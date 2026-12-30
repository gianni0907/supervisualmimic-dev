"""Online world-model + BPTT training of the two-pad toy on squeeze-lift (P2).

SVM's loop: the policy acts in the simulator, every transition goes to the replay
buffer, the world model trains on buffer windows and the actor-critic trains on
rollouts the world model imagines from buffer states.

  uv run python -m supervisualmimic.toy.train --num-envs 4096
  uv run python -m supervisualmimic.toy.train --no-probes   # world model without probes
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import imageio
import torch
import torch.nn as nn
import tyro
import wandb
from mjlab.envs import ManagerBasedRlEnv
from tensordict import TensorDict

from supervisualmimic.learners.policy_learner import (
  ActorCriticPolicyLearner,
  ActorCriticPolicyLearnerCfg,
)
from supervisualmimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
from supervisualmimic.models import Dynamics, _CudaGraphNormalization, build_mlp
from supervisualmimic.replay_buffer import FieldSpec, ReplayBuffer
from supervisualmimic.runners.runner import Ratio
from supervisualmimic.terrain.dynamic_box import toy_probes
from supervisualmimic.toy.env_cfg import PAD_HALF_SIZE, pad_pose, toy_env_cfg
from supervisualmimic.toy.impulse import ImpulseDynamics, ImpulseWorldModelLearner
from supervisualmimic.toy.representation import ToyBoxRepresentation
from supervisualmimic.toy.wm_video import WorldModelGhost, render_with_ghost

NUM_ACTIONS = 8
XI_LOW = (0.08, 0.08, 0.08, 0.2, 0.4, 0.6)
XI_HIGH = (0.3, 0.3, 0.3, 2.0, 1.0, 1.2)
"""Ranges of the sim context: box sides (3), mass, box-floor and box-pad friction."""
TABLE = (0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.01, 0.01, 0.01)
"""Scene box for ``terrain.boxes`` (center, quaternion, full size): buried, so the
scene distance is the floor's."""
# ponytail: a buried box stands in for "no table"; drop the box argument if the table never returns.
GOAL_RANGE = (0.1, 0.4)
"""Target lift of the box's lowest point above the floor (m)."""


@dataclass
class ToyTrainCfg:
  num_envs: int = 4096
  max_iterations: int = 20_000
  probes: bool = True
  """Whether the world model reads the probe features (False: the no-probe variant)."""
  impulse: bool = False
  """World model with TGI-style contact forces (WM-b, ``toy/impulse.py``); needs probes."""
  solved_friction: bool = False
  """With ``impulse``: pad friction from a no-slip solve capped at mu*N, no box residual."""
  detach_torque: bool = False
  """With ``impulse``: no gradient through the box contact torque in imagination."""
  recompute: bool = False
  """With ``impulse``: recompute the world model's activations in the imagination's
  backward instead of storing them (less memory, one more forward)."""
  spread_contact: bool = False
  """With ``impulse``: each pad's force acts at the average of 5x5 points per pad face,
  weighted by their gap to the box, instead of at the closest point."""
  p_squeezed: float = 0.5
  """Share of episodes that start with the box squeezed between the pads."""
  episode_length_s: float = 10.0
  buffer_size: int = 1000
  replay_ratio: int = 16
  dynamics_hidden_dims: tuple[int, ...] = (2048, 2048, 2048)
  actor_hidden_dims: tuple[int, ...] = (512, 256, 128)
  critic_hidden_dims: tuple[int, ...] = (256, 128)
  termination_softness: float = 0.05
  pad_corner_probes: bool = True
  """Whether the probes include the pad corners' distances to the box (16)."""
  actor_pad_corners: bool = False
  """Whether the actor also observes the pad corners' distances to the box (16)."""
  action_rate: float = 0.01
  """Weight of the action-rate penalty."""
  flush_weight: float = 0.0
  """Weight of the flush-grasp term: pad faces aligned with box faces while gripping."""
  grad_cap: float = 0.0
  """Per-trajectory cap on the imagination gradient, in multiples of the batch
  median, at every step's actions and state (0: off)."""
  log_interval: int = 10
  save_interval: int = 1000
  video_interval: int = 1000
  """Iterations between videos of env 0 (0: no videos)."""
  video_steps: int = 250
  wandb_project: str = "supervisualmimic-toy"
  run_name: str | None = None
  device: str = "cuda:0"
  wm: WorldModelLearnerCfg = field(
    default_factory=lambda: WorldModelLearnerCfg(
      nominal_error_joint_pos=0.01, nominal_error_joint_vel=0.1
    )
  )
  policy: ActorCriticPolicyLearnerCfg = field(
    default_factory=ActorCriticPolicyLearnerCfg
  )


PAD_CORNER_DIM = 16
"""Probe features 72:88: the pad corners' distances to the box."""


def actor_input(
  rep_state: torch.Tensor, goal: torch.Tensor, probes: torch.Tensor, pad_corners: bool
) -> torch.Tensor:
  """Actor observation: rep state, goal, and optionally the pad corner distances."""
  parts = [rep_state, goal]
  if pad_corners:
    parts.append(probes[:, -PAD_CORNER_DIM:])
  return torch.cat(parts, -1)


class ToyProbe(nn.Module):
  """The 72 probe features (88 with the pad corners), in the ``terrain(aux, joint_pos, ids)`` form the world
  model learner calls; ``ids`` holds the raw sim context (box sides first)."""

  def __init__(self, device: str, pad_corners: bool = True) -> None:
    super().__init__()
    self.pad_corners = pad_corners
    self.dim = 72 + (PAD_CORNER_DIM if pad_corners else 0)
    self.register_buffer("table", torch.tensor(TABLE, device=device), persistent=False)
    self.register_buffer(
      "pad_half", torch.tensor(PAD_HALF_SIZE, device=device), persistent=False
    )

  def forward(
    self, aux: torch.Tensor, joint_pos: torch.Tensor, xi: torch.Tensor
  ) -> torch.Tensor:
    pos, yaw = pad_pose(joint_pos)
    return toy_probes(
      pos,
      yaw,
      self.pad_half,
      aux[:, :3],
      aux[:, 3:7],
      0.5 * xi[:, :3],
      self.table,
      pad_corners=self.pad_corners,
    )


class Actor(nn.Module):
  """Normalized MLP from ``obs["actor"]`` to actions in [-1, 1]."""

  def __init__(
    self, obs_dim: int, hidden_dims: tuple[int, ...], num_actions: int = NUM_ACTIONS
  ) -> None:
    super().__init__()
    self.norm = _CudaGraphNormalization(obs_dim)
    self.norm.eval()
    self.mlp = build_mlp(obs_dim, hidden_dims, num_actions)

  def forward(self, obs: TensorDict) -> torch.Tensor:
    return torch.tanh(self.mlp(self.norm(obs["actor"])))

  def update_normalization(self, x: torch.Tensor) -> None:
    self.norm.train()
    self.norm.update(x)
    self.norm.eval()


def lift_reward(
  rep_state: torch.Tensor,
  probes: torch.Tensor,
  goal: torch.Tensor,
  xi: torch.Tensor,
  action: torch.Tensor,
  last_action: torch.Tensor,
  action_rate: float = 0.01,
  flush_weight: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Squeeze-lift reward (doc §9.2) and the lift of the box's lowest point (m)."""
  terms, lift = lift_reward_terms(
    rep_state, probes, goal, xi, action, last_action, action_rate, flush_weight
  )
  return sum(terms.values()), lift


def face_alignment(rep_state: torch.Tensor) -> torch.Tensor:
  """Per pad (B, 2): |cos| of the angle between the pad face normal and the closest
  box face normal, from the pad yaws and the box rot6d (columns 0 and 1, interleaved)."""
  r6 = rep_state[:, 29:35]
  c0, c1 = r6[:, 0::2], r6[:, 1::2]
  box_axes = torch.stack([c0, c1, torch.cross(c0, c1, dim=-1)], 1)
  yaw = rep_state[:, 13:18:4]
  pad_x = torch.stack([torch.cos(yaw), torch.sin(yaw), torch.zeros_like(yaw)], -1)
  return (pad_x @ box_axes.transpose(-1, -2)).abs().amax(-1)


def lift_reward_terms(
  rep_state: torch.Tensor,
  probes: torch.Tensor,
  goal: torch.Tensor,
  xi: torch.Tensor,
  action: torch.Tensor,
  last_action: torch.Tensor,
  action_rate: float = 0.01,
  flush_weight: float = 0.0,
  alignment: torch.Tensor | None = None,
  tight_weight: float = 0.0,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
  """Weighted terms of the squeeze-lift reward and the lift of the box's lowest point.
  ``alignment`` (B, 2): each gripper's face alignment, default from the pad yaws."""
  g_b = rep_state[:, 1:4]
  lift = rep_state[:, 0] - (g_b.abs() * 0.5 * xi[:, :3]).sum(-1)
  pad_box = 0.25 * probes[:, 0:2]
  contact = torch.sigmoid((0.005 - pad_box) / 0.005)
  # Box surface normal at each pad's contact: side face when it is near horizontal.
  side = torch.sigmoid((0.5 - probes[:, 4:8:3].abs()) / 0.1)
  grip = contact[:, 0] * contact[:, 1] * side[:, 0] * side[:, 1]
  error_sq = (lift - goal[:, 0]) ** 2
  terms = {
    "lift_wide": 1.0 * grip * torch.exp(-error_sq / 0.25**2),
    "lift_narrow": 1.0 * grip * torch.exp(-error_sq / 0.05**2),
    "approach": 0.5 * torch.exp(-(pad_box.clamp(min=0.0) ** 2) / 0.2**2).mean(-1),
    "contact": 0.5 * grip,
    "action_rate": -action_rate * (action - last_action).pow(2).sum(-1),
  }
  if tight_weight > 0:
    terms["lift_tight"] = tight_weight * grip * torch.exp(-error_sq / 0.015**2)
  if flush_weight > 0:
    if alignment is None:
      alignment = face_alignment(rep_state)
    flush = torch.exp(-(1.0 - alignment) / 0.03)
    terms["flush"] = flush_weight * grip * flush[:, 0] * flush[:, 1]
  return terms, lift


class _CapRows(torch.autograd.Function):
  """Identity; the backward scales each row's gradient to at most ``cap`` times the
  median row norm."""

  @staticmethod
  def forward(ctx, x: torch.Tensor, cap: float) -> torch.Tensor:
    ctx.cap = cap
    return x.view_as(x)

  @staticmethod
  def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor, None]:
    norm = grad.norm(dim=-1, keepdim=True)
    limit = ctx.cap * norm.median()
    return grad * torch.clamp(limit / (norm + 1e-12), max=1.0), None


def cap_rows(x: torch.Tensor, cap: float) -> torch.Tensor:
  return _CapRows.apply(x, cap) if cap > 0 else x


def box_out(aux: torch.Tensor, softness: float) -> torch.Tensor:
  """Soft version of the env's box_out termination."""
  error = torch.maximum(aux[:, :2].abs().max(-1).values, -aux[:, 2] / 0.1)
  return torch.sigmoid((error - 1.0) / softness)


class ToyImagination:
  """World-model env for the policy learner: imagined rollouts from buffer states."""

  def __init__(
    self,
    dynamics: Dynamics,
    representation: ToyBoxRepresentation,
    probe: ToyProbe,
    wm_probes: bool,
    replay_buffer: ReplayBuffer,
    batch_size: int,
    softness: float,
    grad_cap: float = 0.0,
    actor_pad_corners: bool = False,
    action_rate: float = 0.01,
    flush_weight: float = 0.0,
  ) -> None:
    self.dynamics = dynamics
    self.representation = representation
    self.probe = probe
    self.wm_probes = wm_probes
    self.replay_buffer = replay_buffer
    self.num_envs = batch_size
    self.num_actions = NUM_ACTIONS
    self.softness = softness
    self.grad_cap = grad_cap
    self.actor_pad_corners = actor_pad_corners
    self.action_rate = action_rate
    self.flush_weight = flush_weight
    self.max_step_reward = representation.dt * (3.0 + flush_weight)

  def sample_initial_states(self) -> TensorDict:
    return self.replay_buffer.sample(1, self.num_envs).squeeze(1)

  def reset(self, batch: TensorDict) -> TensorDict:
    full = batch["state"]
    self.aux = self.representation.extract_aux_state(full).detach()
    self.rep_state = self.representation.represent(full).detach()
    self.last_actions = batch["prev_action"].detach()
    self.sim_ctx, self.xi, self.goal = batch["sim_ctx"], batch["xi"], batch["goal"]
    self._update_probes()
    return self._obs()

  def step(
    self, actions: torch.Tensor
  ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
    feat = self.probes if self.wm_probes else None
    actions = cap_rows(actions, self.grad_cap)
    self.aux, self.rep_state = self.dynamics(
      self.rep_state, actions, self.aux, self.sim_ctx, feat
    )
    self.aux = cap_rows(self.aux, self.grad_cap)
    self.rep_state = cap_rows(self.rep_state, self.grad_cap)
    self._update_probes()
    reward, _ = lift_reward(
      self.rep_state,
      self.probes,
      self.goal,
      self.xi,
      actions,
      self.last_actions,
      self.action_rate,
      self.flush_weight,
    )
    self.last_actions = actions
    term = box_out(self.aux, self.softness)
    return self._obs(), reward * self.representation.dt, term, {}

  def _update_probes(self) -> None:
    joint_pos = self.representation.joint_pos(self.rep_state)
    self.probes = self.probe(self.aux, joint_pos, self.xi)

  def _obs(self) -> TensorDict:
    actor = actor_input(self.rep_state, self.goal, self.probes, self.actor_pad_corners)
    critic = torch.cat([actor, self.sim_ctx, self.probes], -1)
    return TensorDict({"actor": actor, "critic": critic}, batch_size=[self.num_envs])


def build_dynamics(
  cfg: ToyTrainCfg,
  rep: ToyBoxRepresentation,
  probe: ToyProbe,
  xi_low: torch.Tensor,
  xi_high: torch.Tensor,
) -> Dynamics:
  """The world model of ``cfg``: SVM's MLP, or WM-b with contact forces."""
  args = (
    rep,
    NUM_ACTIONS,
    len(XI_LOW),
    torch.ones(NUM_ACTIONS, device=xi_low.device),
    torch.zeros(NUM_ACTIONS, device=xi_low.device),
    tuple(cfg.dynamics_hidden_dims),
    probe.dim if cfg.probes else 0,
  )
  if cfg.impulse:
    assert cfg.probes, "the contact-force world model reads the probe features"
    return ImpulseDynamics(
      *args,
      xi_low,
      xi_high,
      probe.table,
      cfg.solved_friction,
      cfg.detach_torque,
      cfg.recompute,
      cfg.spread_contact,
    ).to(xi_low.device)
  return Dynamics(*args).to(xi_low.device)


def _sample_goal(n: int, device: str) -> torch.Tensor:
  low, high = GOAL_RANGE
  return low + (high - low) * torch.rand(n, 1, device=device)


def _init_wandb(cfg: ToyTrainCfg, log_dir: Path) -> None:
  mode = None
  if "WANDB_MODE" not in os.environ and not wandb.api.api_key:
    print("[INFO] No Weights & Biases login found: training without it.")
    mode = "disabled"
  wandb.init(
    project=cfg.wandb_project,
    name=cfg.run_name or log_dir.name,
    config=asdict(cfg),
    mode=mode,
  )


def train(cfg: ToyTrainCfg) -> None:
  device = cfg.device
  env = ManagerBasedRlEnv(
    toy_env_cfg(cfg.num_envs, cfg.p_squeezed, cfg.episode_length_s),
    device=device,
    render_mode="rgb_array" if cfg.video_interval > 0 else None,
  )
  decimation = env.cfg.decimation

  rep = ToyBoxRepresentation(device).to(device)
  rep.dt = env.step_dt
  rep.substep_coeff = (decimation + 1) / (2 * decimation)
  assert cfg.pad_corner_probes or not cfg.actor_pad_corners
  probe = ToyProbe(device, cfg.pad_corner_probes)
  xi_low = torch.tensor(XI_LOW, device=device)
  xi_high = torch.tensor(XI_HIGH, device=device)
  dynamics = build_dynamics(cfg, rep, probe, xi_low, xi_high)

  schema = {
    "state": FieldSpec(rep.full_state_dim),
    "action": FieldSpec(NUM_ACTIONS),
    "prev_action": FieldSpec(NUM_ACTIONS),
    "terminated": FieldSpec(dtype=torch.bool),
    "truncated": FieldSpec(dtype=torch.bool),
    "sim_ctx": FieldSpec(len(XI_LOW)),
    "xi": FieldSpec(len(XI_LOW)),
    "goal": FieldSpec(1),
    "contact": FieldSpec(12),
  }
  buffer = ReplayBuffer(schema, cfg.buffer_size, cfg.num_envs, device)
  # The learner reads the probe input under the key "terrain_id".
  learner_cls = ImpulseWorldModelLearner if cfg.impulse else WorldModelLearner
  wm_learner = learner_cls(
    dynamics, rep, cfg.wm, device=device, terrain=probe if cfg.probes else None
  )
  imagination = ToyImagination(
    dynamics,
    rep,
    probe,
    cfg.probes,
    buffer,
    cfg.policy.batch_size,
    cfg.termination_softness,
    cfg.grad_cap,
    cfg.actor_pad_corners,
    cfg.action_rate,
    cfg.flush_weight,
  )
  actor_dim = rep.rep_state_dim + 1 + (PAD_CORNER_DIM if cfg.actor_pad_corners else 0)
  actor = Actor(actor_dim, cfg.actor_hidden_dims).to(device)
  critic = build_mlp(actor_dim + len(XI_LOW) + probe.dim, cfg.critic_hidden_dims, 1).to(
    device
  )
  learner = ActorCriticPolicyLearner(actor, critic, imagination, cfg.policy, device)
  ghost = WorldModelGhost(
    dynamics, rep, probe, cfg.probes, xi_low, xi_high, cfg.policy.horizon
  )

  log_dir = Path("logs", "toy", datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
  log_dir.mkdir(parents=True, exist_ok=False)
  (log_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
  _init_wandb(cfg, log_dir)
  print(f"[INFO] Logging to {log_dir}")

  should_train = Ratio(
    cfg.num_envs
    / cfg.wm.num_batches
    / cfg.wm.batch_size
    / cfg.wm.horizon
    * cfg.replay_ratio
  )
  obs, _ = env.reset()
  # Spread the first episode ends so episodes do not end in lockstep.
  env.episode_length_buf = torch.randint_like(
    env.episode_length_buf, env.max_episode_length
  )
  ep_return = torch.zeros(cfg.num_envs, device=device)
  ep_length = torch.zeros(cfg.num_envs, device=device)
  last_ok = torch.zeros(cfg.num_envs, device=device)
  episodes = dict.fromkeys(("return", "length", "success", "count"), 0.0)
  goal = _sample_goal(cfg.num_envs, device)
  sums: dict[str, float] = {}
  logs: dict[str, torch.Tensor] = {}
  start = time.time()

  frames: list | None = None
  for it in range(cfg.max_iterations):
    if cfg.video_interval > 0 and it % cfg.video_interval == 0 and frames is None:
      frames = []
      ghost.reset()
    with torch.inference_mode():
      state = obs["full_state"]
      xi = obs["sim_context"]
      sim_ctx = 2.0 * (xi - xi_low) / (xi_high - xi_low) - 1.0
      rep_state = rep.represent(state)
      probes = probe(rep.extract_aux_state(state), rep.joint_pos(rep_state), xi)
      actor_obs = actor_input(rep_state, goal, probes, cfg.actor_pad_corners)
      mean = actor(TensorDict({"actor": actor_obs}, batch_size=[cfg.num_envs]))
      action = learner.explore(mean).clamp(-1.0, 1.0)
      prev_action = env.action_manager.action.clone()
      if frames is not None:
        predicted = ghost.step(state[:1], action[:1], xi[:1])
      obs, _, terminated, truncated, _ = env.step(action)
      dones = terminated | truncated
      if frames is not None:
        if dones[0]:
          ghost.k, predicted = 0, None
        else:
          ghost.record_error(predicted, obs["full_state"][:1])
        frames.append(render_with_ghost(env, predicted, 0.5 * xi[0, :3]))
      buffer.insert(
        TensorDict(
          {
            "state": state,
            "action": action,
            "prev_action": prev_action,
            "terminated": terminated & ~truncated,
            "truncated": truncated,
            "sim_ctx": sim_ctx,
            "xi": xi,
            "goal": goal,
            "contact": obs["contact"],
          },
          batch_size=[cfg.num_envs],
        )
      )
      next_state = obs["full_state"]
      next_rep = rep.represent(next_state)
      aux = rep.extract_aux_state(next_state)
      terms, lift = lift_reward_terms(
        next_rep,
        probe(aux, rep.joint_pos(next_rep), xi),
        goal,
        xi,
        action,
        prev_action,
        cfg.action_rate,
        cfg.flush_weight,
      )
      reward = sum(terms.values())
      alive = (~dones).float()
      num_alive = alive.sum().clamp(min=1.0)
      step_stats = {
        "Sim/reward": (reward * alive).sum() / num_alive,
        "Sim/lift_error_cm": 100.0
        * ((lift - goal[:, 0]).abs() * alive).sum()
        / num_alive,
        "Sim/success": (((lift - goal[:, 0]).abs() < 0.02).float() * alive).sum()
        / num_alive,
        "Sim/box_out": (terminated & ~truncated).float().mean(),
      }
      step_stats |= {
        f"Reward/{k}": (v * alive).sum() / num_alive for k, v in terms.items()
      }
      for k, v in step_stats.items():
        sums[k] = sums.get(k, 0.0) + float(v)
      # Episode return of the simulator reward; success = within 2 cm at the end.
      ep_return += reward * env.step_dt * alive
      ep_length += 1.0
      ended = dones.float()
      episodes["return"] += float((ep_return * ended).sum())
      episodes["length"] += float((ep_length * ended).sum())
      episodes["success"] += float((last_ok * ended).sum())
      episodes["count"] += float(ended.sum())
      last_ok = ((lift - goal[:, 0]).abs() < 0.02).float()
      ep_return *= 1.0 - ended
      ep_length *= 1.0 - ended
      goal = torch.where(dones[:, None], _sample_goal(cfg.num_envs, device), goal)

    if frames is not None and len(frames) >= cfg.video_steps:
      _log_video(frames, log_dir / f"video_{it:06d}.mp4", round(1.0 / env.step_dt), it)
      if wandb.run is not None:
        wandb.log({"WM/video_box_error_cm": ghost.mean_box_error_cm}, step=it)
      frames = None

    wm_learner.update_normalization(state.clone(), action.clone())
    actor.update_normalization(actor_obs.clone())

    for _ in range(should_train(it)):
      if buffer.num_transitions < cfg.wm.horizon:
        continue
      data = (
        buffer.sample(cfg.wm.horizon, cfg.wm.batch_size)
        for _ in range(cfg.wm.num_batches)
      )
      logs.update(wm_learner.update(_as_terrain_ids(data)))
      logs.update(learner.update())

    if it % cfg.log_interval == 0 and it > 0:
      elapsed = time.time() - start
      row = {k: v / cfg.log_interval for k, v in sums.items()}
      row |= {k: float(v) for k, v in logs.items()}
      if episodes["count"] > 0:
        row["Episode/return"] = episodes["return"] / episodes["count"]
        row["Episode/length_s"] = episodes["length"] / episodes["count"] * env.step_dt
        row["Episode/success"] = episodes["success"] / episodes["count"]
      row["Perf/steps_per_s"] = cfg.log_interval * cfg.num_envs / elapsed
      wandb.log(row, step=it)
      print(
        f"it {it:6d}  sim reward {row['Sim/reward']:.3f}  "
        f"success {row['Sim/success']:.2f}  lift err {row['Sim/lift_error_cm']:.1f} cm  "
        f"wm loss {row.get('Loss/state', float('nan')):.3f}  "
        f"imagined reward {row.get('Policy/reward', float('nan')):.3f}  "
        f"episode return {row.get('Episode/return', float('nan')):.2f}  "
        f"{row['Perf/steps_per_s']:.0f} steps/s"
      )
      sums.clear()
      if episodes["count"] > 0:
        episodes = dict.fromkeys(episodes, 0.0)
      start = time.time()
    if it % cfg.save_interval == 0 or it == cfg.max_iterations - 1:
      torch.save({"dynamics": dynamics.state_dict()}, log_dir / "world_model.pt")
      torch.save(actor.state_dict(), log_dir / "actor.pt")
      torch.save(critic.state_dict(), log_dir / "critic.pt")

  env.close()
  wandb.finish()


def _log_video(frames: list, path: Path, fps: int, it: int) -> None:
  """Write ``frames`` to ``path`` and log it to W&B as ``Video/sim``."""
  imageio.mimsave(path, frames, fps=fps)
  if wandb.run is not None:
    wandb.log({"Video/sim": wandb.Video(str(path), format="mp4")}, step=it)


def _as_terrain_ids(data):
  """Buffer windows with the raw sim context under the learner's probe key."""
  for td in data:
    td["terrain_id"] = td["xi"]
    yield td


if __name__ == "__main__":
  train(tyro.cli(ToyTrainCfg))
