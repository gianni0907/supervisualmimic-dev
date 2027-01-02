"""PPO baseline of the two-pad toy: same env, actor, observations and reward as
``toy/train.py``, trained on simulator rollouts without a world model.

  uv run python -m supervisualmimic.toy.ppo --num-envs 4096
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
import tyro
import wandb
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import matrix_from_quat
from tensordict import TensorDict

from supervisualmimic.learners.ppo import Ppo, PpoCfg
from supervisualmimic.models import _CudaGraphNormalization, build_mlp
from supervisualmimic.terrain.dynamic_box import box_sdf
from supervisualmimic.toy.env_cfg import PAD_HALF_SIZE, pad_pose, toy_env_cfg
from supervisualmimic.toy.representation import ToyBoxRepresentation
from supervisualmimic.toy.train import (
  NUM_ACTIONS,
  XI_HIGH,
  XI_LOW,
  Actor,
  ToyProbe,
  _init_wandb,
  _log_video,
  _sample_goal,
  lift_reward_terms,
)


@dataclass
class ToyPpoCfg:
  num_envs: int = 4096
  max_iterations: int = 5000
  num_steps_per_env: int = 24
  """Control steps of every env between two updates."""
  p_squeezed: float = 0.5
  """Share of episodes that start with the box squeezed between the pads."""
  episode_length_s: float = 10.0
  policy_input: Literal["pose", "pose_size", "contact"] = "pose"
  """What the policy sees besides the pads and the goal: box pose and velocity, the same
  plus the box side lengths, or ``contact_input``."""
  actor_hidden_dims: tuple[int, ...] = (512, 256, 128)
  critic_hidden_dims: tuple[int, ...] = (256, 128)
  action_rate: float = 0.03
  """Weight of the action-rate penalty."""
  flush_weight: float = 1.0
  """Weight of the flush-grasp term."""
  cap_contact: bool = True
  """The contact term counts a pad pressed into the box as touching it."""
  squeeze_weight: float = 1.0
  """Weight of the penalty on squeeze above ``squeeze_margin`` times the minimum."""
  squeeze_margin: float = 2.0
  squeeze_ramp: tuple[int, int] = (500, 1500)
  """Iterations between which the squeeze penalty grows from zero to its full weight."""
  log_interval: int = 10
  save_interval: int = 250
  video_interval: int = 500
  """Iterations between videos of env 0 (0: no videos)."""
  video_steps: int = 250
  wandb_project: str = "supervisualmimic-toy"
  run_name: str | None = None
  seed: int = 42
  """Seed of every random generator: env, networks and exploration."""
  device: str = "cuda:0"
  ppo: PpoCfg = field(
    default_factory=lambda: PpoCfg(init_noise_std=0.5, entropy_coef=0.0)
  )


class Critic(nn.Module):
  """Normalized MLP from the privileged observation to the value."""

  def __init__(self, obs_dim: int, hidden_dims: tuple[int, ...]) -> None:
    super().__init__()
    self.norm = _CudaGraphNormalization(obs_dim)
    self.norm.eval()
    self.mlp = build_mlp(obs_dim, hidden_dims, 1)

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    return self.mlp(self.norm(obs))

  def update_normalization(self, x: torch.Tensor) -> None:
    self.norm.train()
    self.norm.update(x)
    self.norm.eval()


def contact_input(
  state: torch.Tensor, xi: torch.Tensor, goal: torch.Tensor
) -> torch.Tensor:
  """Policy observation (B, 51) without the box pose or size: pad positions, velocities
  and target offsets (24), goal (1), then per pad the distances from its center and 4
  corners to the surface (10), the closest surface normal (6) and that surface point's
  velocity relative to the pad (6), in the pad frame, and the object center from the
  pads' midpoint (3) and lowest point's height (1), in the world frame."""
  box_pos, box_quat, joints = state[:, :3], state[:, 3:7], state[:, 7:15]
  box_vel, box_spin, joint_vel = state[:, 15:18], state[:, 18:21], state[:, 21:29]
  half = 0.5 * xi[:, :3]
  pos, yaw = pad_pose(joints)
  cos, sin, zero = torch.cos(yaw), torch.sin(yaw), torch.zeros_like(yaw)
  # Pad axes in the world frame, one per row.
  pad_x = torch.stack([cos, sin, zero], -1)
  pad_y = torch.stack([-sin, cos, zero], -1)
  pad_z = torch.stack([zero, zero, zero + 1.0], -1)
  axes = torch.stack([pad_x, pad_y, pad_z], -2)
  _, hy, hz = PAD_HALF_SIZE
  corners = [[0, 0, 0], [0, hy, hz], [0, hy, -hz], [0, -hy, hz], [0, -hy, -hz]]
  points = pos[:, :, None] + state.new_tensor(corners) @ axes
  dist, normal = box_sdf(
    points, box_pos[:, None, None], box_quat[:, None, None], half[:, None, None]
  )
  normal = normal[:, :, 0]
  surface = pos - dist[:, :, :1] * normal
  pad_vel, yaw_rate = pad_pose(joint_vel)
  spin = box_spin[:, None].expand(-1, 2, -1)
  slip = box_vel[:, None] + torch.cross(spin, surface - box_pos[:, None], dim=-1)
  slip = (
    slip - pad_vel - torch.cross(yaw_rate[..., None] * pad_z, surface - pos, dim=-1)
  )
  lowest = box_pos[:, 2] - (matrix_from_quat(box_quat)[:, 2].abs() * half).sum(-1)
  return torch.cat(
    [
      joints,
      joint_vel,
      state[:, 29:37],
      goal,
      dist.flatten(1),
      (axes @ normal[..., None]).flatten(1),
      (axes @ slip[..., None]).flatten(1),
      box_pos - pos.mean(1),
      lowest[:, None],
    ],
    -1,
  )


def policy_obs(
  kind: str,
  state: torch.Tensor,
  rep_state: torch.Tensor,
  xi: torch.Tensor,
  goal: torch.Tensor,
) -> torch.Tensor:
  """Policy observation of the option ``kind`` of ``ToyPpoCfg.policy_input``."""
  if kind == "contact":
    return contact_input(state, xi, goal)
  parts = [rep_state, goal] + ([xi[:, :3]] if kind == "pose_size" else [])
  return torch.cat(parts, -1)


POLICY_INPUT_DIM = {"pose": 44, "pose_size": 47, "contact": 51}


def squeeze_minimum(xi: torch.Tensor) -> torch.Tensor:
  """Squeeze per pad (N) whose friction just carries the box: m g / (2 mu)."""
  return 9.81 * xi[:, 3] / (2.0 * xi[:, 5])


def squeeze_penalty(
  squeeze: torch.Tensor, contact: torch.Tensor, xi: torch.Tensor, margin: float
) -> torch.Tensor:
  """Squeeze above ``margin`` times the minimum, in units of one motor's limit (60 N);
  zero unless both pads touch the box."""
  excess = (squeeze - margin * squeeze_minimum(xi)).clamp(min=0.0) / 60.0
  return excess * (contact[:, :2] > 0.5).all(-1)


def ramp(it: int, start: int, end: int) -> float:
  """Linear from 0 at iteration ``start`` to 1 at ``end``."""
  return min(max((it - start) / max(end - start, 1), 0.0), 1.0)


def touched_normals(probes: torch.Tensor) -> torch.Tensor:
  """World normal of the box surface closest to each pad (B, 2, 3)."""
  return probes[:, 2:8].unflatten(-1, (2, 3))


def broad_face_alignment(
  joint_pos: torch.Tensor, normals: torch.Tensor
) -> torch.Tensor:
  """Per pad (B, 2): |cos| of the angle between its broad face's normal and the touched
  box surface's normal."""
  yaw = pad_pose(joint_pos)[1]
  return (torch.cos(yaw) * normals[..., 0] + torch.sin(yaw) * normals[..., 1]).abs()


def pad_squeeze(
  normals: torch.Tensor, contact: torch.Tensor, xi: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Mean pad force along the touched box surface's normal (N), its ratio to
  ``squeeze_minimum``, and whether both pads hold the box off the floor, per env."""
  force = contact[:, 3:9].unflatten(-1, (2, 3))
  squeeze = (force * normals).sum(-1).abs().mean(-1)
  found = contact[:, :3] > 0.5
  return (
    squeeze,
    squeeze / squeeze_minimum(xi),
    found[:, 0] & found[:, 1] & ~found[:, 2],
  )


def train(cfg: ToyPpoCfg) -> None:
  device = cfg.device
  env_cfg = toy_env_cfg(cfg.num_envs, cfg.p_squeezed, cfg.episode_length_s)
  env_cfg.seed = cfg.seed
  env = ManagerBasedRlEnv(
    env_cfg,
    device=device,
    render_mode="rgb_array" if cfg.video_interval > 0 else None,
  )
  rep = ToyBoxRepresentation(device).to(device)
  rep.dt = env.step_dt
  probe = ToyProbe(device, pad_corners=False)
  xi_low = torch.tensor(XI_LOW, device=device)
  xi_high = torch.tensor(XI_HIGH, device=device)
  actor_dim = POLICY_INPUT_DIM[cfg.policy_input]
  critic_dim = rep.rep_state_dim + 1 + len(XI_LOW) + probe.dim
  actor = Actor(actor_dim, cfg.actor_hidden_dims).to(device)
  critic = Critic(critic_dim, cfg.critic_hidden_dims).to(device)
  ppo = Ppo(actor, critic, NUM_ACTIONS, cfg.ppo, device)

  log_dir = Path("logs", "toy_ppo", datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
  log_dir.mkdir(parents=True, exist_ok=False)
  (log_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
  _init_wandb(cfg, log_dir)
  print(f"[INFO] Logging to {log_dir}")

  obs, _ = env.reset()
  # Spread the first episode ends so episodes do not end in lockstep.
  env.episode_length_buf = torch.randint_like(
    env.episode_length_buf, env.max_episode_length
  )
  goal = _sample_goal(cfg.num_envs, device)
  last_ok = torch.zeros(cfg.num_envs, device=device)
  sums: dict[str, torch.Tensor] = {}
  frames: list | None = None

  def add(name: str, value: torch.Tensor, mask: torch.Tensor) -> None:
    """Accumulate the sum and count of ``value`` over ``mask``."""
    entry = torch.stack([(value * mask).sum(), mask.float().sum()])
    sums[name] = sums.get(name, 0.0) + entry

  def read() -> tuple[torch.Tensor, torch.Tensor]:
    """Actor and critic observations of the envs as they are now."""
    state, xi = obs["full_state"], obs["sim_context"]
    rep_state = rep.represent(state)
    probes = probe(rep.extract_aux_state(state), rep.joint_pos(rep_state), xi)
    actor_obs = policy_obs(cfg.policy_input, state, rep_state, xi, goal)
    sim_ctx = 2.0 * (xi - xi_low) / (xi_high - xi_low) - 1.0
    return actor_obs, torch.cat([rep_state, goal, sim_ctx, probes], -1)

  @torch.no_grad()
  def collect(squeeze_weight: float) -> TensorDict:
    """A time-major rollout; the normalizers take it in at the end."""
    nonlocal obs, goal, last_ok
    steps = []
    for _ in range(cfg.num_steps_per_env):
      actor_obs, critic_obs = read()
      actor_td = TensorDict({"actor": actor_obs}, batch_size=[cfg.num_envs])
      mean = actor(actor_td)
      sample = ppo.explore(mean)
      action = sample.clamp(-1.0, 1.0)
      prev_action = env.action_manager.action.clone()
      xi = obs["sim_context"]
      obs, _, terminated, truncated, _ = env.step(action)
      if frames is not None:
        frames.append(env.render())
      dones = terminated | truncated
      alive = ~dones
      rep_state = rep.represent(obs["full_state"])
      joint_pos = rep.joint_pos(rep_state)
      probes = probe(rep.extract_aux_state(obs["full_state"]), joint_pos, xi)
      normals = touched_normals(probes)
      if cfg.cap_contact:
        # Columns 0-1: scaled pad-box distances, negative inside the box.
        probes = torch.cat([probes[:, :2].clamp(min=0.0), probes[:, 2:]], -1)
      terms, lift = lift_reward_terms(
        rep_state,
        probes,
        goal,
        xi,
        action,
        prev_action,
        cfg.action_rate,
        cfg.flush_weight,
        alignment=broad_face_alignment(joint_pos, normals),
      )
      squeeze, ratio, held = pad_squeeze(normals, obs["contact"], xi)
      terms["squeeze"] = -squeeze_weight * squeeze_penalty(
        squeeze, obs["contact"], xi, cfg.squeeze_margin
      )
      # A done env already shows its next episode, so its last step earns nothing.
      reward = sum(terms.values()) * alive
      steps.append(
        TensorDict(
          {
            "obs": actor_td,
            "reward": reward * env.step_dt,
            "done": dones,
            "truncated": truncated & ~terminated,
            **ppo.record(mean, sample, critic_obs),
          },
          batch_size=[cfg.num_envs],
        )
      )
      error = (lift - goal[:, 0]).abs()
      held = held & alive
      add("Sim/reward", reward, alive)
      add("Sim/lift_error_cm", 100.0 * error, alive)
      add("Sim/success", (error < 0.02).float(), alive)
      add("Sim/held", held.float(), alive)
      add("Sim/box_out", (terminated & ~truncated).float(), torch.ones_like(alive))
      add("Force/squeeze_N", squeeze, held)
      add("Force/squeeze_over_minimum", ratio, held)
      for name, value in terms.items():
        add(f"Reward/{name}", value, alive)
      # Success = within 2 cm of the goal at the episode's end.
      add("Episode/success", last_ok, dones)
      last_ok = (error < 0.02).float()
      goal = torch.where(dones[:, None], _sample_goal(cfg.num_envs, device), goal)
    rollout = torch.stack(steps)
    actor.update_normalization(rollout["obs", "actor"].flatten(0, 1))
    critic.update_normalization(rollout["critic_obs"].flatten(0, 1))
    return rollout

  # One rollout for the normalizers alone.
  collect(0.0)
  sums.clear()
  start = time.time()
  for it in range(cfg.max_iterations):
    if cfg.video_interval > 0 and it % cfg.video_interval == 0 and frames is None:
      frames = []
    rollout = collect(cfg.squeeze_weight * ramp(it, *cfg.squeeze_ramp))
    with torch.no_grad():
      last_value = critic(read()[1]).squeeze(-1)
    logs = ppo.update(rollout, last_value)

    if frames is not None and len(frames) >= cfg.video_steps:
      _log_video(frames, log_dir / f"video_{it:06d}.mp4", round(1.0 / env.step_dt), it)
      frames = None

    if it % cfg.log_interval == 0 and it > 0:
      row = {k: float(v[0] / v[1].clamp(min=1.0)) for k, v in sums.items()}
      row |= {f"Ppo/{k}": float(v) for k, v in logs.items()}
      steps = cfg.log_interval * cfg.num_steps_per_env * cfg.num_envs
      row["Perf/steps_per_s"] = steps / (time.time() - start)
      wandb.log(row, step=it)
      print(
        f"it {it:6d}  sim reward {row['Sim/reward']:.3f}  "
        f"success {row['Sim/success']:.2f}  episode success "
        f"{row['Episode/success']:.2f}  lift err {row['Sim/lift_error_cm']:.1f} cm  "
        f"squeeze {row['Force/squeeze_N']:.1f} N "
        f"({row['Force/squeeze_over_minimum']:.1f}x)  std {row['Ppo/noise_std']:.2f}  "
        f"{row['Perf/steps_per_s']:.0f} steps/s",
        flush=True,
      )
      sums.clear()
      start = time.time()
    if it % cfg.save_interval == 0 or it == cfg.max_iterations - 1:
      torch.save(actor.state_dict(), log_dir / "actor.pt")
      torch.save(critic.state_dict(), log_dir / "critic.pt")
      torch.save(ppo.log_std.detach(), log_dir / "log_std.pt")

  env.close()
  wandb.finish()


if __name__ == "__main__":
  train(tyro.cli(ToyPpoCfg))
