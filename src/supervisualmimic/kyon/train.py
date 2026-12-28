"""Online world-model + BPTT training of block 3 on the box lift with Kyon's arms
(docs/toy_box_experiment.md, section 17.3).

The toy's loop (``toy/train.py``): block 3 acts in the simulator through frozen block
2 (``Block3Driver``), the world model (``KyonDynamics``) trains on buffer windows and
the actor-critic on rollouts it imagines. The actor sees the rep state (box, hands,
block 3's command state, episode time) and the goal (box start raised by the lift) in
the task frame; no arm joints. Reward: ``kyon/rewards.py``.

  docker/run.sh uv run python -m supervisualmimic.kyon.train --checkpoint logs/block2/model_49999.pt
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import torch
import tyro
import wandb
from mjlab.envs import ManagerBasedRlEnv
from tensordict import TensorDict

from supervisualmimic.kyon.box_env import (
  BOX_FAR,
  NUM_ACTIONS,
  Block3Driver,
  box_env_cfg,
  scripted_action,
)
from supervisualmimic.kyon.impulse import KyonDynamics, KyonProbe
from supervisualmimic.kyon.play_b2 import DEFAULT_CHECKPOINT
from supervisualmimic.kyon.representation import PELVIS, KyonBoxRepresentation
from supervisualmimic.kyon.rewards import (
  AT_GOAL,
  MAX_STEP_REWARD,
  goal_in_task,
  lift_reward_terms,
)
from supervisualmimic.learners.policy_learner import (
  ActorCriticPolicyLearner,
  ActorCriticPolicyLearnerCfg,
)
from supervisualmimic.learners.wm_learner import WorldModelLearnerCfg
from supervisualmimic.models import build_mlp
from supervisualmimic.replay_buffer import FieldSpec, ReplayBuffer
from supervisualmimic.runners.runner import Ratio
from supervisualmimic.toy.impulse import ImpulseWorldModelLearner
from supervisualmimic.toy.train import (
  TABLE,
  XI_HIGH,
  XI_LOW,
  Actor,
  _as_terrain_ids,
  _log_video,
  cap_rows,
)


@dataclass
class KyonTrainCfg:
  num_envs: int = 2048
  max_iterations: int = 20_000
  checkpoint: Path = DEFAULT_CHECKPOINT
  """Block 2's training checkpoint."""
  solved_friction: bool = True
  """Hand friction from a no-slip solve capped at mu*N (the middle-ground model)."""
  episode_length_s: float = 10.0
  buffer_size: int = 1000
  replay_ratio: int = 32
  dynamics_hidden_dims: tuple[int, ...] = (2048, 2048, 2048)
  actor_hidden_dims: tuple[int, ...] = (512, 256, 128)
  critic_hidden_dims: tuple[int, ...] = (256, 128)
  termination_softness: float = 0.05
  lift_range: tuple[float, float] = (0.10, 0.40)
  """Goal height above the box's start, sampled per episode (m)."""
  warm_fraction: float = 0.5
  """Share of episodes that start with the scripted grasp."""
  warm_until_s: tuple[float, float] = (3.5, 7.0)
  """Range of the per-episode handoff time from the scripted grasp to block 3 (s):
  squeeze at 3 s, lift from 4.5 s to 5.5 s, then hold."""
  noise_start: float = 0.3
  noise_end: float = 0.05
  noise_decay_fraction: float = 0.6
  """Exploration noise falls linearly from noise_start to noise_end over this share of
  the iterations."""
  grad_cap: float = 0.0
  log_interval: int = 10
  save_interval: int = 1000
  video_interval: int = 1000
  """Iterations between videos of env 0 (0: no videos)."""
  video_steps: int = 500
  wandb_project: str = "supervisualmimic-kyon"
  run_name: str | None = None
  device: str = "cuda:0"
  wm: WorldModelLearnerCfg = field(
    default_factory=lambda: WorldModelLearnerCfg(
      nominal_error_body_pos=0.01,
      nominal_error_body_rot=0.02,
      nominal_error_body_vel=0.1,
      nominal_error_body_avel=0.5,
    )
  )
  policy: ActorCriticPolicyLearnerCfg = field(
    default_factory=lambda: ActorCriticPolicyLearnerCfg(batch_size=2048)
  )


def noise_at(cfg: KyonTrainCfg, it: int) -> float:
  frac = min(it / max(cfg.noise_decay_fraction * cfg.max_iterations, 1.0), 1.0)
  return cfg.noise_start + frac * (cfg.noise_end - cfg.noise_start)


def sample_goal(state: torch.Tensor, cfg: KyonTrainCfg) -> torch.Tensor:
  """World goal (N, 3): the box's position raised by a sampled lift."""
  lo, hi = cfg.lift_range
  lift = lo + (hi - lo) * torch.rand_like(state[:, 2])
  return state[:, :3] + torch.stack([0.0 * lift, 0.0 * lift, lift], -1)


def box_far_soft(aux: torch.Tensor, softness: float) -> torch.Tensor:
  """Soft version of the env's box_far termination."""
  far = (aux[:, :2] - aux[:, PELVIS][:, :2]).norm(dim=-1) / BOX_FAR
  error = torch.maximum(far, -aux[:, 2] / 0.1)
  return torch.sigmoid((error - 1.0) / softness)


class KyonImagination:
  """World-model env for the policy learner: imagined rollouts from buffer states."""

  def __init__(self, dynamics, representation, probe, buffer, cfg: KyonTrainCfg):
    self.dynamics = dynamics
    self.representation = representation
    self.probe = probe
    self.replay_buffer = buffer
    self.cfg = cfg
    self.num_envs = cfg.policy.batch_size
    self.num_actions = NUM_ACTIONS
    self.max_step_reward = representation.dt * MAX_STEP_REWARD

  def sample_initial_states(self) -> TensorDict:
    return self.replay_buffer.sample(1, self.num_envs).squeeze(1)

  def reset(self, batch: TensorDict) -> TensorDict:
    full = batch["state"]
    self.aux = self.representation.extract_aux_state(full).detach()
    self.rep_state = self.representation.represent(full).detach()
    self.last_actions = batch["prev_action"].detach()
    self.sim_ctx, self.xi, self.goal = batch["sim_ctx"], batch["xi"], batch["goal"]
    self.probes = self.probe(self.aux, None, self.xi)
    return self._obs()

  def step(self, actions: torch.Tensor):
    cap = self.cfg.grad_cap
    actions = cap_rows(actions, cap)
    self.aux, self.rep_state = self.dynamics(
      self.rep_state, actions, self.aux, self.sim_ctx, self.probes
    )
    self.aux = cap_rows(self.aux, cap)
    self.rep_state = cap_rows(self.rep_state, cap)
    self.probes = self.probe(self.aux, None, self.xi)
    term = box_far_soft(self.aux, self.cfg.termination_softness)
    terms = lift_reward_terms(
      self.aux,
      self.probes,
      self.goal,
      self.xi,
      actions,
      self.last_actions,
      term,
    )
    self.last_actions = actions
    return self._obs(), sum(terms.values()) * self.representation.dt, term, {}

  def _obs(self) -> TensorDict:
    actor = torch.cat([self.rep_state, goal_in_task(self.aux, self.goal)], -1)
    critic = torch.cat([actor, self.sim_ctx, self.probes], -1)
    return TensorDict({"actor": actor, "critic": critic}, batch_size=[self.num_envs])


def _init_wandb(cfg: KyonTrainCfg, log_dir: Path) -> None:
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


def train(cfg: KyonTrainCfg) -> None:
  device = cfg.device
  env = ManagerBasedRlEnv(
    box_env_cfg(cfg.num_envs, cfg.episode_length_s),
    device=device,
    render_mode="rgb_array" if cfg.video_interval > 0 else None,
  )
  obs, _ = env.reset()
  driver = Block3Driver(env, str(cfg.checkpoint))

  rep = KyonBoxRepresentation(device).to(device)
  rep.dt = env.step_dt
  decimation = env.cfg.decimation
  rep.substep_coeff = (decimation + 1) / (2 * decimation)
  xi_low = torch.tensor(XI_LOW, device=device)
  xi_high = torch.tensor(XI_HIGH, device=device)
  table = torch.tensor(TABLE, device=device)
  probe = KyonProbe(table)
  dynamics = KyonDynamics(
    rep,
    driver.command,
    env.physics_dt,
    decimation,
    NUM_ACTIONS,
    len(XI_LOW),
    tuple(cfg.dynamics_hidden_dims),
    probe.dim,
    xi_low,
    xi_high,
    table,
    cfg.solved_friction,
  ).to(device)

  schema = {
    "state": FieldSpec(rep.full_state_dim),
    "action": FieldSpec(NUM_ACTIONS),
    "prev_action": FieldSpec(NUM_ACTIONS),
    "terminated": FieldSpec(dtype=torch.bool),
    "truncated": FieldSpec(dtype=torch.bool),
    "sim_ctx": FieldSpec(len(XI_LOW)),
    "xi": FieldSpec(len(XI_LOW)),
    "goal": FieldSpec(3),
    "contact": FieldSpec(12),
  }
  buffer = ReplayBuffer(schema, cfg.buffer_size, cfg.num_envs, device)
  wm_learner = ImpulseWorldModelLearner(
    dynamics, rep, cfg.wm, device=device, terrain=probe
  )
  imagination = KyonImagination(dynamics, rep, probe, buffer, cfg)
  actor_dim = rep.rep_state_dim + 3
  actor = Actor(actor_dim, cfg.actor_hidden_dims, NUM_ACTIONS).to(device)
  critic = build_mlp(actor_dim + len(XI_LOW) + probe.dim, cfg.critic_hidden_dims, 1).to(
    device
  )
  learner = ActorCriticPolicyLearner(actor, critic, imagination, cfg.policy, device)

  log_dir = Path("logs", "kyon", datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
  log_dir.mkdir(parents=True, exist_ok=False)
  (log_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2, default=str))
  _init_wandb(cfg, log_dir)
  print(f"[INFO] Logging to {log_dir}")

  should_train = Ratio(
    cfg.num_envs
    / cfg.wm.num_batches
    / cfg.wm.batch_size
    / cfg.wm.horizon
    * cfg.replay_ratio
  )
  # Spread the first episode ends so episodes do not end in lockstep.
  env.episode_length_buf = torch.randint_like(
    env.episode_length_buf, env.max_episode_length
  )
  last_action = torch.zeros(cfg.num_envs, NUM_ACTIONS, device=device)
  ep_return = torch.zeros(cfg.num_envs, device=device)
  ep_length = torch.zeros(cfg.num_envs, device=device)
  last_ok = torch.zeros(cfg.num_envs, device=device)
  episodes = dict.fromkeys(
    ("return", "length", "success", "count", "warm_success", "warm_count"), 0.0
  )

  def full(obs):
    t = env.episode_length_buf.float()[:, None] * env.step_dt
    return torch.cat([obs["full_state"], driver.state, t], -1)

  goal = sample_goal(obs["full_state"], cfg)
  warm = torch.rand(cfg.num_envs, device=device) < cfg.warm_fraction
  lo_s, hi_s = cfg.warm_until_s
  handoff = lo_s + (hi_s - lo_s) * torch.rand(cfg.num_envs, device=device)
  sums: dict[str, float] = {}
  logs: dict[str, torch.Tensor] = {}
  start = time.time()

  frames: list | None = None
  for it in range(cfg.max_iterations):
    if cfg.video_interval > 0 and it % cfg.video_interval == 0 and frames is None:
      frames = []
    learner.cfg.noise = noise_at(cfg, it)
    with torch.inference_mode():
      state = full(obs)
      xi = obs["sim_context"]
      sim_ctx = 2.0 * (xi - xi_low) / (xi_high - xi_low) - 1.0
      rep_state = rep.represent(state)
      aux = rep.extract_aux_state(state)
      actor_obs = torch.cat([rep_state, goal_in_task(aux, goal)], -1)
      mean = actor(TensorDict({"actor": actor_obs}, batch_size=[cfg.num_envs]))
      action = learner.explore(mean)
      t = env.episode_length_buf.float() * env.step_dt
      scripted = warm & (t < handoff)
      action = torch.where(scripted[:, None], scripted_action(driver, env, t), action)
      action = action.clamp(-1.0, 1.0)
      prev_action = last_action.clone()
      obs, _, terminated, truncated, _ = env.step(driver(action))
      if frames is not None:
        frames.append(env.render())
      dones = terminated | truncated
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
      next_state = full(obs)
      next_aux = rep.extract_aux_state(next_state)
      terms = lift_reward_terms(
        next_aux,
        probe(next_aux, None, xi),
        goal,
        xi,
        action,
        prev_action,
        (terminated & ~truncated).float(),
      )
      height_error = (next_aux[:, 2] - goal[:, 2]).abs()
      reward = sum(terms.values())
      alive = (~dones).float()
      num_alive = alive.sum().clamp(min=1.0)
      ok = (height_error < AT_GOAL).float()
      step_stats = {
        "Sim/reward": (reward * alive).sum() / num_alive,
        "Sim/lift_error_cm": 100.0 * (height_error * alive).sum() / num_alive,
        "Sim/success": (ok * alive).sum() / num_alive,
        "Sim/box_out": (terminated & ~truncated).float().mean(),
      }
      step_stats |= {
        f"Reward/{k}": (v * alive).sum() / num_alive for k, v in terms.items()
      }
      for k, v in step_stats.items():
        sums[k] = sums.get(k, 0.0) + float(v)
      ep_return += reward * env.step_dt * alive
      ep_length += 1.0
      ended = dones.float()
      episodes["return"] += float((ep_return * ended).sum())
      episodes["length"] += float((ep_length * ended).sum())
      episodes["success"] += float((last_ok * ended).sum())
      episodes["count"] += float(ended.sum())
      episodes["warm_success"] += float((last_ok * ended * warm).sum())
      episodes["warm_count"] += float((ended * warm).sum())
      last_ok = ok
      ep_return *= 1.0 - ended
      ep_length *= 1.0 - ended
      last_action = torch.where(dones[:, None], 0.0, action)
      goal = torch.where(dones[:, None], sample_goal(obs["full_state"], cfg), goal)
      new_warm = torch.rand_like(goal[:, 0]) < cfg.warm_fraction
      warm = torch.where(dones, new_warm, warm)
      new_handoff = lo_s + (hi_s - lo_s) * torch.rand_like(handoff)
      handoff = torch.where(dones, new_handoff, handoff)
      done_ids = dones.nonzero().squeeze(-1)
      if len(done_ids) > 0:
        driver.reset(done_ids)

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
        cold = episodes["count"] - episodes["warm_count"]
        cold_ok = episodes["success"] - episodes["warm_success"]
        row["Episode/success_cold"] = cold_ok / max(cold, 1.0)
        row["Episode/success_warm"] = episodes["warm_success"] / max(
          episodes["warm_count"], 1.0
        )
      row["Policy/noise"] = learner.cfg.noise
      row["Perf/steps_per_s"] = cfg.log_interval * cfg.num_envs / elapsed
      wandb.log(row, step=it)
      print(
        f"it {it:6d}  sim reward {row['Sim/reward']:.3f}  "
        f"success {row['Sim/success']:.2f}  lift err {row['Sim/lift_error_cm']:.1f} cm  "
        f"wm loss {row.get('Loss/state', float('nan')):.3f}  "
        f"imagined reward {row.get('Policy/reward', float('nan')):.3f}  "
        f"episode return {row.get('Episode/return', float('nan')):.2f}  "
        f"success cold {row.get('Episode/success_cold', float('nan')):.2f} "
        f"warm {row.get('Episode/success_warm', float('nan')):.2f}  "
        f"noise {learner.cfg.noise:.3f}  {row['Perf/steps_per_s']:.0f} steps/s",
        flush=True,
      )
      sums.clear()
      if episodes["count"] > 0:
        episodes = dict.fromkeys(episodes, 0.0)
      start = time.time()
    if frames is not None and len(frames) >= cfg.video_steps:
      _log_video(frames, log_dir / f"video_{it:06d}.mp4", round(1.0 / env.step_dt), it)
      frames = None
    if it % cfg.save_interval == 0 or it == cfg.max_iterations - 1:
      torch.save({"dynamics": dynamics.state_dict()}, log_dir / "world_model.pt")
      torch.save(actor.state_dict(), log_dir / "actor.pt")
      torch.save(critic.state_dict(), log_dir / "critic.pt")

  env.close()
  wandb.finish()


if __name__ == "__main__":
  train(tyro.cli(KyonTrainCfg))
