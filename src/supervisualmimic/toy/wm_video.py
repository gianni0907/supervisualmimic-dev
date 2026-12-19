"""Videos of env 0: simulator and world-model prediction side by side, plus success stats."""

from dataclasses import dataclass
from pathlib import Path

import imageio
import mujoco
import numpy as np
import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from tensordict import TensorDict

from supervisualmimic.models import Dynamics
from supervisualmimic.toy.env_cfg import toy_env_cfg
from supervisualmimic.toy.representation import ToyBoxRepresentation


class WorldModelGhost:
  """Open-loop world-model rollout of env 0, restarted from the sim every ``horizon`` steps."""

  def __init__(
    self,
    dynamics: Dynamics,
    rep: ToyBoxRepresentation,
    probe,
    use_probes: bool,
    xi_low: torch.Tensor,
    xi_high: torch.Tensor,
    horizon: int = 32,
  ) -> None:
    self.dynamics, self.rep, self.probe = dynamics, rep, probe
    self.use_probes, self.xi_low, self.xi_high = use_probes, xi_low, xi_high
    self.horizon = horizon
    self.reset()

  def reset(self) -> None:
    self.k = 0
    self.err_sum, self.err_count = 0.0, 0

  def step(
    self, state: torch.Tensor, action: torch.Tensor, xi: torch.Tensor
  ) -> torch.Tensor:
    """Predicted full state (25,) after ``action`` from the sim ``state`` (1, 25)."""
    if self.k % self.horizon == 0:
      self.aux, self.rs = self.rep.extract_aux_state(state), self.rep.represent(state)
    ctx = 2.0 * (xi - self.xi_low) / (self.xi_high - self.xi_low) - 1.0
    feat = (
      self.probe(self.aux, self.rep.joint_pos(self.rs), xi) if self.use_probes else None
    )
    self.aux, self.rs = self.dynamics(self.rs, action, self.aux, ctx, feat)
    self.k += 1
    return self.rep.reconstruct_full_state(self.aux, self.rs)[0]

  def record_error(self, predicted: torch.Tensor, sim_next: torch.Tensor) -> None:
    self.err_sum += float((predicted[:3] - sim_next[0, :3]).norm())
    self.err_count += 1

  @property
  def mean_box_error_cm(self) -> float:
    return 100.0 * self.err_sum / max(self.err_count, 1)


def render_side_by_side(
  env: ManagerBasedRlEnv, predicted: torch.Tensor | None
) -> np.ndarray:
  """Env 0 rendered twice side by side: sim (left), world-model prediction (right)."""
  # ponytail: drives mjlab's offscreen renderer internals (_data, _cam, _opt).
  r = env._offline_renderer
  r.update(env.sim.data)
  sim = r.render()
  if predicted is None:
    return np.concatenate([sim, sim // 3], 1)
  s = predicted.detach().double().cpu().numpy()
  r._data.qpos[:] = np.concatenate([s[7:13], s[0:3], s[3:7]])
  r._data.qvel[:] = 0.0
  mujoco.mj_forward(r._model, r._data)
  r.renderer.update_scene(r._data, camera=r._cam, scene_option=r._opt)
  return np.concatenate([sim, r.render()], 1)


@dataclass
class WmVideoCfg:
  run: Path
  """Training log dir with config.json, actor.pt and world_model.pt."""
  out: Path = Path("wm_video.mp4")
  steps: int = 400
  num_envs: int = 256
  """Envs simulated for the success stats; env 0 is rendered."""
  episode_length_s: float = 4.0
  horizon: int = 32
  """Steps between restarts of the world model from the sim state."""
  p_squeezed: float = 0.5
  seed: int = 0
  device: str = "cuda:0"


def main(cfg: WmVideoCfg) -> None:
  import json

  from supervisualmimic.toy.train import (
    NUM_ACTIONS,
    XI_HIGH,
    XI_LOW,
    Actor,
    ToyProbe,
    _sample_goal,
  )

  train_cfg = json.loads((cfg.run / "config.json").read_text())
  dev = cfg.device
  env_cfg = toy_env_cfg(cfg.num_envs, cfg.p_squeezed, cfg.episode_length_s)
  env_cfg.seed = cfg.seed
  env = ManagerBasedRlEnv(env_cfg, device=dev, render_mode="rgb_array")
  rep = ToyBoxRepresentation(dev).to(dev)
  rep.dt = env.step_dt
  rep.substep_coeff = (env.cfg.decimation + 1) / (2 * env.cfg.decimation)
  probe = ToyProbe(dev)
  dynamics = Dynamics(
    rep,
    NUM_ACTIONS,
    len(XI_LOW),
    torch.ones(NUM_ACTIONS, device=dev),
    torch.zeros(NUM_ACTIONS, device=dev),
    hidden_dims=tuple(train_cfg["dynamics_hidden_dims"]),
    terrain_dim=probe.dim if train_cfg["probes"] else 0,
  ).to(dev)
  dynamics.load_state_dict(
    torch.load(cfg.run / "world_model.pt", map_location=dev)["dynamics"]
  )
  actor = Actor(rep.rep_state_dim + 1, tuple(train_cfg["actor_hidden_dims"])).to(dev)
  actor.load_state_dict(torch.load(cfg.run / "actor.pt", map_location=dev))
  xi_low = torch.tensor(XI_LOW, device=dev)
  xi_high = torch.tensor(XI_HIGH, device=dev)
  ghost = WorldModelGhost(
    dynamics, rep, probe, train_cfg["probes"], xi_low, xi_high, cfg.horizon
  )

  obs, _ = env.reset()
  goal = _sample_goal(cfg.num_envs, dev)
  frames = []
  ends, successes = 0, 0
  with torch.inference_mode():
    for _ in range(cfg.steps):
      state, xi = obs["full_state"], obs["sim_context"]
      rs = rep.represent(state)
      lift = rs[:, 0] - (rs[:, 1:4].abs() * 0.5 * xi[:, :3]).sum(-1)
      actor_obs = torch.cat([rs, goal], -1)
      action = actor(TensorDict({"actor": actor_obs}, batch_size=[cfg.num_envs]))
      predicted = ghost.step(state[:1], action[:1], xi[:1])
      obs, _, terminated, truncated, _ = env.step(action)
      dones = terminated | truncated
      ok = (lift - goal[:, 0]).abs() < 0.02
      ends += int(dones.sum())
      successes += int((ok & dones).sum())
      done = bool(dones[0])
      if done:
        print(
          f"env 0 episode end: target {100 * goal[0, 0]:.1f} cm, "
          f"lift {100 * lift[0]:.1f} cm, {'success' if ok[0] else 'fail'}"
        )
      if done:
        ghost.k = 0
      else:
        ghost.record_error(predicted, obs["full_state"][:1])
      frames.append(render_side_by_side(env, None if done else predicted))
      goal = torch.where(dones[:, None], _sample_goal(cfg.num_envs, dev), goal)
  imageio.mimsave(cfg.out, frames, fps=round(1.0 / env.step_dt))
  print(
    f"[INFO] {cfg.out} (left sim, right world model): mean world-model box error "
    f"{ghost.mean_box_error_cm:.2f} cm (restart every {cfg.horizon} steps)"
  )
  print(
    f"[INFO] success within 2 cm at episode end: {successes}/{ends} "
    f"= {successes / max(ends, 1):.2f} over {cfg.num_envs} envs"
  )
  env.close()


if __name__ == "__main__":
  main(tyro.cli(WmVideoCfg))
