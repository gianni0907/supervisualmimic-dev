"""Videos of env 0 with the world model's prediction drawn as see-through ghosts."""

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
from supervisualmimic.toy.env_cfg import PAD_HALF_SIZE, pad_pose, toy_env_cfg
from supervisualmimic.toy.representation import ToyBoxRepresentation

GHOST_BOX_RGBA = (0.1, 0.9, 0.3, 0.2)
GHOST_PAD_RGBA = (1.0, 0.9, 0.1, 0.45)
GHOST_MARGIN = 0.003
GOAL_RGBA = (1.0, 0.1, 0.1, 0.35)
GOAL_HALF_SIZE = (0.12, 0.12, 0.0005)


def goal_box(box_xy: torch.Tensor, goal: float):
  """(half size, center, rotation matrix, rgba) of a thin square at the lift goal
  height, under the box: the box's lowest point should sit on it."""
  pos = np.array([*box_xy.detach().float().cpu().tolist(), goal])
  return np.array(GOAL_HALF_SIZE), pos, np.eye(3).flatten(), GOAL_RGBA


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
    """Predicted full state (29,) after ``action`` from the sim ``state`` (1, 29)."""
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


def _add_geom(scene, geom_type, size, pos, mat, rgba) -> None:
  if scene.ngeom >= scene.maxgeom:
    return
  g = scene.geoms[scene.ngeom]
  mujoco.mjv_initGeom(
    g,
    geom_type,
    np.asarray(size, dtype=np.float64),
    np.asarray(pos, dtype=np.float64),
    np.asarray(mat, dtype=np.float64),
    np.asarray(rgba, dtype=np.float32),
  )
  g.category = mujoco.mjtCatBit.mjCAT_DECOR
  scene.ngeom += 1


def ghost_boxes(ghost: torch.Tensor, half_size: torch.Tensor):
  """(half size, center, rotation matrix, rgba) of the ghost box and pads."""
  s = ghost.detach().float().cpu().numpy()
  mat = np.zeros(9)
  mujoco.mju_quat2Mat(mat, s[3:7].astype(np.float64))
  boxes = [(half_size.cpu().numpy() + GHOST_MARGIN, s[:3], mat, GHOST_BOX_RGBA)]
  pos, yaw = pad_pose(torch.from_numpy(s[7:15]))
  for p, a in zip(pos.numpy(), yaw.numpy(), strict=True):
    pad_mat = np.array([np.cos(a), -np.sin(a), 0, np.sin(a), np.cos(a), 0, 0, 0, 1])
    boxes.append((np.array(PAD_HALF_SIZE) + GHOST_MARGIN, p, pad_mat, GHOST_PAD_RGBA))
  return boxes


def render_with_ghost(
  env: ManagerBasedRlEnv,
  ghost: torch.Tensor | None,
  half_size: torch.Tensor,
  goal: tuple | None = None,
) -> np.ndarray:
  """Render env 0 with the ghost full state (box pose, pad poses) and the goal overlaid."""
  renderer = env._offline_renderer
  renderer.update(env.sim.data)
  boxes = [] if ghost is None else ghost_boxes(ghost, half_size)
  if goal is not None:
    boxes.append(goal)
  if boxes:
    for size, pos, mat, rgba in boxes:
      _add_geom(
        renderer.renderer.scene, mujoco.mjtGeom.mjGEOM_BOX, size, pos, mat, rgba
      )
  return renderer.render()


@dataclass
class WmVideoCfg:
  run: Path
  """Training log dir with config.json, actor.pt and world_model.pt."""
  out: Path = Path("wm_video.mp4")
  steps: int = 500
  num_envs: int = 16
  horizon: int = 32
  """Steps between restarts of the world model from the sim state."""
  p_squeezed: float = 0.5
  seed: int = 0
  device: str = "cuda:0"
  viewer: bool = False
  """Run the policy in the MuJoCo viewer (one env, with ghosts) instead of a video."""
  goal: float = 0.25
  """Lift target (m) in the viewer."""


def main(cfg: WmVideoCfg) -> None:
  import json

  from supervisualmimic.toy.train import (
    PAD_CORNER_DIM,
    XI_HIGH,
    XI_LOW,
    Actor,
    ToyProbe,
    ToyTrainCfg,
    _sample_goal,
    actor_input,
    build_dynamics,
  )

  _SIMPLE_KEYS = ("probes", "impulse", "solved_friction", "dynamics_hidden_dims")

  train_cfg = json.loads((cfg.run / "config.json").read_text())
  dev = cfg.device
  num_envs = 1 if cfg.viewer else cfg.num_envs
  env_cfg = toy_env_cfg(num_envs, cfg.p_squeezed)
  env_cfg.seed = cfg.seed
  env = ManagerBasedRlEnv(
    env_cfg, device=dev, render_mode=None if cfg.viewer else "rgb_array"
  )
  rep = ToyBoxRepresentation(dev).to(dev)
  rep.dt = env.step_dt
  rep.substep_coeff = (env.cfg.decimation + 1) / (2 * env.cfg.decimation)
  probe = ToyProbe(dev, train_cfg.get("pad_corner_probes", False))
  dynamics = build_dynamics(
    ToyTrainCfg(**{k: v for k, v in train_cfg.items() if k in _SIMPLE_KEYS}),
    rep,
    probe,
    torch.tensor(XI_LOW, device=dev),
    torch.tensor(XI_HIGH, device=dev),
  )
  dynamics.load_state_dict(
    torch.load(cfg.run / "world_model.pt", map_location=dev)["dynamics"]
  )
  corners = train_cfg.get("actor_pad_corners", False)
  actor_dim = rep.rep_state_dim + 1 + (PAD_CORNER_DIM if corners else 0)
  actor = Actor(actor_dim, tuple(train_cfg["actor_hidden_dims"])).to(dev)

  def actor_obs_of(obs: dict, goal: torch.Tensor) -> torch.Tensor:
    state = obs["full_state"]
    rs = rep.represent(state)
    probes = probe(rep.extract_aux_state(state), rep.joint_pos(rs), obs["sim_context"])
    return actor_input(rs, goal, probes, corners)

  actor.load_state_dict(torch.load(cfg.run / "actor.pt", map_location=dev))
  xi_low = torch.tensor(XI_LOW, device=dev)
  xi_high = torch.tensor(XI_HIGH, device=dev)
  ghost = WorldModelGhost(
    dynamics, rep, probe, train_cfg["probes"], xi_low, xi_high, cfg.horizon
  )
  if cfg.viewer:
    from mjlab.viewer import NativeMujocoViewer

    goal = torch.full((1, 1), cfg.goal, device=dev)
    shown: dict = {}

    def policy(obs: dict) -> torch.Tensor:
      action = actor(TensorDict({"actor": actor_obs_of(obs, goal)}, batch_size=[1]))
      xi = obs["sim_context"]
      shown["ghost"] = ghost.step(obs["full_state"], action, xi)
      shown["half"] = 0.5 * xi[0, :3]
      shown["goal"] = goal_box(obs["full_state"][0, :2], cfg.goal)
      return action

    def reset(dones: torch.Tensor | None = None) -> None:
      if dones is None or bool(dones[0]):
        ghost.k = 0
        shown.pop("ghost", None)

    def draw_ghost(visualizer) -> None:
      boxes = ghost_boxes(shown["ghost"], shown["half"]) if "ghost" in shown else []
      for size, pos, mat, rgba in boxes + ([shown["goal"]] if "goal" in shown else []):
        visualizer.add_box(pos, size, mat, rgba)

    policy.reset = reset
    env.update_visualizers = draw_ghost
    env.reset()
    NativeMujocoViewer(env, policy).run()
    return
  obs, _ = env.reset()
  goal = _sample_goal(cfg.num_envs, dev)
  frames = []
  with torch.inference_mode():
    for _ in range(cfg.steps):
      state, xi = obs["full_state"], obs["sim_context"]
      actor_obs = actor_obs_of(obs, goal)
      action = actor(TensorDict({"actor": actor_obs}, batch_size=[cfg.num_envs]))
      predicted = ghost.step(state[:1], action[:1], xi[:1])
      obs, _, terminated, truncated, _ = env.step(action)
      done = bool((terminated | truncated)[0])
      if done:
        ghost.k = 0
      else:
        ghost.record_error(predicted, obs["full_state"][:1])
      frames.append(
        render_with_ghost(
          env,
          None if done else predicted,
          0.5 * xi[0, :3],
          goal_box(state[0, :2], float(goal[0, 0])),
        )
      )
      goal = torch.where(
        (terminated | truncated)[:, None], _sample_goal(cfg.num_envs, dev), goal
      )
  imageio.mimsave(cfg.out, frames, fps=round(1.0 / env.step_dt))
  print(
    f"[INFO] {cfg.out}: mean world-model box error {ghost.mean_box_error_cm:.2f} cm "
    f"(restart every {cfg.horizon} steps)"
  )
  env.close()


if __name__ == "__main__":
  main(tyro.cli(WmVideoCfg))
