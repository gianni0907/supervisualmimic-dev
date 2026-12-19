"""Toy mjlab task: two actuated spheres and a free box (docs/toy_box_experiment.md, section 4).

All envs share one origin (no terrain); every position below is in that frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import mujoco
import torch
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr, last_action, time_out
from mjlab.envs.mdp.actions.actions import BaseAction, BaseActionCfg
from mjlab.managers.event_manager import (
  EventTermCfg,
  RecomputeLevel,
  requires_model_fields,
)
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.viewer import ViewerConfig

ASSETS = Path(__file__).parent / "assets"
SPHERE_RADIUS = 0.04
MAX_STEP = 0.05
"""Largest sphere target offset per policy step (m)."""


# Scene.


def _robot_cfg() -> EntityCfg:
  start = {
    "s1_x": -0.35,
    "s1_y": -0.25,
    "s1_z": 0.3,
    "s2_x": -0.35,
    "s2_y": 0.25,
    "s2_z": 0.3,
  }
  return EntityCfg(
    spec_fn=lambda: mujoco.MjSpec.from_file(str(ASSETS / "spheres.xml")),
    init_state=EntityCfg.InitialStateCfg(joint_pos=start),
    articulation=EntityArticulationInfoCfg(
      actuators=(
        BuiltinPositionActuatorCfg(
          target_names_expr=(".*",), stiffness=1000.0, damping=50.0, effort_limit=60.0
        ),
      )
    ),
  )


def _box_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name="box")
  body.add_freejoint(name="box")
  # priority=1: box-floor/table contacts use the box friction; conaffinity=3: spheres hit it.
  body.add_geom(
    name="box",
    type=mujoco.mjtGeom.mjGEOM_BOX,
    size=(0.1, 0.1, 0.1),
    mass=1.0,
    conaffinity=3,
    priority=1,
    rgba=(0.76, 0.6, 0.4, 1.0),
  )
  return spec


def _add_world(spec: mujoco.MjSpec) -> None:
  world = mujoco.MjSpec.from_file(str(ASSETS / "world.xml"))
  spec.attach(world, prefix="world/", frame=spec.worldbody.add_frame())
  spec.visual.headlight.diffuse = (0.5, 0.5, 0.5)
  spec.visual.headlight.ambient = (0.25, 0.25, 0.25)
  spec.visual.headlight.specular = (0.0, 0.0, 0.0)
  spec.visual.quality.shadowsize = 4096


# Action.


@dataclass(kw_only=True)
class SphereDeltaActionCfg(BaseActionCfg):
  def build(self, env: ManagerBasedRlEnv) -> SphereDeltaAction:
    return SphereDeltaAction(self, env)


class SphereDeltaAction(BaseAction):
  """Target = sphere position at the start of the step + scale * clip(action, -1, 1).

  The target is held over the substeps and clipped to the joint (workspace) limits.
  """

  def process_actions(self, actions: torch.Tensor) -> None:
    self._raw_actions[:] = actions
    pos = self._entity.data.joint_pos[:, self._target_ids]
    lim = self._entity.data.joint_pos_limits[:, self._target_ids]
    target = pos + actions.clamp(-1.0, 1.0) * self._scale
    self._processed_actions = torch.clamp(target, lim[..., 0], lim[..., 1])

  def apply_actions(self) -> None:
    self._entity.set_joint_position_target(
      self._processed_actions, joint_ids=self._target_ids
    )


# Events.


@requires_model_fields("body_mass", "body_inertia", recompute=RecomputeLevel.set_const)
def box_mass_from_size(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, mass_range: tuple[float, float]
) -> None:
  """Sample box mass; set inertia of a uniform-density box of the current size."""
  env_ids = (
    torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
  )
  box = env.scene["box"]
  gid, bid = box.indexing.geom_ids[0], box.indexing.body_ids[0]
  model = env.sim.model
  mass = torch.empty(len(env_ids), device=env.device).uniform_(*mass_range)
  sq = (2.0 * model.geom_size[env_ids, gid]) ** 2
  model.body_mass[env_ids, bid] = mass
  model.body_inertia[env_ids, bid] = (
    mass[:, None] / 12.0 * (sq.sum(-1, keepdim=True) - sq)
  )


def reset_toy(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  p_squeezed: float = 0.5,
  lift_range: tuple[float, float] = (0.01, 0.4),
  p_pressed: float = 0.5,
  press_range: tuple[float, float] = (0.005, 0.015),
) -> None:
  """R-mixed reset: R-squeezed with probability p_squeezed, else R-floor.

  R-floor: box flat on the floor, random yaw; spheres >= 10 cm from the box, on its -x side.
  R-squeezed: box lifted by lift_range, spheres on the faces across its shorter
  horizontal axis: pressed in by press_range with probability p_pressed, else touching.
  """
  env_ids = (
    torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
  )
  n, dev = len(env_ids), env.device
  box, robot = env.scene["box"], env.scene["robot"]
  half = env.sim.model.geom_size[env_ids, box.indexing.geom_ids[0]]

  def uniform(lo: float, hi: float, *shape: int) -> torch.Tensor:
    return torch.empty(shape or (n,), device=dev).uniform_(lo, hi)

  squeezed = torch.rand(n, device=dev) < p_squeezed
  yaw = uniform(-math.pi, math.pi)
  xy = torch.stack([uniform(-0.25, 0.0), uniform(-0.2, 0.2)], -1)
  z = half[:, 2] + torch.where(squeezed, uniform(*lift_range), 0.0)
  zeros = torch.zeros(n, device=dev)
  quat = torch.stack([torch.cos(yaw / 2), zeros, zeros, torch.sin(yaw / 2)], -1)
  root = torch.cat([xy, z[:, None], quat, torch.zeros(n, 6, device=dev)], -1)
  box.write_root_state_to_sim(root, env_ids=env_ids)

  use_x = half[:, 0] <= half[:, 1]
  ang = yaw + torch.where(use_x, 0.0, math.pi / 2)
  press = torch.where(torch.rand(n, device=dev) < p_pressed, uniform(*press_range), 0.0)
  reach = torch.where(use_x, half[:, 0], half[:, 1]) + SPHERE_RADIUS - press
  side = torch.stack([torch.cos(ang), torch.sin(ang), zeros], -1) * reach[:, None]
  center = torch.cat([xy, z[:, None]], -1)
  pos_squeezed = torch.stack([center + side, center - side], 1)

  radius = half[:, :2].norm(dim=-1) + 0.1 + SPHERE_RADIUS
  phi = uniform(math.pi / 2, 3 * math.pi / 2, n, 2)
  pos_floor = torch.stack(
    [
      xy[:, None, 0] + radius[:, None] * torch.cos(phi),
      xy[:, None, 1] + radius[:, None] * torch.sin(phi),
      uniform(0.1, 0.5, n, 2),
    ],
    -1,
  )
  pos = torch.where(squeezed[:, None, None], pos_squeezed, pos_floor).reshape(n, 6)
  robot.write_joint_state_to_sim(pos, torch.zeros_like(pos), env_ids=env_ids)


# Observations and terminations.


def sphere_pos(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.scene["robot"].data.joint_pos


def sphere_vel(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.scene["robot"].data.joint_vel


def box_pose(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Box position and quaternion (wxyz), world frame (7)."""
  d = env.scene["box"].data
  return torch.cat([d.root_link_pos_w, d.root_link_quat_w], -1)


def box_vel(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Box linear and angular velocity, world frame (6)."""
  d = env.scene["box"].data
  return torch.cat([d.root_link_lin_vel_w, d.root_link_ang_vel_w], -1)


def sim_context(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Box side lengths (3), box mass, box-floor friction, box-sphere friction (6)."""
  box, robot = env.scene["box"], env.scene["robot"]
  gid, bid = box.indexing.geom_ids[0], box.indexing.body_ids[0]
  sid = robot.indexing.geom_ids[0]
  m = env.sim.model
  return torch.cat(
    [
      2.0 * m.geom_size[:, gid],
      m.body_mass[:, bid, None],
      m.geom_friction[:, gid, :1],
      m.geom_friction[:, sid, :1],
    ],
    -1,
  )


def box_out(env: ManagerBasedRlEnv) -> torch.Tensor:
  pos = env.scene["box"].data.root_link_pos_w
  return (pos[:, :2].abs() > 1.0).any(-1) | (pos[:, 2] < -0.1)


# Config.


def toy_env_cfg(
  num_envs: int = 1, p_squeezed: float = 0.5, episode_length_s: float = 10.0
) -> ManagerBasedRlEnvCfg:
  actor_terms = {
    "sphere_pos": ObservationTermCfg(func=sphere_pos),
    "sphere_vel": ObservationTermCfg(func=sphere_vel),
    "actions": ObservationTermCfg(func=last_action),
  }
  # SVM's gencoord layout: box as root, sphere slide joints as joints (25).
  state_terms = {
    "box_pose": ObservationTermCfg(func=box_pose),
    "sphere_pos": ObservationTermCfg(func=sphere_pos),
    "box_vel": ObservationTermCfg(func=box_vel),
    "sphere_vel": ObservationTermCfg(func=sphere_vel),
  }
  box_geom = SceneEntityCfg("box", geom_names=("box",))
  sphere_geoms = SceneEntityCfg("robot", geom_names=("sphere1", "sphere2"))
  events = {
    "box_size": EventTermCfg(
      func=dr.geom_size,
      mode="startup",
      params={"asset_cfg": box_geom, "operation": "abs", "ranges": (0.05, 0.15)},
    ),
    "box_mass": EventTermCfg(
      func=box_mass_from_size, mode="startup", params={"mass_range": (0.2, 2.0)}
    ),
    "box_friction": EventTermCfg(
      func=dr.geom_friction,
      mode="startup",
      params={
        "asset_cfg": box_geom,
        "operation": "abs",
        "axes": [0],
        "ranges": (0.4, 1.0),
      },
    ),
    "sphere_friction": EventTermCfg(
      func=dr.geom_friction,
      mode="startup",
      params={
        "asset_cfg": sphere_geoms,
        "operation": "abs",
        "axes": [0],
        "ranges": (0.6, 1.2),
        "shared_random": True,
      },
    ),
    "reset": EventTermCfg(
      func=reset_toy, mode="reset", params={"p_squeezed": p_squeezed}
    ),
  }
  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      num_envs=num_envs,
      env_spacing=0.0,
      entities={
        "robot": _robot_cfg(),
        "box": EntityCfg(
          spec_fn=_box_spec, init_state=EntityCfg.InitialStateCfg(pos=(-0.1, 0.0, 0.1))
        ),
      },
      spec_fn=_add_world,
    ),
    observations={
      "actor": ObservationGroupCfg(actor_terms, history_length=10),
      "full_state": ObservationGroupCfg(state_terms),
      "sim_context": ObservationGroupCfg({"xi": ObservationTermCfg(func=sim_context)}),
    },
    actions={
      "spheres": SphereDeltaActionCfg(
        entity_name="robot", actuator_names=(".*",), scale=MAX_STEP
      )
    },
    events=events,
    terminations={
      "time_out": TerminationTermCfg(func=time_out, time_out=True),
      "box_out": TerminationTermCfg(func=box_out),
    },
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.WORLD,
      lookat=(0.1, 0.0, 0.2),
      distance=1.8,
      elevation=-25.0,
      azimuth=-35.0,
      max_extra_envs=0,
      height=480,
      width=640,
    ),
    sim=SimulationCfg(
      nconmax=55,
      njmax=600,
      mujoco=MujocoCfg(
        timestep=0.005, iterations=10, ls_iterations=20, cone="elliptic", impratio=10
      ),
    ),
    decimation=4,
    episode_length_s=episode_length_s,
  )
