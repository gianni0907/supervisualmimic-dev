"""Box lift with Kyon's arms (docs/toy_box_experiment.md, section 17): the toy's box on the
floor in front of the pelvis; block 3 drives the hands through frozen block 2 and moves
the pelvis with block 1's command.

``python -m supervisualmimic.kyon.box_env`` runs a scripted grasp and lift in the viewer
(red: commanded hand poses, green: held waypoints).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

import torch
import tyro
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  normalize,
  quat_apply,
  quat_apply_inverse,
  quat_conjugate,
  quat_from_euler_xyz,
  quat_mul,
  quat_unique,
  yaw_quat,
)

from supervisualmimic.kyon.block2 import GOAL_DT, NUM_GOAL_FRAMES, Block2, follow
from supervisualmimic.kyon.env_cfg import arm_joint_pos, arm_joint_vel, kyon_env_cfg
from supervisualmimic.kyon.play_b2 import DEFAULT_CHECKPOINT
from supervisualmimic.kyon.robot import ARM_JOINTS, HAND_BODIES, NOMINAL_POSTURE
from supervisualmimic.toy.env_cfg import (
  _box_spec,
  box_mass_from_size,
  box_out,
  box_pose,
  box_vel,
  near_cube_box_size,
)

HAND_GEOMS = ("hand_1", "hand_2")
HAND_HALF = (0.042, 0.042, 0.06)
"""Hand box half sizes; z is the long axis."""
HAND_OFFSET = 0.088
"""Hand box center ahead of the hand frame along the hand's z (m)."""
LEVEL_QUAT = (0.5, 0.5, 0.5, 0.5)
"""Hand frame with x left (face normal), y up, z forward, task frame."""
GRASP_TILT = 1.0
"""Scripted grasp: LEVEL_QUAT with the long axis (z) tilted down about x (rad)."""
VELOCITY_LO = (-0.8, -0.5, -1.0)
VELOCITY_HI = (0.8, 0.5, 1.0)
VELOCITY_RATE = (1.0, 1.0, 2.0)
"""Block 1 velocity command ranges and rate limits (vx, vy m/s^2, wz rad/s^2)."""
POSTURE_SCALE = (0.3, 0.3, 0.2)
POSTURE_LO = (-0.3, -0.3, 0.30)
POSTURE_HI = (0.3, 0.3, 0.65)
POSTURE_RATE = (0.5, 0.5, 0.2)
"""Block 1 posture offset per unit action, ranges and rate limits (roll, pitch, height)."""
POSITION_SCALE = 0.5
"""Hand position offset from homing per unit action (m)."""
WAYPOINT_SPEED = (1.0, 2.5)
"""Held waypoint linear (m/s) and angular (rad/s) caps."""
BOX_LO = (-1.1, -1.3, -0.1)
BOX_HI = (1.5, 1.3, 2.0)
"""Hand position limits, task frame (block 2's reference generator box)."""
NUM_ACTIONS = 20


class Block3Driver:
  """Block 3's action (N, 20) to the env's action (N, 16) through frozen block 2, as
  the Isaac Lab pit task (``WaypointReachAction`` + ``SuperMimicArmsAction``).

  Block 3: velocity (3), posture (3), per arm commanded pose (position 3, quaternion
  4) as offsets from homing in the task frame (pelvis heading, origin on the floor
  under the pelvis). The held waypoint moves toward the commanded pose within
  WAYPOINT_SPEED; block 2's goal window rolls it toward the commanded pose.
  """

  def __init__(self, env: ManagerBasedRlEnv, checkpoint: str):
    self.env, dev, n = env, env.device, env.num_envs
    self.base = env.action_manager.get_term("base")
    self.robot = env.scene["robot"]
    self.hand_ids, _ = self.robot.find_bodies(HAND_BODIES, preserve_order=True)
    self.joint_ids, _ = self.robot.find_joints(ARM_JOINTS, preserve_order=True)
    self.b2 = Block2(checkpoint, n, dev)
    t = lambda v: torch.tensor(v, device=dev)  # noqa: E731
    dt = env.step_dt
    self.vel_lo, self.vel_hi, self.vel_step = (
      t(VELOCITY_LO),
      t(VELOCITY_HI),
      t(VELOCITY_RATE) * dt,
    )
    self.post_nom, self.post_scale = t(NOMINAL_POSTURE), t(POSTURE_SCALE)
    self.post_lo, self.post_hi, self.post_step = (
      t(POSTURE_LO),
      t(POSTURE_HI),
      t(POSTURE_RATE) * dt,
    )
    self.box_lo, self.box_hi = t(BOX_LO), t(BOX_HI)
    self.times = GOAL_DT * torch.arange(NUM_GOAL_FRAMES, device=dev)
    self.home_pos, self.home_quat = (x[0].clone() for x in self.hand_pose_task())
    self.velocity = torch.zeros(n, 3, device=dev)
    self.posture = self.post_nom.repeat(n, 1)
    self.wp_pos, self.wp_quat = (
      self.home_pos.repeat(n, 1, 1),
      self.home_quat.repeat(n, 1, 1),
    )
    self.cmd_pos, self.cmd_quat = self.wp_pos.clone(), self.wp_quat.clone()

  def reset(self, env_ids: torch.Tensor | None = None) -> None:
    """Waypoint and command at homing, zero velocity, nominal posture."""
    ids = slice(None) if env_ids is None else env_ids
    for x, home in ((self.wp_pos, self.home_pos), (self.cmd_pos, self.home_pos)):
      x[ids] = home
    for x in (self.wp_quat, self.cmd_quat):
      x[ids] = self.home_quat
    self.velocity[ids] = 0.0
    self.posture[ids] = self.post_nom
    self.b2.reset(env_ids)

  def task_frame(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Task frame origin (N, 3) and yaw quaternion (N, 4) in the world."""
    pose = self.base.pose()
    origin = pose[:, :3].clone()
    origin[:, 2] = 0.0
    return origin, yaw_quat(pose[:, 3:]).contiguous()

  def hand_pose_task(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Hand frame positions (N, 2, 3) and quaternions (N, 2, 4), task frame."""
    origin, yaw = self.task_frame()
    yaw2 = yaw[:, None].expand(-1, 2, -1).contiguous()
    d = self.robot.data
    pos = quat_apply_inverse(
      yaw2, d.body_link_pos_w[:, self.hand_ids] - origin[:, None]
    )
    quat = quat_mul(
      quat_conjugate(yaw2), d.body_link_quat_w[:, self.hand_ids].contiguous()
    )
    return pos, quat

  def to_world(self, pos: torch.Tensor) -> torch.Tensor:
    """Task frame positions (N, 2, 3) in the world."""
    origin, yaw = self.task_frame()
    return (
      quat_apply(yaw[:, None].expand(-1, 2, -1).contiguous(), pos) + origin[:, None]
    )

  def __call__(self, action: torch.Tensor) -> torch.Tensor:
    vel = torch.maximum(torch.minimum(action[:, :3], self.vel_hi), self.vel_lo)
    self.velocity += torch.maximum(
      torch.minimum(vel - self.velocity, self.vel_step), -self.vel_step
    )
    post = self.post_nom + action[:, 3:6] * self.post_scale
    post = torch.maximum(torch.minimum(post, self.post_hi), self.post_lo)
    self.posture += torch.maximum(
      torch.minimum(post - self.posture, self.post_step), -self.post_step
    )

    arm = action[:, 6:].view(-1, 2, 7)
    pos = self.home_pos + POSITION_SCALE * arm[..., :3]
    self.cmd_pos = torch.maximum(torch.minimum(pos, self.box_hi), self.box_lo)
    self.cmd_quat = quat_unique(normalize(self.home_quat + arm[..., 3:]))
    dt = torch.tensor([self.env.step_dt], device=self.env.device)
    wp = follow(
      self.wp_pos, self.wp_quat, self.cmd_pos, self.cmd_quat, dt, *WAYPOINT_SPEED
    )
    self.wp_pos, self.wp_quat = wp[0][0], wp[1][0]

    fp, fq = follow(
      self.wp_pos,
      self.wp_quat,
      self.cmd_pos,
      self.cmd_quat,
      self.times,
      *WAYPOINT_SPEED,
    )
    pose = self.base.pose()
    fp = fp.clone()
    fp[..., 2] -= pose[None, :, None, 2]
    rot6d = matrix_from_quat(fq)[..., :2].flatten(-2)
    window = torch.cat(
      [fp.transpose(0, 1).flatten(1), rot6d.transpose(0, 1).flatten(1)], -1
    )
    ang_vel = torch.zeros_like(pose[:, :3])
    ang_vel[:, 2] = self.base.velocity_command[:, 2]
    data = self.robot.data
    frame = self.b2.sensor_frame(
      pose[:, 3:],
      ang_vel,
      data.joint_pos[:, self.joint_ids],
      data.joint_vel[:, self.joint_ids],
      self.base.velocity_command,
      self.base.posture_command,
    )
    with torch.no_grad():
      arms = self.b2.act(frame, window)
    return torch.cat([arms, self.velocity, self.posture], -1)


# Events, observations.


def reset_box(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  x_range: tuple[float, float] = (0.70, 0.80),
  y_range: tuple[float, float] = (-0.08, 0.08),
) -> None:
  """Box flat on the floor in front of the pelvis (pelvis at the origin, heading +x),
  yaw within +-45 deg (the box's grasp axes repeat every 90 deg)."""
  env_ids = (
    torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
  )
  n, dev = len(env_ids), env.device
  box = env.scene["box"]
  half = env.sim.model.geom_size[env_ids, box.indexing.geom_ids[0]]
  u = lambda r: torch.empty(n, device=dev).uniform_(*r)  # noqa: E731
  yaw = u((-math.pi / 4, math.pi / 4))
  zeros = torch.zeros(n, device=dev)
  quat = torch.stack([torch.cos(yaw / 2), zeros, zeros, torch.sin(yaw / 2)], -1)
  pos = torch.stack([u(x_range), u(y_range), half[:, 2]], -1)
  root = torch.cat([pos, quat, torch.zeros(n, 6, device=dev)], -1)
  box.write_root_state_to_sim(root, env_ids=env_ids)


def hand_pose(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Hand box centers and quaternions, world frame (2 x 7)."""
  robot = env.scene["robot"]
  ids, _ = robot.find_geoms(HAND_GEOMS, preserve_order=True)
  d = robot.data
  return torch.cat([d.geom_pos_w[:, ids], d.geom_quat_w[:, ids]], -1).flatten(1)


def hand_vel(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Hand frame linear and angular velocities, world frame (2 x 6)."""
  robot = env.scene["robot"]
  ids, _ = robot.find_bodies(HAND_BODIES, preserve_order=True)
  d = robot.data
  return torch.cat(
    [d.body_link_lin_vel_w[:, ids], d.body_link_ang_vel_w[:, ids]], -1
  ).flatten(1)


def pelvis_pose(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Pelvis position and quaternion, world frame (7)."""
  return env.action_manager.get_term("base").pose()


def sim_context(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Box side lengths (3), box mass, box-floor friction, hand friction (6)."""
  box, robot = env.scene["box"], env.scene["robot"]
  gid, bid = box.indexing.geom_ids[0], box.indexing.body_ids[0]
  hid = robot.find_geoms(HAND_GEOMS[:1])[0][0]
  m = env.sim.model
  return torch.cat(
    [
      2.0 * m.geom_size[:, gid],
      m.body_mass[:, bid, None],
      m.geom_friction[:, gid, :1],
      m.geom_friction[:, robot.indexing.geom_ids[hid], None, 0],
    ],
    -1,
  )


def contact_labels(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Contact flags (hand 1-box, hand 2-box, box-scene) and the net force on the box
  from each, world frame, averaged over the last policy step (3 + 9)."""
  hands, scene = env.scene["hand_box"].data, env.scene["box_scene"].data
  found = torch.cat([hands.found, scene.found], -1) > 0
  force = torch.cat([hands.force_history, -scene.force_history], 1).mean(2)
  return torch.cat([found.float(), force.flatten(1)], -1)


def box_env_cfg(
  num_envs: int = 1, episode_length_s: float = 10.0
) -> ManagerBasedRlEnvCfg:
  cfg = kyon_env_cfg(num_envs, episode_length_s)
  cfg.scene.entities["box"] = EntityCfg(
    spec_fn=_box_spec, init_state=EntityCfg.InitialStateCfg(pos=(0.75, 0.0, 0.1))
  )
  cfg.scene.sensors = (
    ContactSensorCfg(
      name="hand_box",
      primary=ContactMatch(mode="geom", pattern=HAND_GEOMS, entity="robot"),
      secondary=ContactMatch(mode="geom", pattern="box", entity="box"),
      reduce="netforce",
      history_length=4,
    ),
    ContactSensorCfg(
      name="box_scene",
      primary=ContactMatch(mode="geom", pattern="box", entity="box"),
      secondary=ContactMatch(mode="body", pattern="world"),
      reduce="netforce",
      history_length=4,
    ),
  )
  box_geom = SceneEntityCfg("box", geom_names=("box",))
  hand_geoms = SceneEntityCfg("robot", geom_names=HAND_GEOMS)
  friction = lambda asset, r, **kw: EventTermCfg(  # noqa: E731
    func=dr.geom_friction,
    mode="startup",
    params={"asset_cfg": asset, "operation": "abs", "axes": [0], "ranges": r, **kw},
  )
  cfg.events |= {
    "box_size": EventTermCfg(
      func=near_cube_box_size,
      mode="startup",
      params={"half_range": (0.05, 0.125), "aspect_range": (0.85, 1.15)},
    ),
    "box_mass": EventTermCfg(
      func=box_mass_from_size, mode="startup", params={"mass_range": (0.2, 2.0)}
    ),
    "box_friction": friction(box_geom, (0.4, 1.0)),
    "hand_friction": friction(hand_geoms, (0.6, 1.2), shared_random=True),
    "reset_box": EventTermCfg(func=reset_box, mode="reset"),
  }
  state = {
    "box_pose": ObservationTermCfg(func=box_pose),
    "hand_pose": ObservationTermCfg(func=hand_pose),
    "pelvis_pose": ObservationTermCfg(func=pelvis_pose),
    "box_vel": ObservationTermCfg(func=box_vel),
    "hand_vel": ObservationTermCfg(func=hand_vel),
    "arm_pos": ObservationTermCfg(func=arm_joint_pos),
    "arm_vel": ObservationTermCfg(func=arm_joint_vel),
  }
  cfg.observations = {
    "full_state": ObservationGroupCfg(state),
    "sim_context": ObservationGroupCfg({"xi": ObservationTermCfg(func=sim_context)}),
    "contact": ObservationGroupCfg({"labels": ObservationTermCfg(func=contact_labels)}),
  }
  cfg.terminations["box_out"] = TerminationTermCfg(func=box_out)
  cfg.sim = replace(
    cfg.sim,
    nconmax=60,
    njmax=600,
    mujoco=MujocoCfg(
      timestep=0.005, iterations=10, ls_iterations=20, cone="elliptic", impratio=10
    ),
  )
  return cfg


# Scripted grasp and lift.


def _yaw(q: torch.Tensor) -> torch.Tensor:
  w, x, y, z = q.unbind(-1)
  return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def scripted_action(
  driver: Block3Driver,
  env: ManagerBasedRlEnv,
  t: float,
  posture: tuple[float, float, float] = (0.0, 0.0, 0.30),
  squeeze: float = 0.04,
) -> torch.Tensor:
  """Block 3 action: lower the pelvis, hands above the box sides across the axis
  closest to the heading y, down, squeeze into the box, lift 15 cm over 1 s, hold."""
  dev, n = env.device, env.num_envs
  box = env.scene["box"].data
  origin, heading = driver.task_frame()
  c = quat_apply_inverse(heading, box.root_link_pos_w - origin)
  rel = _yaw(box.root_link_quat_w) - _yaw(heading)
  yaw = torch.remainder(rel + math.pi / 4, math.pi / 2) - math.pi / 4
  half = env.sim.model.geom_size[:, env.scene["box"].indexing.geom_ids[0]]
  # Box x axis across the heading when its yaw is near +-90 deg.
  across_x = torch.remainder(rel + math.pi / 4, math.pi) >= math.pi / 2
  width = torch.where(across_x, half[:, 0], half[:, 1])
  gap = 0.06 if t < 3.0 else -squeeze
  side = width + HAND_HALF[0] + gap
  hand_z = half[:, 2].clamp(min=0.075)
  fwd, down = HAND_OFFSET * math.cos(GRASP_TILT), HAND_OFFSET * math.sin(GRASP_TILT)
  lift = 0.15 * min(max(t - 4.5, 0.0), 1.0)
  above = 0.12 if t < 1.5 else 0.0
  cy, sy = torch.cos(yaw), torch.sin(yaw)
  pos = torch.zeros(n, 2, 3, device=dev)
  for i, s in enumerate((1.0, -1.0)):
    pos[:, i, 0] = c[:, 0] - s * side * sy - fwd * cy
    pos[:, i, 1] = c[:, 1] + s * side * cy - fwd * sy
    pos[:, i, 2] = hand_z + down + above + lift
  zero = torch.zeros_like(yaw)
  turn = quat_from_euler_xyz(zero, zero, yaw)
  tilt = quat_from_euler_xyz(zero, zero + GRASP_TILT, zero)
  level = torch.tensor(LEVEL_QUAT, device=dev).expand(n, 4)
  quat = quat_mul(turn, quat_mul(tilt, level))[:, None].expand(n, 2, 4)
  home_q = driver.home_quat.expand(n, 2, 4)
  quat = torch.where((quat * home_q).sum(-1, keepdim=True) < 0, -quat, quat)
  arm = torch.cat([(pos - driver.home_pos) / POSITION_SCALE, quat - home_q], -1)
  post = (torch.tensor(posture, device=dev) - driver.post_nom) / driver.post_scale
  vel = torch.zeros(n, 3, device=dev)
  return torch.cat([vel, post.expand(n, 3), arm.flatten(1)], -1)


@dataclass
class PlayBoxCfg:
  checkpoint: Path = DEFAULT_CHECKPOINT
  """Block 2's training checkpoint."""
  device: str = "cuda:0"


def main(cfg: PlayBoxCfg) -> None:
  from mjlab.viewer import NativeMujocoViewer

  env = ManagerBasedRlEnv(box_env_cfg(1, episode_length_s=9.0), device=cfg.device)
  env.reset()
  driver = Block3Driver(env, str(cfg.checkpoint))
  state = {"k": 0}

  def policy(obs: dict) -> torch.Tensor:
    a = scripted_action(driver, env, state["k"] * env.step_dt)
    state["k"] += 1
    return driver(a)

  def reset(dones: torch.Tensor | None = None) -> None:
    if dones is None or bool(dones[0]):
      state["k"] = 0
      driver.reset()

  def draw(visualizer) -> None:
    for p in driver.to_world(driver.cmd_pos)[0]:
      visualizer.add_sphere(p.cpu().numpy(), 0.03, (1.0, 0.2, 0.2, 0.5))
    for p in driver.to_world(driver.wp_pos)[0]:
      visualizer.add_sphere(p.cpu().numpy(), 0.02, (0.2, 1.0, 0.2, 0.8))

  policy.reset = reset
  env.update_visualizers = draw
  NativeMujocoViewer(env, policy).run()


if __name__ == "__main__":
  main(tyro.cli(PlayBoxCfg))
