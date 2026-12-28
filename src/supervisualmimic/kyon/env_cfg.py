"""Kyon's pelvis and arms on a floor: block 2's arm action and a kinematic pelvis
moved by block 1's command (velocity, posture)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp import reset_scene_to_default, time_out
from mjlab.envs.mdp.actions.actions import BaseAction, BaseActionCfg
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.utils.lab_api.math import (
  axis_angle_from_quat,
  quat_conjugate,
  quat_from_euler_xyz,
  quat_mul,
)
from mjlab.viewer import ViewerConfig

from supervisualmimic.kyon.robot import (
  ARM_JOINTS,
  HAND_BODIES,
  NOMINAL_POSTURE,
  VELOCITY_LIMIT,
  kyon_upper_cfg,
)
from supervisualmimic.toy.env_cfg import _add_world

SIGMA_A = 2.0
"""Block 2's action normalization (rad per unit action)."""
RATE_SCALE = 0.8
"""Block 2's target rate limit as a fraction of the actuator velocity limit."""


def _velocity_limits(device: str) -> torch.Tensor:
  key = lambda j: "wrist" if j.startswith("wrist") else j.rsplit("_", 1)[0]  # noqa: E731
  return torch.tensor([VELOCITY_LIMIT[key(j)] for j in ARM_JOINTS], device=device)


# Actions.


@dataclass(kw_only=True)
class ArmOffsetActionCfg(BaseActionCfg):
  def build(self, env: ManagerBasedRlEnv) -> ArmOffsetAction:
    return ArmOffsetAction(self, env)


class ArmOffsetAction(BaseAction):
  """Block 2's action: target = q + clamp(a / SIGMA_A, -1, 1), moved at most
  RATE_SCALE * v_max * step_dt from the previous target (the joint position on an
  episode's first step); held over the substeps."""

  def __init__(self, cfg: BaseActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self._max_step = RATE_SCALE * _velocity_limits(self.device) * env.step_dt

  def process_actions(self, actions: torch.Tensor) -> None:
    self._raw_actions[:] = actions
    pos = self._entity.data.joint_pos[:, self._target_ids]
    fresh = (self._env.episode_length_buf == 0).unsqueeze(-1)
    prev = torch.where(fresh, pos, self._processed_actions)
    desired = pos + torch.clamp(actions / SIGMA_A, -1.0, 1.0)
    step = torch.maximum(torch.minimum(desired - prev, self._max_step), -self._max_step)
    self._processed_actions = prev + step

  def apply_actions(self) -> None:
    self._entity.set_joint_position_target(
      self._processed_actions, joint_ids=self._target_ids
    )


@dataclass(kw_only=True)
class KinematicBaseActionCfg(ActionTermCfg):
  def build(self, env: ManagerBasedRlEnv) -> KinematicBaseAction:
    return KinematicBaseAction(self, env)


class KinematicBaseAction(ActionTerm):
  """Pelvis moved kinematically by block 1's command: velocity (vx, vy in the heading
  frame, yaw rate) integrated every physics step, posture (roll, pitch, height)
  reached linearly over the policy step's physics steps. ``lin_vel_w`` and
  ``ang_vel_w`` hold the pelvis twist of the last physics step (MuJoCo gives the mocap
  body none)."""

  def __init__(self, cfg: ActionTermCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    n, dev = self.num_envs, self.device
    self._raw = torch.zeros(n, 6, device=dev)
    self._raw[:, 3:] = torch.tensor(NOMINAL_POSTURE, device=dev)
    self.xy = torch.zeros(n, 2, device=dev)
    self.yaw = torch.zeros(n, device=dev)
    self.posture = self._raw[:, 3:].clone()
    self._posture_from = self.posture.clone()
    self._substep = 0
    self.lin_vel_w = torch.zeros(n, 3, device=dev)
    self.ang_vel_w = torch.zeros(n, 3, device=dev)

  @property
  def action_dim(self) -> int:
    return 6

  @property
  def raw_action(self) -> torch.Tensor:
    return self._raw

  @property
  def velocity_command(self) -> torch.Tensor:
    return self._raw[:, :3]

  @property
  def posture_command(self) -> torch.Tensor:
    return self._raw[:, 3:]

  def pose(self) -> torch.Tensor:
    """Pelvis pose (N, 7): position, quaternion wxyz (yaw, then pitch, then roll)."""
    zero = torch.zeros_like(self.yaw)
    q_yaw = quat_from_euler_xyz(zero, zero, self.yaw)
    q_tilt = quat_from_euler_xyz(self.posture[:, 0], self.posture[:, 1], zero)
    return torch.cat([self.xy, self.posture[:, 2:3], quat_mul(q_yaw, q_tilt)], -1)

  def process_actions(self, actions: torch.Tensor) -> None:
    self._raw[:] = actions
    self._posture_from = self.posture.clone()
    self._substep = 0

  def apply_actions(self) -> None:
    dt = self._env.physics_dt
    before = self.pose()
    c, s = torch.cos(self.yaw), torch.sin(self.yaw)
    vx, vy = self._raw[:, 0], self._raw[:, 1]
    self.xy += dt * torch.stack([c * vx - s * vy, s * vx + c * vy], -1)
    self.yaw += dt * self._raw[:, 2]
    self._substep += 1
    frac = min(self._substep / self._env.cfg.decimation, 1.0)
    self.posture = self._posture_from + frac * (self._raw[:, 3:] - self._posture_from)
    after = self.pose()
    self.lin_vel_w = (after[:, :3] - before[:, :3]) / dt
    turn = quat_mul(after[:, 3:], quat_conjugate(before[:, 3:]))
    self.ang_vel_w = axis_angle_from_quat(turn) / dt
    self._entity.write_mocap_pose_to_sim(after)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self.xy[ids] = 0.0
    self.yaw[ids] = 0.0
    self._raw[ids, :3] = 0.0
    self._raw[ids, 3:] = torch.tensor(NOMINAL_POSTURE, device=self.device)
    self.posture[ids] = self._raw[ids, 3:]
    self._posture_from[ids] = self._raw[ids, 3:]
    self.lin_vel_w[ids] = 0.0
    self.ang_vel_w[ids] = 0.0
    self._entity.write_mocap_pose_to_sim(self.pose()[ids], env_ids)


# Observations.


def hand_pose_w(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Hand positions and quaternions in the world (N, 2 * 7)."""
  robot = env.scene["robot"]
  ids, _ = robot.find_bodies(HAND_BODIES, preserve_order=True)
  pos, quat = robot.data.body_link_pos_w[:, ids], robot.data.body_link_quat_w[:, ids]
  return torch.cat([pos, quat], -1).flatten(1)


def arm_joint_pos(env: ManagerBasedRlEnv) -> torch.Tensor:
  robot = env.scene["robot"]
  ids, _ = robot.find_joints(ARM_JOINTS, preserve_order=True)
  return robot.data.joint_pos[:, ids]


def arm_joint_vel(env: ManagerBasedRlEnv) -> torch.Tensor:
  robot = env.scene["robot"]
  ids, _ = robot.find_joints(ARM_JOINTS, preserve_order=True)
  return robot.data.joint_vel[:, ids]


def kyon_env_cfg(
  num_envs: int = 1, episode_length_s: float = 20.0
) -> ManagerBasedRlEnvCfg:
  """Robot with arm actions (10, block 2's raw action) then base actions (6)."""
  state = {
    "arm_pos": ObservationTermCfg(func=arm_joint_pos),
    "arm_vel": ObservationTermCfg(func=arm_joint_vel),
    "hands": ObservationTermCfg(func=hand_pose_w),
  }
  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      num_envs=num_envs,
      env_spacing=0.0,
      entities={"robot": kyon_upper_cfg()},
      spec_fn=_add_world,
    ),
    observations={"state": ObservationGroupCfg(state)},
    actions={
      "arms": ArmOffsetActionCfg(
        entity_name="robot", actuator_names=ARM_JOINTS, preserve_order=True
      ),
      "base": KinematicBaseActionCfg(entity_name="robot"),
    },
    events={"reset": EventTermCfg(func=reset_scene_to_default, mode="reset")},
    terminations={"time_out": TerminationTermCfg(func=time_out, time_out=True)},
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.WORLD,
      lookat=(0.4, 0.0, 0.4),
      distance=2.2,
      elevation=-20.0,
      azimuth=-140.0,
      max_extra_envs=0,
      geom_group=(1, 1, 1, 1, 0, 0),
      height=480,
      width=640,
    ),
    sim=SimulationCfg(
      nconmax=40,
      njmax=300,
      mujoco=MujocoCfg(timestep=0.005, iterations=10, ls_iterations=20),
    ),
    decimation=4,
    episode_length_s=episode_length_s,
  )
