"""Frozen block 2 (SuperMimic EE pose tracker) from its deploy bundle (``policy.onnx``).

Observation (306): 3 frames (oldest first) of each sensor term, term-major, then the goal
window. Sensor terms per frame (42): projected gravity (3), pelvis angular velocity (3),
arm joint position minus default (10), arm joint velocity (10), last action (10),
block 1's velocity command (3) and posture command (roll, pitch, height; 3). Goal window
(180): hand positions (10 frames x 2 hands x 3), then 6D rotations (10 x 2 x 6, first two
columns of R interleaved), each frame in its pelvis frame (gravity aligned with the
pelvis yaw, origin at the pelvis); frames 0.1 s apart.
"""

from __future__ import annotations

import numpy as np
import onnxruntime as ort
import torch
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply_inverse,
  quat_conjugate,
  quat_mul,
  yaw_quat,
)

from supervisualmimic.kyon.robot import ARM_JOINTS, DEFAULT_ARM_POS

HISTORY = 3
NUM_GOAL_FRAMES = 10
GOAL_DT = 0.1
SENSOR_WIDTHS = (3, 3, 10, 10, 10, 3, 3)


def goal_window(
  hand_pos: torch.Tensor,
  hand_quat: torch.Tensor,
  pelvis_pos: torch.Tensor,
  pelvis_quat: torch.Tensor,
) -> torch.Tensor:
  """Goal window (N, 180) from world hand targets (N, 10, 2, 3/4) and the pelvis pose
  of each frame (N, 10, 3/4)."""
  heading = yaw_quat(pelvis_quat.contiguous())[:, :, None].expand(*hand_quat.shape)
  heading = heading.contiguous()
  pos = quat_apply_inverse(heading, (hand_pos - pelvis_pos[:, :, None]).contiguous())
  rel = quat_mul(quat_conjugate(heading), hand_quat.contiguous())
  rot6d = matrix_from_quat(rel)[..., :2].flatten(-2)
  return torch.cat([pos.flatten(1), rot6d.flatten(1)], -1)


class Block2:
  """Block 2's observation history and policy; ``act`` returns its raw action (N, 10)."""

  def __init__(self, onnx_path: str, num_envs: int, device: str):
    self.session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    self.input_name = self.session.get_inputs()[0].name
    self.device = device
    self.default = torch.tensor([DEFAULT_ARM_POS[j] for j in ARM_JOINTS], device=device)
    self.history = torch.zeros(num_envs, HISTORY, sum(SENSOR_WIDTHS), device=device)
    self.last_action = torch.zeros(num_envs, len(ARM_JOINTS), device=device)
    self.fresh = torch.ones(num_envs, dtype=torch.bool, device=device)

  def reset(self, env_ids: torch.Tensor | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self.last_action[ids] = 0.0
    self.fresh[ids] = True

  def sensor_frame(
    self,
    pelvis_quat: torch.Tensor,
    pelvis_ang_vel_w: torch.Tensor,
    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
    velocity_command: torch.Tensor,
    posture_command: torch.Tensor,
  ) -> torch.Tensor:
    gravity = torch.tensor([0.0, 0.0, -1.0], device=self.device).expand_as(
      pelvis_ang_vel_w
    )
    return torch.cat(
      [
        quat_apply_inverse(pelvis_quat, gravity),
        quat_apply_inverse(pelvis_quat, pelvis_ang_vel_w),
        joint_pos - self.default,
        joint_vel,
        self.last_action,
        velocity_command,
        posture_command,
      ],
      -1,
    )

  def act(self, frame: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
    """Push the sensor frame (N, 42), run the policy on history + goal (N, 180)."""
    self.history = torch.roll(self.history, -1, 1)
    self.history[:, -1] = frame
    fresh = self.fresh[:, None, None]
    self.history = torch.where(
      fresh, frame[:, None].expand_as(self.history), self.history
    )
    self.fresh[:] = False
    terms = self.history.split(list(SENSOR_WIDTHS), -1)
    obs = torch.cat([t.flatten(1) for t in terms] + [goal], -1)
    # ponytail: the bundle has batch size 1, one call per env; a torch actor for many envs.
    rows = obs.cpu().numpy().astype(np.float32)
    out = [self.session.run(None, {self.input_name: r[None]})[0] for r in rows]
    self.last_action = torch.from_numpy(np.concatenate(out)).to(self.device)
    return self.last_action
