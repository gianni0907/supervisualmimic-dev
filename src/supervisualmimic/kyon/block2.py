"""Frozen block 2 (SuperMimic EE pose tracker): its actor rebuilt in torch from the checkpoint.

Observation (306): 3 frames (oldest first) of each sensor term, term-major, then the goal
window. Sensor terms per frame (42): projected gravity (3), pelvis angular velocity (3),
arm joint position minus default (10), arm joint velocity (10), last action (10),
block 1's velocity command (3) and posture command (roll, pitch, height; 3). Goal window
(180): hand positions (10 frames x 2 hands x 3), then 6D rotations (10 x 2 x 6, first two
columns of R interleaved), each frame in its pelvis frame (gravity aligned with the
pelvis yaw, origin at the pelvis); frames 0.1 s apart.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from mjlab.utils.lab_api.math import (
  axis_angle_from_quat,
  matrix_from_quat,
  quat_apply_inverse,
  quat_conjugate,
  quat_from_angle_axis,
  quat_mul,
  yaw_quat,
)

from supervisualmimic.kyon.robot import ARM_JOINTS, DEFAULT_ARM_POS

HISTORY = 3
NUM_GOAL_FRAMES = 10
GOAL_DT = 0.1
SENSOR_WIDTHS = (3, 3, 10, 10, 10, 3, 3)
HIDDEN = (2048, 1024, 512, 256)
LATENT = 32
NORM_EPS = 1e-2


def _mlp(dims: tuple[int, ...]) -> nn.Sequential:
  layers: list[nn.Module] = []
  for a, b in zip(dims[:-2], dims[1:-1], strict=True):
    layers += [nn.Linear(a, b), nn.LayerNorm(b), nn.GELU()]
  return nn.Sequential(*layers, nn.Linear(dims[-2], dims[-1]))


class Block2Actor(nn.Module):
  """EE encoder + decoder of block 2's ``MultiEncoderAE``: observation (N, 306) to
  action (N, 10). Frozen; gradients flow to the input."""

  def __init__(self, checkpoint: str):
    super().__init__()
    frame = sum(SENSOR_WIDTHS)
    goal = 2 * NUM_GOAL_FRAMES * 9
    self.encoder = _mlp((goal + frame, *HIDDEN, LATENT))
    self.decoder = _mlp((LATENT + HISTORY * frame, *HIDDEN, 10))
    sd = torch.load(checkpoint, map_location="cpu", weights_only=False)["actor"]
    for name, prefix in (("encoder", "encoders.ee."), ("decoder", "decoder.")):
      getattr(self, name).load_state_dict(
        {k[len(prefix) :]: v for k, v in sd.items() if k.startswith(prefix)}
      )
    for name, key in (("obs", "obs_normalizer"), ("goal", "goal_normalizers.ee")):
      self.register_buffer(f"{name}_mean", sd[f"{key}._mean"])
      self.register_buffer(f"{name}_std", sd[f"{key}._std"] + NORM_EPS)
    self.requires_grad_(False)

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    n = HISTORY * sum(SENSOR_WIDTHS)
    terms = obs[:, :n].split([HISTORY * w for w in SENSOR_WIDTHS], -1)
    history = torch.cat(
      [t.view(-1, HISTORY, t.shape[-1] // HISTORY) for t in terms], -1
    )
    history = (history - self.obs_mean) / self.obs_std
    goal = (obs[:, n:] - self.goal_mean) / self.goal_std
    z = torch.tanh(self.encoder(torch.cat([goal, history[:, -1]], -1)))
    return self.decoder(torch.cat([z, history.flatten(1)], -1))


def follow(wp, wq, gp, gq, t: torch.Tensor, lin: float, ang: float):
  """Poses (..., 3/4) moved toward the goals at most ``lin`` m/s and ``ang`` rad/s, for
  each time in ``t``: (len(t), ..., 3/4). Straight segment, rotation about one axis."""
  t = t.view(-1, *([1] * wp.dim()))
  dp = gp - wp
  pos = wp + dp * (lin * t / dp.norm(dim=-1, keepdim=True).clamp(min=1e-9)).clamp(
    max=1.0
  )
  aa = axis_angle_from_quat(quat_mul(gq, quat_conjugate(wq)))
  a = aa.norm(dim=-1, keepdim=True)
  step = (a * (ang * t / a.clamp(min=1e-9)).clamp(max=1.0)).squeeze(-1)
  axis = (aa / a.clamp(min=1e-9)).expand(*step.shape, 3).contiguous()
  rot = quat_from_angle_axis(step, axis)
  return pos, quat_mul(rot, wq.expand(*step.shape, 4).contiguous())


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

  def __init__(self, checkpoint: str, num_envs: int, device: str):
    self.actor = Block2Actor(checkpoint).to(device).eval()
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
    self.last_action = self.actor(obs)
    return self.last_action
