"""World-model state representation of the box lift with Kyon's hands.

Full state (76): box pose (7) and twist (6), world; hand frames: positions (2 x 3),
quaternions (2 x 4), linear and angular velocities (2 x 3 each), world; pelvis x, y,
yaw (3); block 3's command state (34, ``Block3Command``); episode time (1, s).
Aux state (71): the full state without the box twist (poses, hand twists, pelvis,
command state, time), world.
Rep state (92), in the task frame (pelvis heading, origin on the floor under the
pelvis) except the box's gencoord part: box z, g_b, v_b, w_b (10), box position (3)
and rot6d (6), hand positions (6), rot6d (12), linear and angular velocities (6 + 6),
then the command state with rot6d for its quaternions (42), the episode time (1).
Prediction (18): box Δv_b, Δw_b (6, box frame); hand Δv, Δw (2 x 6, task frame).
"""

from __future__ import annotations

import math

import torch
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply,
  quat_apply_inverse,
  quat_conjugate,
  quat_from_euler_xyz,
  quat_mul,
)

from supervisualmimic.representations import GenCoordRepresentation
from supervisualmimic.utils.gencoord_helpers import compute_gencoord_state
from supervisualmimic.utils.helpers import quat_integrate

FULL_DIM = 77
AUX_DIM = 71
REP_DIM = 92
PRED_DIM = 18
HANDS = slice(7, 33)
"""Hand states in the aux state."""
PELVIS = slice(33, 36)
COMMAND = slice(36, 70)
TIME = slice(70, 71)


def task_frame(aux: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """Task frame origin (..., 3) and yaw quaternion (..., 4) from the aux state."""
  pelvis = aux[..., PELVIS]
  origin = torch.cat([pelvis[..., :2], torch.zeros_like(pelvis[..., :1])], -1)
  zero = torch.zeros_like(pelvis[..., 2])
  return origin, quat_from_euler_xyz(zero, zero, pelvis[..., 2])


def hands(aux: torch.Tensor):
  """Hand positions (..., 2, 3), quaternions (..., 2, 4), linear and angular
  velocities (..., 2, 3), world."""
  h = aux[..., HANDS]
  return (
    h[..., 0:6].unflatten(-1, (2, 3)),
    h[..., 6:14].unflatten(-1, (2, 4)),
    h[..., 14:20].unflatten(-1, (2, 3)),
    h[..., 20:26].unflatten(-1, (2, 3)),
  )


def _r6(q: torch.Tensor) -> torch.Tensor:
  return matrix_from_quat(q)[..., :2].flatten(-2)


def _yaw2(yaw: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
  return yaw.unsqueeze(-2).expand(*like.shape[:-1], 4).contiguous()


class KyonBoxRepresentation(GenCoordRepresentation):
  """Gencoord box root without joints, the hands as free bodies, and the pelvis and
  command state carried through (the dynamics advances them exactly)."""

  LOSS_WEIGHT_CONFIG = {
    "root_pos": "nominal_error_root_pose_pos",
    "root_ori": "nominal_error_root_pose_ori",
    "body_pos": "nominal_error_body_pos",
    "body_rot": "nominal_error_body_rot",
    "body_vel": "nominal_error_body_vel",
    "body_avel": "nominal_error_body_avel",
  }

  def __init__(self, device: torch.device | str = "cpu"):
    super().__init__(0, torch.zeros(0, device=device))
    self.full_state_dim = FULL_DIM
    self.rep_state_dim = REP_DIM
    self.prediction_dim = PRED_DIM

  def extract_aux_state(self, full_state: torch.Tensor) -> torch.Tensor:
    return torch.cat([full_state[..., :7], full_state[..., 13:]], -1)

  def features(self, aux: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
    """Rep state from the aux state and the box's gencoord part (z, g_b, v_b, w_b)."""
    origin, yaw = task_frame(aux)
    box_pos = quat_apply_inverse(yaw, aux[..., :3] - origin)
    box_quat = quat_mul(quat_conjugate(yaw), aux[..., 3:7])
    pos, quat, lin, ang = hands(aux)
    y2 = _yaw2(yaw, pos)
    hand = [
      quat_apply_inverse(y2, pos - origin.unsqueeze(-2)),
      _r6(quat_mul(quat_conjugate(_yaw2(yaw, quat)), quat.contiguous())),
      quat_apply_inverse(y2, lin.contiguous()),
      quat_apply_inverse(y2, ang.contiguous()),
    ]
    c = aux[..., COMMAND]
    command = [
      c[..., :12],
      _r6(c[..., 12:20].unflatten(-1, (2, 4))).flatten(-2),
      c[..., 20:26],
      _r6(c[..., 26:34].unflatten(-1, (2, 4))).flatten(-2),
    ]
    parts = [box, box_pos, _r6(box_quat), *(h.flatten(-2) for h in hand), *command]
    parts.append(aux[..., TIME])
    return torch.cat(parts, -1)

  def represent(self, full_state: torch.Tensor) -> torch.Tensor:
    flat = full_state[..., :13].reshape(-1, 13)
    box = compute_gencoord_state(flat).reshape(*full_state.shape[:-1], 10)
    return self.features(self.extract_aux_state(full_state), box)

  def apply_prediction(
    self,
    aux_state: torch.Tensor,
    curr_rep_state: torch.Tensor,
    prediction: torch.Tensor,
    dt: float,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Box as gencoord; each hand's twist advances by its predicted increment (task
    frame), its pose integrates semi-implicitly. Pelvis, command state and time
    unchanged."""
    box_aux, box = super().apply_prediction(
      aux_state[..., :7], curr_rep_state[..., :10], prediction[..., :6], dt
    )
    _, yaw = task_frame(aux_state)
    pos, quat, lin, ang = hands(aux_state)
    d = prediction[..., 6:18].unflatten(-1, (2, 6))
    y2 = _yaw2(yaw, pos)
    dv = quat_apply(y2, d[..., :3].contiguous())
    dw = quat_apply(y2, d[..., 3:].contiguous())
    c = self.substep_coeff
    next_pos = pos + (lin + c * dv) * dt
    next_quat = quat_integrate(quat, ang + c * dw, dt)
    next_hands = torch.cat(
      [x.flatten(-2) for x in (next_pos, next_quat, lin + dv, ang + dw)], -1
    )
    next_aux = torch.cat([box_aux, next_hands, aux_state[..., 33:]], -1)
    return next_aux, self.features(next_aux, box)

  def reconstruct_full_state(
    self, aux_state: torch.Tensor, rep_state: torch.Tensor
  ) -> torch.Tensor:
    box_full = super().reconstruct_full_state(aux_state[..., :7], rep_state[..., :10])
    return torch.cat([box_full, aux_state[..., 7:]], -1)

  def loss_blocks(
    self, rep_state: torch.Tensor, aux_state: torch.Tensor
  ) -> dict[str, torch.Tensor]:
    pos, quat, lin, ang = hands(aux_state)
    return {
      "root_pos": aux_state[..., :3],
      "root_ori": matrix_from_quat(aux_state[..., 3:7]).flatten(-2) * math.sqrt(0.5),
      "body_pos": pos.flatten(-2),
      "body_rot": matrix_from_quat(quat).flatten(-3) * math.sqrt(0.5),
      "body_vel": lin.flatten(-2),
      "body_avel": ang.flatten(-2),
    }

  def joint_state(self, rep_state: torch.Tensor) -> torch.Tensor:
    return rep_state[..., :0]

  def joint_pos(self, rep_state: torch.Tensor) -> torch.Tensor:
    return rep_state[..., :0]

  def compute_wm_obs(self, rep_state, aux_state, joint_state, sim_ctx) -> torch.Tensor:
    raise NotImplementedError("the box lift's actor reads the rep state")

  def world_frame_bodies(self, aux_state, rep_state):
    raise NotImplementedError("no forward kinematics: the hands are free bodies")
