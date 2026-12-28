"""World model of the box lift with Kyon's hands: the toy's contact-force model
(``toy/impulse.py``) with the hand boxes as the contact bodies.

Block 3's command state and the pelvis advance exactly (``Block3Command``,
``pelvis_step``). The MLP reads the advanced state and predicts the contact forces on
the box (hand 1, hand 2, the box's 14 points vs the floor), each hand's twist
increment (residual) and each hand's response B_k to its contact wrench, in the task
frame: frozen block 2 and the arms are one learned plant, seen through the hands.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from mjlab.utils.lab_api.math import matrix_from_quat, quat_apply, quat_apply_inverse

from supervisualmimic.kyon.box_env import (
  HAND_HALF,
  HAND_OFFSET,
  Block3Command,
  pelvis_step,
)
from supervisualmimic.kyon.representation import (
  COMMAND,
  PELVIS,
  KyonBoxRepresentation,
  hands,
  task_frame,
)
from supervisualmimic.models import Dynamics, build_mlp
from supervisualmimic.terrain.boxes import signed_distance
from supervisualmimic.terrain.dynamic_box import (
  body_box_probes,
  box_points,
  pad_box_distance,
)
from supervisualmimic.toy.impulse import (
  F0,
  GATE_EPS,
  GATE_TAU,
  GRAVITY,
  MU,
  MU_Z,
  NUM_CONTACTS,
  PARAMS,
)

HAND_DOF = 6
"""Hand twist increments driven by its wrench: linear (3), angular (3)."""


def hand_boxes(aux: torch.Tensor, offset: torch.Tensor):
  """Hand box centers (B, 2, 3), quaternions (B, 2, 4) and center velocities (B, 2, 3),
  world, from the hand frames in the aux state; ``offset`` (3,) is the box center in
  the hand frame."""
  pos, quat, lin, ang = hands(aux)
  arm = quat_apply(quat.contiguous(), offset.expand_as(pos))
  return pos + arm, quat, lin + torch.cross(ang, arm, dim=-1)


class KyonProbe(nn.Module):
  """The toy's 88 probe features with the hand boxes in place of the pads, in the
  ``terrain(aux, joint_pos, xi)`` form the world-model learner calls."""

  def __init__(self, table: torch.Tensor) -> None:
    super().__init__()
    self.dim = 88
    self.register_buffer("table", table.clone(), persistent=False)
    self.register_buffer(
      "hand_half", torch.tensor(HAND_HALF, device=table.device), persistent=False
    )
    self.register_buffer(
      "offset",
      torch.tensor((0.0, 0.0, HAND_OFFSET), device=table.device),
      persistent=False,
    )

  def forward(
    self, aux: torch.Tensor, joint_pos: torch.Tensor, xi: torch.Tensor
  ) -> torch.Tensor:
    del joint_pos
    center, quat, _ = hand_boxes(aux, self.offset)
    half = self.hand_half.expand(aux.shape[0], 2, 3)
    return body_box_probes(
      center, quat, half, aux[:, :3], aux[:, 3:7], 0.5 * xi[:, :3], self.table
    )


class KyonDynamics(Dynamics):
  """``Dynamics`` of the box lift: exact command and pelvis update, then predicted
  contact forces and hand increments."""

  def __init__(
    self,
    representation: KyonBoxRepresentation,
    command: Block3Command,
    physics_dt: float,
    substeps: int,
    num_actions: int,
    sim_ctx_dim: int,
    hidden_dims: tuple[int, ...],
    terrain_dim: int,
    xi_low: torch.Tensor,
    xi_high: torch.Tensor,
    table: torch.Tensor,
    solved_friction: bool = True,
  ):
    dev = xi_low.device
    super().__init__(
      representation,
      num_actions,
      sim_ctx_dim,
      torch.ones(num_actions, device=dev),
      torch.zeros(num_actions, device=dev),
      hidden_dims,
      terrain_dim,
    )
    self.rep = representation
    self.command = command
    self.physics_dt, self.substeps = physics_dt, substeps
    self.prediction_dim = representation.prediction_dim
    self.mlp = build_mlp(
      self.mlp[0].in_features,
      hidden_dims,
      self.prediction_dim + NUM_CONTACTS * PARAMS + 2 * HAND_DOF * HAND_DOF,
    )
    torch.nn.init.zeros_(self.mlp[-1].weight)
    torch.nn.init.zeros_(self.mlp[-1].bias)
    self.register_buffer("xi_low", xi_low.clone())
    self.register_buffer("xi_high", xi_high.clone())
    self.register_buffer("table", table.clone())
    self.register_buffer("hand_half", torch.tensor(HAND_HALF, device=dev))
    self.register_buffer("offset", torch.tensor((0.0, 0.0, HAND_OFFSET), device=dev))
    self.register_buffer(
      "m_arm", torch.tensor((MU_Z, HAND_HALF[1], HAND_HALF[2]), device=dev)
    )
    self.register_buffer("gravity", torch.tensor([0.0, 0.0, -GRAVITY], device=dev))
    self.solved_friction = solved_friction

  def advance_command(self, rep_state, action, aux_state):
    """Aux and rep state with block 3's command state, the pelvis and the time advanced."""
    cmd = self.command.step(aux_state[:, COMMAND], action)
    pelvis = pelvis_step(aux_state[:, PELVIS], cmd, self.physics_dt, self.substeps)
    time = aux_state[:, COMMAND.stop :] + self.dt
    aux = torch.cat([aux_state[:, : PELVIS.start], pelvis, cmd, time], -1)
    return aux, self.rep.features(aux, rep_state[:, :10])

  def forward(
    self, rep_state, action, aux_state, sim_ctx, terrain_feat=None, held=None
  ):
    aux, rep, _, _ = self.forward_full(
      rep_state, action, aux_state, sim_ctx, terrain_feat
    )
    return aux, rep

  def forward_full(self, rep_state, action, aux_state, sim_ctx, terrain_feat=None):
    """Next (aux, rep), contact probabilities (B, 16) and forces on the box (B, 16, 3)."""
    aux_state, rep_state = self.advance_command(rep_state, action, aux_state)
    inputs = [
      self.state_normalizer(rep_state),
      self.action_normalizer(self.proc(action)),
      sim_ctx,
    ]
    if self.terrain_dim > 0:
      inputs.append(terrain_feat)
    y = self.mlp(torch.cat(inputs, dim=-1))
    residual = y[:, : self.prediction_dim]
    split = self.prediction_dim + NUM_CONTACTS * PARAMS
    params = y[:, self.prediction_dim : split].unflatten(-1, (NUM_CONTACTS, PARAMS))
    b_hand = y[:, split:].unflatten(-1, (2, HAND_DOF, HAND_DOF))

    xi = self.xi_low + 0.5 * (sim_ctx + 1.0) * (self.xi_high - self.xi_low)
    num = aux_state.shape[0]
    center, quat, v_center = hand_boxes(aux_state, self.offset)
    half = 0.5 * xi[:, :3]
    d_hb, n_hb, x_hb = pad_box_distance(
      center,
      quat,
      self.hand_half.expand(num, 2, 3),
      aux_state[:, :3],
      aux_state[:, 3:7],
      half,
    )
    points = box_points(aux_state[:, :3], aux_state[:, 3:7], half)
    d_bs, n_bs = signed_distance(
      points, self.table.expand(num, -1)[:, None].expand(-1, 14, -1)
    )
    d, n, x = (
      torch.cat([d_hb, d_bs], 1),
      torch.cat([-n_hb, n_bs], 1),
      torch.cat([x_hb, points], 1),
    )
    prob = torch.sigmoid((GATE_EPS - d) / GATE_TAU) * torch.sigmoid(params[..., 0])
    magnitude = prob * F.softplus(params[..., 1]) * F0
    t = params[..., 2:5]
    t = t - (t * n).sum(-1, keepdim=True) * n
    t_norm = torch.sqrt((t * t).sum(-1, keepdim=True) + 1e-8)
    if self.solved_friction:
      force = self._solved_force(
        magnitude, n, t, t_norm, xi, aux_state, rep_state, v_center
      )
      residual = torch.cat([torch.zeros_like(residual[:, :6]), residual[:, 6:]], -1)
    else:
      force = magnitude.unsqueeze(-1) * (n + MU * torch.tanh(t_norm) * t / t_norm)
    # Hand moments: torsion and center of pressure in the hand frame, to world.
    m_loc = magnitude[:, :2, None] * self.m_arm * torch.tanh(params[:, :2, 5:8])
    moment = (matrix_from_quat(quat) @ m_loc.unsqueeze(-1)).squeeze(-1)

    # Box: gravity and contact forces through the rigid-body update, in the box frame.
    rot_t = matrix_from_quat(aux_state[:, 3:7]).transpose(-1, -2)
    mass = xi[:, 3:4]
    sq = xi[:, :3] ** 2
    inertia = mass / 12.0 * (sq.sum(-1, keepdim=True) - sq)
    torque = torch.cross(x - aux_state[:, None, :3], force, dim=-1).sum(1) + moment.sum(
      1
    )
    dv = (rot_t @ force.sum(1).unsqueeze(-1)).squeeze(-1) * self.dt / mass
    dv = dv + GRAVITY * self.dt * rep_state[:, 1:4]
    dw = (rot_t @ torque.unsqueeze(-1)).squeeze(-1) * self.dt / inertia
    # Hands: their reaction wrench about the hand box center, task frame, through B.
    reaction = -force[:, :2]
    about = torch.cross(x[:, :2] - center, reaction, dim=-1) - moment
    _, yaw = task_frame(aux_state)
    y2 = yaw[:, None].expand(-1, 2, -1).contiguous()
    wrench = torch.cat(
      [
        quat_apply_inverse(y2, reaction.contiguous()) / F0,
        quat_apply_inverse(y2, about.contiguous()) / (F0 * HAND_HALF[2]),
      ],
      -1,
    )
    dhand = (b_hand @ wrench.unsqueeze(-1)).squeeze(-1)
    physics = torch.cat([dv, dw, dhand.flatten(1)], -1)
    next_aux, next_rep = self.rep.apply_prediction(
      aux_state, rep_state, residual + physics, self.dt
    )
    return next_aux, next_rep, prob, force

  def _solved_force(self, magnitude, n, t, t_norm, xi, aux_state, rep_state, v_hand):
    """Contact forces with hand friction from a no-slip solve capped at mu*N, floor
    friction learned within each env's cone (``ImpulseDynamics.solved_force``)."""
    mu = torch.cat(
      [xi[:, 5:6].expand(-1, 2), xi[:, 4:5].expand(-1, NUM_CONTACTS - 2)], 1
    )
    mu = mu.unsqueeze(-1)
    normal = magnitude.unsqueeze(-1) * n
    force = normal + magnitude.unsqueeze(-1) * mu * torch.tanh(t_norm) * t / t_norm
    mass = xi[:, 3:4]
    v_box = (matrix_from_quat(aux_state[:, 3:7]) @ rep_state[:, 4:7, None]).squeeze(-1)
    push = force[:, 2:].sum(1) + normal[:, :2].sum(1)
    v_free = v_box + self.dt * (self.gravity + push / mass)
    load = magnitude[:, :2]
    share = load / (load.sum(1, keepdim=True) + 1e-6)
    need = (
      share.unsqueeze(-1) * mass.unsqueeze(1) * (v_hand - v_free.unsqueeze(1)) / self.dt
    )
    n_hand = n[:, :2]
    need = need - (need * n_hand).sum(-1, keepdim=True) * n_hand
    cap = mu[:, :2] * load.unsqueeze(-1)
    size = torch.sqrt((need * need).sum(-1, keepdim=True) + 1e-8)
    f_t = need * cap / torch.maximum(size, cap)
    return torch.cat([normal[:, :2] + f_t, force[:, 2:]], 1)


def face_alignment(aux: torch.Tensor) -> torch.Tensor:
  """Per hand (B, 2): |cos| of the angle between the hand's face normal (its x axis)
  and the closest box face normal."""
  _, quat, _, _ = hands(aux)
  hand_x = matrix_from_quat(quat)[..., 0]
  return (hand_x @ matrix_from_quat(aux[:, 3:7])).abs().amax(-1)
