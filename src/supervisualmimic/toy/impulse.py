"""World model with TGI-style contact forces for the two-pad toy (WM-b).

Each contact k (pad 1-box, pad 2-box, and the box's 14 corners and face centers
against the floor and table) gets a force on the box

  p_k = sig((eps - d_k) / tau) * sig(l_k)                  gated contact probability
  F_k = p_k * softplus(m_k) * F0 * (n_k + mu * tanh(|t_k|) * t_k / |t_k|)

with d_k, n_k and the contact point x_k from the analytic geometry and l_k, m_k, t_k
learned. Each pad contact also carries a moment, in the pad frame

  M_k = p_k * softplus(m_k) * F0 * (mu_z, h_y, h_z) * tanh(r_k)

(torsion, and the center of pressure inside the pad face). The box velocity
increments are gravity plus the forces and moments through the exact rigid-body
update (mass and inertia from the sim context), plus a learned residual. Each pad's
increment is its learned residual plus B_k Q_k, with Q_k the pad's reaction wrench
(force, moment about its yaw axis) and B_k a learned effective inverse inertia.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from mjlab.utils.lab_api.math import matrix_from_quat
from tensordict import TensorDict
from torch.utils.checkpoint import checkpoint

from supervisualmimic.learners.learner_utils import _optimize_step
from supervisualmimic.learners.wm_learner import WorldModelLearner
from supervisualmimic.models import Dynamics, build_mlp
from supervisualmimic.terrain.boxes import signed_distance
from supervisualmimic.terrain.dynamic_box import (
  box_points,
  box_sdf,
  pad_box_distance,
  yaw_quat,
)
from supervisualmimic.toy.env_cfg import PAD_HALF_SIZE, pad_pose

GATE_EPS, GATE_TAU = 0.01, 0.005
"""Contact gate: probability 1/2 at a 1 cm gap, width 5 mm."""
F0 = 20.0
"""Force unit (N)."""
MU = 1.2
"""Friction cone bound (largest sampled box-pad friction)."""
MU_Z = 0.02
"""Torsional friction arm (m)."""
NUM_CONTACTS = 16
PARAMS = 8
"""Per contact: load logit, magnitude, tangential direction (3), moment (3, pads only)."""
PAD_DOF = 4
"""Pad increments driven by its wrench: velocity (3), yaw rate."""
GRAVITY = 9.81
SPREAD_TAU = 0.0005
"""Gap (m) over which a pad point's share of the contact force drops by e."""


def contact_geometry(
  aux: torch.Tensor,
  joint_pos: torch.Tensor,
  xi: torch.Tensor,
  pad_half: torch.Tensor,
  table: torch.Tensor,
  pad_grid: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Gap d (B, 16), unit direction n of the normal force on the box (B, 16, 3) and
  contact point x (B, 16, 3): pad 1, pad 2, then the box's 14 points vs the scene.
  ``pad_grid`` (P, 3), pad frame: the pads' x is the average of these points on the
  box, weighted by how close each is to it."""
  num = aux.shape[0]
  pos, yaw = pad_pose(joint_pos)
  half = 0.5 * xi[:, :3]
  d_pb, n_pb, x_pb = pad_box_distance(
    pos, yaw_quat(yaw), pad_half.expand(num, 2, 3), aux[:, :3], aux[:, 3:7], half
  )
  if pad_grid is not None:
    rot = matrix_from_quat(yaw_quat(yaw))
    pts = pos.unsqueeze(2) + torch.einsum("bkij,pj->bkpi", rot, pad_grid)
    gap, normal = box_sdf(
      pts, aux[:, None, None, :3], aux[:, None, None, 3:7], half[:, None, None]
    )
    share = torch.softmax(-gap / SPREAD_TAU, -1).unsqueeze(-1)
    x_pb = (share * (pts - gap.unsqueeze(-1) * normal)).sum(-2)
  points = box_points(aux[:, :3], aux[:, 3:7], half)
  d_bs, n_bs = signed_distance(
    points, table.expand(num, -1)[:, None].expand(-1, 14, -1)
  )
  return (
    torch.cat([d_pb, d_bs], 1),
    torch.cat([-n_pb, n_bs], 1),
    torch.cat([x_pb, points], 1),
  )


class ImpulseDynamics(Dynamics):
  """``Dynamics`` whose box and pad increments include predicted contact forces."""

  def __init__(
    self,
    representation,
    num_actions: int,
    sim_ctx_dim: int,
    action_scale: torch.Tensor,
    action_offset: torch.Tensor,
    hidden_dims: tuple[int, ...],
    terrain_dim: int,
    xi_low: torch.Tensor,
    xi_high: torch.Tensor,
    table: torch.Tensor,
    solved_friction: bool = False,
    detach_torque: bool = False,
    recompute: bool = False,
    spread_contact: bool = False,
  ):
    super().__init__(
      representation,
      num_actions,
      sim_ctx_dim,
      action_scale,
      action_offset,
      hidden_dims,
      terrain_dim,
    )
    self._joint_pos = representation.joint_pos
    self.prediction_dim = representation.prediction_dim
    self.mlp = build_mlp(
      self.mlp[0].in_features,
      hidden_dims,
      self.prediction_dim + NUM_CONTACTS * PARAMS + 2 * PAD_DOF * PAD_DOF,
    )
    nn_last = self.mlp[-1]
    torch.nn.init.zeros_(nn_last.weight)
    torch.nn.init.zeros_(nn_last.bias)
    self.register_buffer("xi_low", xi_low.clone())
    self.register_buffer("xi_high", xi_high.clone())
    self.register_buffer("table", table.clone())
    self.register_buffer("pad_half", torch.tensor(PAD_HALF_SIZE, device=table.device))
    arm = (MU_Z, PAD_HALF_SIZE[1], PAD_HALF_SIZE[2])
    self.register_buffer("m_arm", torch.tensor(arm, device=table.device))
    self.register_buffer(
      "gravity", torch.tensor([0.0, 0.0, -GRAVITY], device=table.device)
    )
    self.solved_friction = solved_friction
    self.detach_torque = detach_torque
    self.recompute = recompute
    grid = torch.linspace(-1.0, 1.0, 5, device=table.device)
    faces = torch.tensor([-1.0, 1.0], device=table.device)
    points = torch.cartesian_prod(faces, grid, grid) * self.pad_half
    self.register_buffer(
      "pad_grid", points if spread_contact else None, persistent=False
    )

  def forward(
    self,
    rep_state: torch.Tensor,
    action: torch.Tensor,
    aux_state: torch.Tensor,
    sim_ctx: torch.Tensor,
    terrain_feat: torch.Tensor | None = None,
    held: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    aux, rep, _, _ = self.forward_full(
      rep_state, action, aux_state, sim_ctx, terrain_feat
    )
    return aux, rep

  def forward_full(
    self,
    rep_state: torch.Tensor,
    action: torch.Tensor,
    aux_state: torch.Tensor,
    sim_ctx: torch.Tensor,
    terrain_feat: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Next (aux, rep), contact probabilities (B, 16) and forces on the box (B, 16, 3)."""
    inputs = [
      self.state_normalizer(rep_state),
      self.action_normalizer(self.proc(action)),
      sim_ctx,
    ]
    if self.terrain_dim > 0:
      inputs.append(terrain_feat)
    x_in = torch.cat(inputs, dim=-1)
    if self.recompute and not self.training and torch.is_grad_enabled():
      y = checkpoint(self.mlp, x_in, use_reentrant=False, preserve_rng_state=False)
    else:
      y = self.mlp(x_in)
    residual = y[:, : self.prediction_dim]
    split = self.prediction_dim + NUM_CONTACTS * PARAMS
    params = y[:, self.prediction_dim : split].unflatten(-1, (NUM_CONTACTS, PARAMS))
    b_pad = y[:, split:].unflatten(-1, (2, PAD_DOF, PAD_DOF))

    xi = self.xi_low + 0.5 * (sim_ctx + 1.0) * (self.xi_high - self.xi_low)
    joint_pos = self._joint_pos(rep_state)
    d, n, x = contact_geometry(
      aux_state, joint_pos, xi, self.pad_half, self.table, self.pad_grid
    )
    prob = torch.sigmoid((GATE_EPS - d) / GATE_TAU) * torch.sigmoid(params[..., 0])
    magnitude = prob * F.softplus(params[..., 1]) * F0
    t = params[..., 2:5]
    t = t - (t * n).sum(-1, keepdim=True) * n
    t_norm = torch.sqrt((t * t).sum(-1, keepdim=True) + 1e-8)
    if self.solved_friction:
      force = self.solved_force(magnitude, n, t, t_norm, xi, aux_state, rep_state)
      residual = torch.cat([torch.zeros_like(residual[:, :6]), residual[:, 6:]], -1)
    else:
      force = magnitude.unsqueeze(-1) * (n + MU * torch.tanh(t_norm) * t / t_norm)
    # Pad moments: pad frame (x along the thin axis) rotated by the pad yaw to world.
    pad_pos, pad_yaw = pad_pose(joint_pos)
    m_loc = magnitude[:, :2, None] * self.m_arm * torch.tanh(params[:, :2, 5:8])
    c, s = torch.cos(pad_yaw), torch.sin(pad_yaw)
    moment = torch.stack(
      [
        c * m_loc[..., 0] - s * m_loc[..., 1],
        s * m_loc[..., 0] + c * m_loc[..., 1],
        m_loc[..., 2],
      ],
      -1,
    )

    # Box: gravity and contact forces through the rigid-body update, in the box frame.
    rot_t = matrix_from_quat(aux_state[:, 3:7]).transpose(-1, -2)
    mass = xi[:, 3:4]
    sq = xi[:, :3] ** 2
    inertia = mass / 12.0 * (sq.sum(-1, keepdim=True) - sq)
    torque = torch.cross(x - aux_state[:, None, :3], force, dim=-1).sum(1)
    torque = torque + moment.sum(1)
    dv = (rot_t @ force.sum(1).unsqueeze(-1)).squeeze(-1) * self.dt / mass
    dv = dv + GRAVITY * self.dt * rep_state[:, 1:4]
    torque = (rot_t @ torque.unsqueeze(-1)).squeeze(-1)
    if self.detach_torque and not self.training:
      torque = torque.detach()
    dw = torque * self.dt / inertia
    # Pads: their reaction wrench (force, moment about the yaw axis) through learned B.
    reaction = -force[:, :2]
    yaw_moment = torch.cross(x[:, :2] - pad_pos, reaction, dim=-1)[..., 2:3]
    yaw_moment = yaw_moment - moment[..., 2:3]
    wrench = torch.cat([reaction / F0, yaw_moment / (F0 * PAD_HALF_SIZE[1])], -1)
    dpad = (b_pad @ wrench.unsqueeze(-1)).squeeze(-1)
    physics = torch.cat([dv, dw, dpad.flatten(1)], -1)
    physics = F.pad(physics, (0, self.prediction_dim - physics.shape[-1]))
    next_aux, next_rep = self._apply_prediction(
      aux_state, rep_state, residual + physics, self.dt
    )
    return next_aux, next_rep, prob, force

  def solved_force(self, magnitude, n, t, t_norm, xi, aux_state, rep_state):
    """Contact forces with pad friction from a no-slip solve capped at mu*N, floor
    friction learned within each env's cone."""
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
    v_pad = torch.stack([rep_state[:, 18:21], rep_state[:, 22:25]], 1)
    load = magnitude[:, :2]
    share = load / (load.sum(1, keepdim=True) + 1e-6)
    need = (
      share.unsqueeze(-1) * mass.unsqueeze(1) * (v_pad - v_free.unsqueeze(1)) / self.dt
    )
    n_pad = n[:, :2]
    need = need - (need * n_pad).sum(-1, keepdim=True) * n_pad
    cap = mu[:, :2] * load.unsqueeze(-1)
    size = torch.sqrt((need * need).sum(-1, keepdim=True) + 1e-8)
    f_t = need * cap / torch.maximum(size, cap)
    return torch.cat([normal[:, :2] + f_t, force[:, 2:]], 1)


class ImpulseWorldModelLearner(WorldModelLearner):
  """World-model learner for ``ImpulseDynamics``: the state loss plus contact BCE and
  a force loss (units of ``F0``) against the simulator's contacts."""

  def __init__(
    self, *args, contact_weight: float = 1.0, force_weight: float = 1.0, **kw
  ):
    self.contact_weight, self.force_weight = contact_weight, force_weight
    super().__init__(*args, **kw)

  def update(self, data) -> dict[str, torch.Tensor]:
    self.dynamics.train()
    for p in self._all_params:
      p.requires_grad_(True)
    keys = ["state", "action", "sim_ctx", "terrain_id", "contact"]
    batches = torch.stack([td.select(*keys) for td in data])
    return self._captured_update(batches)

  def _update_from(self, batches: TensorDict) -> dict[str, torch.Tensor]:
    stats = []
    for td in batches.unbind(0):
      full_states, actions = td["state"], td["action"]
      all_rep = self._compiled_represent(full_states)
      all_aux = self.representation.extract_aux_state(full_states)
      pred_rep, pred_aux, prob, force = self._compiled_rollout(
        all_rep[:, 0],
        actions,
        all_aux[:, 0],
        td["sim_ctx"][:, 0],
        td["terrain_id"][:, 0],
      )
      loss_state, group_mse = self._compiled_compute_losses(
        pred_rep, pred_aux, all_rep[:, 1:], all_aux[:, 1:]
      )
      labels = td["contact"][:, :-1]
      found, true_force = labels[..., :3], labels[..., 3:].unflatten(-1, (3, 3))
      # Any of the box's scene contacts, without torch.prod (its backward syncs).
      p_free = torch.exp(torch.log1p(-prob[..., 2:].clamp(max=1 - 1e-6)).sum(-1))
      p_found = torch.cat([prob[..., :2], (1.0 - p_free).unsqueeze(-1)], -1)
      loss_contact = F.binary_cross_entropy(p_found.clamp(1e-6, 1 - 1e-6), found)
      pred_force = torch.cat(
        [force[..., :2, :], force[..., 2:, :].sum(-2, keepdim=True)], -2
      )
      if self.dynamics.solved_friction:
        w_force = 1.0 + 9.0 * found.unsqueeze(-1)
        err = ((pred_force - true_force) / F0).pow(2)
        loss_force = (w_force * err).sum() / w_force.sum()
      else:
        loss_force = ((pred_force - true_force) / F0).pow(2).mean()
      loss = (
        loss_state + self.contact_weight * loss_contact + self.force_weight * loss_force
      )
      _optimize_step(self.optimizers, loss, self._all_params, max_norm=1.0)
      head = torch.stack([loss_state, loss_contact, loss_force])
      stats.append(torch.cat([head, group_mse]).detach())
    names = ["state", "contact", "force", *self.loss_group_weights]
    means = torch.stack(stats).mean(0)
    return {f"Loss/{name}": m for name, m in zip(names, means, strict=True)}

  def _rollout(self, init_rep, actions, init_aux, sim_ctx, terrain_ids, held=None):
    rep, aux = init_rep, init_aux
    reps, auxs, probs, forces = [], [], [], []
    for k in range(actions.shape[1] - 1):
      feat = self.terrain(aux, self.representation.joint_pos(rep), terrain_ids)
      aux, rep, prob, force = self.dynamics.forward_full(
        rep, actions[:, k], aux, sim_ctx, feat
      )
      reps.append(rep)
      auxs.append(aux)
      probs.append(prob)
      forces.append(force)
    stack = lambda xs: torch.stack(xs, dim=1)  # noqa: E731
    return stack(reps), stack(auxs), stack(probs), stack(forces)
