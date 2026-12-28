"""Geometry of a free box that can take any orientation, and the probe features
of the two-pad toy (pads and box against each other and the static scene).

The static scene is the ground plane and one yaw-only table box in the format of
``terrain.boxes``. Every function is batched and differentiable.
"""

from __future__ import annotations

import torch
from mjlab.utils.lab_api.math import matrix_from_quat

from supervisualmimic.terrain.boxes import signed_distance

_SIGNS = [(sx, sy, sz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)] + [
  (1, 0, 0),
  (-1, 0, 0),
  (0, 1, 0),
  (0, -1, 0),
  (0, 0, 1),
  (0, 0, -1),
]
"""Box-frame offsets, in half sizes, of the 8 corners and the 6 face centers."""


def to_box_frame(
  points: torch.Tensor, box_pos: torch.Tensor, box_quat: torch.Tensor
) -> torch.Tensor:
  """``points`` (..., 3) in the frame of the box at ``box_pos`` (..., 3) and
  ``box_quat`` (..., 4, wxyz), broadcast together."""
  rot = matrix_from_quat(box_quat)
  return torch.einsum("...ji,...j->...i", rot, points - box_pos)


def box_sdf(
  points: torch.Tensor,
  box_pos: torch.Tensor,
  box_quat: torch.Tensor,
  half_size: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Signed distance (...) of ``points`` (..., 3) to the box surface, negative
  inside, and the world-frame unit normal (..., 3) pointing away from the box."""
  rot = matrix_from_quat(box_quat)
  local = torch.einsum("...ji,...j->...i", rot, points - box_pos)
  q = local.abs() - half_size
  outside = q.clamp(min=0.0)
  outside_dist = outside.norm(dim=-1)
  dist = outside_dist + q.max(dim=-1).values.clamp(max=0.0)
  # Outside: from the closest surface point to the query. Inside: nearest face axis.
  inside_axis = torch.nn.functional.one_hot(q.argmax(dim=-1), 3).to(q.dtype)
  direction = torch.where(
    (outside_dist > 0.0).unsqueeze(-1),
    outside / outside_dist.clamp(min=1e-9).unsqueeze(-1),
    inside_axis,
  )
  normal_local = direction * torch.where(local >= 0.0, 1.0, -1.0)
  return dist, torch.einsum("...ij,...j->...i", rot, normal_local)


def box_points(
  box_pos: torch.Tensor, box_quat: torch.Tensor, half_size: torch.Tensor
) -> torch.Tensor:
  """World positions (B, 14, 3) of the 8 corners and 6 face centers of the box."""
  hx, hy, hz = half_size.unbind(-1)
  local = torch.stack(
    [torch.stack([sx * hx, sy * hy, sz * hz], -1) for sx, sy, sz in _SIGNS], -2
  )
  rot = matrix_from_quat(box_quat).unsqueeze(-3)
  return box_pos.unsqueeze(-2) + torch.einsum("...ij,...j->...i", rot, local)


def probe_features(
  dist: torch.Tensor, normal: torch.Tensor, reach: float = 0.25
) -> torch.Tensor:
  """SVM's probe feature per point: ``[c, clip(1 - c, 0, 1) * n]`` with
  ``c = clip(d / reach, -1, 1)``. ``dist`` (B, P), ``normal`` (B, P, 3) -> (B, 4P)."""
  c = (dist / reach).clamp(-1.0, 1.0)
  fade = (1.0 - c).clamp(0.0, 1.0).unsqueeze(-1)
  return torch.cat([c, (normal * fade).flatten(1)], dim=-1)


def _closest(
  dist: torch.Tensor, normal: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
  """Smallest ``dist`` (..., P) over the last axis and its ``normal`` (..., P, 3)."""
  idx = dist.argmin(-1, keepdim=True)
  picked = normal.gather(-2, idx.unsqueeze(-1).expand(*idx.shape, 3))
  return dist.gather(-1, idx).squeeze(-1), picked.squeeze(-2)


def yaw_quat(yaw: torch.Tensor) -> torch.Tensor:
  """Quaternions (..., 4, wxyz) of rotations by ``yaw`` (...) about world z."""
  zeros = torch.zeros_like(yaw)
  return torch.stack([torch.cos(0.5 * yaw), zeros, zeros, torch.sin(0.5 * yaw)], -1)


def pad_box_distance(
  pad_pos: torch.Tensor,
  pad_quat: torch.Tensor,
  pad_half: torch.Tensor,
  box_pos: torch.Tensor,
  box_quat: torch.Tensor,
  half_size: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Signed distance (B, K) between each pad (B, K, ...) and the box (B, ...), the
  box surface normal (B, K, 3) at the closest point, pointing away from the box, and
  that point on the box surface (B, K, 3)."""
  # ponytail: 14 points per box both ways; an edge crossing a face away from them is missed.
  k = pad_pos.shape[1]
  pad_pts = box_points(pad_pos, pad_quat, pad_half)
  d_pad, n_pad = box_sdf(
    pad_pts, box_pos[:, None, None], box_quat[:, None, None], half_size[:, None, None]
  )
  box_pts = box_points(box_pos, box_quat, half_size)[:, None].expand(-1, k, -1, -1)
  d_box, n_box = box_sdf(
    box_pts, pad_pos[:, :, None], pad_quat[:, :, None], pad_half[:, :, None]
  )
  # Pad points project onto the box surface along its normal; box points lie on it.
  on_box = torch.cat([pad_pts - d_pad.unsqueeze(-1) * n_pad, box_pts], -2)
  dist = torch.cat([d_pad, d_box], -1)
  idx = dist.argmin(-1, keepdim=True)
  pick = idx.unsqueeze(-1).expand(*idx.shape, 3)
  normal = torch.cat([n_pad, -n_box], -2).gather(-2, pick).squeeze(-2)
  return dist.gather(-1, idx).squeeze(-1), normal, on_box.gather(-2, pick).squeeze(-2)


def toy_probes(
  pad_pos: torch.Tensor,
  pad_yaw: torch.Tensor,
  pad_half: torch.Tensor,
  box_pos: torch.Tensor,
  box_quat: torch.Tensor,
  half_size: torch.Tensor,
  table: torch.Tensor,
  reach: float = 0.25,
  pad_corners: bool = True,
) -> torch.Tensor:
  """Probe features (B, 72 or 88) of the toy: pads vs box (8), pads vs scene (8), box
  corners and face centers vs scene (56), and with ``pad_corners`` the signed distance
  to the box of each pad's 8 corners (16, as ``clip(d / reach, -1, 1)``). ``pad_pos`` (B, 2, 3), ``pad_yaw`` (B, 2),
  ``pad_half`` (3,),
  box pose (B, 3), (B, 4), ``half_size`` (B, 3), ``table`` (B, 10) or (10,).
  Normals stay in the world frame."""
  # ponytail: world frame = fixed workspace frame; rotate normals here for the T3 frame.
  num = pad_pos.shape[0]
  return body_box_probes(
    pad_pos,
    yaw_quat(pad_yaw),
    pad_half.expand(num, 2, 3),
    box_pos,
    box_quat,
    half_size,
    table,
    reach,
    pad_corners,
  )


def body_box_probes(
  pad_pos: torch.Tensor,
  pad_quat: torch.Tensor,
  pad_half_t: torch.Tensor,
  box_pos: torch.Tensor,
  box_quat: torch.Tensor,
  half_size: torch.Tensor,
  table: torch.Tensor,
  reach: float = 0.25,
  pad_corners: bool = True,
) -> torch.Tensor:
  """``toy_probes`` for two box-shaped bodies of any orientation: ``pad_quat``
  (B, 2, 4), ``pad_half_t`` (B, 2, 3)."""
  num = pad_pos.shape[0]
  table = table.expand(num, -1)
  d_pb, n_pb, _ = pad_box_distance(
    pad_pos, pad_quat, pad_half_t, box_pos, box_quat, half_size
  )
  pad_pts = box_points(pad_pos, pad_quat, pad_half_t).flatten(1, 2)
  d_ps, n_ps = signed_distance(pad_pts, table[:, None].expand(-1, 28, -1))
  d_ps, n_ps = _closest(d_ps.unflatten(1, (2, 14)), n_ps.unflatten(1, (2, 14)))
  corners = box_points(box_pos, box_quat, half_size)
  d_bs, n_bs = signed_distance(corners, table[:, None].expand(-1, 14, -1))
  feats = [
    probe_features(d_pb, n_pb, reach),
    probe_features(d_ps, n_ps, reach),
    probe_features(d_bs, n_bs, reach),
  ]
  if pad_corners:
    d_pc, _ = box_sdf(
      pad_pts.unflatten(1, (2, 14))[:, :, :8],
      box_pos[:, None, None],
      box_quat[:, None, None],
      half_size[:, None, None],
    )
    feats.append((d_pc.flatten(1) / reach).clamp(-1.0, 1.0))
  return torch.cat(feats, dim=-1)
