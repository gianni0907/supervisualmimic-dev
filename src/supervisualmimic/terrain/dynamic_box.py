"""Geometry of a free box that can take any orientation, and the probe features
of the two-sphere toy (spheres and box against each other and the static scene).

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


def toy_probes(
  sphere_pos: torch.Tensor,
  sphere_radius: float,
  box_pos: torch.Tensor,
  box_quat: torch.Tensor,
  half_size: torch.Tensor,
  table: torch.Tensor,
  reach: float = 0.25,
) -> torch.Tensor:
  """Probe features (B, 72) of the toy: spheres vs box (8), spheres vs scene (8),
  box corners and face centers vs scene (56). ``sphere_pos`` (B, 2, 3), box pose
  (B, 3), (B, 4), ``half_size`` (B, 3), ``table`` (B, 10) or (10,). Normals stay
  in the world frame."""
  # ponytail: world frame = fixed workspace frame; rotate normals here for the T3 frame.
  num = sphere_pos.shape[0]
  table = table.expand(num, -1)
  d_sb, n_sb = box_sdf(
    sphere_pos, box_pos[:, None], box_quat[:, None], half_size[:, None]
  )
  d_ss, n_ss = signed_distance(sphere_pos, table[:, None].expand(-1, 2, -1))
  corners = box_points(box_pos, box_quat, half_size)
  d_bs, n_bs = signed_distance(corners, table[:, None].expand(-1, 14, -1))
  return torch.cat(
    [
      probe_features(d_sb - sphere_radius, n_sb, reach),
      probe_features(d_ss - sphere_radius, n_ss, reach),
      probe_features(d_bs, n_bs, reach),
    ],
    dim=-1,
  )
