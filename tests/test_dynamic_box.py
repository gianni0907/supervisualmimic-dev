import math

import mujoco
import numpy as np
import torch
from mjlab.utils.lab_api.math import matrix_from_quat

from supervisualmimic.terrain.dynamic_box import (
  box_points,
  box_sdf,
  pad_box_distance,
  toy_probes,
  yaw_quat,
)

_PROBE_RADIUS = 1e-3
_XML = f"""
<mujoco>
  <worldbody>
    <body name="box" mocap="true"><geom name="box" type="box" size="1 1 1"/></body>
    <body name="probe" mocap="true">
      <geom name="probe" type="sphere" size="{_PROBE_RADIUS}"/>
    </body>
  </worldbody>
</mujoco>
"""
_TABLE = torch.tensor([0.55, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0, 0.6, 0.6, 0.4])
_PAD_HALF = (0.01, 0.03, 0.03)
_PAD_HALF_T = torch.tensor(_PAD_HALF)
_PAD_XML = f"""
<mujoco>
  <worldbody>
    <body name="box" mocap="true"><geom name="box" type="box" size="1 1 1"/></body>
    <body name="pad" mocap="true"><geom name="pad" type="box" size="{" ".join(map(str, _PAD_HALF))}"/></body>
  </worldbody>
</mujoco>
"""


def _random_boxes(n: int, gen: torch.Generator) -> tuple[torch.Tensor, ...]:
  pos = torch.rand(n, 3, generator=gen, dtype=torch.float64) - 0.5
  quat = torch.randn(n, 4, generator=gen, dtype=torch.float64)
  quat = quat / quat.norm(dim=-1, keepdim=True)
  half = 0.05 + 0.1 * torch.rand(n, 3, generator=gen, dtype=torch.float64)
  points = pos + 0.4 * (torch.rand(n, 3, generator=gen, dtype=torch.float64) - 0.5)
  return points, pos, quat, half


def test_box_sdf_matches_mujoco():
  gen = torch.Generator().manual_seed(0)
  points, pos, quat, half = _random_boxes(10_000, gen)
  dist, normal = box_sdf(points, pos, quat, half)
  model = mujoco.MjModel.from_xml_string(_XML)
  data = mujoco.MjData(model)
  fromto = np.zeros(6)
  dist_mj = np.zeros(len(points))
  normal_mj = np.zeros((len(points), 3))
  for i in range(len(points)):
    model.geom_size[0] = half[i].numpy()
    data.mocap_pos[0], data.mocap_quat[0] = pos[i].numpy(), quat[i].numpy()
    data.mocap_pos[1] = points[i].numpy()
    mujoco.mj_kinematics(model, data)
    dist_mj[i] = mujoco.mj_geomDistance(model, data, 0, 1, 10.0, fromto) + _PROBE_RADIUS
    normal_mj[i] = np.sign(dist_mj[i]) * (fromto[3:] - fromto[:3])
  assert np.abs(dist.numpy() - dist_mj).max() < 1e-3
  outside = dist_mj > 1e-3
  normal_mj /= np.linalg.norm(normal_mj, axis=-1, keepdims=True).clip(1e-12)
  cos = (normal.numpy() * normal_mj)[outside].sum(-1)
  assert np.degrees(np.arccos(cos.clip(-1, 1))).max() < 1.0


def test_box_sdf_gradient_matches_finite_differences():
  gen = torch.Generator().manual_seed(1)
  points, pos, quat, half = _random_boxes(2_000, gen)
  local = torch.einsum("...ji,...j->...i", matrix_from_quat(quat), points - pos)
  q = local.abs() - half
  top2 = q.topk(2, dim=-1).values
  smooth = (q.abs() > 1e-2).all(-1) & (
    (q.max(-1).values > 0) | (top2[:, 0] - top2[:, 1] > 1e-2)
  )
  args = [t[smooth][:50].clone().requires_grad_() for t in (points, pos, quat, half)]
  assert torch.autograd.gradcheck(
    lambda *a: box_sdf(*a)[0], args, eps=1e-6, atol=1e-6, rtol=1e-3
  )


def _pad_distance(pad_pos, pad_yaw, box_pos, box_quat, half):
  n = pad_pos.shape[0]
  pad_half = pad_pos.new_tensor(_PAD_HALF).expand(n, 1, 3)
  return pad_box_distance(
    pad_pos[:, None], yaw_quat(pad_yaw)[:, None], pad_half, box_pos, box_quat, half
  )


def test_pad_touching_face():
  box = (
    torch.zeros(2, 3),
    torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2),
    torch.full((2, 3), 0.1),
  )
  # Thin side facing the box (yaw 0), then turned 90 deg (3 cm half width along x).
  pads = torch.tensor([[0.12, 0.0, 0.0], [0.14, 0.0, 0.0]])
  dist, normal, point = _pad_distance(pads, torch.tensor([0.0, math.pi / 2]), *box)
  torch.testing.assert_close(dist[:, 0], torch.tensor([0.01, 0.01]), atol=1e-6, rtol=0)
  torch.testing.assert_close(normal[:, 0], torch.tensor([[1.0, 0.0, 0.0]] * 2))
  torch.testing.assert_close(point[:, 0, 0], torch.tensor([0.1, 0.1]))


def test_pad_box_distance_matches_mujoco():
  gen = torch.Generator().manual_seed(2)
  n = 3000
  _, pos, quat, half = _random_boxes(n, gen)
  direction = torch.randn(n, 3, generator=gen, dtype=torch.float64)
  direction /= direction.norm(dim=-1, keepdim=True)
  pad_pos = pos + direction * (half.norm(dim=-1, keepdim=True) * 0.9 + 0.05)
  pad_yaw = math.pi * (2 * torch.rand(n, generator=gen, dtype=torch.float64) - 1)
  dist, _, _ = _pad_distance(pad_pos, pad_yaw, pos, quat, half)
  model = mujoco.MjModel.from_xml_string(_PAD_XML)
  data = mujoco.MjData(model)
  fromto = np.zeros(6)
  dist_mj = np.zeros(n)
  for i in range(n):
    model.geom_size[0] = half[i].numpy()
    data.mocap_pos[0], data.mocap_quat[0] = pos[i].numpy(), quat[i].numpy()
    data.mocap_pos[1], data.mocap_quat[1] = (
      pad_pos[i].numpy(),
      yaw_quat(pad_yaw[i]).numpy(),
    )
    mujoco.mj_kinematics(model, data)
    dist_mj[i] = mujoco.mj_geomDistance(model, data, 0, 1, 10.0, fromto)
  err = dist[:, 0].numpy() - dist_mj
  near = (dist_mj > 0) & (dist_mj < 0.05)
  assert near.sum() > 300
  # Point sampling can only overestimate a positive gap.
  assert err[near].min() > -1e-6
  assert np.quantile(err[near], 0.9) < 0.01


def _bottom_clearance(box_pos: torch.Tensor, box_quat: torch.Tensor) -> torch.Tensor:
  pads = torch.tensor([[[-0.5, -0.5, 0.5], [-0.5, 0.5, 0.5]]])
  feats = toy_probes(
    pads,
    torch.zeros(1, 2),
    _PAD_HALF_T,
    box_pos,
    box_quat,
    torch.full((1, 3), 0.1),
    _TABLE,
  )
  return feats[0, 16 : 16 + 14] * 0.25


def test_box_resting_flat():
  clearance = _bottom_clearance(
    torch.tensor([[-0.3, 0.0, 0.1]]), torch.tensor([[1.0, 0.0, 0.0, 0.0]])
  )
  bottom = [0, 2, 4, 6, 13]
  torch.testing.assert_close(clearance[bottom], torch.zeros(5), atol=1e-6, rtol=0)
  assert (clearance[[1, 3, 5, 7, 12]] > 0.19).all()


def test_box_tilted_on_edge():
  half_angle = math.pi / 8
  quat = torch.tensor([[math.cos(half_angle), math.sin(half_angle), 0.0, 0.0]])
  clearance = _bottom_clearance(torch.tensor([[-0.3, 0.0, 0.1 * math.sqrt(2)]]), quat)
  # Rotating 45 deg about x puts the y=-half, z=-half edge on the floor.
  torch.testing.assert_close(clearance[[0, 4]], torch.zeros(2), atol=1e-6, rtol=0)
  assert (clearance[[1, 2, 3, 5, 6, 7]] > 0.05).all()


def test_box_points_and_probe_shape():
  points = box_points(
    torch.zeros(3, 3), torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 3), torch.ones(3, 3)
  )
  assert points.shape == (3, 14, 3)
  feats = toy_probes(
    torch.zeros(3, 2, 3),
    torch.zeros(3, 2),
    _PAD_HALF_T,
    torch.zeros(3, 3),
    torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 3),
    torch.full((3, 3), 0.1),
    _TABLE,
  )
  assert feats.shape == (3, 88)


def test_pad_corner_distances_flush_and_yawed():
  def corners(yaw: float) -> torch.Tensor:
    feats = toy_probes(
      torch.tensor([[[0.11, 0.0, 0.2], [-0.5, 0.0, 0.2]]]),
      torch.tensor([[yaw, 0.0]]),
      _PAD_HALF_T,
      torch.tensor([[0.0, 0.0, 0.2]]),
      torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
      torch.full((1, 3), 0.1),
      _TABLE,
    )
    return 0.25 * feats[0, 72:80]

  flush = corners(0.0).sort().values
  torch.testing.assert_close(flush[:4], torch.zeros(4), atol=1e-6, rtol=0)
  torch.testing.assert_close(flush[4:], torch.full((4,), 0.02), atol=1e-6, rtol=0)
  yawed = corners(0.3)
  assert yawed.min() < -0.005 and yawed.max() > 0.025
