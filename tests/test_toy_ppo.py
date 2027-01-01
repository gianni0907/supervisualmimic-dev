import math

import pytest
import torch

from supervisualmimic.toy.ppo import (
  broad_face_alignment,
  pad_squeeze,
  ramp,
  squeeze_penalty,
  touched_normals,
)
from supervisualmimic.toy.train import ToyProbe

XI = torch.tensor([[0.2, 0.2, 0.2, 1.0, 0.5, 0.981]])
"""Box sides, mass, floor friction, pad friction: minimum squeeze 5 N."""


def grasp(yaw: float, reach: float) -> tuple[torch.Tensor, torch.Tensor]:
  """Pad joints and touched normals of two pads at the box's y faces."""
  y = 0.1 + reach
  joint_pos = torch.tensor([[0.0, -y, 0.2, yaw, 0.0, y, 0.2, yaw]])
  box = torch.tensor([[0.0, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0]])
  return joint_pos, touched_normals(ToyProbe("cpu", False)(box, joint_pos, XI))


@pytest.mark.parametrize(
  ("yaw", "reach", "aligned"), [(math.pi / 2, 0.0095, 1.0), (0.0, 0.0295, 0.0)]
)
def test_squeeze_is_the_same_for_flat_and_thin_edge_grips(yaw, reach, aligned):
  joint_pos, normals = grasp(yaw, reach)
  forces = [3.0, 20.0, 5.0, -3.0, -20.0, 5.0, 0.0, 0.0, 0.0]
  contact = torch.tensor([[1.0, 1.0, 0.0, *forces], [1.0, 1.0, 1.0, *forces]])
  squeeze, ratio, held = pad_squeeze(normals.repeat(2, 1, 1), contact, XI.repeat(2, 1))
  torch.testing.assert_close(squeeze, torch.full((2,), 20.0))
  torch.testing.assert_close(ratio, torch.full((2,), 4.0))
  assert held.tolist() == [True, False]
  alignment = broad_face_alignment(joint_pos, normals)
  torch.testing.assert_close(alignment, torch.full((1, 2), aligned), atol=1e-5, rtol=0)


def test_squeeze_penalty_counts_only_the_excess_while_both_pads_touch():
  squeeze = torch.tensor([9.0, 70.0, 70.0])
  contact = torch.zeros(3, 12)
  contact[:, :2] = torch.tensor([[1.0, 1.0], [1.0, 1.0], [1.0, 0.0]])
  penalty = squeeze_penalty(squeeze, contact, XI.repeat(3, 1), margin=2.0)
  torch.testing.assert_close(penalty, torch.tensor([0.0, 1.0, 0.0]))


def test_ramp_is_zero_before_its_start_and_one_after_its_end():
  assert [ramp(it, 500, 1500) for it in (0, 500, 1000, 1500, 4000)] == [0, 0, 0.5, 1, 1]
