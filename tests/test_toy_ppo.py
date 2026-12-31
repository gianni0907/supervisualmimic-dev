import math

import torch

from supervisualmimic.toy.ppo import pad_squeeze, squeeze_penalty


def test_pad_squeeze_reads_the_normal_force_and_its_minimum():
  yaw = math.pi / 2
  joint_pos = torch.tensor([[0.0, -0.1, 0.2, yaw, 0.0, 0.1, 0.2, yaw]]).repeat(2, 1)
  forces = [3.0, 20.0, 5.0, -3.0, -20.0, 5.0, 0.0, 0.0, 0.0]
  contact = torch.tensor([[1.0, 1.0, 0.0, *forces], [1.0, 1.0, 1.0, *forces]])
  xi = torch.tensor([[0.2, 0.2, 0.2, 1.0, 0.5, 0.981]]).repeat(2, 1)
  squeeze, ratio, held = pad_squeeze(joint_pos, contact, xi)
  torch.testing.assert_close(squeeze, torch.full((2,), 20.0))
  torch.testing.assert_close(ratio, torch.full((2,), 4.0))
  assert held.tolist() == [True, False]


def test_squeeze_penalty_counts_only_the_excess_while_both_pads_touch():
  squeeze = torch.tensor([9.0, 70.0, 70.0])
  contact = torch.zeros(3, 12)
  contact[:, :2] = torch.tensor([[1.0, 1.0], [1.0, 1.0], [1.0, 0.0]])
  xi = torch.tensor([[0.2, 0.2, 0.2, 1.0, 0.5, 0.981]]).repeat(3, 1)
  penalty = squeeze_penalty(squeeze, contact, xi, margin=2.0)
  torch.testing.assert_close(penalty, torch.tensor([0.0, 1.0, 0.0]))
