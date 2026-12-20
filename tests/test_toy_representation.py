import math

import torch

from supervisualmimic.toy.representation import ToyBoxRepresentation
from supervisualmimic.utils.helpers import quat_to_rot6d

DT = 0.02


def _random_state(n: int) -> torch.Tensor:
  gen = torch.Generator().manual_seed(0)
  state = torch.randn(n, 37, generator=gen)
  state[:, 3:7] /= state[:, 3:7].norm(dim=-1, keepdim=True)
  return state


def _rep() -> ToyBoxRepresentation:
  rep = ToyBoxRepresentation()
  rep.dt, rep.substep_coeff = DT, 5 / 8
  return rep


def test_dims_and_round_trip():
  rep, state = _rep(), _random_state(64)
  rep_state = rep.represent(state)
  assert (rep.full_state_dim, rep.rep_state_dim, rep.prediction_dim) == (37, 43, 22)
  assert rep_state.shape == (64, 43)
  back = rep.reconstruct_full_state(rep.extract_aux_state(state), rep_state)
  torch.testing.assert_close(back, state, atol=1e-5, rtol=1e-5)


def test_prediction_keeps_box_pose_consistent():
  rep, state = _rep(), _random_state(64)
  aux = rep.extract_aux_state(state)
  pred = 0.1 * torch.randn(64, 22)
  next_aux, next_rep = rep.apply_prediction(aux, rep.represent(state), pred, DT)
  torch.testing.assert_close(next_rep[:, 26:29], next_aux[:, :3])
  torch.testing.assert_close(next_rep[:, 29:35], quat_to_rot6d(next_aux[:, 3:7]))
  torch.testing.assert_close(next_rep[:, 0], next_aux[:, 2])


def test_free_fall():
  rep = _rep()
  half = math.pi / 8
  state = torch.zeros(1, 37)
  state[0, :7] = torch.tensor([0.1, 0.2, 0.5, math.cos(half), 0.0, math.sin(half), 0.0])
  state[0, 15:18] = torch.tensor([0.3, 0.0, 0.0])
  aux, rep_state = rep.extract_aux_state(state), rep.represent(state)
  # Gravity increment, in the current box frame (rep_state's g_b points down).
  pred = torch.cat([9.81 * DT * rep_state[:, 1:4], torch.zeros(1, 19)], dim=-1)
  next_aux, next_rep = rep.apply_prediction(aux, rep_state, pred, DT)
  next_full = rep.reconstruct_full_state(next_aux, next_rep)
  expected_vel = torch.tensor([[0.3, 0.0, -9.81 * DT]])
  expected_pos = state[:, :3] + DT * torch.tensor([[0.3, 0.0, -9.81 * DT * 5 / 8]])
  torch.testing.assert_close(next_full[:, 15:18], expected_vel, atol=1e-6, rtol=0)
  torch.testing.assert_close(next_full[:, :3], expected_pos, atol=1e-6, rtol=0)
  torch.testing.assert_close(next_aux[:, 3:7], aux[:, 3:7])
