import torch

from supervisualmimic.toy.impulse import ImpulseDynamics, contact_geometry
from supervisualmimic.toy.representation import ToyBoxRepresentation
from supervisualmimic.toy.train import TABLE, XI_HIGH, XI_LOW, ToyProbe

DT = 0.02


def _setup():
  rep = ToyBoxRepresentation()
  rep.dt, rep.substep_coeff = DT, 5 / 8
  probe = ToyProbe("cpu")
  dyn = ImpulseDynamics(
    rep,
    8,
    6,
    torch.ones(8),
    torch.zeros(8),
    (64,),
    probe.dim,
    torch.tensor(XI_LOW),
    torch.tensor(XI_HIGH),
    torch.tensor(TABLE),
  )
  return rep, probe, dyn


def _state(box_z: float, pad1_x: float) -> tuple[torch.Tensor, torch.Tensor]:
  state = torch.zeros(1, 37)
  state[0, :7] = torch.tensor([-0.1, 0.0, box_z, 1.0, 0.0, 0.0, 0.0])
  state[0, 7:15] = torch.tensor([pad1_x, 0.0, 0.1, 0.0, -0.4, 0.3, 0.4, 0.0])
  xi = torch.tensor([[0.2, 0.2, 0.2, 1.0, 0.7, 0.9]])
  return state, xi


def _step(rep, probe, dyn, state, xi):
  lo, hi = torch.tensor(XI_LOW), torch.tensor(XI_HIGH)
  aux, rs = rep.extract_aux_state(state), rep.represent(state)
  feat = probe(aux, rep.joint_pos(rs), xi)
  ctx = 2 * (xi - lo) / (hi - lo) - 1
  return dyn.forward_full(rs, torch.zeros(1, 8), aux, ctx, feat)


def test_free_fall_away_from_contacts():
  rep, probe, dyn = _setup()
  state, xi = _state(box_z=0.5, pad1_x=0.3)
  next_aux, next_rep, prob, _ = _step(rep, probe, dyn, state, xi)
  assert prob.max() < 1e-3
  full = rep.reconstruct_full_state(next_aux, next_rep)
  torch.testing.assert_close(full[0, 17], torch.tensor(-9.81 * DT), atol=1e-5, rtol=0)


def test_floor_pushes_box_up_and_pad_pushes_it_away():
  rep, probe, dyn = _setup()
  # Box resting on the floor, pad 1 touching its +x face.
  state, xi = _state(box_z=0.1, pad1_x=-0.1 + 0.1 + 0.01)
  next_aux, next_rep, prob, force = _step(rep, probe, dyn, state, xi)
  assert prob[0, 0] > 0.3 and prob[0, 2:].max() > 0.3
  assert force[0, 2:, 2].sum() > 0.0
  assert force[0, 0, 0] < 0.0
  full = rep.reconstruct_full_state(next_aux, next_rep)
  assert full[0, 17] > -9.81 * DT


def test_pad_moment_turns_box():
  rep, probe, dyn = _setup()
  state, xi = _state(box_z=0.1, pad1_x=-0.1 + 0.1 + 0.01)
  yaw_rate = []
  for bias in (0.0, 5.0):
    with torch.no_grad():
      dyn.mlp[-1].bias[dyn.prediction_dim + 7] = bias  # pad 1, moment about its z axis
    next_aux, next_rep, _, _ = _step(rep, probe, dyn, state, xi)
    yaw_rate.append(rep.reconstruct_full_state(next_aux, next_rep)[0, 20])
  assert yaw_rate[1] > yaw_rate[0] + 0.1


def test_detach_torque_only_cuts_the_gradient_in_eval_mode():
  rep, probe, dyn = _setup()
  torch.nn.init.normal_(dyn.mlp[-1].weight, std=0.1)
  state, xi = _state(box_z=0.1, pad1_x=-0.1 + 0.1 + 0.01)

  def run(detach: bool, training: bool):
    dyn.detach_torque = detach
    dyn.train(training)
    _, next_rep, _, _ = _step(rep, probe, dyn, state, xi)
    spin = next_rep[0, 7:10].sum()
    contact_bias = torch.autograd.grad(spin, dyn.mlp[-1].bias)[0]
    return next_rep.detach(), contact_bias[dyn.prediction_dim :]

  for training in (True, False):
    full, cut = run(False, training), run(True, training)
    assert torch.equal(full[0], cut[0])
    assert full[1].abs().max() > 0
    if training:
      assert torch.equal(full[1], cut[1])
    else:
      assert cut[1].abs().max() == 0


def test_recompute_keeps_predictions_and_gradients():
  rep, probe, dyn = _setup()
  torch.nn.init.normal_(dyn.mlp[-1].weight, std=0.1)
  dyn.eval()
  state, xi = _state(box_z=0.1, pad1_x=-0.1 + 0.1 + 0.01)
  results = []
  for recompute in (False, True):
    dyn.recompute = recompute
    leaf = state.clone().requires_grad_(True)
    _, next_rep, _, _ = _step(rep, probe, dyn, leaf, xi)
    results.append((next_rep.detach(), torch.autograd.grad(next_rep.sum(), leaf)[0]))
  assert results[0][1].abs().max() > 0
  torch.testing.assert_close(results[0], results[1])


def test_spread_contact_point_follows_the_pressing_side():
  _, _, dyn = _setup()
  grid = torch.cartesian_prod(
    torch.tensor([-1.0, 1.0]), torch.linspace(-1, 1, 5), torch.linspace(-1, 1, 5)
  )
  grid = grid * dyn.pad_half
  state, xi = _state(box_z=0.1, pad1_x=0.01)

  def point(yaw: float, pad_y: float = 0.0) -> torch.Tensor:
    s = state.clone()
    s[0, 8], s[0, 10] = pad_y, yaw
    return contact_geometry(s[:, :7], s[:, 7:15], xi, dyn.pad_half, dyn.table, grid)[2][
      0, 0
    ]

  # Flat: the pad center on the box's +x face. Tilted: near the pressing edge.
  torch.testing.assert_close(point(0.0), torch.tensor([0.0, 0.0, 0.1]))
  assert point(0.1)[1] > 0.025 and point(-0.1)[1] < -0.025
  # Half off the box (edge at y = 0.1): only the part on the box counts.
  assert 0.08 < point(0.0, pad_y=0.1)[1] < 0.1
