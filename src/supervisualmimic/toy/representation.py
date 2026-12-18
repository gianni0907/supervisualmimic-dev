"""World-model state representation of the two-sphere toy."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from supervisualmimic.representations import (
  GenCoordRepresentation,
  StateRepresentation,
)
from supervisualmimic.utils.helpers import quat_to_rot6d

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

  from supervisualmimic.sim_context import SimContext

NUM_JOINTS = 6


class ToyBoxRepresentation(GenCoordRepresentation):
  """Gencoord with the box as root and the six sphere slide joints as joints.

  Full state: [box_pos(3), box_quat(4), sphere_pos(6), box_lin_vel(3),
  box_ang_vel(3), sphere_vel(6)], world frame (25).
  Rep state:  [z(1), g_b(3), v_b(3), w_b(3), sphere_pos(6), sphere_vel(6),
  box_pos(3), box_rot6d(6)] (31): the gencoord state plus the box world pose.
  Prediction: [Δv_b(3), Δw_b(3), Δsphere_vel(6)] (12), as gencoord.
  """

  def __init__(self, device: torch.device | str = "cpu"):
    super().__init__(NUM_JOINTS, torch.zeros(NUM_JOINTS, device=device))
    self._base_dim = self.rep_state_dim
    self.rep_state_dim += 9

  def bind(self, env: ManagerBasedRlEnv, sim_context: SimContext) -> None:
    StateRepresentation.bind(self, env, sim_context)

  def _with_pose(self, base: torch.Tensor, aux_state: torch.Tensor) -> torch.Tensor:
    return torch.cat(
      [base, aux_state[..., :3], quat_to_rot6d(aux_state[..., 3:7])], dim=-1
    )

  def represent(self, full_state: torch.Tensor) -> torch.Tensor:
    return self._with_pose(super().represent(full_state), full_state[..., :7])

  def apply_prediction(
    self,
    aux_state: torch.Tensor,
    curr_rep_state: torch.Tensor,
    prediction: torch.Tensor,
    dt: float,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    next_aux, next_base = super().apply_prediction(
      aux_state, curr_rep_state[..., : self._base_dim], prediction, dt
    )
    return next_aux, self._with_pose(next_base, next_aux)

  def reconstruct_full_state(
    self, aux_state: torch.Tensor, rep_state: torch.Tensor
  ) -> torch.Tensor:
    return super().reconstruct_full_state(aux_state, rep_state[..., : self._base_dim])

  def loss_blocks(
    self, rep_state: torch.Tensor, aux_state: torch.Tensor
  ) -> dict[str, torch.Tensor]:
    return super().loss_blocks(rep_state[..., : self._base_dim], aux_state)

  def joint_state(self, rep_state: torch.Tensor) -> torch.Tensor:
    return super().joint_state(rep_state[..., : self._base_dim])

  def joint_pos(self, rep_state: torch.Tensor) -> torch.Tensor:
    return super().joint_pos(rep_state[..., : self._base_dim])

  def compute_wm_obs(
    self,
    rep_state: torch.Tensor,
    aux_state: torch.Tensor,
    joint_state: torch.Tensor,
    sim_ctx: torch.Tensor,
  ) -> torch.Tensor:
    """Sphere positions and velocities, as the toy's actor observation."""
    return joint_state

  def proprio_term_widths(self, num_actions: int) -> list[int]:
    return [NUM_JOINTS, NUM_JOINTS, num_actions]

  def proprio_noise_bounds(
    self, num_actions: int, device: torch.device | str
  ) -> torch.Tensor:
    # ponytail: toy sensors are noise-free; add bounds when the toy obs get noise.
    return torch.zeros(sum(self.proprio_term_widths(num_actions)), device=device)
