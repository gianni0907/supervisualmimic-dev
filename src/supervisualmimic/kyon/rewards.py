"""Box lift reward for training through imagined rollouts (BPTT): every term is
smooth and has a slope far from the goal.

- move_to_object: the Isaac Lab pit task's (``pit_object/mdp/rewards.py``), threshold
  tests as sigmoids: base faces the box and stands 0.5-0.8 m from it or walks to it.
- reach: minus each hand's distance to the box (center minus half its mean size).
- grip: both hands touching the box on side faces (the toy's, from the hand probes).
- goal: minus the box's distance to its goal, and a narrow bonus around it; every step.
- termination, action rates: as the pit task.
"""

from __future__ import annotations

import torch
from mjlab.utils.lab_api.math import quat_apply_inverse

from supervisualmimic.kyon.representation import COMMAND, hands, task_frame

AT_GOAL = 0.025
"""Box center within this of the goal height counts as success (m)."""
WEIGHTS = {
  "move_to_object": 0.5,
  "reach": 1.0,
  "grip": 1.0,
  "goal": 2.0,
  "goal_bonus": 2.0,
  "termination": -100.0,
  "action_rate_vel": -0.02,
  "action_rate_posture": -0.02,
  "action_rate_waypoint": -0.01,
}
MAX_STEP_REWARD = 0.5 + 1.0 + 2.0
"""Largest reward per second."""


def _above(x: torch.Tensor, threshold: float, width: float) -> torch.Tensor:
  return torch.sigmoid((x - threshold) / width)


def _below(x: torch.Tensor, threshold: float, width: float) -> torch.Tensor:
  return torch.sigmoid((threshold - x) / width)


def goal_in_task(aux: torch.Tensor, goal_w: torch.Tensor) -> torch.Tensor:
  """Goal position (B, 3) in the task frame."""
  origin, yaw = task_frame(aux)
  return quat_apply_inverse(yaw, goal_w - origin)


def lift_reward_terms(
  aux: torch.Tensor,
  probes: torch.Tensor,
  goal_w: torch.Tensor,
  xi: torch.Tensor,
  action: torch.Tensor,
  last_action: torch.Tensor,
  terminated: torch.Tensor,
) -> dict[str, torch.Tensor]:
  """Weighted reward terms per second (B,). ``probes``: ``KyonProbe`` features;
  ``terminated``: termination probability (B,)."""
  origin, yaw = task_frame(aux)
  box = aux[:, :3]
  target = quat_apply_inverse(yaw, box - origin)[:, :2]
  dist = target.norm(dim=-1)
  vel = aux[:, COMMAND][:, :2]
  speed = vel.norm(dim=-1)
  cos = (vel * target).sum(-1) / (speed * dist + 1e-6)
  facing = _above(target[:, 0] / (dist + 1e-6), 0.7, 0.05)
  near = _above(dist, 0.5, 0.02) * _below(dist, 0.8, 0.02)
  speed_ok = _above(speed, 0.2, 0.02) * _below(speed, 0.8, 0.02)
  moving = _above(dist, 0.8, 0.02) * _above(cos, 0.5, 0.05) * speed_ok

  pos, _, _, _ = hands(aux)
  d_hand = (pos - box[:, None]).norm(dim=-1) - 0.5 * xi[:, None, :3].mean(-1)

  hand_box = 0.25 * probes[:, 0:2]
  contact = torch.sigmoid((0.005 - hand_box) / 0.005)
  side = torch.sigmoid((0.5 - probes[:, 4:8:3].abs()) / 0.1)
  grip = contact[:, 0] * contact[:, 1] * side[:, 0] * side[:, 1]

  d_goal = (goal_w - box).norm(dim=-1)
  rate = (action - last_action) ** 2
  raw = {
    "move_to_object": facing * (near + moving),
    "reach": -d_hand.clamp(min=0.0).mean(-1),
    "grip": grip,
    "goal": -d_goal,
    "goal_bonus": torch.exp(-((d_goal / AT_GOAL) ** 2)),
    "termination": terminated,
    "action_rate_vel": rate[:, :3].sum(-1),
    "action_rate_posture": rate[:, 3:6].sum(-1),
    "action_rate_waypoint": rate[:, 6:].sum(-1),
  }
  return {k: WEIGHTS[k] * v for k, v in raw.items()}
