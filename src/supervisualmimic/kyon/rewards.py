"""Box lift reward: the Isaac Lab pit task's (``pit_object/mdp/rewards.py``,
``PitObjectRewardsCfg``) without its placing terms (on the rim, arms homing). The goal
is the box's start position raised by the episode's lift.

Threshold tests of the pit task are sigmoids here, so gradients reach block 3 through
the imagined rollouts; untimed terms run every step, timed ones before or inside the
final GOAL_WINDOW_S (1/T inside: they integrate to their weight at most).
"""

from __future__ import annotations

import torch
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

from supervisualmimic.kyon.representation import COMMAND, TIME, hands, task_frame

GOAL_WINDOW_S = 3.0
AT_GOAL = 0.025
"""Box center within this of the goal counts as at the goal (m); also episode success
on the height."""
WEIGHTS = {
  "move_to_object": 0.5,
  "hands_to_object": 0.5,
  "object_goal": 30.0,
  "object_move_to_goal": 1.5,
  "termination": -100.0,
  "action_rate_vel": -0.02,
  "action_rate_posture": -0.02,
  "action_rate_waypoint": -0.01,
}
MAX_STEP_REWARD = 0.5 + 0.5 + 30.0 / GOAL_WINDOW_S + 1.5
"""Largest reward per second."""


def _above(x: torch.Tensor, threshold: float, width: float) -> torch.Tensor:
  return torch.sigmoid((x - threshold) / width)


def _below(x: torch.Tensor, threshold: float, width: float) -> torch.Tensor:
  return torch.sigmoid((threshold - x) / width)


def _speed_band(speed: torch.Tensor) -> torch.Tensor:
  return _above(speed, 0.2, 0.02) * _below(speed, 0.8, 0.02)


def goal_in_task(aux: torch.Tensor, goal_w: torch.Tensor) -> torch.Tensor:
  """Goal position (B, 3) in the task frame."""
  origin, yaw = task_frame(aux)
  return quat_apply_inverse(yaw, goal_w - origin)


def lift_reward_terms(
  aux: torch.Tensor,
  box_vel_b: torch.Tensor,
  goal_w: torch.Tensor,
  xi: torch.Tensor,
  action: torch.Tensor,
  last_action: torch.Tensor,
  terminated: torch.Tensor,
  episode_s: float,
) -> dict[str, torch.Tensor]:
  """Weighted reward terms per second (B,). ``box_vel_b``: box linear velocity in its
  frame (the rep state's v_b); ``terminated``: termination probability (B,)."""
  origin, yaw = task_frame(aux)
  box = aux[:, :3]
  box_t = quat_apply_inverse(yaw, box - origin)
  left = episode_s - aux[:, TIME.start]
  before = (left > GOAL_WINDOW_S).float()
  final = (left <= GOAL_WINDOW_S).float() / GOAL_WINDOW_S

  # Base faces the box and stands 0.5-0.8 m from it, or walks toward it.
  target = box_t[:, :2]
  dist = target.norm(dim=-1)
  vel = aux[:, COMMAND][:, :2]
  speed = vel.norm(dim=-1)
  cos = (vel * target).sum(-1) / (speed * dist + 1e-6)
  facing = _above(target[:, 0] / (dist + 1e-6), 0.7, 0.05)
  near = _above(dist, 0.5, 0.02) * _below(dist, 0.8, 0.02)
  moving = _above(dist, 0.8, 0.02) * _above(cos, 0.5, 0.05) * _speed_band(speed)
  move_to_object = facing * (near + moving) * before

  # Hands near the box: distance to its center minus half its mean size.
  pos, _, _, _ = hands(aux)
  d_hand = (pos - box[:, None]).norm(dim=-1) - 0.5 * xi[:, None, :3].mean(-1)
  hands_to_object = (1.0 / (1.0 + 4.0 * d_hand.clamp(min=0.0) ** 2)).mean(-1) * before

  # Box at its goal (final window), at it or moving toward it (every step).
  to_goal = goal_w - box
  d_goal = to_goal.norm(dim=-1)
  object_goal = final / (1.0 + 8.0 * d_goal**2)
  v_box = quat_apply(aux[:, 3:7], box_vel_b)
  v = v_box.norm(dim=-1)
  cos_goal = (v_box * to_goal).sum(-1) / (v * d_goal + 1e-6)
  at = _below(d_goal, AT_GOAL, 0.005)
  toward = _above(cos_goal, 0.5, 0.05) * _speed_band(v)
  object_move_to_goal = at + (1.0 - at) * toward

  rate = (action - last_action) ** 2
  raw = {
    "move_to_object": move_to_object,
    "hands_to_object": hands_to_object,
    "object_goal": object_goal,
    "object_move_to_goal": object_move_to_goal,
    "termination": terminated,
    "action_rate_vel": rate[:, :3].sum(-1),
    "action_rate_posture": rate[:, 3:6].sum(-1),
    "action_rate_waypoint": rate[:, 6:].sum(-1),
  }
  return {k: WEIGHTS[k] * v for k, v in raw.items()}
