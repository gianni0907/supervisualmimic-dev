"""Kyon's pelvis and arms: ``assets/kyon_upper.xml`` (kyon.xml without legs, meshes,
sensors and free joint) with the arm actuators of block 2's Isaac Lab training env."""

from __future__ import annotations

from pathlib import Path

import mujoco
from mjlab.actuator import IdealPdActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

ASSETS = Path(__file__).parent / "assets"

ARM_LINKS = (
  "shoulder_yaw",
  "shoulder_pitch",
  "elbow_pitch",
  "wrist_pitch",
  "wrist_yaw",
)
ARM_JOINTS = tuple(f"{link}_{arm}" for arm in (1, 2) for link in ARM_LINKS)
"""Block 2's joint order: arm 1, then arm 2."""
HAND_BODIES = ("wrist_yaw_1_link", "wrist_yaw_2_link")
"""Block 2's hand frames."""
DEFAULT_ARM_POS = {
  "shoulder_yaw_1": 0.0,
  "shoulder_pitch_1": 1.0,
  "elbow_pitch_1": 2.1,
  "wrist_pitch_1": 0.7,
  "wrist_yaw_1": 0.0,
  "shoulder_yaw_2": 0.0,
  "shoulder_pitch_2": -1.0,
  "elbow_pitch_2": -2.1,
  "wrist_pitch_2": -0.7,
  "wrist_yaw_2": 0.0,
}
NOMINAL_POSTURE = (0.0, 0.0, 0.562)
"""Block 1's nominal posture command: roll, pitch (rad), pelvis height (m)."""
VELOCITY_LIMIT = {
  "shoulder_pitch": 3.8,
  "shoulder_yaw": 4.6,
  "elbow_pitch": 4.6,
  "wrist": 14.0,
}
"""Actuator velocity limits (rad/s) of the Isaac Lab env, used by block 2's action rate limit."""
DELAY = (2, 14)
"""Command delay range (physics steps) of the Isaac Lab actuators."""


def _spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(ASSETS / "kyon_upper.xml"))


def _group(names: tuple[str, ...], kp, kd, effort, armature, friction, viscous):
  return IdealPdActuatorCfg(
    target_names_expr=names,
    stiffness=kp,
    damping=kd,
    effort_limit=effort,
    armature=armature,
    frictionloss=friction,
    viscous_damping=viscous,
    delay_min_lag=DELAY[0],
    delay_max_lag=DELAY[1],
  )


def kyon_upper_cfg() -> EntityCfg:
  """Fixed-base entity (mjlab wraps the pelvis in a mocap body) with the four arm
  actuator groups of block 2's training env (motors B, C, D)."""
  return EntityCfg(
    spec_fn=_spec,
    init_state=EntityCfg.InitialStateCfg(
      pos=(0.0, 0.0, NOMINAL_POSTURE[2]), joint_pos=DEFAULT_ARM_POS
    ),
    articulation=EntityArticulationInfoCfg(
      actuators=(
        _group(("shoulder_pitch_.*",), 300.0, 10.0, 146.0, 0.472, 2.75, 5.1),
        _group(
          ("shoulder_yaw_.*", "elbow_pitch_.*"), 100.0, 5.0, 122.0, 0.382, 3.2, 6.75
        ),
        _group(("wrist_.*",), 100.0, 5.0, 25.0, 0.078, 1.0, 0.7),
      )
    ),
  )
