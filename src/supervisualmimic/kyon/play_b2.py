"""Block 2 on Kyon's arms in the MuJoCo viewer.

Interactive (default): a control window sets each hand's goal (offset from the default
pose and roll/pitch/yaw, pelvis heading frame) and block 1's command (velocity,
posture). A waypoint per hand follows its goal at capped speed; block 2's goal frames
are the waypoint rolled forward at the same caps (as ``play_ee.py`` in Isaac).
Red spheres = goals, green = waypoints. ``--scripted``: a fixed 14 s goal loop instead.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from pathlib import Path

import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import (
  axis_angle_from_quat,
  matrix_from_quat,
  quat_apply,
  quat_conjugate,
  quat_from_angle_axis,
  quat_from_euler_xyz,
  quat_mul,
  yaw_quat,
)

from supervisualmimic.kyon.block2 import GOAL_DT, NUM_GOAL_FRAMES, Block2
from supervisualmimic.kyon.env_cfg import kyon_env_cfg
from supervisualmimic.kyon.robot import NOMINAL_POSTURE

DEFAULT_CHECKPOINT = (
  Path.home()
  / "isaac_ws/supermimic/out/logs"
  / "2026-12-14_01-20-48_pilot_2048_ee_pose_tracking_ee_forces_dr/model_49999.pt"
)
PERIOD = 14.0
HAND_KEYS = ("x", "y", "z", "roll", "pitch", "yaw")
BASE_SLIDERS = (
  ("vx", -0.8, 0.8, 0.0),
  ("vy", -0.5, 0.5, 0.0),
  ("yaw rate", -1.0, 1.0, 0.0),
  ("roll", -0.3, 0.3, NOMINAL_POSTURE[0]),
  ("pitch", -0.3, 0.3, NOMINAL_POSTURE[1]),
  ("height", 0.30, 0.65, NOMINAL_POSTURE[2]),
)
SLIDER_RANGE = {k: (-0.25, 0.25) for k in HAND_KEYS[:3]}
SLIDER_RANGE |= {k: (-0.8, 0.8) for k in HAND_KEYS[3:]}
SLIDER_RANGE |= {name: (lo, hi) for name, lo, hi, _ in BASE_SLIDERS}
HELD_KEYS = {
  "Up": ("vx", 0.4),
  "Down": ("vx", -0.4),
  "Left": ("vy", 0.3),
  "Right": ("vy", -0.3),
  "z": ("yaw rate", 0.6),
  "x": ("yaw rate", -0.6),
}
"""Velocity keys: the command holds while the key is down."""
HAND_KEY_PAIRS = (
  ("1", "2"),
  ("3", "4"),
  ("5", "6"),
  ("7", "8"),
  ("9", "0"),
  ("minus", "equal"),
)
"""Hand goal x, y, z (2 cm steps), roll, pitch, yaw (0.1 rad steps): minus, plus."""
POSTURE_KEYS = (
  ("height", ("h", "y"), 0.02),
  ("pitch", ("j", "u"), 0.05),
  ("roll", ("k", "i"), 0.05),
)
KEY_HELP = (
  "Click this window, then:  arrows: walk (vx, vy)   Z/X: turn\n"
  "1/2 x  3/4 y  5/6 z  7/8 roll  9/0 pitch  -/= yaw  (selected hands)\n"
  "A: select hand 1 / 2 / both   E: home hands   H/Y height  J/U pitch  K/I roll"
)


@dataclass
class PlayB2Cfg:
  checkpoint: Path = DEFAULT_CHECKPOINT
  """Block 2's training checkpoint."""
  scripted: bool = False
  """Fixed goal loop instead of the control window."""
  walk: bool = False
  """With ``--scripted``: also move the pelvis."""
  speed: float = 0.5
  """Waypoint speed cap (m/s)."""
  ang_speed: float = 1.5
  """Waypoint angular speed cap (rad/s)."""
  device: str = "cuda:0"


def follow(wp, wq, gp, gq, t: torch.Tensor, speed: float, ang_speed: float):
  """Waypoint (2, 3/4) moved toward the goal (2, 3/4) for durations t (T,) at the
  speed caps: positions and quaternions (T, 2, 3/4)."""
  d = gp - wp
  dist = d.norm(dim=-1, keepdim=True)
  step = torch.minimum(dist, speed * t[:, None, None])
  pos = wp + step * d / dist.clamp(min=1e-9)
  rel = axis_angle_from_quat(quat_mul(gq, quat_conjugate(wq)))
  angle = rel.norm(dim=-1, keepdim=True)
  turn = torch.minimum(angle, ang_speed * t[:, None, None])
  axis = rel / angle.clamp(min=1e-9)
  dq = quat_from_angle_axis(turn[..., 0], axis.expand_as(pos).contiguous())
  quat = quat_mul(dq, wq.expand(len(t), 2, 4).contiguous())
  return pos, quat


def scripted_goal(t: float, home_p, home_q):
  """Goal of ``--scripted`` at time t: default, +10 cm forward and up, 8 cm apart,
  a vertical circle."""
  t = t % PERIOD
  off = torch.zeros_like(home_p)
  if 2.0 <= t < 5.0:
    off[:, 0] += 0.10
    off[:, 2] += 0.10
  elif 5.0 <= t < 8.0:
    off[:, 1] += torch.tensor([0.08, -0.08], device=off.device)
  elif t >= 8.0:
    phase = 2.0 * math.pi * (t - 8.0) / 3.0
    off[:, 0] += 0.08 * math.sin(phase)
    off[:, 2] += 0.08 * (1.0 - math.cos(phase))
  return home_p + off, home_q


def scripted_base(t: float, walk: bool) -> list[float]:
  t = t % PERIOD
  v = [0.0] * 3 if not walk else ([0.2, 0.0, 0.0] if t < 7.0 else [0.0, 0.0, 0.4])
  return v + list(NOMINAL_POSTURE)


class ControlWindow:
  """Tk sliders in their own thread; ``values`` is read by the policy."""

  def __init__(self) -> None:
    self.values = {f"h{i} {k}": 0.0 for i in (1, 2) for k in HAND_KEYS}
    self.values.update({name: v for name, _, _, v in BASE_SLIDERS})
    threading.Thread(target=self._run, daemon=True).start()

  def _run(self) -> None:
    import tkinter as tk

    root = tk.Tk()
    root.title("block 2 goals and block 1 command")
    scales = {}

    def slider(frame, row, name, lo, hi, init):
      var = tk.DoubleVar(value=init)
      var.trace_add("write", lambda *_: self.values.__setitem__(name, var.get()))
      s = tk.Scale(
        frame,
        label=name,
        from_=lo,
        to=hi,
        resolution=0.005,
        orient="horizontal",
        length=220,
        variable=var,
      )
      s.grid(row=row, column=0)
      scales[name] = (var, init)

    for col, i in enumerate((1, 2)):
      frame = tk.LabelFrame(root, text=f"hand {i} ({'left' if i == 1 else 'right'})")
      frame.grid(row=0, column=col, padx=4, pady=4, sticky="n")
      for row, k in enumerate(HAND_KEYS):
        lim = 0.25 if row < 3 else 0.8
        slider(frame, row, f"h{i} {k}", -lim, lim, 0.0)
    frame = tk.LabelFrame(root, text="block 1 command")
    frame.grid(row=0, column=2, padx=4, pady=4, sticky="n")
    for row, (name, lo, hi, init) in enumerate(BASE_SLIDERS):
      slider(frame, row, name, lo, hi, init)

    def reset(prefixes):
      for name, (var, init) in scales.items():
        if name.startswith(prefixes):
          var.set(init)

    tk.Button(root, text="Home hands", command=lambda: reset(("h1", "h2"))).grid(
      row=1, column=0
    )
    tk.Button(
      root, text="Stop base", command=lambda: reset(("vx", "vy", "yaw rate"))
    ).grid(row=1, column=2)
    self._bind_keys(tk, root, scales, reset)
    root.mainloop()

  def _bind_keys(self, tk, root, scales, reset) -> None:
    """``play_ee.py``'s layout, active while this window has focus."""
    sel = {"i": 2}
    label = tk.Label(root, text="keys move: both hands")
    label.grid(row=2, column=0, columnspan=3)
    tk.Label(root, justify="left", text=KEY_HELP).grid(row=3, column=0, columnspan=3)

    def add(name, delta):
      var, _ = scales[name]
      lo, hi = SLIDER_RANGE[name[3:] if name.startswith(("h1 ", "h2 ")) else name]
      var.set(min(max(var.get() + delta, lo), hi))

    def nudge(axis, sign):
      for i in (1, 2) if sel["i"] == 2 else (sel["i"] + 1,):
        add(f"h{i} {HAND_KEYS[axis]}", sign * (0.02 if axis < 3 else 0.1))

    def select(_):
      sel["i"] = (sel["i"] + 1) % 3
      label.config(text=f"keys move: {('hand 1', 'hand 2', 'both hands')[sel['i']]}")

    for k in ("Left", "Right", "Up", "Down"):
      root.unbind_class("Scale", f"<{k}>")
    for key, (name, value) in HELD_KEYS.items():
      root.bind(f"<KeyPress-{key}>", lambda _, n=name, v=value: scales[n][0].set(v))
      root.bind(f"<KeyRelease-{key}>", lambda _, n=name: scales[n][0].set(0.0))
    for axis, (minus, plus) in enumerate(HAND_KEY_PAIRS):
      root.bind(f"<KeyPress-{minus}>", lambda _, a=axis: nudge(a, -1.0))
      root.bind(f"<KeyPress-{plus}>", lambda _, a=axis: nudge(a, 1.0))
    for name, (minus, plus), step in POSTURE_KEYS:
      root.bind(f"<KeyPress-{minus}>", lambda _, n=name, s=step: add(n, -s))
      root.bind(f"<KeyPress-{plus}>", lambda _, n=name, s=step: add(n, s))
    root.bind("<KeyPress-a>", select)
    root.bind("<KeyPress-e>", lambda _: reset(("h1", "h2")))
    root.focus_force()

  def goal(self, home_p, home_q):
    p, q = home_p.clone(), home_q.clone()
    for i in (0, 1):
      v = [self.values[f"h{i + 1} {k}"] for k in HAND_KEYS]
      p[i] += torch.tensor(v[:3], device=p.device)
      r = quat_from_euler_xyz(*(torch.tensor(x, device=p.device) for x in v[3:]))
      q[i] = quat_mul(r, q[i])
    return p, q

  def base(self) -> list[float]:
    return [self.values[name] for name, *_ in BASE_SLIDERS]


def main(cfg: PlayB2Cfg) -> None:
  from mjlab.viewer import NativeMujocoViewer

  dev = cfg.device
  env = ManagerBasedRlEnv(kyon_env_cfg(1, episode_length_s=1e6), device=dev)
  obs, _ = env.reset()
  base = env.action_manager.get_term("base")
  b2 = Block2(str(cfg.checkpoint), 1, dev)
  pose = base.pose()[0]
  hands = obs["state"][0, 20:].view(2, 7)
  heading = yaw_quat(pose[3:])[None].expand(2, 4).contiguous()
  home_p = quat_apply(quat_conjugate(heading), hands[:, :3] - pose[:3])
  home_q = quat_mul(quat_conjugate(heading), hands[:, 3:].contiguous())
  panel = None if cfg.scripted else ControlWindow()
  times = GOAL_DT * torch.arange(NUM_GOAL_FRAMES, device=dev)
  state = {"k": 0, "wp": home_p.clone(), "wq": home_q.clone()}
  shown: dict = {}

  def policy(obs: dict) -> torch.Tensor:
    t = state["k"] * env.step_dt
    if panel is None:
      gp, gq = scripted_goal(t, home_p, home_q)
      cmd = scripted_base(t, cfg.walk)
    else:
      gp, gq = panel.goal(home_p, home_q)
      cmd = panel.base()
    dt = torch.tensor([env.step_dt], device=dev)
    wp, wq = follow(state["wp"], state["wq"], gp, gq, dt, cfg.speed, cfg.ang_speed)
    state["wp"], state["wq"] = wp[0], wq[0]
    fp, fq = follow(state["wp"], state["wq"], gp, gq, times, cfg.speed, cfg.ang_speed)
    goal = torch.cat([fp.flatten(), matrix_from_quat(fq)[..., :2].flatten()])[None]
    pose = base.pose()
    s = obs["state"]
    ang_vel = torch.cat(
      [torch.zeros(1, 2, device=dev), base.velocity_command[:, 2:]], -1
    )
    frame = b2.sensor_frame(
      pose[:, 3:],
      ang_vel,
      s[:, :10],
      s[:, 10:20],
      base.velocity_command,
      base.posture_command,
    )
    action = b2.act(frame, goal)
    yaw = yaw_quat(pose[0, 3:])[None].expand(2, 4).contiguous()
    shown["goal"] = pose[0, :3] + quat_apply(yaw, gp)
    shown["waypoint"] = pose[0, :3] + quat_apply(yaw, state["wp"])
    state["k"] += 1
    return torch.cat([action, torch.tensor([cmd], device=dev)], -1)

  def reset(dones: torch.Tensor | None = None) -> None:
    if dones is None or bool(dones[0]):
      state.update(k=0, wp=home_p.clone(), wq=home_q.clone())
      b2.reset()

  def draw(visualizer) -> None:
    for p in shown.get("goal", []):
      visualizer.add_sphere(p.cpu().numpy(), 0.03, (1.0, 0.2, 0.2, 0.5))
    for p in shown.get("waypoint", []):
      visualizer.add_sphere(p.cpu().numpy(), 0.02, (0.2, 1.0, 0.2, 0.8))

  policy.reset = reset
  env.update_visualizers = draw

  class Viewer(NativeMujocoViewer):
    def setup(self) -> None:
      super().setup()
      assert self.viewer is not None
      self.viewer.opt.geomgroup[3] = 1

  Viewer(env, policy).run()


if __name__ == "__main__":
  main(tyro.cli(PlayB2Cfg))
