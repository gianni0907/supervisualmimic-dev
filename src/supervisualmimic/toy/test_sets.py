"""Collect the toy's held-out test sets (doc §8.2): scripted interactions and random targets.

  uv run python -m supervisualmimic.toy.test_sets --kind scripted
  uv run python -m supervisualmimic.toy.test_sets --kind random --num-envs 512 --steps 1000

Each env records ``steps`` control steps (episodes reset as in training). Saved per step:
state, action, prev_action, xi (raw), done, contact flags, regime label and script id.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import matrix_from_quat

from supervisualmimic.toy.env_cfg import (
  MAX_STEP,
  MAX_YAW_STEP,
  PAD_HALF_SIZE,
  PAD_REACH,
  pad_pose,
  toy_env_cfg,
)
from supervisualmimic.toy.representation import ToyBoxRepresentation
from supervisualmimic.toy.train import ToyProbe

CONTACT_MARGIN = 0.005
"""A surface closer than this counts as touching (m)."""
REST_SPEED = 0.01
TARGET_NOISE = 0.01
TABLE_SPOT = (0.4, 0.0, 0.4)
"""Where the carry script puts the box: on the table's near half, top at z = 0.4."""

SCRIPTS = ("push", "lift_drop", "carry", "shake")
REGIMES = ("free", "pushed", "held", "resting", "falling", "other")


def regime(contact: torch.Tensor, box_speed: torch.Tensor) -> torch.Tensor:
  """Regime label per step from ``contact`` (..., 3): pad 1-box, pad 2-box,
  box-scene. ``other``: one pad holds the box in the air."""
  s1, s2, scene = contact.unbind(-1)
  pads = s1 | s2
  label = torch.full_like(box_speed, REGIMES.index("other"), dtype=torch.uint8)
  label[~pads & scene & (box_speed >= REST_SPEED)] = REGIMES.index("free")
  label[~pads & scene & (box_speed < REST_SPEED)] = REGIMES.index("resting")
  label[pads & scene] = REGIMES.index("pushed")
  label[s1 & s2 & ~scene] = REGIMES.index("held")
  label[~pads & ~scene] = REGIMES.index("falling")
  return label


def _smooth(t: torch.Tensor, start: float, length: float) -> torch.Tensor:
  """0 before ``start``, 1 after ``start + length``, smooth in between."""
  x = ((t - start) / length).clamp(0.0, 1.0)
  return x * x * (3.0 - 2.0 * x)


class ScriptedInteractions:
  """Per env, one script per episode: pad targets from the box pose at the episode
  start and the time since it, plus Gaussian noise. Pads face the squeeze axis."""

  def __init__(self, env: ManagerBasedRlEnv):
    self.env = env
    n, dev = env.num_envs, env.device
    self.script = torch.zeros(n, dtype=torch.long, device=dev)
    self.c0 = torch.zeros(n, 3, device=dev)
    self.u = torch.zeros(n, 3, device=dev)
    """Unit horizontal axis across which the pads squeeze (push: the face normal)."""
    self.w = torch.zeros(n, device=dev)
    """Half width of the box along ``u``."""
    self.half_z = torch.zeros(n, device=dev)
    self.params = torch.zeros(n, 4, device=dev)
    self.s0 = torch.zeros(n, 2, 3, device=dev)
    self.table = torch.tensor(TABLE_SPOT, device=dev)

  def _new_episodes(self, new: torch.Tensor, xi: torch.Tensor) -> None:
    env, k = self.env, int(new.sum())
    if k == 0:
      return
    dev = env.device
    box = env.scene["box"].data
    rot = matrix_from_quat(box.root_link_quat_w[new])
    half = 0.5 * xi[new, :3]
    shorter = half[:, 0] < half[:, 1]
    axis = torch.where(shorter[:, None], rot[:, :, 0], rot[:, :, 1])
    axis[:, 2] = 0.0
    axis = axis / axis.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    sign = torch.where(torch.rand(k, 1, device=dev) < 0.5, 1.0, -1.0)
    self.u[new] = sign * axis
    self.w[new] = torch.where(shorter, half[:, 0], half[:, 1])
    self.half_z[new] = half[:, 2]
    self.c0[new] = box.root_link_pos_w[new]
    self.script[new] = torch.randint(len(SCRIPTS), (k,), device=dev)
    self.params[new] = torch.rand(k, 4, device=dev)

  def __call__(self, xi: torch.Tensor) -> torch.Tensor:
    env = self.env
    pos, yaw = pad_pose(_commanded(env))
    new = env.episode_length_buf == 0
    self.s0[new] = pos[new]
    self._new_episodes(new, xi)
    t = (env.episode_length_buf.float() * env.step_dt)[:, None, None]
    # The grasp follows the box until the squeeze starts.
    tracking = (t[:, 0, 0] < 1.5)[:, None]
    self.c0 = torch.where(tracking, env.scene["box"].data.root_link_pos_w, self.c0)

    p = self.params[:, None]
    c0, u, w = self.c0[:, None], self.u[:, None], self.w[:, None, None]
    side = torch.tensor([1.0, -1.0], device=u.device)[None, :, None]
    up = torch.tensor([0.0, 0.0, 1.0], device=u.device)
    r, clear = PAD_HALF_SIZE[0], PAD_REACH
    script = self.script[:, None, None]

    # Approach over the box: rise, move across, lower to the open grasp, squeeze 1-3 cm.
    depth = 0.01 + 0.02 * p[..., 0:1]
    open_ = c0 + side * (w + r + 0.05) * u
    closed = c0 + side * (w + r - depth) * u
    high = torch.maximum(
      self.s0[..., 2:3], (c0[..., 2] + self.half_z[:, None] + clear + 0.08)[..., None]
    )
    x = self.s0.clone()
    x = _lerp(x, torch.cat([self.s0[..., :2], high], -1), _smooth(t, 0.0, 0.5))
    x = _lerp(x, torch.cat([open_[..., :2], high], -1), _smooth(t, 0.5, 0.5))
    x = _lerp(x, open_, _smooth(t, 1.0, 0.5))
    x = _lerp(x, closed, _smooth(t, 1.5, 0.5))

    # Move the grasp: lift 5-40 cm, then per script.
    move = _smooth(t, 2.0, 1.0) * (0.05 + 0.35 * p[..., 1:2]) * up
    spot = self.table + (self.half_z[:, None, None] + 0.01) * up - c0
    carry = _lerp(move, spot + 0.15 * up, _smooth(t, 3.5, 1.5))
    carry = _lerp(carry, spot, _smooth(t, 5.0, 1.0))
    carry = carry + _smooth(t, 7.0, 0.5) * 0.15 * up
    freq = 0.5 + 1.5 * p[..., 3:4]
    wave = torch.sin(2.0 * math.pi * freq * (t - 3.0)) * (t > 3.0)
    shake = move + 0.05 * wave * u + side * 0.04 * wave * up
    move = torch.where(script == 2, carry, torch.where(script == 3, shake, move))

    # Open: lift_drop after a 1-3 s hold, carry on the table, shake at 7 s.
    open_at = torch.where(
      script == 1, 4.0 + 2.0 * p[..., 2:3], torch.where(script == 2, 6.5, 7.0)
    )
    release = (t > open_at).float() * side * (depth + 0.1) * u
    grasp = x + move + release

    # Push: pad 1 over the box to 10 cm outside a face, then 5-15 cm through it.
    face = c0[:, 0] + (w[:, 0] + r + 0.1) * u[:, 0]
    through = c0[:, 0] + (w[:, 0] + r - 0.05 - 0.1 * p[:, 0, 0:1]) * u[:, 0]
    y = self.s0[:, 0]
    y = _lerp(y, torch.cat([y[:, :2], high[:, 0]], -1), _smooth(t[:, 0], 0.0, 0.5))
    y = _lerp(y, torch.cat([face[:, :2], high[:, 0]], -1), _smooth(t[:, 0], 0.5, 0.5))
    y = _lerp(y, face, _smooth(t[:, 0], 1.0, 0.5))
    y = _lerp(y, through, _smooth(t[:, 0], 1.5, 2.0))
    push = torch.stack([y, c0[:, 0] - (w[:, 0] + r + 0.2) * u[:, 0]], 1)

    targets = torch.where(script == 0, push, grasp)
    targets = targets + TARGET_NOISE * torch.randn_like(targets)
    target_yaw = torch.atan2(self.u[:, 1], self.u[:, 0])[:, None].expand(-1, 2)
    return _pad_action(targets, target_yaw, pos, yaw)


def _lerp(a: torch.Tensor, b: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
  return a + s * (b - a)


def _pad_action(
  target_pos: torch.Tensor,
  target_yaw: torch.Tensor,
  pos: torch.Tensor,
  yaw: torch.Tensor,
) -> torch.Tensor:
  """Actions (N, 8) toward pad targets; yaw turns the short way modulo pi (symmetric pad)."""
  turn = torch.remainder(target_yaw - yaw + math.pi / 2, math.pi) - math.pi / 2
  move = (target_pos - pos) / MAX_STEP
  return torch.cat([move, (turn / MAX_YAW_STEP)[..., None]], -1).clamp(-1, 1).flatten(1)


def _commanded(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Pad position targets (N, 8): joint position plus the action term's offset."""
  return (
    env.scene["robot"].data.joint_pos + env.action_manager.get_term("pads").offset()
  )


class RandomTargets:
  """Smooth random pad targets: Ornstein-Uhlenbeck around the box area, and in yaw."""

  def __init__(self, env: ManagerBasedRlEnv, theta: float = 1.0, sigma: float = 0.3):
    self.env, self.theta, self.sigma = env, theta, sigma
    self.mean = torch.tensor([-0.1, 0.0, 0.2], device=env.device)
    pos, yaw = pad_pose(env.scene["robot"].data.joint_pos)
    self.targets, self.yaw_targets = pos.clone(), yaw.clone()

  def __call__(self, xi: torch.Tensor) -> torch.Tensor:
    env = self.env
    pos, yaw = pad_pose(_commanded(env))
    new = env.episode_length_buf == 0
    self.targets[new], self.yaw_targets[new] = pos[new], yaw[new]
    dt = env.step_dt
    noise = torch.randn_like(self.targets) * self.sigma * math.sqrt(dt)
    self.targets += self.theta * (self.mean - self.targets) * dt + noise
    self.targets[..., 2].clamp_(PAD_HALF_SIZE[2], 0.8)
    self.yaw_targets += 3.0 * self.sigma * math.sqrt(dt) * torch.randn_like(yaw)
    return _pad_action(self.targets, self.yaw_targets, pos, yaw)


def collect(
  kind: str,
  num_envs: int,
  steps: int,
  device: str,
  video: str | None = None,
  seed: int = 0,
) -> dict[str, torch.Tensor]:
  cfg = toy_env_cfg(num_envs, p_squeezed=0.5)
  cfg.seed = seed
  env = ManagerBasedRlEnv(
    cfg,
    device=device,
    render_mode="rgb_array" if video else None,
  )
  frames = []
  rep = ToyBoxRepresentation(device)
  probe = ToyProbe(device)
  obs, _ = env.reset()
  policy = ScriptedInteractions(env) if kind == "scripted" else RandomTargets(env)
  keys = ("state", "action", "prev_action", "xi", "done", "contact", "regime", "script")
  out: dict[str, list[torch.Tensor]] = {k: [] for k in keys}
  with torch.inference_mode():
    for _ in range(steps):
      state, xi = obs["full_state"], obs["sim_context"]
      rep_state = rep.represent(state)
      feats = probe(rep.extract_aux_state(state), rep.joint_pos(rep_state), xi)
      pad_box = 0.25 * feats[:, 0:2]
      box_scene = 0.25 * feats[:, 16:30].min(-1).values
      contact = torch.cat(
        [pad_box < CONTACT_MARGIN, (box_scene < CONTACT_MARGIN)[:, None]], -1
      )
      speed = state[:, 15:18].norm(dim=-1)
      action = policy(xi)
      prev_action = env.action_manager.action.clone()
      script = (
        policy.script.clone()
        if isinstance(policy, ScriptedInteractions)
        else torch.full((num_envs,), -1, device=device)
      )
      obs, _, terminated, truncated, _ = env.step(action)
      if video:
        frames.append(env.render())
      for k, v in zip(
        keys,
        (
          state,
          action,
          prev_action,
          xi,
          terminated | truncated,
          contact,
          regime(contact, speed),
          script,
        ),
        strict=True,
      ):
        out[k].append(v.clone())
  if video:
    import imageio

    imageio.mimsave(video, frames, fps=round(1.0 / env.step_dt))
  env.close()
  return {k: torch.stack(v, 1).cpu() for k, v in out.items()}


def report(data: dict[str, torch.Tensor]) -> dict[str, float]:
  """Share of steps per regime."""
  counts = torch.bincount(data["regime"].flatten().long(), minlength=len(REGIMES))
  shares = counts.float() / counts.sum()
  return {name: float(s) for name, s in zip(REGIMES, shares, strict=True)}


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--kind", choices=("scripted", "random"), default="scripted")
  parser.add_argument("--num-envs", type=int, default=512)
  parser.add_argument("--steps", type=int, default=1000)
  parser.add_argument("--out-dir", default="logs/toy_test_sets")
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--video", help="mp4 path for env 0")
  parser.add_argument("--seed", type=int, default=0)
  args = parser.parse_args()
  data = collect(
    args.kind, args.num_envs, args.steps, args.device, args.video, args.seed
  )
  shares = report(data)
  print("regime shares (steps):", {k: f"{v:.1%}" for k, v in shares.items()})
  if args.kind == "scripted":
    for i, name in enumerate(SCRIPTS):
      mask = data["script"] == i
      lifted = data["contact"][..., 2][mask].logical_not().float().mean()
      print(
        f"  {name}: {mask.float().mean():.0%} of steps, box off the scene {lifted:.0%}"
      )
  out = Path(args.out_dir)
  out.mkdir(parents=True, exist_ok=True)
  torch.save(data, out / f"{args.kind}.pt")
  print(f"saved {out / f'{args.kind}.pt'}")


if __name__ == "__main__":
  main()
