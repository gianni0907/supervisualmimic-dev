"""Scripted run of the toy env: squeeze, lift 20 cm and hold (squeezed resets), push (floor resets).

uv run python -m supervisualmimic.toy.play                  # 256 envs: slip report and checks
uv run python -m supervisualmimic.toy.play --video toy.mp4  # also record env 0
uv run python -m supervisualmimic.toy.play --viewer         # MuJoCo viewer (env 0, loops)
"""

from __future__ import annotations

import argparse

import torch
from mjlab.envs import ManagerBasedRlEnv

from supervisualmimic.toy.env_cfg import MAX_STEP, MAX_YAW_STEP, pad_pose, toy_env_cfg

SQUEEZE_S, LIFT_S, LIFT_M, DEPTH_M = 0.5, 1.0, 0.2, 0.02


class ScriptedPolicy:
  """Steers the pad targets to per-env waypoints, yaw held; the phase follows the time
  since the last reset."""

  def __init__(self, env: ManagerBasedRlEnv):
    self.env = env
    self.s0 = torch.zeros(env.num_envs, 2, 3, device=env.device)
    self.c0 = torch.zeros(env.num_envs, 3, device=env.device)
    self.yaw0 = torch.zeros(env.num_envs, 2, device=env.device)
    self.held = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

  def __call__(self, obs=None) -> torch.Tensor:
    env = self.env
    pos, yaw = pad_pose(env.scene["robot"].data.joint_pos)
    box = env.scene["box"].data.root_link_pos_w
    new = env.episode_length_buf == 0
    self.s0[new], self.c0[new], self.yaw0[new] = pos[new], box[new], yaw[new]
    half_z = env.sim.model.geom_size[:, env.scene["box"].indexing.geom_ids[0], 2]
    self.held[new] = (box[:, 2] - half_z)[new] > 0.005

    out = self.s0 - self.c0[:, None]
    out[..., 2] = 0.0
    squeeze = self.s0 - DEPTH_M * out / out.norm(dim=-1, keepdim=True)
    t = env.episode_length_buf.float() * env.step_dt
    lift = LIFT_M * ((t - SQUEEZE_S) / LIFT_S).clamp(0.0, 1.0)
    squeeze[..., 2] += lift[:, None]
    push = self.c0[:, None].expand(-1, 2, -1).clone()
    goal = torch.where(self.held[:, None, None], squeeze, push)
    target = (
      env.scene["robot"].data.joint_pos + env.action_manager.get_term("pads").offset()
    )
    target_pos, target_yaw = pad_pose(target)
    move = (goal - target_pos) / MAX_STEP
    turn = ((self.yaw0 - target_yaw) / MAX_YAW_STEP)[..., None]
    return torch.cat([move, turn], -1).clamp(-1.0, 1.0).reshape(-1, 8)


def slip_report(
  env: ManagerBasedRlEnv, policy: ScriptedPolicy, steps: int, frames: list
) -> None:
  start = int((SQUEEZE_S + LIFT_S) / env.step_dt)
  for i in range(steps):
    obs, *_ = env.step(policy())
    if frames is not None:
      frames.append(env.render())
    if i == start:
      gap0 = obs["full_state"][:, [9, 13]].mean(-1) - obs["full_state"][:, 2]
  state, xi = obs["full_state"], obs["sim_context"]
  held = policy.held
  slip = (state[:, [9, 13]].mean(-1) - state[:, 2] - gap0)[held]
  rise = (state[:, 2] - policy.c0[:, 2])[held]
  print(
    f"squeezed envs {int(held.sum())}/{env.num_envs}: lifted > 15 cm {(rise > 0.15).float().mean():.0%}"
  )
  print(
    f"slip over the 2.5 s hold: mean {slip.mean() * 100:.2f} cm, max {slip.max() * 100:.2f} cm"
  )
  worst = slip.argsort(descending=True)[:3]
  for j in worst.tolist():
    s = xi[held][j]
    print(
      f"  slip {slip[j] * 100:.2f} cm  box {s[0]:.2f}x{s[1]:.2f}x{s[2]:.2f} m  "
      f"mass {s[3]:.2f} kg  mu box-pad {s[5]:.2f}"
    )
  assert (rise > 0.15).float().mean() > 0.95 and slip.max() < 0.01, (
    "grasp does not hold"
  )


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--num-envs", type=int, default=256)
  parser.add_argument("--video", help="mp4 path for env 0")
  parser.add_argument("--viewer", action="store_true")
  args = parser.parse_args()

  num_envs = 1 if args.viewer else args.num_envs
  cfg = toy_env_cfg(num_envs=num_envs, p_squeezed=0.5)
  if args.viewer:
    cfg.episode_length_s = 4.0
  env = ManagerBasedRlEnv(
    cfg=cfg,
    device="cuda:0",
    render_mode="rgb_array" if args.video else None,
  )
  policy = ScriptedPolicy(env)
  if args.viewer:
    from mjlab.viewer import NativeMujocoViewer

    env.reset()
    NativeMujocoViewer(env, policy).run()
    return

  env.reset()
  frames = [] if args.video else None
  slip_report(env, policy, int(4.0 / env.step_dt), frames)

  for _ in range(400):
    obs, *_ = env.step(2.0 * torch.rand(num_envs, 8, device=env.device) - 1.0)
    if frames is not None and len(frames) < 400:
      frames.append(env.render())
  state = obs["full_state"]
  assert torch.isfinite(state).all(), "non-finite state after random actions"
  assert (state[:, 2] > 0.03).all(), "box below the floor"
  print("random actions across a reset: finite, box above floor: ok")

  if frames:
    import imageio

    imageio.mimsave(args.video, frames, fps=round(1.0 / env.step_dt))
    print(f"video: {args.video}")
  env.close()


if __name__ == "__main__":
  main()
