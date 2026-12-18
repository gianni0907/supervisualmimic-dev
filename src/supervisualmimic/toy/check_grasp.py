"""Grasp check of the toy scene in plain MuJoCo: squeeze the box between the two
spheres, lift it, hold it, and report how far it slips.

  uv run python -m supervisualmimic.toy.check_grasp
  uv run python -m supervisualmimic.toy.check_grasp --view 2.0 0.8   # watch one case
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

XML = Path(__file__).parent / "assets" / "toy_box.xml"
HALF = 0.1
RADIUS = 0.04


def run(
  mass: float, mu: float, squeeze: float = 0.02, lift: float = 0.2, view: bool = False
) -> dict:
  """Slip (m) of the box relative to the spheres after a lift of ``lift`` m and
  a 2 s hold, with squeeze targets ``squeeze`` m inside the faces. ``view``
  plays it in the MuJoCo viewer in real time."""
  model = mujoco.MjModel.from_xml_path(str(XML))
  box_geom = model.geom("box").id
  model.geom_friction[box_geom, 0] = mu
  for name in ("sphere1", "sphere2"):
    model.geom_friction[model.geom(name).id, 0] = mu
  model.body_mass[model.body("box").id] = mass
  data = mujoco.MjData(model)

  z0 = HALF
  touch = HALF + RADIUS
  data.qpos[7:13] = [-touch - 0.02, 0.0, z0, touch + 0.02, 0.0, z0]
  mujoco.mj_forward(model, data)
  target = np.array([-touch + squeeze, 0.0, z0, touch - squeeze, 0.0, z0])
  viewer = mujoco.viewer.launch_passive(model, data) if view else None

  def advance(seconds: float, z_from: float, z_to: float) -> None:
    steps = int(seconds / model.opt.timestep)
    for i in range(steps):
      z = z_from + (z_to - z_from) * (i + 1) / steps
      data.ctrl[:] = target
      data.ctrl[[2, 5]] = z
      mujoco.mj_step(model, data)
      if viewer is not None:
        viewer.sync()
        time.sleep(model.opt.timestep)

  advance(1.0, z0, z0)
  start = data.qpos[2] - data.qpos[[9, 12]].mean()
  advance(1.0, z0, z0 + lift)
  advance(2.0, z0 + lift, z0 + lift)
  slip = start - (data.qpos[2] - data.qpos[[9, 12]].mean())
  force = abs(data.actuator_force[0])
  if viewer is not None:
    advance(2.0, z0 + lift, z0 + lift)  # hold on screen before closing
    viewer.close()
  return {
    "box_z": float(data.qpos[2]),
    "slip": float(slip),
    "squeeze_force": float(force),
  }


if __name__ == "__main__":
  if "--view" in sys.argv:
    mass, mu = (float(x) for x in sys.argv[sys.argv.index("--view") + 1 :][:2])
    print(run(mass, mu, view=True))
    sys.exit()
  cases = [(0.2, 1.2), (1.0, 0.8), (2.0, 0.8), (2.0, 0.6)]
  results = {}
  for mass, mu in cases:
    r = run(mass, mu)
    results[(mass, mu)] = r
    print(
      f"mass {mass:.1f} kg  mu {mu:.1f}:  box z {r['box_z']:.3f} m  "
      f"slip {100 * r['slip']:.2f} cm  squeeze {r['squeeze_force']:.1f} N"
    )
  # The doc's claim: a 2 cm squeeze holds 2 kg at mu = 0.8.
  assert results[(2.0, 0.8)]["slip"] < 0.01, "2 kg box slips at mu 0.8"
  print("ok")
