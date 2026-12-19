# Toy experiment: two actuated spheres and a free box
## Can a world model learn object dynamics, and can a depth encoder recover the object state?

**Start:** Fri 18 Dec 2026. **Answer due:** Sun 10 Jan 2027.
**Codebase:** Super Visual Mimic (SVM), `github.com/SuperVisualMimic/SuperVisualMimic`, on mjlab + MuJoCo Warp.
**Place in the project:** main-plan Phase A, then this toy, then the go/no-go decision for main-plan Phase B (porting the quadruped with two arms). See `object_grounded_imagination_plan.md`.

---

## 0. Summary

### 0.1 Hypotheses

| | Claim | How tested |
|---|---|---|
| **H1** | A world model, given geometric probe features, predicts the motion of a free box accurately over H = 32 imagined steps in all regimes (free, pushed, held, resting, falling, switching), including interactions the policy never performs | trained online with the policy (as SVM); measured on held-out test sets (§8) |
| **H2** | BPTT through that model trains a privileged policy (sees box state) faster than PPO | same runs vs PPO (§9) |
| **H3** | A depth encoder, trained jointly with the privileged encoder (shared decoder, latent alignment), extracts the same object information | §10 |

As in SVM, the world model trains from a replay buffer filled by the current policy in the simulator; there is no offline dataset, and H1 and H2 come from the same runs.

H3 depends on H1 (the task gradient for both encoders flows through the world model) **and** on observability (one depth frame has no velocity; the spheres can hide the box).

### 0.2 Scope for 10 Jan

| Priority | Items |
|---|---|
| **Must** | Phase A done (PHP5 reproduced); toy env; moving-box geometry layer with tests; E1 (world model measured inside the online P2 runs) with variants a, a0, c; E2 on P1 + P2 (BPTT vs PPO, 3 seeds); E3 first signal on P2 (joint training + linear probe) |
| **Should** | E1-b (TGI-style force model); E2 on P3; E3 occlusion test and frame-stack ablation |
| **Could** | P4 (reorient); ablations T3, T6, T7; gradient-cut experiments |

### 0.3 Deliverable on 10 Jan

A short report (§13) answering H1, H2 and H3 (as far as reached), with the plots listed in §12, and a **go / no-go / change-design** decision for main-plan Phase B.

---

## 1. Calendar (18 Dec 2026 – 10 Jan 2027)

Italian holidays are marked; they are used for long unattended GPU runs. Each day lists the **exit criterion**.

| Date | Work | Exit criterion |
|---|---|---|
| **Fri 18 Dec** | Install SVM (`install.sh`, `uv`). Launch PHP5 reproduction (`uv run svm train --clips php5`, ≈ 1.6 h). Meanwhile read `models.py`, `representations.py`, `terrain/boxes.py`, `terrain/features.py` (§3). | PHP5 run started; `NOTES.md` started |
| Sat 19 – Sun 20 | (weekend) | — |
| **Mon 21 Dec** | Check the PHP5 result against the paper (40/40). Read `runners/`, `learners/`, `replay_buffer.py`, renderer, `recipes.py`, `cli.py`, `tasks/`, baselines. Find the three "gate lines" (§3.3). | Phase A gate passed; `NOTES.md` complete |
| **Tue 22 Dec** | Toy MJCF + mjlab task registration (§4). Sphere PD control, gravity compensation, box randomization, resets. | Toy runs with 4,096 envs; scripted squeeze-lift holds the box without slip |
| **Wed 23 Dec** | Moving-box geometry layer (§6): full-rotation SDF with gradients, three probe sets, unit tests vs MuJoCo. | All tests pass (§6.4) |
| **Thu 24 Dec** | (Christmas Eve, half day) Toy state representation (§5): box as an extra body, velocity-increment prediction, analytic integration. Scripted test policies; collect the scripted and random test sets (§8.2). | Test sets saved, every regime ≥ 5% |
| Fri 25 – Sun 27 | (Christmas, St Stephen, weekend) | — |
| **Mon 28 Dec** | Plug the toy into SVM's runner: task, P2 reward and soft terminations (§9.2), privileged encoder, replay schema. Launch the online P2 run with WM-a (§8.1). | Run training; world-model losses decreasing |
| **Tue 29 Dec** | Evaluation script on the test sets (§8.3); launch WM-a0 and WM-c runs; gradient check vs MuJoCo (§8.4). Decide the E1 gate (§8.5). | E1 gate decision written down |
| **Wed 30 Dec** | E2: P1 reward (§9.2), PPO baseline config. Launch the remaining P1 and P2 runs, BPTT and PPO, 3 seeds each. | 12 runs launched |
| Thu 31 Dec – Sun 3 Jan | (New Year, weekend) E2 runs finish unattended. *Should:* E1-b in spare time. | — |
| **Mon 4 Jan** | E2 analysis on P1 and P2 (§9.5). *Should:* launch P3 (BPTT + PPO). | E2 plots for P1, P2 |
| **Tue 5 Jan** | E3 setup (§10): renderer for the toy, fixed camera, frame-stacked depth encoder, joint training on P2. Launch (3 seeds). | E3 runs launched |
| Wed 6 Jan | (Epiphany) E3 runs continue unattended. | — |
| **Thu 7 Jan** | E3 analysis: success, latent distance, linear probe (§10.4). *Should:* occlusion test, k = 1 vs 3. | E3 plots |
| **Fri 8 Jan** | Fill gaps: missing seeds, P3 analysis, *Could* items. Freeze all plots. | All plots of §12 exist |
| Sat 9 – Sun 10 Jan | Write the report (§13); decision for Phase B. | Report done |

**Slack rules:** if Phase A slips, cut E1-b and P3 first. If E1 fails its gate on 29 Dec, spend 30 Dec – 4 Jan on the world model (variants, data, probes) instead of E2: a clear negative answer on H1 is still a valid result for 10 Jan.

---

## 2. Reference: SVM networks and code facts (from the code, Dec 17)

### 2.1 World model (`models.py: Dynamics`)
- **Input:** normalized representation state + normalized processed action (`action · scale + offset`) [+ held action if action delay is on] + sim context ξ + terrain features (4 × 48 for the G1).
- **MLP:** `Linear → LayerNorm → GELU` × 3 (2048 units), final Linear.
- **Output (default `gencoord` representation, `representations.py: GenCoordRepresentation`):** `[Δv_b(3), Δω_b(3), Δv_j(N)]`, i.e. **velocity increments** in the current root frame. Positions and orientation are **integrated analytically** (semi-implicit, with a substep coefficient; quaternion integration for the root), so every predicted state is kinematically consistent.
- **Alternative `maxcoord` representation** (per-body, ControlVAE-style): per-body velocity and angular-velocity increments, poses integrated the same way. Selected via `representation: "gencoord" | "maxcoord"` in the runner config.
- Running mean/std normalizers on states and actions.

### 2.2 Policy (`models.py: MultiEncoderAE`)
- One encoder per "task" (slot) + **one shared decoder**.
  - Default encoder: MLP (2048, 1024, 512, 256) on the goal → 32-D latent.
  - `DepthEncoder`: CNN `Conv(1→16, 5×5, s2) → ELU → Conv(16→32, 3×3, s2) → ELU → Conv(32→64, 3×3, s2) → ELU → Flatten → Linear(→128) → ELU`, then an MLP on [128 features, command, flattened 10-step proprio history] → 32-D latent. **Single image, single channel.**
- **Decoder:** MLP on `[tanh(latent), normalized 10-step proprio history]` → actions.
- **Slots:** the batch is split into contiguous blocks per encoder (`slot_mix`, e.g. 0.5/0.5), for both simulator collection and imagined rollouts.
- **Latent alignment** (`_compute_aux_loss`): the **first** task is the anchor (privileged). For every other encoder: `weight · mean((tanh(z) − tanh(z_anchor))²)`; anchor under `no_grad`, inputs detached, so it updates **only the non-anchor encoder**. Skipped when the anchor slot is empty.

### 2.3 Critic
- MLP (256, 128) → 1, on privileged inputs (state, goal/reference, ξ, terrain features). Built in `runners/runner.py`.

### 2.4 Geometry (`terrain/`)
- `boxes.py`: box = `[center(3), quat_wxyz(4), full_size(3)]`, **yaw-only, standing on z = 0**; pools padded to a fixed count per environment; `nearest_box`, `box_clearance` are `@torch.no_grad()`.
- `features.py`: probe points = centers of collision **spheres** and end centers of **capsules** (other geom types raise an error); points on the same body closer than 3 cm are merged.
- Ray casting: `scripts/sim2sim.py` has `cast_rays`, `cast_rays_at_capsules` (slab method for boxes); find the training-time renderer during Phase A.

### 2.5 Hyperparameters to start from (SVM Table 4)
- 4,096 environments, 50 Hz control, exploration noise σ = 0.1 on actions.
- Replay buffer: the last 1,000 steps of every environment. World-model fitting: 10 batches of 2,048 windows per round, 8-step autoregressive loss. Updates on 2 of every 5 simulator steps on average.
- H = 32, γ = 0.99, λ = 0.95, 4,096 imagined rollouts per update.
- Muon for hidden MLP matrices; Adam for the rest (including the CNN). Learning rate 2e-4. Adam betas (0.9, 0.95) for the policy, (0.9, 0.999) for the world model and critic.
- Policy gradient clipping: global norm 1.0, element-wise 0.1. Latent alignment weight 0.1.
- Depth 58 × 87, clipped to [0.3, 3] m; latency 3–4 steps; per-pixel noise and per-episode offset 3 cm each; camera pose perturbation up to 2.5 cm and 3°.

---

## 3. Step 0 = main-plan Phase A (18–21 Dec)

### 3.1 Reproduce
- `uv run svm train --clips php5`, 1 seed (more only if the result is off). Expected: about 1.6 h for 20k iterations on an RTX PRO 6000; paper: 40/40 trials within 1.3–1.6 GPU-hours. On a different GPU, note the time ratio.

### 3.2 Read, and record in `NOTES.md`

| Where | What to write down | Used for |
|---|---|---|
| `models.py` | everything in §2.1–2.2 (verify) | toy WM, encoders |
| `representations.py` | `represent`, `extract_aux_state`, `apply_prediction`, `loss_blocks`, `LOSS_WEIGHT_CONFIG`, substep coefficient | box as an extra body (§5) |
| `terrain/boxes.py`, `terrain/features.py`, `terrain/obstacles.py`, `terrain/command.py` | box tensors, pools, placement; probe computation and normalization; where gradients are cut | geometry layer (§6) |
| renderer (training) + `scripts/sim2sim.py` | ray casting, latency buffer, noise, robot-body rendering | E3 (§10) |
| `replay_buffer.py`, `runners/runner.py`, `learners/policy_learner.py` | collection, WM fitting, imagination loop, critic λ-returns, losses, optimizer split | E2 integration (§9) |
| `recipes.py`, `cli.py`, `tasks/task_spec.py` | how a task/recipe/goal is registered (`TaskSpec`, `goal_dim`, `build_encoder`) | toy tasks |
| `learners/ppo.py`, `runners/sim_baselines.py` | PPO baseline config | E2 baseline |
| `scripts/sim_jacobian.py` | finite-difference gradient check used for App. C.6 | E1 gradient check (§8.4) |

### 3.3 Gate lines (must be found)
1. Where terrain features are **recomputed from the predicted state** at each imagined step.
2. Where the depth image is **rendered with stop-gradient** in imagination.
3. Where the **latent-alignment loss** is added to the policy loss.

---

## 4. Toy environment (22 Dec)

### 4.1 MJCF (starting values; adjust if unstable)
- **Physics:** timestep 5 ms, 4 substeps per control step (50 Hz), as in SVM.
- **Floor:** plane, z = 0.
- **Table** (needed for P3; can be absent in P1/P2): static box, top at z = 0.4 m, 0.6 × 0.6 m, placed beside the start area. Represented in the **static** box pool.
- **Box:** free joint.
  - Size: each side uniform in [0.10, 0.30] m. Mass: [0.2, 2.0] kg; inertia from uniform density.
  - Friction: box–floor μ ∈ [0.4, 1.0], box–sphere μ ∈ [0.6, 1.2]. Also try MuJoCo `condim = 4` or `6` for the sphere contacts if grasps slip unrealistically (rolling/torsional friction).
- **Spheres** (×2): radius 0.04 m, mass 0.5 kg, **`gravcomp="1"`** (gravity-compensated), three slide joints (x, y, z) each, joint damping ≈ 5 N·s/m.
  - **Actuators:** position actuators (PD), kp ≈ 1,000 N/m, kv ≈ 50 N·s/m, force limit ≈ 60 N per axis.
  - **Squeeze check:** a target 2 cm inside the box face gives ≈ 20 N per sphere. Holding a 2 kg box needs μ · 2 · F ≥ m · g, i.e. F ≥ 12 N at μ = 0.8: OK.
  - Workspace limits on the slide joints: x, y ∈ [−0.6, 0.6] m, z ∈ [0.02, 0.9] m.
  - No sphere–sphere collision.
- **Collision geoms of the "robot":** the spheres themselves (compatible with SVM's probe code).

### 4.2 Interface
- **Action:** 6-D, target-position offsets of both spheres from their current target, scaled (e.g. 0.05 m per step maximum), clipped to the workspace.
- **Proprioception (both policies):** sphere positions and velocities (12), previous action (6); 10-step history.
- **Sim context ξ:** box size (3), mass (1), friction coefficients (2), [optional actuator gain scale].
- **Episode:** 10 s (500 steps); resets as in §4.3.

### 4.3 Resets
- **R-floor:** box at a random pose on the floor (yaw uniform, flat), spheres at random positions ≥ 10 cm from the box.
- **R-squeezed:** box lifted 1–5 cm, spheres in contact on two opposite faces with squeeze targets (the T0 analogue; used for P2/P3 so no contact discovery is needed).
- **R-mixed:** each env picks one of the two per episode, 50/50 (`p_squeezed`); used by the online E1 runs and the test sets.

---

## 5. Toy state representation (24 Dec)

Model the box like SVM models the robot root: **predict velocity increments, integrate poses analytically**.

- **Full state** (SVM's gencoord layout, box as root, the six sphere slide joints as joints): `[box_pos(3), box_quat(4), sphere_pos(6), box_linvel(3), box_angvel(3), sphere_vel(6)]`, world frame (25).
- **Representation state (network input, 31):**
  - box height (1), gravity in the box frame (3), box linear and angular velocity in the **box frame** (3 + 3);
  - sphere positions and velocities in the workspace frame (6 + 6);
  - box world position (3) and rotation in **6-D** (6): unlike a robot root, the box's place relative to the spheres and the table matters.
- **Reference frame:** fixed workspace frame (start). Ablation T3: frame at the midpoint of the two spheres, yaw-aligned.
- **Prediction (network output):** `[Δv_box(3), Δω_box(3), Δv_s1(3), Δv_s2(3)]` (12), box increments in the current box frame.
  - Integration is SVM's gencoord `apply_prediction` unchanged: box pose semi-implicitly from the twist, sphere positions from their velocities; the box world pose in the rep state is recomputed from the integrated pose.
  - Free fall = constant `Δv_box = g · dt` (easy); resting = zero increments.
- **Loss weights:** per block (sphere pos/vel, box pos, box rot, box vel/angvel), normalized by nominal errors as in `LOSS_WEIGHT_CONFIG`.
- **Implementation:** `toy/representation.py: ToyBoxRepresentation`, a `GenCoordRepresentation` subclass; loss blocks are gencoord's (box pose as root pose, sphere positions and velocities as joints).

---

## 6. Moving-box geometry layer (23 Dec; carries over to the real robot)

### 6.1 Functions (new module, e.g. `terrain/dynamic_box.py`)
- `to_box_frame(points, box_pos, box_quat)`: full quaternion rotation (not yaw-only).
- `box_sdf(points, box_pos, box_quat, half_size) -> (d, n)`: signed distance and outward normal in world frame. **Differentiable** with respect to points, pose and size (no `no_grad`). The normal comes from the SDF gradient, or analytically from the closest face/edge/corner.
- Keep SVM's static-box functions for the table and floor; do not change their yaw-only assumptions (`height`, `footprint`, `_top` rely on a horizontal top face).

### 6.2 Probe sets (SVM feature: `c = clip(d/ρ, −1, 1)`, `f = [c, clip(1 − c, 0, 1) · R_frameᵀ n]`, ρ = 0.25 m)

| Set | Points | Against | Dim |
|---|---|---|---|
| φ_sb | 2 sphere centers (d minus the radius) | dynamic box | 2 × 4 = 8 |
| φ_ss | 2 sphere centers | floor + table (static) | 2 × 4 = 8 |
| φ_bs | 8 box corners + 6 face centers | floor + table (static) | 14 × 4 = 56 |

Total 72 features, recomputed from the **imagined** state at every step. The normals are expressed in the reference frame (§5).

### 6.3 Renderer (needed for E3; can wait until 5 Jan)
- Ray casting against: the dynamic box (full rotation; slab method in the box frame), the two spheres (analytic ray–sphere), floor plane, table (static box).
- The same function is used for simulator collection and imagined rollouts; stop-gradient on the output.

### 6.4 Unit tests (exit criterion for 23 Dec)
- `box_sdf` vs MuJoCo distance queries on 10k random box poses and points: |error| < 1 mm; normals within 1°.
- Gradients of `box_sdf` vs finite differences (ε = 1e-4): relative error < 1e-3 away from edges.
- Probes on a known configuration (sphere touching a face, box resting flat, box tilted on an edge) give the expected d and n.
- (E3) Rendered depth vs MuJoCo's own depth camera on 100 random scenes: ≥ 99% of pixels within 1 cm.

---

## 7. World-model variants

| ID | Box dynamics | Probes | Priority |
|---|---|---|---|
| **WM-a** | learned: one MLP predicts all increments (§5) | φ_sb, φ_ss, φ_bs | **Must** |
| **WM-a0** | learned | none (raw poses only); the "no terrain" ablation | **Must** |
| **WM-c** | learned, but when the soft contact probability of every box contact is ≈ 0, the box increments are replaced by analytic free fall: `ĉ_free = Π_k (1 − sig((ε_c − d_k)/κ_c))`, `Δv_box = ĉ_free · g · dt + (1 − ĉ_free) · Δv_box^net`, same for Δω | all | **Must** (cheap) |
| **WM-b** | analytic rigid-body update driven by TGI-style predicted forces at sphere–box and box–scene contacts (gated contact probability, magnitude, friction-cone direction); sphere increments learned + J_cᵀF (here simply the reaction force on each sphere) | all | Should |
| WM-a1 | learned, separate output head for the box | all | Could |

**Common settings:**
- MLP 3 × 2048, LN, GELU; 8-step autoregressive loss; Muon + Adam as in §2.5.
- Trained online from SVM's replay buffer (§8.1), never from an offline dataset.
- Optional penetration penalty: `w_pen · mean(relu(−d)²)` over φ_sb and φ_bs distances of the predicted states (start w_pen = 0; enable if penetration shows up).
- For WM-b: + contact BCE (labels from MuJoCo contacts) + force loss in units of 100 N.

---

## 8. E1: Can the world model learn the box? (H1; 28–29 Dec)

The world model trains **online** inside the BPTT runs, as in SVM: no offline dataset, no separate world-model phase. E1 measures it on test data it never trains on, including interactions the policy never performs.

### 8.1 Training data (online, as in SVM)
- **Replay buffer** (`replay_buffer.py`): 1,000 steps per env, filled by the current policy in the simulator, exploration noise included; replay ratio 16; imagined rollouts start from buffer states. SVM has no world-model warm-up; add one only if early imagined rollouts diverge.
- **Reset R-mixed** in every E1 run: the squeezed half gives held-box states from iteration 0, before the policy can grasp; the floor half gives free, pushed and grasp-attempt states.
- **Runs:** P2 squeeze-lift (§9.1) with R-mixed and BPTT, one run per variant (WM-a, a0, c), 1 seed each plus a second seed for the gate variant. The E2 runs log the same metrics.
- **Buffer regime histogram** logged every evaluation (labels as in §8.2): shows what the world model actually trains on.

### 8.2 Test sets (never trained on)
Collected from the simulator with R-mixed, 512 envs × 1,000 steps each. Stored per step: full state, action, ξ, MuJoCo contact flags (sphere–box, box–floor, box–table), contact forces (for WM-b), regime label.

| Set | Source | Question |
|---|---|---|
| **on-policy** | fresh rollouts of the current policy at each evaluation, not inserted in the buffer | is the model accurate where the policy goes? |
| **scripted** | the scripted policies below, sphere targets + Gaussian noise σ = 0.01 m | does it generalize to interactions the policy never does? |
| **random** | smooth random targets (Ornstein–Uhlenbeck in the workspace) | contacts at random angles and speeds |

Scripted policies (test only; squeeze targets 1–3 cm inside opposite faces, across the box's shortest horizontal axis):
- push: one sphere to a random point on a random face, then 5–15 cm through it;
- squeeze → lift (5–40 cm) → hold 1–3 s → open (drop);
- squeeze → lift → move above the table → lower → release → retreat;
- squeeze → lift → shake / tilt (sinusoidal targets, 0.5–2 Hz, opposite z offsets to rotate) → drop or place.

**Regime labels:**
- **free**: no box contact with spheres, box resting or not;
- **pushed**: one or two sphere contacts, box touching the floor;
- **held**: both spheres in contact, box not touching the floor/table;
- **resting**: box on floor/table, no sphere contact, box speed < 1 cm/s;
- **falling**: no contacts at all;
- **switching**: the set of box contacts changes within the evaluated window.

Every regime should have ≥ 5% of windows in the scripted and random sets.

### 8.3 Evaluation protocol
- Every 500 iterations and at the end, on each test set: starting from every 4th state, roll out the world model on the **recorded actions** for 1, 8 and 32 steps (probes recomputed from its own predictions); drop windows with resets.
- **Metrics, per test set, regime and horizon:**
  - box position error (cm), box rotation error (°), box velocity error;
  - sphere position error (cm);
  - **held-box drift**: change of the box pose relative to the sphere midpoint, predicted vs true (cm, °);
  - **resting drift**: predicted box displacement over 32 steps in the resting regime (cm);
  - **free-fall error**: predicted vs analytic vertical acceleration in the falling regime (m/s²);
  - **penetration**: fraction of predicted states with d < −5 mm (sphere–box, box–floor/table), and the mean depth.
- **Generality gap:** scripted error / on-policy error, per regime, at 32 steps.
- **Output:** one table per variant and test set (rows: regime × horizon), as SVM's Table 12; errors over training.

### 8.4 Gradient check (29 Dec; adapt `scripts/sim_jacobian.py`)
- 1,500 states from the on-policy and scripted test sets, 250 per regime. Restore each in MuJoCo (CPU, double precision).
- Replay the next 32 recorded actions; perturb the **first** action ±ε per action dimension (6), ε ∈ {0.001, 0.1} (in action units); central differences of the box state k = 1, 8, 32 steps ahead.
- World model: autodiff of the same rollout (probes recomputed from predictions).
- **Report:** median cosine similarity of `∂(box pos, box rot)/∂a_0`, model vs simulator, per test set, regime and k; norm statistics (median, 99th percentile).

### 8.5 E1 gate (decide on 29 Dec)

Reference (SVM, robot root): 0.21–0.50 cm at 8 steps, 2.6–4.5 cm at 32 steps; gradient cosine 0.87–0.98 at 8 steps.

| Criterion (WM-a or WM-c, on-policy set) | Pass |
|---|---|
| held: box position error at 8 / 32 steps | ≤ 1 cm / ≤ 5 cm |
| resting: drift over 32 steps | ≤ 1 cm |
| falling: acceleration error | ≤ 5% of g |
| penetration rate | ≤ 2% of states |
| gradient cosine at 8 steps (held, pushed) | ≥ 0.8 |
| WM-a vs WM-a0 | WM-a clearly better in pushed/held/switching |
| scripted set: generality gap at 32 steps (held, pushed) | ≤ 2 |

- **Pass** → E2 with the best variant.
- **Fail on-policy** → diagnose (probe design, representation, WM-c/WM-b) through 4 Jan.
- **Pass on-policy, fail scripted** → the model is only locally valid: try more exploration noise, a wider reset distribution, or a small share of scripted rollouts in the buffer; report H1 as partial if still failing.

---

## 9. E2: Privileged policy, BPTT vs PPO (H2; 30 Dec – 4 Jan)

### 9.1 Tasks

| Task | Reset | Goal input | Success |
|---|---|---|---|
| **P1 Push** | R-floor | box goal (x, y, yaw) on the floor, 0.2–0.5 m away | box within 3 cm and 10° of the goal for 1 s |
| **P2 Squeeze-lift** | R-squeezed (Must); R-floor (Should: includes grasp) | target box height 0.1–0.4 m | box height within 2 cm for 2 s, tilt < 15°, not dropped |
| **P3 Carry-place** (Should) | R-squeezed | goal pose on the table | box on the table within 3 cm / 10°, both spheres ≥ 5 cm away, box speed < 1 cm/s for 1 s |
| P4 Reorient (Could) | R-squeezed | target box orientation | rotation error < 15° for 1 s |

### 9.2 Rewards (computed from the imagined state; starting weights)
- Soft contact: `c_k = sig((ε_c − d_k)/κ_c)` with ε_c = 0.005 m, κ_c = 0.005 m, from φ_sb distances.
- **P1:** `2.0 · exp(−‖p_box,xy − p_goal‖²/0.1²) + 1.0 · exp(−Δyaw²/0.3²) + 0.5 · exp(−min_k d_k²/0.1²)` (approach shaping) `− 0.01 · ‖a_t − a_{t−1}‖²`.
- **P2:** `1.0 · exp(−Δz²/0.25²) + 1.0 · exp(−Δz²/0.05²)` (Δz: lift of the box's lowest point minus the goal; the wide term gives a gradient from the floor) `+ 0.5 · mean_k exp(−d_k²/0.2²)` (approach shaping) `+ 0.5 · c_1 · c_2` (both spheres in contact) `+ 0.5 · exp(−tilt²/0.3²) − 0.01 · ‖Δa‖²`.
- **P3:**
  - position `2.0 · exp(−‖p_box − p_goal‖²/0.05²)`, orientation `1.0 · exp(−θ²/0.3²)`;
  - after the box is within 3 cm of the goal and touching the table: release bonus `1.0 · (1 − c_1)(1 − c_2) · exp(−‖v_box‖²/0.05²)`;
  - `− 0.01 · ‖Δa‖²`.
- **Soft terminations (imagination):** box below z = −0.02 (penetration) or outside the workspace; P2/P3 also box dropped below 0.02 m while the goal height is > 0.05 m. Each as a sigmoid with a margin; survival is the product, as in SVM.

### 9.3 Training
- SVM's loop with one slot: the privileged encoder (MLP) reads `[box state in the reference frame, goal]` as the goal input; the decoder reads latent + proprio history.
- The same runs give E1 (§8): the world model trains online and is measured on the test sets.
- H = 32, critic on λ-returns (critic input: full state + ξ + all probes + goal), Muon, clipping as in §2.5. **No gradient cuts.**
- **Log every iteration:** imagined return, simulator success, WM losses, **fraction of imagined steps after a would-be cut** (a contact onset or release detected as `ĉ_{t+1}(1 − ĉ_t) > 0.5` or the reverse), policy gradient norm.

### 9.4 PPO baseline
SVM's `svm baseline ppo` settings adapted to the toy:
- same rewards (computed in the simulator), same observations, same success metric;
- 24 steps per environment per iteration, 4,096 environments, 5 epochs × 4 minibatches;
- adaptive learning rate (KL target 0.01), initial action std 0.5.

### 9.5 Runs and report
- P1, P2: BPTT and PPO, 3 seeds each (12 runs) launched 30 Dec. P3: launched 4 Jan if time allows.
- **Plots:** success vs wall-clock, success vs GPU-hours, success vs simulator transitions (mean + min–max over seeds); final success; time to 50% and 80% success.

---

## 10. E3: Depth policy and alignment (H3; 5–7 Jan)

### 10.1 Camera
- **Fixed** camera: about 1.2 m from the workspace center, 0.9 m high, looking down about 35°, vertical FOV ≈ 60°.
- 58 × 87 depth, clipped to [0.3, 3] m.
- Noise and latency as in SVM (§2.5), camera pose perturbation per episode.
- Render: box, spheres, floor, table.

### 10.2 Encoder
- `DepthEncoder` with a **k-frame stack** (first conv `in_channels = k`; k = 3, frames at the latency-delayed steps t, t−1, t−2).
- Goal for the depth slot: `[k images, task goal]`; proprio history as before. **No box state.**

### 10.3 Training
- Two slots: **anchor = privileged** (first), depth second; slot_mix 0.5/0.5 for simulator collection and imagined rollouts.
- Latent alignment weight 0.1; stop-gradient on rendered images.
- Task: **P2 (Must)**, then P1/P3 if time allows. 3 seeds.
- *Should:* a depth-only run (slot_mix 0/1 with no anchor) for the joint-training comparison (T6).

### 10.4 Measurements
- **Task success:** depth policy vs privileged policy, same task.
- **Latent distance:** mean `‖tanh z_depth − tanh z_priv‖²` on the same states over training.
- **Linear probe:**
  - freeze the depth encoder at checkpoints; collect 200k (latent, true state) pairs from held-out episodes;
  - fit ridge regression from the 32-D latent to box position, rotation (6-D) and velocity in the reference frame;
  - report R² and error on held-out pairs.
  - Do the same for the privileged latent (upper bound) and a random-init depth encoder (lower bound).
- *Should:* **occlusion test**: success and probe error on episodes where a sphere covers > 30% of the box's pixels; k = 1 vs 3 frames.

---

## 11. Ablations (beyond 10 Jan unless time allows)

| ID | Ablation | Question |
|---|---|---|
| T1 | WM-a vs WM-c vs WM-b | learned vs hybrid vs force-driven box dynamics |
| T2 | WM-a vs WM-a0 | do probes carry the interaction for an unactuated object? (in E1) |
| T3 | workspace frame vs sphere-midpoint frame | invariance |
| T4 | gradient cuts on (P3/P4) | do contact switches need TGI-style cuts? |
| T5 | k ∈ {1, 3, 5} | observability of box velocity from depth |
| T6 | joint privileged + depth vs depth only | SVM's joint-training speed-up for objects |
| T7 | stop-gradient vs gradient through rendering | does SVM's finding hold for a moving object? |

---

## 12. Experiment management

- **Run names:** `toy_{E1|E2|E3}_{variant|task}_{method}_s{seed}`, e.g. `toy_E2_P2_bptt_s1`.
- **Seeds:** 3 per configuration (E2, E3); E1 variants 1 seed + a second seed for the gate variant.
- **Logging (wandb or similar):** config, git commit, GPU type, wall-clock, GPU-hours, simulator transitions; the metrics of §8.3, §9.3 and §10.4.
- **Plots for the report:**
  1. E1 error table per test set + error vs horizon per regime + error over training (WM-a, a0, c[, b]); buffer regime histogram; generality gap.
  2. E1 gradient cosine vs horizon per regime.
  3. E2 success vs GPU-hours, BPTT vs PPO, P1 and P2 (P3).
  4. E2 fraction of steps after a would-be cut over training.
  5. E3 success (depth vs privileged), latent distance over training, linear-probe R².
  6. (Should) Occlusion and frame-stack results.

---

## 13. Report for 10 Jan (outline)

1. **Setup:** one paragraph + a figure of the toy.
2. **H1:** error table by regime and test set, generality gap, gradient check, verdict against the §8.5 gate.
3. **H2:** BPTT vs PPO curves; speed-up at 80% success; failure modes.
4. **H3:** depth vs privileged success; linear probe; occlusion.
5. **Surprises and lessons** (data balance, representation, numerical issues).
6. **Decision for Phase B:**

| Outcome | Decision |
|---|---|
| H1 ✓, H2 ✓ (clear speed-up), H3 ✓ or promising | **Go**: port the quadruped (main-plan Phase B) with the chosen WM variant |
| H1 ✓, H2 ✗ (no speed-up) | **Change design**: investigate why (gradient quality, cut fraction, horizon) before porting |
| H1 ✗ (WM-a/c fail), WM-b works | **Go with force-based object model** (TGI-style) |
| H1 ✗ for all variants | **No-go** for learned object dynamics; reconsider (e.g. differentiable simulator for the object, or model-free for the interaction) |
| H3 ✗ but H1, H2 ✓ | Go for privileged; investigate perception separately (more frames, camera, recurrence) |

---

## 14. Risks (time and technical)

| Risk | Symptom | Response |
|---|---|---|
| Phase A setup issues (CUDA, mjlab, MuJoCo Warp versions) | install or run failures on 18 Dec | use the repo's `uv.lock`; ask in the repo issues; fall back to a smaller env count |
| mjlab task registration more involved than expected | 22 Dec slips | start from an SVM task file and strip it down; keep the reference-motion machinery out |
| Grasp physics unrealistic (slipping, jitter) | scripted grasps drop boxes unintentionally | condim 4/6, higher kp, softer solref/solimp, smaller box mass range |
| Policy data too narrow | low on-policy error, high scripted error | more exploration noise; wider resets; small share of scripted rollouts in the buffer |
| Policy never grasps from the floor | buffer holds held states only from the squeezed reset | raise `p_squeezed`; train P2 from R-squeezed first |
| Resting drift / penetration in WM | E1 diagnostics | WM-c; penetration penalty; more resting data |
| SVM loop assumes a reference motion (tracking reward, motion command) | runner integration on 28 Dec takes longer | write the toy task's reward/termination as a separate module; bypass the motion command term; budget the whole of 28 Dec |
| Holidays reduce available days | less analysis time | launch long runs before each break; keep Must scope only |

## 15. What carries over to the main plan

- Geometry layer (§6) → main-plan Phase C, unchanged.
- Box representation (§5) and the chosen WM variant (§7) → main-plan Phase D.
- E1 diagnostics (§8.3–8.4) → main-plan Phase D diagnostics.
- Frame-stacked depth encoder and the alignment measurements (§10) → main-plan Phase F.

## 16. References

- Liu, You et al., *Super Visual Mimic: Learning Perceptive Humanoid Control in Hours*, arXiv 2612.23596; code github.com/SuperVisualMimic/SuperVisualMimic
- Heyrman & Hutter, *Terrain-Grounded Imagination*, arXiv 2611.41771; code github.com/leggedrobotics/terrain-grounded-imagination
- Liao et al., *SuperMimic*, arXiv 2610.28480
- Zakka et al., *mjlab*, arXiv 2601.22074
- You, Liu, Abraham, *Accelerating visual-policy learning through parallel differentiable simulation*, NeurIPS 2025, arXiv 2505.10646
- Suh et al., *Do Differentiable Simulators Give Better Policy Gradients?*, ICML 2022, arXiv 2202.00817
