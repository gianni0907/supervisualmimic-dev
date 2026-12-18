# Object-Grounded Imagination for Pick-Carry-Place
## Quadruped with two arms, simulation only. Built on Super Visual Mimic (mjlab), with TGI's contact-force model

*Working plan, v2, Dec 17 2026. Supersedes the v1 plan (Dec 9) and the object-interaction phases of `supermimic_object_interaction_plan.md`.*

---

## 0. Goal and decisions

**Question:** can a pick-carry-place policy trained by **BPTT through a world model** that knows the scene geometry, *including a moving object*, beat the current PPO policy in compute and wall-clock time, and get to **depth-based perception** quickly?

**Decisions (Dec 17)**

1. **Base codebase: Super Visual Mimic (SVM)**: `github.com/SuperVisualMimic/SuperVisualMimic` (Apache-2.0), on **mjlab + MuJoCo Warp**. The robot, controllers and tasks are ported from Isaac Lab (< 3.0, PhysX).
2. **Port from TGI**: the **impulse model** (contact forces inside a friction cone, entering through the contact Jacobian), the **gated contact probability**, and later the **gradient cut** at contact events.
3. **Extension both papers lack: moving objects.** The box pose and velocity become part of the imagined state; every geometry query (probes, contact distances, depth rendering) is evaluated at the *imagined* box pose.
4. **World model at joint level (50 Hz)**, as in SVM. The frozen locomotion policy and EE tracker run **inside imagination** as known differentiable functions. The high-level policy outputs base-velocity commands, EE pose targets and gripper commands.
5. **v1 without gradient cuts** (the cut signal is computed and logged only). **Muon** for MLP weights, as in both papers.
6. **Order:** privileged (object-state) policy first, then turn on SVM's one-stage privileged + depth training as early as possible.

---

## 1. What we reuse

### 1.1 From SVM (paper arXiv 2612.23596 + code)

- **Terrain-aware world model**: `ŝ_{t+1} = f_ω(ŝ_t, a_t, ξ, φ(ŝ_t))`. The features φ are recomputed from the model's own predicted state at every imagined step; the world model never predicts the scene.
- **Body-centric probes**: P points at the centers of collision spheres and the endpoints of collision capsules. At each probe:
  ```
  c_p = clip(d_p / ρ, −1, 1),   f_p = [ c_p , clip(1 − c_p, 0, 1) · R(s)ᵀ n_p ],   ρ = 0.25 m
  ```
  The probes go to the world model and the critic, **not** to the visual policy.
  - Ablation in the paper: a height map in the world model raises the contact prediction error by 1.6×; no terrain triples it and the policy fails on most of the benchmark.
- **Depth rendering in imagination**: ray casting from the imagined state, with the camera pose from forward kinematics; the same renderer is used in the simulator and in imagination. **Stop-gradient on the image** (`I_t = sg(R(ŝ_t))`): 2.2× faster per run, policy gradient almost unchanged (< 8°, ≤ 2.3% in magnitude).
  - Latency 3–4 steps, per-pixel noise, camera pose perturbation, robot body rendered as capsules.
- **One-stage joint training**: a privileged encoder and a visual encoder share one motor decoder. Half the environments and half the imagined rollouts use each. Latent alignment `β/d · ‖z^v − sg(z^m)‖²`, β = 0.1, updates only the visual encoder.
- **Hyperparameters to start from**:
  - 4,096 environments; world model = MLP 3 × 2048, LayerNorm, GELU, 8-step autoregressive loss.
  - H = 32, γ = 0.99, λ = 0.95; policy gradient clipping global 1.0 / element-wise 0.1.
  - Muon for hidden MLP matrices, Adam for the rest (including CNN), learning rate 2e-4.
  - Depth 58 × 87, clipped to [0.3, 3] m.
- **Gradient-quality evidence** (their App. C.6): world-model vs simulator gradient cosine 0.95–0.99 one step ahead and 0.87–0.98 at 8 steps across contact classes; 0.40–0.84 at 32 steps, where the simulator's own finite differences also become inconsistent. The world model's gradient norms are much lighter-tailed. This supports v1 without cuts.
- **Baselines in the repo**: model-free PPO, PPO in the world model (`wm-ppo`), DAgger, DAgger + PPO.

### 1.2 From TGI (arXiv 2611.41771, `github.com/leggedrobotics/terrain-grounded-imagination`)

- **Impulse model** (per contact body k; d_k and n_k come from the analytic query):
  ```
  ĉ_k = sig((ε_c − d_k)/κ_c) · sig(ℓ_k)                       # gated contact probability, ℓ_k learned (BCE on sim contact flags)
  F̂_k = ĉ_k · m_k · ( n_k + μ · tanh(‖t_k‖) · t_k/‖t_k‖ )     # m_k ≥ 0 and t_k ⊥ n_k learned; friction cone by construction
  ŝ' ⊖ ŝ = Δ^f + B · J_cᵀ · F̂                                 # Δ^f and B learned
  ```
  The force loss is measured in units of 100 N. Known weakness: impacts are underestimated and rare contacts are less reliable.
- **Gradient cut** at bad contact events + likelihood-ratio term (for later stages).
- **Computed rewards and terminations**; terminations as products of sigmoids.

### 1.3 What the SVM code assumes (must change for moving objects)

Found in `src/supervisualmimic/terrain/`:
- `boxes.py`: a box is `[center(3), quat_wxyz(4), full_size(3)]`, **standing on the ground plane and rotating only about z (yaw)**. Box sets are padded to a fixed pool per environment.
- `nearest_box`, `box_clearance` are `@torch.no_grad()`: fine for static obstacles, but for a manipulated box we need gradients with respect to the box pose.
- `features.py`: probes accept **only sphere and capsule** collision geoms; anything else raises an error.
- Depth renderer: ray casting against boxes and robot capsules. Find the training-time implementation; the sim2sim script has `cast_rays` / `cast_rays_at_capsules`.

---

## 2. Phase A: Learn the codebase, reproduce SVM (≈ 3–5 days)

- [ ] Install (`install.sh`, `uv`), read the README, `recipes.py`, `runners/`, `learners/`, `terrain/`, `envs/`, `tasks/`.
- [ ] **Reproduce PHP5** (`uv run svm train --clips php5`): the README reports about 1.6 h for 20k iterations on an RTX PRO 6000. Check it against the paper's 40/40 trials.
- [ ] Map out in `NOTES.md`:
  - where the box tensor lives per environment and how resets place boxes;
  - the probe computation and where its gradients are cut;
  - the depth renderer (training and imagination), its latency buffer and noise;
  - the world-model state layout and how it's canonicalized;
  - the imagination loop, policy/critic losses, alignment loss, and the Muon/Adam parameter split;
  - the PPO and `wm-ppo` baselines.

**Gate A → B:** PHP5 reproduces within noise.

## 3. Phase B: Port the robot, controllers and tasks to mjlab (≈ 1–2 weeks)

### B.1 Robot model
- [ ] URDF → MJCF; check masses, inertias, joint limits, actuator gains and effort limits, and joint ordering against the Isaac Lab setup.
- [ ] **Collision geometry as spheres and capsules only** (needed by the probes, and fast). Feet as spheres; legs, arm links and grippers as capsules; gripper pads as small sphere sets.
- [ ] PD control at the same rates as in Isaac Lab; check the action convention (`q_target = default + scale · a`).

### B.2 Frozen low-level controllers
- [ ] Export the locomotion policy and the EE tracker to plain PyTorch modules (they must be **differentiable** inside imagination). If the EE tracker is an IK solver, implement a differentiable version, e.g. a few damped least-squares iterations in torch, or distill it into a small MLP.
- [ ] **PhysX → MuJoCo check**: run the frozen controllers in mjlab, measuring tracking error, falls and foot slip. If the gap is large, fine-tune them in mjlab with their original rewards before going further.

### B.3 Tasks and the PPO baseline (in mjlab, for a fair comparison)
- [ ] Scene: floor + table (static boxes, fine with the current code) + one dynamic box (free joint).
- [ ] **T0**: box spawned between the grippers, carry it to a goal pose. **T1**: T0 + place on the table + release.
- [ ] Port the current PPO task to mjlab on the same high-level interface (base velocity, 2× EE pose, 2× gripper), with the same rewards and the same success metrics. Logs: success vs wall-clock, GPU-hours, simulator transitions; ≥ 3 seeds.

**Gate B → C:** controllers work in mjlab; PPO baselines for T0/T1 are running and logged.

## 4. Phase C: Geometry layer for moving objects (≈ 1 week)

1. **Full 3D box rotation**: generalize `_to_local` from yaw-only to a full quaternion rotation; remove the "stands on the ground plane" assumption wherever it's used (e.g. `height`, `footprint`, `_top`).
2. **Two kinds of boxes**: static boxes (floor, table, shelves: the current pool) and **dynamic boxes**, whose pose comes from the (imagined) state each step.
3. **Differentiable queries for the dynamic box**: a version of `box_clearance` / `signed_distance` with gradients with respect to both the probe points (robot state) and the box pose. Keep `no_grad` for choosing the nearest static box if useful.
4. **Three probe sets**:
   - robot ↔ static scene (as in SVM);
   - robot ↔ dynamic box: probes on gripper pads, forearms and base, with features as in SVM's formula;
   - box ↔ static scene: probe points on the box (8 corners + face centers) against the table and floor.
5. **Contact geometry for the impulse model**: per contact pair, the distance d_k, normal n_k and contact point from the same queries.
6. **Unit tests**: compare query values and normals against MuJoCo's own contact and distance computations on random poses; check gradients with finite differences.

## 5. Phase D: World model with the object (≈ 2 weeks)

**State:** robot state (as in SVM) + box pose (relative to the base, for invariance) and twist. **Context ξ** adds box mass, inertia, size and friction.

Two variants, both kept: this comparison is a contribution in itself.

| ID | Robot | Box | Contacts |
|---|---|---|---|
| **WM-a (SVM-style)** | learned, conditioned on all probe sets | **learned**: the world model predicts the box state increment directly, conditioned on the probes | implicit |
| **WM-b (TGI-style)** | learned free motion Δ^f + B·J_cᵀ·F̂ (forces at the grippers included) | **analytic rigid-body update** driven by −Σ F̂^grip + Σ F̂^box–scene + gravity; optional learned residual | impulse model for gripper↔box and box↔scene, gated contact probability |

- **Loss**: SVM's normalized 8-step autoregressive state loss (robot + box), + contact BCE, + force loss (WM-b, in units of 100 N).
- **Data balancing**: oversample windows with gripper–box contact and with box–table contact.
- **Diagnostics** (SVM App. C.5/C.6 style): open-loop error at 1/8/32 steps, split into robot / box and by contact class (free, gripper contact, box on table); gradient cosine against simulator finite differences by contact class; force error and phantom-contact rate (WM-b).

**Gate D → E:** 8-step box-pose error small enough that T0 rollouts stay plausible over H = 32 (target to be set after the first measurements).

## 6. Phase E: Privileged policy on T0, first comparison with PPO (≈ 1–2 weeks)

- **Policy**: SVM's encoder → shared decoder. The decoder outputs **high-level commands** (base velocity, EE poses, gripper), which pass through the frozen locomotion policy and EE tracker inside imagination to produce joint targets.
  - Alternative to test if the frozen controllers limit performance: the decoder outputs joint targets directly, as in SVM.
- **Privileged encoder input**: box state relative to the base, goal pose, proprioceptive history.
- **Objective**: SVM's imagined return with critic bootstrap at H = 32; rewards and terminations computed analytically (box-to-goal distance, box held between the grippers, box not dropped, robot not fallen, smoothness).
- **No cuts in v1**; log the cut signal (§8).
- **Compare** with the mjlab PPO baseline: time-to-X% success, final success, drops, falls, GPU-hours, simulator transitions; ≥ 3 seeds. Run both WM-a and WM-b.

**Gate E → F:** at least one world-model variant beats PPO on T0 in GPU-hours at comparable success.

## 7. Phase F: Turn on perception (as early as possible, ≈ 1–2 weeks)

- **Camera**: choose the mount on your robot (base front or between the arms), with a field of view covering the grippers and the table. Use the same camera model in the simulator and in imagination.
- **Render the dynamic box** at its imagined pose, plus the static scene and the robot body (arms included, since they will often occlude the box).
- **One-stage joint training (SVM)**: privileged encoder (box state) + depth encoder sharing the decoder; half the environments and rollouts each; alignment β = 0.1; stop-gradient at the image.
- **Visual policy inputs**: depth image, proprioceptive history, task command (e.g. goal pose or a phase/command signal), but **no box state**.
- **Check**: the visual policy reaches close to the privileged policy's T0 success; compare against SVM's "visual policy only" variant (no privileged half) for the speed-up from joint training.

## 8. Phase G: Harder stages and gradient cuts

| Stage | Task | Contact switches |
|---|---|---|
| T0 | carry (box spawned in the grippers) | none |
| T1 | carry + place + release | box touchdown on the table, release |
| T2 | approach + grasp + lift | gripper contact onset, grasp |
| T3 | full pick-carry-place, random object, start and goal poses | all |

- **Cut signal (always logged)**: fraction of imagined steps after a would-be cut. Turn cuts on (TGI-style, critic bootstrap + likelihood-ratio term) if the T1/T2 gradient diagnostics degrade or the fraction is high.
- **"Bad" events** for later refinement:
  - pad landing on a box edge or corner (sample points on the pad, query the box SDF);
  - box touching down partly over the table edge (TGI's unsupported-share test with the box as the "foot");
  - grasp forces near the friction-cone limit;
  - high impact velocity.
- **Contact-gate softness κ_c sweep in T2**: does some gradient just before contact help the approach?

---

## 9. Ablations (summary)

| ID | Ablation | Question |
|---|---|---|
| A1 | WM-a vs WM-b | do explicit forces + analytic box dynamics beat direct prediction? |
| A2 | probes vs height map for the box | SVM's result, for a moving object |
| A3 | no robot↔box probes | do probes carry the interaction? (analogue of SVM's / TGI's "no terrain" ablation) |
| A4 | gradient cuts on (TGI-style) vs off | T1/T2 |
| A5 | stop-gradient vs gradient through rendering | does SVM's finding hold with a moving object? |
| A6 | joint privileged + visual vs visual only | SVM's 1.7× speed-up for this task? |
| A7 | decoder → frozen controllers vs decoder → joint targets | do the frozen controllers help or limit? |
| A8 | κ_c sweep | gradient before contact (T2) |
| A9 | Muon vs Adam | for this task |
| A10 | horizon H ∈ {16, 32} | trade-off between bias and gradient quality in contact |

## 10. Risks and fallbacks

| Risk | Symptom | Fallback |
|---|---|---|
| PhysX → MuJoCo gap for the frozen controllers | falls or poor tracking in mjlab | fine-tune the controllers in mjlab; adjust contact parameters (friction, solref) |
| EE tracker not differentiable | can't run it inside imagination | damped-least-squares IK in torch, or distill it into an MLP |
| Collision geometry too coarse as spheres/capsules | wrong contacts at the grippers | denser pad sphere sets; separate visual mesh |
| Box prediction drifts over H | box error grows quickly in imagination | WM-b (analytic dynamics); shorter H; more contact data |
| Forces underestimated (TGI's known issue) | box slips in imagination but not in the simulator, or vice versa | data balancing; force-loss weight; per-object friction in ξ |
| Payload hurts the locomotion controller | falls when carrying | wider payload range during controller fine-tuning; base-height/attitude rewards |
| Occlusion by the arms | visual policy loses the box | camera placement; render the arms (as SVM renders the body); short memory in the depth encoder |
| Long horizon of the full task | critic can't bridge phases | phase/command input; staged T0 → T3 |

## 11. Timeline

| Week | Work |
|---|---|
| 1 | Phase A (read + reproduce PHP5) |
| 2–3 | Phase B (port robot, controllers, T0/T1 + PPO baselines in mjlab) |
| 4 | Phase C (geometry for moving boxes + tests) |
| 5–6 | Phase D (WM-a, then WM-b; diagnostics) |
| 7–8 | Phase E (privileged T0, comparison with PPO) |
| 9–10 | Phase F (depth policy, one-stage joint training) |
| 11+ | Phase G (T1 → T3, cuts), ablations |

## 12. References

- Liu, You et al., *Super Visual Mimic: Learning Perceptive Humanoid Control in Hours*, arXiv 2612.23596. Code: github.com/SuperVisualMimic/SuperVisualMimic
- Heyrman & Hutter, *Terrain-Grounded Imagination: A Recipe for Training Perceptive Legged Locomotion through a World Model*, arXiv 2611.41771. Code: github.com/leggedrobotics/terrain-grounded-imagination
- Liao et al., *SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model*, arXiv 2610.28480
- Zakka et al., *mjlab: A lightweight framework for GPU-accelerated robot learning*, arXiv 2601.22074
- You, Liu, Abraham, *Accelerating visual-policy learning through parallel differentiable simulation*, NeurIPS 2025, arXiv 2505.10646 (decoupled rendering)
- Suh et al., *Do Differentiable Simulators Give Better Policy Gradients?*, ICML 2022, arXiv 2202.00817
- Jordan et al., *Muon: An optimizer for hidden layers in neural networks*, 2024
