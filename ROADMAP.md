# Roadmap

This is follow-up work after the course submission (December 2026). Each item lists why it matters, what to build, and how to tell whether it worked, measured against the report numbers: my SfM is at **1.61% mean / 3.28% max relative error** and **1.11 px median reprojection error**, and COLMAP is at 0.45% / 1.21% / 0.76 px.

Items are roughly ordered so each one builds on the ones before it.

---

## Phase 1: Make the SfM code easy to iterate on

### 1.1 Move the notebook logic into modules
- **Why:** every later item changes the pipeline. Running a full notebook to test one change is slow, and it's easy to break something without noticing.
- **Build:** move the logic in `sfm_self.ipynb` into the existing `.py` modules (`features`, `epipolar`, `two_view`, `tracks`, `camera`), plus a `pipeline.py` with one entry point that takes images and K and returns poses, points and tracks. The notebook then only calls that entry point and plots the results.
- **Done when:** the notebook reproduces the report numbers (97 registered images, ~12.3k points, 1.61% mean error) through the new entry point.

### 1.2 Synthetic test scene
- **Why:** on a synthetic scene the answer is known exactly, so each component can be tested on its own.
- **Build:** random 3D points plus a ring of cameras with a known K; project the points, add pixel noise and outliers. Write a test for each stage: F and E recovery, pose recovery up to scale, P3P, and triangulation.
- **Done when:** with zero noise every stage recovers the true values to numerical precision. With noise the error grows gradually as noise increases, with no sudden failures.

### 1.3 Export to `common/record.py`
- **Why:** if every method writes the same record format, one evaluator can score all of them (see 4.1).
- **Done when:** the SfM output saves as a record and loads again without losing anything.

---

## Phase 2: Close the gap to COLMAP

### 2.1 Bundle adjustment ⭐ (highest impact)
- **Why:** the report attributes most of the 1.61% vs 0.45% gap to the missing BA. Without it, error accumulates with every registered image.
- **Concepts:** nonlinear least squares over all camera poses (axis-angle plus translation) and 3D points, minimizing reprojection error. Levenberg–Marquardt, a **sparse Jacobian** (each residual depends on one camera and one point), and a robust loss (Huber or Cauchy) to limit the effect of outliers. The gauge freedom (global rotation, translation and scale) has to be fixed, for example by holding the first camera fixed and fixing the scale.
- **Tools you're allowed to lean on:** `scipy.optimize.least_squares` with `jac_sparsity` (the SciPy cookbook has a BA example to read for structure). A later step could be writing your own LM with the Schur complement.
- **Steps:** (a) one global BA at the end; (b) local BA over the last *k* cameras after each registration; (c) re-triangulate tracks and filter outliers after each BA.
- **Done when:** median reprojection error < 1 px, the inlier-ratio curve no longer decays over the run, and mat/panel errors move closer to the door errors.

### 2.2 Multi-view triangulation
- **Why:** new points are currently triangulated from only two views. Using every registered observation of a track is more accurate and more stable.
- **Build:** N-view DLT, then refine each point on its own by minimizing reprojection error. Extend tracks and merge them as new images are added.
- **Done when:** more points pass the angle and reprojection filters, and the report's "local consistency, global drift" pattern weakens.

### 2.3 Refine the intrinsics
- **Why:** K is computed once from EXIF and held fixed, with no lens distortion. COLMAP refines the focal length and distortion.
- **Build:** add f (and optionally k1, k2 radial distortion) as shared parameters in BA.
- **Done when:** the refined focal length is stable across runs and errors drop. Also compare against a checkerboard calibration as a sanity check.

### 2.4 Stronger robust estimation
- **Build:** adaptive RANSAC iteration counts, then LO-RANSAC (re-estimate with local optimization on the inliers); compare with MAGSAC++ via OpenCV as a reference.
- **Done when:** more images register (97 → closer to COLMAP's 109) with fewer iterations.

---

## Phase 3: Implement the other method families myself

### 3.1 Global SfM
- **Why:** it's the other main classical approach, which the report's intro mentions (GLOMAP).
- **Concepts:** rotation averaging (chordal L2, then robust IRLS), translation averaging or global positioning, then a single global BA.
- **Done when:** it reconstructs the room faster than incremental SfM, with comparable error.

### 3.2 Finish the from-scratch NeRF (`models/neural/nerf.ipynb`)
- **Build:** get it working on synthetic data first (positional encoding, stratified + hierarchical sampling, volume rendering). Then train it on the room using COLMAP poses, and extract expected depth the same way the nerfstudio evaluation does.
- **Done when:** its measurement errors can be compared with Nerfacto (0.70% mean), and the view-spread metric tells the same story.
- **Stretch:** a hash-grid encoding (Instant-NGP style) to make it fast enough for 113 images on a laptop.

### 3.3 Feed-forward
- A full VGGT reimplementation isn't realistic on a laptop. Smaller pieces that are:
  - Run VGGT **with** its BA option on a GPU (Colab or the campus cluster) and measure how much BA helps a feed-forward method.
  - Use VGGT's predicted poses as initialization for my own BA from 2.1: a hybrid of feed-forward and classical.
  - Add DUSt3R/MASt3R as more feed-forward baselines.

---

## Phase 4: Better evaluation

### 4.1 One evaluator for every method
- Read every method's `record.py` output in one script: endpoint triangulation or ray lifting, leave-one-out scaling, and a results table plus figures that match the report, generated automatically.

### 4.2 More data and more metrics
- More scenes (a larger room, a textureless hallway), more tape-measured lengths, and a second capture of the same room to measure repeatability.
- Sensitivity to the number of views (for example 10 / 20 / 40 / 113 images), which was in the original plan.
- Pose accuracy against COLMAP as pseudo ground truth (ATE after Sim(3) alignment).

### 4.3 Reproducibility
- A command-line script per method (the notebooks become just for figures), a config file for thresholds, and `pip freeze` lock files in `proj/envs/`.
