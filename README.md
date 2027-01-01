# How Accurate Is 3D Reconstruction, Really?

**Measuring real-world geometric accuracy of classical, radiance-field, and feed-forward 3D reconstruction from ordinary phone photos**

Jonathan Wang · CS 444 Deep Learning for Computer Vision, UIUC · Fall 2026

📄 **[Read the report (PDF)](reports/main.pdf)** · 🗺️ **[Roadmap](ROADMAP.md)**

---

I help with my dad's real estate business, and measuring rooms by hand is tedious. That raised a question: **how accurately can real dimensions be recovered from a handful of ordinary interior photos?** 3D reconstruction methods are usually judged by how good their renders look. Here I judge them by whether their *measurements* are right.

I captured 113 iPhone photos of a living room, tape-measured four lengths as ground truth, and ran the same photos through four methods:

| Category | Method | How I used it |
|---|---|---|
| Classical | **Incremental SfM, implemented from scratch** (NumPy + OpenCV SIFT) | My own implementation |
| Classical | COLMAP (pycolmap) | Baseline |
| Radiance field | NeRF / Nerfacto (nerfstudio, 30k iters, COLMAP poses) | Baseline |
| Feed-forward | VGGT-1B (pretrained, one forward pass, no BA) | Baseline |

Every method goes through one evaluator: triangulate (or ray-lift) the annotated endpoints, fix scale with **leave-one-out median scaling**, and compare the predicted lengths with the tape-measured ones.

<p align="center"><img src="reports/fig/pipeline.png" width="720" alt="Evaluation pipeline"></p>

## Results

Relative error of the predicted lengths across four tape-measured lengths (door top 31.75 in, door height 79.26 in, mat width 29.5 in, door-panel diagonal 27.0 in):

| Method | Mean rel. error | Median rel. error | Max rel. error | Registered images | Median reproj. error |
|---|---:|---:|---:|---:|---:|
| **My SfM** | 1.61% | 1.43% | 3.28% | 97 / 113 | 1.11 px |
| COLMAP | **0.45%** | 0.20% | 1.21% | 109 / 113 | 0.76 px |
| VGGT | 0.58% | 0.56% | **0.86%** | n/a | n/a |
| NeRF (Nerfacto) | 0.70% | **0.09%** | 2.57% | n/a | n/a |

At the 79-inch door, ~1.2% works out to about one inch.

**Takeaways**

- **COLMAP wins on average.** It follows the same incremental recipe as my SfM, but adds local and global **bundle adjustment** and refines the intrinsics. That is most of the gap between 0.45% and 1.61%.
- **My SfM is accurate locally but drifts.** Both door measurements land within 0.33%. The mat and panel lengths, in other parts of the scene, are off by 2.5–3.3%. Without BA, pose and triangulation errors build up as images are added, which also shows in the falling PnP inlier ratio.
- **VGGT is the most consistent.** It has the lowest worst-case error and comes close to COLMAP's mean, with no per-scene optimization at all.
- **Good renders don't guarantee correct geometry.** NeRF has the best median but fails on the panel diagonal, where its depth spread across views reaches 46%. It is accurate when it works and unreliable when it doesn't.

<table>
<tr>
<td align="center"><img src="reports/fig/point_cloud.png" width="340"><br><sub>My SfM</sub></td>
<td align="center"><img src="reports/fig/point_cloud_colmap.png" width="340"><br><sub>COLMAP</sub></td>
</tr>
<tr>
<td align="center"><img src="reports/fig/point_cloud_vggt.png" width="340"><br><sub>VGGT</sub></td>
<td align="center"><img src="reports/fig/point_cloud_nerf.png" width="340"><br><sub>NeRF (Nerfacto)</sub></td>
</tr>
</table>

## My SfM implementation

[`proj/models/classical/sfm_self.ipynb`](proj/models/classical/sfm_self.ipynb) implements the full incremental pipeline from scratch. OpenCV is used only for SIFT, descriptor matching and the homography test.

- **Pairwise geometry:** ratio test plus mutual nearest neighbor, then the **normalized 8-point algorithm in RANSAC** scored by Sampson distance. `E = KᵀFK`, projected to singular values (1, 1, 0), and the pose is recovered by a cheirality check.
- **Tracks:** pairwise inliers are linked into multi-view tracks with **union-find** ([`check_adjacency.py`](proj/models/classical/check_adjacency.py)).
- **Initialization:** the initial pair must have a median triangulation angle ≥ 16°, a low homography fit (to reject pure rotation or a planar scene) and strong E/F agreement.
- **Registration:** **P3P** (quartic solve, then Kabsch) in RANSAC, followed by DLT triangulation with reprojection, depth and angle filters.
- **Not yet implemented:** bundle adjustment. That is the first item on the [roadmap](ROADMAP.md).

<p align="center"><img src="reports/fig/sfm_keypoints_matches.png" width="640" alt="SIFT keypoints and RANSAC inliers"></p>

## Repository layout

```
proj/
  models/classical/      my incremental SfM
    sfm_self.ipynb         final pipeline + evaluation (results above)
    sfm_pipeline.ipynb     earlier modular version built on the .py modules
    features.py epipolar.py two_view.py tracks.py camera.py sfm_utils.py check_adjacency.py
  models/neural/
    nerf.ipynb             from-scratch NeRF, work in progress (not yet run on the room)
  baselines/
    classic/               COLMAP reconstruction + figures (pycolmap)
    neural/                nerfstudio Nerfacto evaluation + point cloud export
    feed_forward/          VGGT inference + evaluation (uses the official demo code)
  common/record.py       shared reconstruction record format (poses, K, points)
  scripts/
    select_images.py       EXIF-consistent, sharpness-filtered subset; strips GPS metadata
    annotate_points.py     click measurement endpoints and save them to JSON
  envs/                  one conda env per stack + setup guide
reports/                 CVPR-format LaTeX report (main.pdf) and proposal
```

## Reproducing

1. Create the conda envs: see [`proj/envs/README.md`](proj/envs/README.md). Four envs are needed because COLMAP, VGGT and nerfstudio pin conflicting versions of pycolmap, numpy and torch.
2. Put your images in `proj/data/inputs_large/`. Use `scripts/select_images.py` to downsample them and strip metadata. Then click the measurement endpoints with `scripts/annotate_points.py`, which writes `proj/data/annotations/inputs_large.json`.
3. Run the notebooks from their own directories. They use paths relative to `proj/data`.

The captured images are not included because they show a private residence.

## Limitations

- One scene and four measured lengths. The numbers show trends; they are not a benchmark.
- The intrinsics are computed from EXIF and held fixed for my SfM.
- VGGT runs without bundle adjustment because of memory limits on a laptop.

## AI usage

The SfM implementation is my own. I used AI assistants to explain concepts (the 8-point algorithm, P3P, intrinsics), to debug, to write throwaway scripts that checked my data structures, and to navigate the nerfstudio and VGGT APIs. The details are in the AI Usage section of the [report](reports/main.pdf).
