# Baselines

Off-the-shelf reference implementations, one per method family. Each writes the same common record
(`common/record.py`) as your own implementation, so the evaluator treats them identically.
None of this is your code: say so in the report and leave it out of the code zip (or mark it clearly).

| Family | Baseline | Script | Env | Your implementation |
|---|---|---|---|---|
| Classical | COLMAP (pycolmap 4.2.1) | `classic/run_colmap.py` | `colmap_baseline` | `models/classical/` |
| Neural | Nerfstudio nerfacto | `neural/run_nerfstudio.py` | `nerfstudio_baseline` | `models/neural/` |
| Feed-forward | official VGGT code + `facebook/VGGT-1B` | `feed_forward/run_vggt.py` | `vggt_baseline` | `models/feed-forward/` |

Run everything from `proj/`.

```bash
# classical
/opt/anaconda3/envs/colmap_baseline/bin/python baselines/classic/run_colmap.py \
    --images data/images_all --out data/outputs/colmap/images_all

# feed-forward (~4 min and ~19 GB for 50 views on the M5 Pro via MPS; 105 views won't fit on 24 GB)
/opt/anaconda3/envs/vggt_baseline/bin/python baselines/feed_forward/run_vggt.py \
    --images data/images_50 --out data/outputs/vggt/images_50

# neural: poses come from the COLMAP record and are kept fixed (camera optimizer off).
# On the M5 Pro (MPS), 600 x 800 renders: ~0.33 s/iter, so 30k iters takes ~2.75 h; export takes ~28 s/view,
# ~48 min for 103 views. Stages can run separately (prepare / train / export). For a quick check, use
# `--iters 2000` and `export --max-views 2`.
/opt/anaconda3/envs/nerfstudio_baseline/bin/python baselines/neural/run_nerfstudio.py all \
    --images data/images_all --poses data/outputs/colmap/images_all --out data/outputs/nerfacto/images_all
```

## What each record contains

| | COLMAP | nerfacto | VGGT |
|---|---|---|---|
| frame / scale | COLMAP's | same as the pose source (COLMAP) | camera 0 = world, VGGT's normalized scale |
| `K` | refined shared K, original pixels | pose source's K, original pixels | predicted per image (N x 3 x 3), original pixels |
| `poses_w2c` | estimated | copied from the pose source | predicted |
| `points_xyz` | sparse SfM points | rendered depth, accumulation >= 0.9, unprojected | depth head + predicted cameras, conf >= 50th percentile |
| `depth_maps` | none | z-depth at NeRF resolution | z-depth at 392 x 518 (padding removed) |
| `depth_conf` | none | accumulated opacity | VGGT depth confidence |
| `depth_K` (extra) | none | K for the depth-map pixels | K for the depth-map pixels |

Depth maps are lower resolution than the images. For depth-lift measurements, use `depth_K`, not `K`.
Scale `K` by the resolution ratio to map a pixel clicked in the original image onto the depth map.

## Things to keep straight when comparing

- **VGGT preprocessing.** It uses the repo's `pad` mode (long side 518, white padding), not `crop`,
  because `crop` would cut the top and bottom 25% off the portrait images. If your port uses `crop`, the
  outputs won't match.
- **VGGT precision.** The aggregator runs under fp16 autocast and the heads in fp32, matching the official
  demo. On CUDA the default is bf16 when supported.
- **nerfacto vs vanilla NeRF.** nerfacto uses a hash grid, proposal sampling, appearance embeddings and scene
  contraction. It is a strong NeRF, not a re-run of your architecture. The camera optimizer is off so poses
  are inputs for both.
- **nerfacto depth.** The default `depth` key is the median depth along the ray. `--depth-key expected_depth`
  gives sum w_i t_i, the definition in the plan. Use the same definition as your NeRF, or report both.
- **Nerfstudio + torch 2.6+.** The 1.1.5 checkpoints contain numpy scalars, so `export` allowlists those
  types for `torch.load`. `eval_setup` never picks MPS, so `export` moves the pipeline itself.
  `train` turns off Nerfstudio's periodic evaluation: on MPS it grew memory to 20 GB by step 1000 and
  the Mac swapped (~1 min/iter). Without it, training stays at about 5.4 GB.
- **Pixel centres.** All three use the +0.5 convention (the top-left pixel's centre is (0.5, 0.5)).
  OpenCV uses integer centres. The 0.5 px difference doesn't matter at this scale.
