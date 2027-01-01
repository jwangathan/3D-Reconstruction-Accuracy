"""
Export a point cloud from a trained nerfacto model WITHOUT nerfstudio's exporter
(its pymeshlab/open3d imports segfault next to torch on this Mac).

Same idea as `ns-export pointcloud`: render depth for training cameras, unproject
origin + depth * direction, keep confident pixels, subsample. Points are mapped back to
the transforms.json world frame (undoing nerfstudio's dataparser transform), so they line
up with the camera poses in data/nerfstudio_processed/transforms.json.

Usage (nerfstudio env, from proj/):
  DYLD_LIBRARY_PATH=/opt/anaconda3/envs/nerfstudio/lib TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 /opt/anaconda3/envs/nerfstudio/bin/python \
      baselines/neural/export_nerf_pc.py CONFIG.yml OUT_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

EVERY_NTH_CAMERA = 4      # render every 4th training camera
DOWNSCALE = 0.25          # render at 1/4 resolution (240 x 320 for 960 x 1280 images)
MIN_ACCUMULATION = 0.95   # keep rays whose opacity reached at least this (drops sky/empty rays)
NUM_POINTS = 100_000      # same count as the VGGT cloud


def write_ply(path, xyz, rgb):
    with open(path, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\n"
                 "property float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
        rec = np.empty(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                        ("r", "u1"), ("g", "u1"), ("b", "u1")])
        rec["x"], rec["y"], rec["z"] = xyz.T
        rec["r"], rec["g"], rec["b"] = rgb.T
        f.write(rec.tobytes())


def main():
    from nerfstudio.utils.eval_utils import eval_setup

    config_path, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    config, pipeline, _, _ = eval_setup(config_path, test_mode="inference")
    model = pipeline.model.eval()
    cameras = pipeline.datamanager.train_dataset.cameras
    idxs = list(range(0, len(cameras), EVERY_NTH_CAMERA))
    print(f"rendering {len(idxs)} of {len(cameras)} cameras at {DOWNSCALE}x resolution")

    pts, cols = [], []
    for k, i in enumerate(idxs):
        cam = cameras[i : i + 1]
        cam.rescale_output_resolution(DOWNSCALE)
        cam = cam.to(model.device)
        bundle = cam.generate_rays(camera_indices=0, keep_shape=True)
        with torch.no_grad():
            out = model.get_outputs_for_camera_ray_bundle(bundle)
        keep = (out["accumulation"][..., 0] >= MIN_ACCUMULATION)
        o = bundle.origins[keep]
        d = bundle.directions[keep]
        depth = out["depth"][keep]  # nerfacto's depth is distance along the (unit) ray direction
        pts.append((o + d * depth).cpu().numpy())
        cols.append((out["rgb"][keep].clamp(0, 1) * 255).round().byte().cpu().numpy())
        print(f"  [{k + 1}/{len(idxs)}] camera {i}: {int(keep.sum())} points")

    xyz = np.concatenate(pts)
    rgb = np.concatenate(cols)
    rng = np.random.default_rng(0)
    if len(xyz) > NUM_POINTS:
        sel = rng.choice(len(xyz), NUM_POINTS, replace=False)
        xyz, rgb = xyz[sel], rgb[sel]

    # undo the dataparser transform: p_ns = scale * (R p + t)  ->  p = R^T (p_ns / scale - t)
    dp = json.loads((config_path.parent / "dataparser_transforms.json").read_text())
    T, s = np.array(dp["transform"]), dp["scale"]
    xyz_world = (xyz / s - T[:, 3]) @ T[:, :3]

    write_ply(out_dir / "point_cloud.ply", xyz_world, rgb)
    print(f"wrote {len(xyz_world)} points to {out_dir / 'point_cloud.ply'} (transforms.json world frame)")


if __name__ == "__main__":  # needed: nerfstudio's datamanager spawns worker processes
    main()
