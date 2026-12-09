"""
NeRF baseline: Nerfstudio's nerfacto trained on the same images with FIXED poses from a pose-source record
(default: the COLMAP baseline), then depth rendered for every training view and exported to the common record.

This is the reference for your own NeRF: same poses in, same depth-extraction idea out
(expected/median ray depth -> filter by accumulated opacity -> unproject -> fuse).

Three stages (run all with `all`, or one at a time):
  prepare  pose-source record + images -> <out>/ns_data/{images/, transforms.json}
           images resized to --long-side; poses converted OpenCV w2c -> OpenGL c2w (Nerfstudio's convention)
  train    ns-train nerfacto with the camera optimizer OFF (poses stay exactly as given, like your NeRF)
           and eval-mode "all" (every image is a training image, so every view gets a depth map)
  export   render depth + accumulation + rgb for every view, map points back into the pose-source frame,
           write record.npz / meta.json / points.ply in --out

Frames: Nerfstudio re-centres, re-orients and re-scales the poses internally (dataparser_transform,
dataparser_scale). export undoes that exactly, so points, poses and depth maps are in the SAME frame and
scale as the pose-source record (e.g. COLMAP units). Depth maps are OpenCV z-depth (not ray distance).

Outputs in --out:
  ns_data/                 Nerfstudio dataset
  ns_runs/                 Nerfstudio training run (config.yml, checkpoints)
  record.npz, meta.json    common record
      K           3 x 3 from the pose source (ORIGINAL image pixels)
      poses_w2c   copied from the pose source (registered images only)
      points_xyz  fused cloud from rendered depth, filtered by accumulation
      depth_maps  N x h x w at the NeRF resolution, NaN where filtered; depth_conf = accumulation
      extra: depth_K (3 x 3 for depth_maps' pixels), psnr_per_view
  points.ply

Usage (nerfstudio_baseline env, from proj/):
  /opt/anaconda3/envs/nerfstudio_baseline/bin/python baselines/neural/run_nerfstudio.py all \
      --images data/images_all --poses data/outputs/colmap/images_all --out data/outputs/nerfacto/images_all
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # proj/ on the path
from common.record import load_record, save_record  # noqa: E402

OPENCV_TO_OPENGL = np.diag([1.0, -1.0, -1.0, 1.0])  # camera axes: (x right, y down, z fwd) -> (x right, y up, z back)


# ---------------- prepare ----------------

def prepare(args):
    images_dir = Path(args.images).resolve()
    src = load_record(args.poses)
    names = src["image_names"]
    K = np.asarray(src["K"], dtype=np.float64)
    assert K.shape == (3, 3), "prepare expects one shared K in the pose-source record"
    poses_w2c = src["poses_w2c"]

    W, H = Image.open(images_dir / names[0]).size
    s = min(1.0, args.long_side / max(W, H))
    w, h = round(W * s), round(H * s)
    sx, sy = w / W, h / H

    data = Path(args.out).resolve() / "ns_data"
    if data.exists():
        if not args.overwrite:
            raise SystemExit(f"{data} exists; pass --overwrite to rebuild it")
        shutil.rmtree(data)
    (data / "images").mkdir(parents=True)

    frames = []
    for n, w2c in zip(names, poses_w2c):
        img = Image.open(images_dir / n).convert("RGB")
        assert img.size == (W, H), f"{n} has size {img.size}, expected {(W, H)}"
        img.resize((w, h), Image.Resampling.LANCZOS).save(data / "images" / n, quality=95)
        c2w = np.linalg.inv(w2c) @ OPENCV_TO_OPENGL
        frames.append({"file_path": f"images/{n}", "transform_matrix": c2w.tolist()})

    transforms = {
        "camera_model": "OPENCV",
        "w": w, "h": h,
        # pixel centres at +0.5 in both COLMAP and Nerfstudio, so pure scaling is exact
        "fl_x": K[0, 0] * sx, "fl_y": K[1, 1] * sy, "cx": K[0, 2] * sx, "cy": K[1, 2] * sy,
        "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0,
        "frames": frames,
    }
    (data / "transforms.json").write_text(json.dumps(transforms, indent=2))
    (data / "source.json").write_text(json.dumps({
        "pose_source": str(Path(args.poses).resolve()), "images_dir": str(images_dir),
        "original_size": [W, H], "size": [w, h], "scale_x": sx, "scale_y": sy}, indent=2))
    print(f"prepared {len(frames)} views at {w} x {h} in {data}")


# ---------------- train ----------------

def train(args):
    out = Path(args.out).resolve()
    data = out / "ns_data"
    runs = out / "ns_runs"
    cmd = [
        str(Path(sys.executable).parent / "ns-train"), "nerfacto",
        "--data", str(data),
        "--output-dir", str(runs),
        "--experiment-name", "nerfacto",
        "--timestamp", "run",
        "--max-num-iterations", str(args.iters),
        "--machine.seed", str(args.seed),
        "--machine.device-type", args.device,
        "--pipeline.model.camera-optimizer.mode", "off",   # poses are inputs, not variables
        "--vis", "tensorboard",
        # no evaluation during training: with eval-mode "all" it only re-renders training views, and the
        # full-image renders make MPS memory grow until the machine swaps (seen: 20 GB at step 1000)
        "--steps-per-eval-batch", str(10 * args.iters),
        "--steps-per-eval-image", str(10 * args.iters),
        "--steps-per-eval-all-images", str(10 * args.iters),
        "--viewer.quit-on-train-completion", "True",
        "--logging.local-writer.enable", "True",
        "nerfstudio-data",
        "--downscale-factor", "1",       # images were already resized by `prepare`
        "--eval-mode", "all",
    ]
    if (runs / "nerfacto" / "nerfacto" / "run").exists():
        if not args.overwrite:
            raise SystemExit(f"{runs} has a run already; pass --overwrite to retrain")
        shutil.rmtree(runs / "nerfacto" / "nerfacto" / "run")
    print(" ".join(cmd))
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True)
    (out / "train_time.json").write_text(json.dumps({"train_s": time.perf_counter() - t0, "iters": args.iters,
                                                     "device": args.device}))


# ---------------- export ----------------

def export(args):
    import torch
    from nerfstudio.utils.eval_utils import eval_setup

    out = Path(args.out).resolve()
    config = out / "ns_runs" / "nerfacto" / "nerfacto" / "run" / "config.yml"
    src = load_record(args.poses)
    info = json.loads((out / "ns_data" / "source.json").read_text())
    K = np.asarray(src["K"], dtype=np.float64)
    pose_of = dict(zip(src["image_names"], src["poses_w2c"]))

    t0 = time.perf_counter()
    # Nerfstudio 1.1.5 checkpoints contain numpy scalars, which torch >= 2.6's weights_only load refuses.
    # The checkpoint is the one `train` just wrote, so allowlist exactly those numpy types.
    torch.serialization.add_safe_globals([np.core.multiarray.scalar, np.dtype, type(np.dtype(np.float64))])
    _, pipeline, ckpt, step = eval_setup(config, test_mode="inference")
    # eval_setup always loads on CUDA if present, else CPU (never MPS), so move the pipeline ourselves
    device = torch.device(args.device if args.device != "mps" or torch.backends.mps.is_available() else "cpu")
    pipeline.to(device)
    model = pipeline.model.eval()
    dpo = pipeline.datamanager.train_dataparser_outputs
    cameras = dpo.cameras.to(device)
    T = dpo.dataparser_transform.double().cpu().numpy()    # 3 x 4: p_ns = scale * (T[:, :3] p + T[:, 3])
    scale = float(dpo.dataparser_scale)
    ns_names = [Path(p).name for p in dpo.image_filenames]
    names = [n for n in src["image_names"] if n in set(ns_names)][: args.max_views]
    print(f"loaded step {step}; rendering {len(names)} views")

    # check the frame inversion: Nerfstudio's camera centres mapped back must equal the pose source's
    c_ns = dpo.cameras.camera_to_worlds[:, :3, 3].double().numpy()
    c_back = (c_ns / scale - T[:, 3]) @ T[:, :3]
    c_src = np.stack([-pose_of[n][:3, :3].T @ pose_of[n][:3, 3] for n in ns_names])
    frame_err = float(np.abs(c_back - c_src).max())
    print(f"frame check: max camera-centre error after undoing the dataparser transform {frame_err:.2e}")
    assert frame_err < 1e-3 * np.ptp(c_src, axis=0).max(), "dataparser transform inversion is wrong"

    w, h = info["size"]
    K_depth = np.diag([info["scale_x"], info["scale_y"], 1.0]) @ K
    depth_maps = np.full((len(names), h, w), np.nan, np.float32)
    acc_maps = np.zeros((len(names), h, w), np.float32)
    xyz_all, rgb_all, psnr = [], [], []

    for k, n in enumerate(names):
        ci = ns_names.index(n)
        with torch.no_grad():
            bundle = cameras.generate_rays(camera_indices=ci, keep_shape=True)
            outs = model.get_outputs_for_camera_ray_bundle(bundle)
        ray_d = outs[args.depth_key][..., 0].float().cpu().numpy().astype(np.float64)     # distance along the unit ray, ns units
        acc = outs["accumulation"][..., 0].float().cpu().numpy()
        rgb = outs["rgb"].clamp(0, 1).float().cpu().numpy()
        o = bundle.origins.float().cpu().numpy().astype(np.float64)
        d = bundle.directions.float().cpu().numpy().astype(np.float64)
        assert ray_d.shape == (h, w), f"rendered {ray_d.shape}, expected {(h, w)}"

        # ns world -> pose-source world: p = R^T (p_ns / scale - t)
        p_ns = o + d * ray_d[..., None]
        p = (p_ns / scale - T[:, 3]) @ T[:, :3]
        # z-depth in the pose source's OpenCV camera
        w2c = pose_of[n]
        z = p @ w2c[2, :3] + w2c[2, 3]

        gt = np.asarray(Image.open(out / "ns_data" / "images" / n).convert("RGB"), np.float32) / 255.0
        psnr.append(float(-10 * np.log10(np.mean((rgb - gt) ** 2))))

        valid = (acc >= args.min_accumulation) & (z > 0)
        depth_maps[k][valid] = z[valid]
        acc_maps[k] = acc
        xyz_all.append(p[valid])
        rgb_all.append((rgb[valid] * 255).round().astype(np.uint8))
        if k % 10 == 0 or k == len(names) - 1:
            print(f"  view {k + 1}/{len(names)} {n}: PSNR {psnr[-1]:.2f} dB, valid {valid.mean():.0%}, "
                  f"{(time.perf_counter() - t0) / (k + 1):.1f} s/view", flush=True)

    xyz = np.concatenate(xyz_all)
    rgb = np.concatenate(rgb_all)
    n_valid = len(xyz)
    if n_valid > args.max_points:
        sel = np.random.default_rng(args.seed).choice(n_valid, args.max_points, replace=False)
        xyz, rgb = xyz[sel], rgb[sel]
    export_s = time.perf_counter() - t0

    poses = np.stack([pose_of[n] for n in names])
    train_info = json.loads((out / "train_time.json").read_text()) if (out / "train_time.json").exists() else {}
    import nerfstudio
    meta = {
        "method": "nerfacto",
        "nerfstudio_version": getattr(nerfstudio, "__version__", "unknown"),
        "torch_version": torch.__version__,
        "pose_source": str(Path(args.poses).resolve()),
        "pose_source_method": src["meta"].get("method"),
        "camera_optimizer": "off",
        "checkpoint": str(ckpt), "step": int(step),
        "render_size": [w, h],
        "depth_key": args.depth_key,
        "min_accumulation": args.min_accumulation,
        "num_input_images": len(names),
        "num_registered": len(names),
        "num_valid_pixels": int(n_valid),
        "num_points": int(len(xyz)),
        "psnr_train_views_mean": float(np.mean(psnr)),
        "frame_check_max_err": frame_err,
        "dataparser_scale": scale,
        "timings_s": {"train_s": train_info.get("train_s"), "export_s": export_s},
        "args": vars(args),
        "convention": "same frame/scale as the pose source; poses_w2c OpenCV; depth_maps OpenCV z-depth at "
                      "NeRF resolution (depth_K); depth_conf = accumulated opacity; pixel centres at +0.5",
    }
    save_record(out, names, K, poses, xyz, points_rgb=rgb, depth_maps=depth_maps, depth_conf=acc_maps,
                meta=meta, extra={"depth_K": K_depth, "psnr_per_view": np.array(psnr)})
    write_ply(out / "points.ply", xyz, rgb)
    print(f"\n{len(names)} views, mean PSNR {np.mean(psnr):.2f} dB, {n_valid} valid pixels -> {len(xyz)} points")
    print(f"wrote record to {out}")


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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["prepare", "train", "export", "all"])
    ap.add_argument("--images", default=None, help="folder with the ORIGINAL-resolution images (prepare)")
    ap.add_argument("--poses", required=True, help="pose-source record dir, e.g. data/outputs/colmap/images_all")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--long-side", type=int, default=800, help="NeRF training resolution (long side, px)")
    ap.add_argument("--iters", type=int, default=30000, help="nerfacto default is 30000")
    ap.add_argument("--device", default="mps", choices=["cuda", "mps", "cpu"])
    ap.add_argument("--depth-key", default="depth", choices=["depth", "expected_depth"],
                    help="nerfacto's 'depth' is the median depth along the ray; 'expected_depth' = sum w_i t_i")
    ap.add_argument("--min-accumulation", type=float, default=0.9,
                    help="keep pixels whose accumulated opacity is at least this")
    ap.add_argument("--max-views", type=int, default=None, help="export: render only the first N views (quick check)")
    ap.add_argument("--max-points", type=int, default=2_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.stage in ("prepare", "all"):
        if not args.images:
            ap.error("--images is required for prepare")
        prepare(args)
    if args.stage in ("train", "all"):
        train(args)
    if args.stage in ("export", "all"):
        export(args)


if __name__ == "__main__":
    main()
