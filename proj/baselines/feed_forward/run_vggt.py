"""
VGGT baseline (official facebookresearch/vggt code + facebook/VGGT-1B weights): one forward pass over
all images -> cameras, depth maps, confidences, point map, then export to the common record.

This is the reference for your own VGGT port / post-processing: same images, same record format.
Everything here uses the authors' network code; only the pre/post-processing is written in this file.

Preprocessing ("pad", the repo's mode that keeps the whole image): resize so the LONG side is 518 px and
the short side is the nearest multiple of 14, then pad the short side to 518 with white. For the
1200 x 1600 portrait images that is 392 x 518 content + 63 px white on the left and right.
The padding is removed from every output; intrinsics are mapped back analytically.

Outputs in --out:
  record.npz, meta.json   common record (see common/record.py)
      K           N x 3 x 3  VGGT's predicted intrinsics, in pixels of the ORIGINAL images (e.g. 1200 x 1600)
      poses_w2c   N x 4 x 4  world = first image's camera frame, OpenCV axes, VGGT's normalized scale
      points_xyz  depth-head points (depth + predicted camera, unprojected), confidence filtered
      depth_maps  N x h x w  z-depth at MODEL resolution (padding removed), NaN where filtered out
      depth_conf  N x h x w
      extra: depth_K (N x 3 x 3, intrinsics for depth_maps' pixels), pointmap_xyz / pointmap_conf
             (point-head output, same h x w, only with --save-pointmap)
  points.ply              the filtered point cloud (MeshLab / CloudCompare / Open3D)

Usage (vggt_baseline env, from proj/):
  /opt/anaconda3/envs/vggt_baseline/bin/python baselines/feed_forward/run_vggt.py \
      --images data/images_50 --out data/outputs/vggt/images_50
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # proj/ on the path
from common.record import save_record  # noqa: E402

from vggt.models.vggt import VGGT  # noqa: E402
from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402

PATCH = 14
TARGET = 518


# ---------------- preprocessing ----------------

def load_padded(paths, target=TARGET):
    """
    Same as vggt.utils.load_fn.load_and_preprocess_images(mode="pad") but also returns, per image,
    the geometry needed to undo it: (scale_x, scale_y, pad_left, pad_top, content_w, content_h).
    Returns images (S, 3, target, target) in [0, 1] and a list of those tuples.
    """
    tensors, geo = [], []
    for p in paths:
        img = Image.open(p).convert("RGB")
        W, H = img.size
        if W >= H:
            new_w = target
            new_h = round(H * (target / W) / PATCH) * PATCH
        else:
            new_h = target
            new_w = round(W * (target / H) / PATCH) * PATCH
        img = img.resize((new_w, new_h), Image.Resampling.BICUBIC)
        x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
        pad_top = (target - new_h) // 2
        pad_left = (target - new_w) // 2
        x = torch.nn.functional.pad(x, (pad_left, target - new_w - pad_left, pad_top, target - new_h - pad_top),
                                    mode="constant", value=1.0)
        tensors.append(x)
        geo.append((new_w / W, new_h / H, pad_left, pad_top, new_w, new_h))
    return torch.stack(tensors), geo


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pick_dtype(name, device):
    if name == "fp32" or device.type == "cpu":
        return torch.float32
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    # auto: what the official demo does on CUDA; fp16 elsewhere
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    return torch.float16


def peak_memory_gb(device):
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / 1e9
    if device.type == "mps":
        return torch.mps.driver_allocated_memory() / 1e9  # current driver allocation, not a true peak
    return None


# ---------------- geometry ----------------

def orthonormalize(R):
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def unproject(depth, K, w2c):
    """depth (h, w) z-depth, K (3, 3), w2c (4, 4) -> (h, w, 3) world points. Pixel centres at +0.5 (VGGT/COLMAP)."""
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    x = (u - K[0, 2]) / K[0, 0] * depth
    y = (v - K[1, 2]) / K[1, 1] * depth
    Xc = np.stack([x, y, depth], axis=-1)
    R, t = w2c[:3, :3], w2c[:3, 3]
    return (Xc - t) @ R  # R^T (Xc - t)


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


# ---------------- main ----------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="folder with images + manifest.json")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--subset", default=None,
                    help="optional JSON file with a list of image names (a view subset); default: all in the manifest")
    ap.add_argument("--max-views", type=int, default=None, help="use only the first N images (memory test)")
    ap.add_argument("--checkpoint", default="facebook/VGGT-1B", help="Hugging Face repo id or local folder")
    ap.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp32", "fp16", "bf16"],
                    help="autocast dtype for the forward pass (heads' outputs are cast to fp32 afterwards)")
    ap.add_argument("--conf-percentile", type=float, default=50.0,
                    help="drop pixels whose depth confidence is below this percentile over ALL views "
                         "(the official demo's default filter is 50)")
    ap.add_argument("--min-conf", type=float, default=1.0 + 1e-3,
                    help="also drop pixels with confidence below this (VGGT confidence is 1 + exp(x) >= 1)")
    ap.add_argument("--max-points", type=int, default=2_000_000, help="random subsample of the fused cloud")
    ap.add_argument("--save-pointmap", action="store_true", help="also store the point-head maps (large)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    images_dir = Path(args.images).resolve()
    out = Path(args.out).resolve()
    manifest = json.loads((images_dir / "manifest.json").read_text())
    names = manifest["image_names"]
    if args.subset:
        wanted = set(json.loads(Path(args.subset).read_text()))
        names = [n for n in names if n in wanted]
    if args.max_views:
        names = names[: args.max_views]
    K_manifest = np.array(manifest["K"])

    device = pick_device(args.device)
    dtype = pick_dtype(args.dtype, device)
    torch.manual_seed(args.seed)
    print(f"{len(names)} images, device {device}, autocast dtype {dtype}")
    timings = {}

    # 1. model
    t0 = time.perf_counter()
    model = VGGT.from_pretrained(args.checkpoint).to(device).eval()
    timings["load_model_s"] = time.perf_counter() - t0

    # 2. images
    t0 = time.perf_counter()
    images, geo = load_padded([images_dir / n for n in names])
    images = images.to(device)
    timings["preprocess_s"] = time.perf_counter() - t0
    S, _, Hm, Wm = images.shape

    # 3. forward pass (one pass over all views: they all attend to each other)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    # Same split as the official demo: the aggregator (the big transformer) under autocast, the heads in
    # fp32. VGGT.forward only disables *CUDA* autocast around the heads, so on MPS we call the parts here.
    with torch.no_grad():
        x = images[None]
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype != torch.float32):
            tokens, ps_idx = model.aggregator(x)
        tokens = [None if t is None else t.float() for t in tokens]  # unused layers are None
        pred = {"pose_enc": model.camera_head(tokens)[-1]}
        pred["depth"], pred["depth_conf"] = model.depth_head(tokens, images=x, patch_start_idx=ps_idx)
        pred["world_points"], pred["world_points_conf"] = model.point_head(tokens, images=x, patch_start_idx=ps_idx)
        del tokens
        extrinsic, intrinsic = pose_encoding_to_extri_intri(pred["pose_enc"].float(), (Hm, Wm))
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
    timings["forward_s"] = time.perf_counter() - t0
    mem = peak_memory_gb(device)
    print(f"forward: {timings['forward_s']:.1f} s" + (f", memory {mem:.1f} GB" if mem else ""))

    extr = extrinsic[0].float().cpu().numpy().astype(np.float64)          # S x 3 x 4 world-to-camera, OpenCV
    intr = intrinsic[0].float().cpu().numpy().astype(np.float64)          # S x 3 x 3, model (padded 518 x 518) pixels
    depth = pred["depth"][0, ..., 0].float().cpu().numpy()   # S x Hm x Wm
    dconf = pred["depth_conf"][0].float().cpu().numpy()
    wpts = pred["world_points"][0].float().cpu().numpy()     # S x Hm x Wm x 3
    wconf = pred["world_points_conf"][0].float().cpu().numpy()
    rgb_model = (images.permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8)
    del pred, model, images

    # 4. undo the padding and map intrinsics back to the original images
    t0 = time.perf_counter()
    sx, sy, pl, pt, cw, ch = geo[0]
    assert all(g == geo[0] for g in geo), "all images must have the same size (one shared preprocessing)"
    crop = (slice(None), slice(pt, pt + ch), slice(pl, pl + cw))
    depth, dconf, rgb_model = depth[crop], dconf[crop], rgb_model[crop]
    wpts, wconf = wpts[crop], wconf[crop]

    poses = np.zeros((S, 4, 4))
    K_depth = np.zeros((S, 3, 3))
    K_orig = np.zeros((S, 3, 3))
    for k in range(S):
        poses[k, :3, :3] = orthonormalize(extr[k, :, :3])
        poses[k, :3, 3] = extr[k, :, 3]
        poses[k, 3, 3] = 1.0
        Kd = intr[k].copy()
        Kd[0, 2] -= pl
        Kd[1, 2] -= pt
        K_depth[k] = Kd
        K_orig[k] = np.diag([1 / sx, 1 / sy, 1.0]) @ Kd   # pixel centres at +0.5, so pure scaling is exact

    # 5. confidence filter + unprojection (depth head + predicted cameras, as the authors recommend)
    thr = max(np.percentile(dconf, args.conf_percentile), args.min_conf)
    valid = dconf >= thr
    depth_out = np.where(valid, depth, np.nan).astype(np.float32)
    xyz = np.concatenate([unproject(depth[k], K_depth[k], poses[k])[valid[k]] for k in range(S)])
    rgb = np.concatenate([rgb_model[k][valid[k]] for k in range(S)])
    n_valid = len(xyz)
    if len(xyz) > args.max_points:
        sel = np.random.default_rng(args.seed).choice(len(xyz), args.max_points, replace=False)
        xyz, rgb = xyz[sel], rgb[sel]
    timings["postprocess_s"] = time.perf_counter() - t0

    # 6. sanity numbers: how far is VGGT's focal from the EXIF estimate, and do the two point sources agree?
    f_vggt = K_orig[:, [0, 1], [0, 1]].mean(axis=1)
    f_exif = K_manifest[0, 0]
    pm_vs_depth = np.linalg.norm(wpts[valid] - np.concatenate(
        [unproject(depth[k], K_depth[k], poses[k])[valid[k]] for k in range(S)]), axis=1)
    scene_size = np.linalg.norm(np.percentile(xyz, 95, axis=0) - np.percentile(xyz, 5, axis=0))

    meta = {
        "method": "vggt",
        "checkpoint": args.checkpoint,
        "torch_version": torch.__version__,
        "device": str(device),
        "dtype": str(dtype),
        "images_dir": str(images_dir),
        "num_input_images": len(names),
        "num_registered": len(names),  # VGGT always outputs a camera for every image
        "model_input": {"size": [Wm, Hm], "content_size": [cw, ch], "pad_left": pl, "pad_top": pt,
                        "scale_x": sx, "scale_y": sy, "mode": "pad (white)"},
        "depth_map_size": [cw, ch],
        "conf_threshold": float(thr),
        "conf_percentile": args.conf_percentile,
        "num_valid_pixels": int(n_valid),
        "num_points": int(len(xyz)),
        "focal_exif_px": float(f_exif),
        "focal_vggt_px_median": float(np.median(f_vggt)),
        "focal_vggt_px_range": [float(f_vggt.min()), float(f_vggt.max())],
        "pointmap_vs_depth_median_dist": float(np.median(pm_vs_depth)),
        "scene_extent_5_95": float(scene_size),
        "peak_memory_gb": mem,
        "timings_s": timings,
        "args": vars(args),
        "convention": "poses_w2c world-to-camera, OpenCV axes, world = camera 0, VGGT normalized scale; "
                      "K in original-image pixels, depth_K in depth-map pixels; pixel centres at +0.5",
    }
    extra = {"depth_K": K_depth}
    if args.save_pointmap:
        extra["pointmap_xyz"] = wpts.astype(np.float32)
        extra["pointmap_conf"] = wconf.astype(np.float32)
    save_record(out, names, K_orig, poses, xyz, points_rgb=rgb, depth_maps=depth_out, depth_conf=dconf,
                meta=meta, extra=extra)
    write_ply(out / "points.ply", xyz, rgb)

    print(f"\n{S} cameras, {n_valid} confident pixels -> {len(xyz)} points (conf >= {thr:.2f})")
    print(f"focal: EXIF {f_exif:.1f} px, VGGT median {np.median(f_vggt):.1f} px "
          f"({100 * (np.median(f_vggt) / f_exif - 1):+.2f}%)")
    print(f"point head vs depth head: median distance {np.median(pm_vs_depth):.4f} "
          f"(scene extent ~{scene_size:.2f}, VGGT units)")
    print(f"wrote record to {out}")


if __name__ == "__main__":
    main()
