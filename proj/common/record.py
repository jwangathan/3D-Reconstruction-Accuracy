"""
Common reconstruction record (the contract between every method and the evaluator).

One record per (method, view subset), stored in a directory as:
    record.npz   arrays (see save_record)
    meta.json    timings, parameters, versions, notes

Conventions (all methods must follow them):
    - poses_w2c are world-to-camera 4x4 matrices, OpenCV camera axes (x right, y down, z forward)
    - poses and points share one frame, in the method's own arbitrary scale
      (NO metric scale applied: the evaluator does scale alignment for every method the same way)
    - K is in pixels of the images listed in image_names

Only depends on numpy + json so it works in every environment.
"""

import json
from pathlib import Path

import numpy as np


def save_record(out_dir, image_names, K, poses_w2c, points_xyz,
                points_rgb=None, depth_maps=None, depth_conf=None,
                meta=None, extra=None):
    """
    image_names: list of N image file names (order defines the camera index)
    K:           3x3 shared intrinsics, or N x 3 x 3 per image
    poses_w2c:   N x 4 x 4 world-to-camera
    points_xyz:  M x 3
    points_rgb:  M x 3 uint8 (optional)
    depth_maps:  N x H x W float, NaN where invalid (optional)
    depth_conf:  N x H x W float (optional)
    meta:        dict, written to meta.json
    extra:       dict of additional named arrays to store in record.npz
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    N = len(image_names)
    K = np.asarray(K, dtype=np.float64)
    poses_w2c = np.asarray(poses_w2c, dtype=np.float64)
    points_xyz = np.asarray(points_xyz, dtype=np.float64)

    assert K.shape == (3, 3) or K.shape == (N, 3, 3), f"K has shape {K.shape}"
    assert poses_w2c.shape == (N, 4, 4), f"poses_w2c has shape {poses_w2c.shape}, expected ({N}, 4, 4)"
    assert np.allclose(poses_w2c[:, 3, :], [0, 0, 0, 1]), "poses_w2c last row must be [0, 0, 0, 1]"
    R = poses_w2c[:, :3, :3]
    assert np.allclose(R @ R.transpose(0, 2, 1), np.eye(3), atol=1e-5), "pose rotations are not orthonormal"
    assert np.allclose(np.linalg.det(R), 1.0, atol=1e-5), "pose rotations must have det +1"
    assert points_xyz.ndim == 2 and points_xyz.shape[1] == 3, f"points_xyz has shape {points_xyz.shape}"

    arrays = {
        "image_names": np.asarray(image_names, dtype=str),
        "K": K,
        "poses_w2c": poses_w2c,
        "points_xyz": points_xyz,
    }
    if points_rgb is not None:
        points_rgb = np.asarray(points_rgb, dtype=np.uint8)
        assert points_rgb.shape == points_xyz.shape, "points_rgb must match points_xyz"
        arrays["points_rgb"] = points_rgb
    if depth_maps is not None:
        depth_maps = np.asarray(depth_maps, dtype=np.float32)
        assert depth_maps.ndim == 3 and depth_maps.shape[0] == N, f"depth_maps has shape {depth_maps.shape}"
        arrays["depth_maps"] = depth_maps
    if depth_conf is not None:
        depth_conf = np.asarray(depth_conf, dtype=np.float32)
        assert depth_maps is not None and depth_conf.shape == depth_maps.shape, "depth_conf must match depth_maps"
        arrays["depth_conf"] = depth_conf
    for k, v in (extra or {}).items():
        assert k not in arrays, f"extra key {k} clashes with a standard field"
        arrays[k] = np.asarray(v)

    np.savez_compressed(out_dir / "record.npz", **arrays)
    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta or {}, f, indent=2, default=str)


def load_record(record_dir):
    """Returns a dict of the arrays in record.npz plus 'meta' (dict) and 'image_names' (list)."""
    record_dir = Path(record_dir)
    with np.load(record_dir / "record.npz", allow_pickle=False) as data:
        rec = {k: data[k] for k in data.files}
    rec["image_names"] = rec["image_names"].tolist()
    meta_path = record_dir / "meta.json"
    rec["meta"] = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return rec


def camera_centers(poses_w2c):
    """N x 4 x 4 world-to-camera -> N x 3 camera centers in world coordinates (C = -R^T t)."""
    R = poses_w2c[:, :3, :3]
    t = poses_w2c[:, :3, 3]
    return -np.einsum("nji,nj->ni", R, t)
