"""Run bookkeeping (timing, stats log, caching) and diagnostic plots."""

import json
import pickle
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt


class RunLog:
    """Collects timings and stats for one run; save() writes them to JSON next to the cache."""

    def __init__(self, config):
        self.data = {"config": dict(config), "timings_s": {}, "stats": {}}

    @contextmanager
    def stage(self, name):
        t0 = time.perf_counter()
        yield
        dt = time.perf_counter() - t0
        self.data["timings_s"][name] = round(dt, 2)
        print(f"[{name}] {dt:.1f}s")

    def record(self, name, stats):
        self.data["stats"][name] = stats
        print(f"[{name}] " + ", ".join(f"{k}={v}" for k, v in stats.items() if not isinstance(v, dict)))

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.data, indent=2, default=_to_jsonable))


def _to_jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def save_cache(path, **objs):
    """Pickle named objects (numpy arrays, dicts, lists; not cv2.KeyPoint/DMatch)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(objs, fh, protocol=pickle.HIGHEST_PROTOCOL)


def load_cache(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


# ---------- plots ----------

def plot_view_graph(adj_list, title="verified pairs (inlier count)"):
    """B x B image of inlier counts: diagonal band = neighbours, off-diagonal blobs = loop closures,
    empty rows = images with no verified pair."""
    B = len(adj_list)
    Mat = np.zeros((B, B))
    for i in range(B):
        for j, e in adj_list[i].items():
            Mat[i, j] = e["num_inliers"]
    plt.figure(figsize=(6, 5))
    plt.imshow(np.log1p(Mat), cmap="viridis")
    plt.colorbar(label="log(1 + inliers)")
    plt.xlabel("image j")
    plt.ylabel("image i")
    plt.title(title)
    isolated = [i for i in range(B) if not adj_list[i]]
    print(f"images with no verified pair: {isolated}")


def plot_pose_quality(pose_results, chosen=None):
    """Each verified pair: median triangulation angle vs fraction of points in front.
    Good initial pairs sit in the top right."""
    ang = np.array([r["median_tri_angle_deg"] for r in pose_results.values()])
    fr = np.array([r["front_ratio"] for r in pose_results.values()])
    n = np.array([r["num_inliers"] for r in pose_results.values()])
    plt.figure(figsize=(6, 4))
    plt.scatter(ang, fr, s=8 + 40 * n / n.max(), alpha=0.6)
    if chosen is not None:
        r = pose_results[chosen]
        plt.scatter([r["median_tri_angle_deg"]], [r["front_ratio"]], s=120, facecolors="none",
                    edgecolors="red", label=f"chosen {chosen}")
        plt.legend()
    plt.xlabel("median triangulation angle (deg)")
    plt.ylabel("fraction of inliers in front of both cameras")
    plt.title("two-view pose quality per pair (marker size = inliers)")


def plot_track_lengths(tracks):
    lengths = np.array([len(t) for t in tracks])
    plt.figure(figsize=(6, 3))
    plt.hist(lengths, bins=np.arange(2, lengths.max() + 2) - 0.5)
    plt.yscale("log")
    plt.xlabel("track length (images)")
    plt.ylabel("number of tracks")
    plt.title(f"{len(tracks)} tracks, mean length {lengths.mean():.2f}")


def plot_keypoints(images, keypoints, counts, idxs, title_prefix="SIFT keypoints"):
    """All detected keypoints of each image in idxs, side by side (images are BGR)."""
    fig, axes = plt.subplots(1, len(idxs), figsize=(6 * len(idxs), 7))
    axes = np.atleast_1d(axes)
    for ax, i in zip(axes, idxs):
        xy = keypoints[i, :counts[i], :2]
        ax.imshow(images[i][..., ::-1])
        ax.scatter(xy[:, 0], xy[:, 1], s=2, c="lime")
        ax.set_title(f"{title_prefix}: image {i}, {counts[i]} keypoints")
        ax.axis("off")
    plt.tight_layout()


def plot_two_view(X, R, t, max_points=3000, title="two-view reconstruction"):
    """3D scatter of triangulated points with the two camera centres."""
    X = X[:, np.all(np.isfinite(X), axis=0)]
    if X.shape[1] > max_points:
        X = X[:, np.random.default_rng(0).choice(X.shape[1], max_points, replace=False)]
    C2 = (-R.T @ t).ravel()
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(projection="3d")
    ax.scatter(X[0], X[1], X[2], s=1)
    ax.scatter([0, C2[0]], [0, C2[1]], [0, C2[2]], c="red", s=40)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z (forward)")
    ax.set_title(title)
