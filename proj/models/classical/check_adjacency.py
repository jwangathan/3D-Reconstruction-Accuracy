"""
Consistency checks for the SfM adjacency list.

Usage (in sfm.ipynb, after the RANSAC cell):

    from check_adjacency import check_adjacency, plot_edge
    check_adjacency(adj_list, keypoints, counts, K, t_px=2.0)
    plot_edge(images, keypoints, adj_list, 0, 1)

Expected edge format:
    adj_list[i][j] = {"E": 3x3, "inlier_pairs": M x 2 int, "num_inliers": M}   (+ optional "F": 3x3, pixels)
    If "F" is present, the inliers were chosen with F, so the epipolar check uses F; how well the
    projected E = K^T F K fits the same inliers is reported as information, not as an error.
    inlier_pairs[:, 0] indexes keypoints of image i, inlier_pairs[:, 1] of image j.
"""

import numpy as np


def _sampson_px(F, x1, x2):
    """Sampson distance (squared, pixels^2) for 3 x M homogeneous pixel points."""
    Fx1 = F @ x1
    Ftx2 = F.T @ x2
    num = (x2 * Fx1).sum(axis=0) ** 2
    den = Fx1[0] ** 2 + Fx1[1] ** 2 + Ftx2[0] ** 2 + Ftx2[1] ** 2
    return num / (den + 1e-12)


def _homog(xy):
    """M x 2 -> 3 x M homogeneous."""
    return np.vstack([xy.T, np.ones(len(xy))])


def check_adjacency(adj_list, keypoints, counts, K, t_px=2.0, verbose=True):
    """
    Run all checks. Prints a report and raises AssertionError if any hard check fails.
    Warnings (e.g. one-to-many matches) are reported but do not fail.
    """
    errors, warnings = [], []
    B = len(adj_list)
    K_inv = np.linalg.inv(K)
    n_edges = 0
    e_fit = []  # (pair, fraction of inliers the stored E fits within t_px), only for edges that also store F

    for i in range(B):
        for j, edge in adj_list[i].items():
            tag = f"edge ({i},{j})"

            # 1. structure
            missing = {"E", "inlier_pairs", "num_inliers"} - set(edge)
            if missing:
                errors.append(f"{tag}: missing keys {missing}")
                continue
            pairs = np.asarray(edge["inlier_pairs"])
            if pairs.ndim != 2 or pairs.shape[1] != 2:
                errors.append(f"{tag}: inlier_pairs has shape {pairs.shape}, expected (M, 2)")
                continue
            if not np.issubdtype(pairs.dtype, np.integer):
                errors.append(f"{tag}: inlier_pairs dtype {pairs.dtype} is not integer")
            M = len(pairs)
            if edge["num_inliers"] != M:
                errors.append(f"{tag}: num_inliers={edge['num_inliers']} but {M} inlier pairs")
            if i == j:
                errors.append(f"{tag}: self-edge")
                continue

            # 2. keypoint indices in range
            if pairs.size and (pairs[:, 0].min() < 0 or pairs[:, 0].max() >= counts[i]):
                errors.append(f"{tag}: column 0 index out of range [0, {counts[i]})")
                continue
            if pairs.size and (pairs[:, 1].min() < 0 or pairs[:, 1].max() >= counts[j]):
                errors.append(f"{tag}: column 1 index out of range [0, {counts[j]})")
                continue

            # 3. symmetry with the reverse edge
            if i not in adj_list[j]:
                errors.append(f"{tag}: reverse edge ({j},{i}) missing")
            else:
                rev = adj_list[j][i]
                rev_pairs = np.asarray(rev["inlier_pairs"])
                if rev_pairs.shape != pairs.shape or not np.array_equal(rev_pairs[:, ::-1], pairs):
                    errors.append(f"{tag}: reverse edge inlier_pairs are not this edge with columns swapped")
                if rev["num_inliers"] != edge["num_inliers"]:
                    errors.append(f"{tag}: num_inliers differs from reverse edge")
                if not np.allclose(rev["E"], edge["E"].T):
                    errors.append(f"{tag}: reverse E is not E.T")
                if "F" in edge and ("F" not in rev or not np.allclose(rev["F"], edge["F"].T)):
                    errors.append(f"{tag}: reverse F is not F.T")

            # 4. duplicates / one-to-many (warnings: a mutual-NN check removes these)
            n_dup_rows = M - len(np.unique(pairs, axis=0))
            if n_dup_rows:
                errors.append(f"{tag}: {n_dup_rows} duplicate (a, b) rows")
            if i < j:
                multi0 = M - len(np.unique(pairs[:, 0]))
                multi1 = M - len(np.unique(pairs[:, 1]))
                if multi0 or multi1:
                    warnings.append(f"{tag}: keypoints reused - {multi0} in image {i}, {multi1} in image {j} "
                                    f"(will create conflicting tracks)")

            # 5. E is a valid essential matrix: singular values (s, s, 0)
            E = edge["E"]
            s = np.linalg.svd(E, compute_uv=False)
            if s[0] < 1e-12 or abs(s[0] - s[1]) / s[0] > 1e-6 or s[2] / s[0] > 1e-6:
                errors.append(f"{tag}: E singular values {np.round(s, 6)} are not (s, s, 0)")

            # 6. every stored inlier satisfies the epipolar constraint within t_px (in pixels),
            #    using the matrix RANSAC actually scored with (F if stored, otherwise E -> F)
            if M and i < j:
                use_F = "F" in edge
                F = edge["F"] if use_F else K_inv.T @ E @ K_inv
                x1 = _homog(keypoints[i, pairs[:, 0], :2].astype(np.float64))
                x2 = _homog(keypoints[j, pairs[:, 1], :2].astype(np.float64))
                d = _sampson_px(F, x1, x2)
                n_bad = int(np.count_nonzero(d >= t_px ** 2))
                name = "F" if use_F else "E"
                if n_bad:
                    errors.append(f"{tag}: {n_bad}/{M} stored inliers have Sampson error >= {t_px} px "
                                  f"with {name} (max {np.sqrt(d.max()):.2f} px)")
                # reverse direction must give identical errors
                if i in adj_list[j]:
                    rev = adj_list[j][i]
                    Fr = rev["F"] if use_F and "F" in rev else K_inv.T @ rev["E"] @ K_inv
                    d_rev = _sampson_px(Fr, x2, x1)
                    if not np.allclose(d, d_rev, rtol=1e-6, atol=1e-9):
                        errors.append(f"{tag}: reverse-edge Sampson errors differ from forward")
                # information only: how much of the inlier set the projected E still explains
                e_info = ""
                if use_F:
                    dE = _sampson_px(K_inv.T @ E @ K_inv, x1, x2)
                    frac = float(np.mean(dE < t_px ** 2))
                    e_fit.append(((i, j), frac))
                    e_info = f" | projected E fits {frac:4.0%}"
                if verbose:
                    print(f"{tag}: {M:5d} inliers, {name} Sampson RMS {np.sqrt(d.mean()):.3f} px, "
                          f"max {np.sqrt(d.max()):.3f} px{e_info}")
            n_edges += 1

    if verbose:
        print(f"\nchecked {n_edges} directed edges ({n_edges // 2} pairs) across {B} images")
        connected = sum(1 for i in range(B) if adj_list[i])
        print(f"images with at least one verified pair: {connected}/{B}")
        if e_fit:
            fr = np.array([f for _, f in e_fit])
            worst = sorted(e_fit, key=lambda pf: pf[1])[:5]
            print(f"projected E vs F inliers (info): median fit {np.median(fr):.0%}; "
                  f"{np.mean(fr < 0.5):.0%} of pairs below 50%; worst: "
                  + ", ".join(f"{p} {f:.0%}" for p, f in worst))
            print("  -> pair poses from E are unreliable on low-fit pairs; choose the initial pair among high-fit ones")
        for w in warnings:
            print("WARNING:", w)
        for e in errors:
            print("ERROR:  ", e)
        if not errors:
            print("all hard checks passed")
    assert not errors, f"{len(errors)} adjacency check(s) failed (see ERROR lines above)"
    return warnings


def plot_edge(images, keypoints, adj_list, i, j, n_show=40, seed=0):
    """Draw a random subset of stored inliers for edge (i, j) side by side (images are BGR)."""
    import matplotlib.pyplot as plt

    pairs = adj_list[i][j]["inlier_pairs"]
    rng = np.random.default_rng(seed)
    sel = rng.choice(len(pairs), size=min(n_show, len(pairs)), replace=False)
    im1, im2 = images[i][..., ::-1], images[j][..., ::-1]
    h = max(im1.shape[0], im2.shape[0])
    canvas = np.zeros((h, im1.shape[1] + im2.shape[1], 3), dtype=im1.dtype)
    canvas[:im1.shape[0], :im1.shape[1]] = im1
    canvas[:im2.shape[0], im1.shape[1]:] = im2

    plt.figure(figsize=(14, 7))
    plt.imshow(canvas)
    for a, b in pairs[sel]:
        x1, y1 = keypoints[i, a, :2]
        x2, y2 = keypoints[j, b, :2]
        plt.plot([x1, x2 + im1.shape[1]], [y1, y2], "-", lw=0.8)
        plt.plot([x1, x2 + im1.shape[1]], [y1, y2], "o", ms=3)
    plt.title(f"edge ({i},{j}): {len(sel)} of {len(pairs)} inliers")
    plt.axis("off")
    plt.show()
