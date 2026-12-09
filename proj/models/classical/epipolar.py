"""Epipolar geometry: 8-point F / E, Sampson cost, RANSAC, and building the adjacency list."""

import numpy as np

from camera import normalize_points


def compute_fundamental(pts1, pts2):
    '''
    x_2^T F x_1 = 0
    Af = 0
    Inputs:
    pts1, pts2: 3 x N homogeneous pixel coordinates (N >= 8)
    Outputs:
    F matrix: 3 x 3 matrix
    '''
    _, N = pts1.shape
    A = np.zeros((N, 9))

    # hartley normalization
    xy1, xy2 = pts1[0:2, :], pts2[0:2, :]
    xy1_mean = xy1.mean(axis=1, keepdims=True)
    xy2_mean = xy2.mean(axis=1, keepdims=True)
    s1 = np.sqrt(2) / ((1 / N) * np.sqrt(((xy1 - xy1_mean) ** 2).sum(axis=0)).sum())
    s2 = np.sqrt(2) / ((1 / N) * np.sqrt(((xy2 - xy2_mean) ** 2).sum(axis=0)).sum())
    T1 = np.array([[s1, 0, -s1 * xy1_mean[0, 0]], [0, s1, -s1 * xy1_mean[1, 0]], [0, 0, 1]])
    T2 = np.array([[s2, 0, -s2 * xy2_mean[0, 0]], [0, s2, -s2 * xy2_mean[1, 0]], [0, 0, 1]])
    pts1 = T1 @ pts1
    pts2 = T2 @ pts2

    for i in range(N):
        p1 = pts1[:, i]
        p2 = pts2[:, i]
        A[i] = np.array([p1[0] * p2[0], p2[0] * p1[1], p2[0], p1[0] * p2[1], p1[1] * p2[1], p2[1], p1[0], p1[1], 1])
    _, _, Vh = np.linalg.svd(A)
    F_prime = Vh[-1, :].reshape((3, 3))
    # rank 2
    U, S, Vh_F = np.linalg.svd(F_prime)
    S[2] = 0
    F = U @ np.diag(S) @ Vh_F
    return T2.T @ F @ T1


def compute_essential(pts1, pts2):
    '''
    8-point algorithm on normalized coordinates, projected to a valid essential matrix.
    Inputs:
    pts1, pts2: 3 x N homogeneous NORMALIZED coordinates (K^-1 x), N >= 8
    Outputs:
    E: essential matrix 3x3 with singular values (1, 1, 0)
    '''
    _, N = pts1.shape
    A = np.zeros((N, 9))
    for i in range(N):
        p1 = pts1[:, i]
        p2 = pts2[:, i]
        A[i] = np.array([p1[0] * p2[0], p2[0] * p1[1], p2[0], p1[0] * p2[1], p1[1] * p2[1], p2[1], p1[0], p1[1], 1])
    _, _, Vh = np.linalg.svd(A)
    E_prime = Vh[-1, :].reshape((3, 3))
    U, S, Vh_E = np.linalg.svd(E_prime)
    return U @ np.diag([1, 1, 0]) @ Vh_E


def compute_cost(F, pt1, pt2, t=2.0):
    '''
    Sampson distance + MSAC cost.
    Inputs:
    F: fundamental (pixel coords) or essential (normalized coords) matrix 3x3
    pt1, pt2: matching points 3 x M
    t: inlier threshold in the same units as the points (pixels, or pixels / f for normalized)
    Output:
    cost, score, inliers (scalar, scalar, M bool)
    '''
    F_pt1 = F @ pt1
    FT_pt2 = F.T @ pt2
    denom = F_pt1[0, :] ** 2 + F_pt1[1, :] ** 2 + FT_pt2[0, :] ** 2 + FT_pt2[1, :] ** 2
    cost = ((pt2 * F_pt1).sum(axis=0) ** 2) / (denom + 1e-8)
    inliers = cost < (t ** 2)
    score = np.count_nonzero(inliers)
    cost = np.minimum(cost, t ** 2).sum()  # MSAC: outliers cost t^2
    return cost, score, inliers


def ransac_essential(xy1, xy2, t_norm, rng, niter=1000, n_to_sample=8):
    '''
    RANSAC (MSAC scoring) for E, then refit on all inliers and re-score.
    Inputs: xy1, xy2: 3 x M normalized points; t_norm: threshold in normalized units (t_px / f)
    Output: best_E, inlier mask (M,), inlier count  (best_E is None if nothing was found)
    '''
    numMatches = xy1.shape[1]
    best_score, best_cost, best_E, in_idx = 0, np.inf, None, None
    for _ in range(niter):
        subset = rng.choice(numMatches, n_to_sample, replace=False)
        E = compute_essential(xy1[:, subset], xy2[:, subset])
        cost, score, inliers = compute_cost(E, xy1, xy2, t=t_norm)
        if cost < best_cost:
            best_cost, best_score, best_E, in_idx = cost, score, E, inliers

    if best_E is None or best_score < 8:
        return None, None, 0

    best_E = compute_essential(xy1[:, in_idx], xy2[:, in_idx])
    _, best_score, in_idx = compute_cost(best_E, xy1, xy2, t=t_norm)
    return best_E, in_idx, int(best_score)


def build_adjacency(all_matches, keypoints, inv_K, f, B, rng, t_px=2.0, niter=1000,
                    min_inliers=20, min_inlier_ratio=0.15):
    '''
    Geometric verification of every matched pair.
    Output:
    adj_list[i][j] = {"E", "inlier_pairs" (M x 2: col 0 = keypoint in i, col 1 = in j), "num_inliers"}
    stats: counts of pairs tested / accepted / rejected
    '''
    adj_list = [{} for _ in range(B)]
    stats = {"pairs_tested": 0, "accepted": 0, "rejected_no_model": 0, "rejected_low_inliers": 0}
    t_norm = t_px / f
    for (im1_i, im2_i), matches in all_matches.items():
        stats["pairs_tested"] += 1
        match_idx = np.array([(m.queryIdx, m.trainIdx) for m in matches], dtype=np.int32)  # numMatches x 2
        xy1 = normalize_points(keypoints[im1_i, match_idx[:, 0], :2], inv_K)
        xy2 = normalize_points(keypoints[im2_i, match_idx[:, 1], :2], inv_K)

        best_E, in_idx, best_score = ransac_essential(xy1, xy2, t_norm, rng, niter)
        if best_E is None:
            stats["rejected_no_model"] += 1
            continue
        inlier_ratio = best_score / len(matches)
        if best_score < min_inliers or inlier_ratio < min_inlier_ratio:
            stats["rejected_low_inliers"] += 1
            continue

        inlier_pairs = match_idx[in_idx]
        adj_list[im1_i][im2_i] = {"E": best_E, "inlier_pairs": inlier_pairs, "num_inliers": best_score}
        adj_list[im2_i][im1_i] = {"E": best_E.T, "inlier_pairs": inlier_pairs[:, ::-1].copy(),
                                  "num_inliers": best_score}
        stats["accepted"] += 1
    return adj_list, stats
