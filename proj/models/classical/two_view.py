"""Two-view geometry: E -> (R, t) candidates, triangulation, cheirality, per-edge pose quality."""

import numpy as np

from camera import edge_points


def decompose_essential(E):
    '''
    E = [t]x R  ->  four (R, t) candidates
    Inputs:
    E: essential matrix 3x3
    Outputs:
    combinations: [(R1, t), (R1, -t), (R2, t), (R2, -t)], R 3x3 with det +1, t 3x1 unit vector
    '''
    U, S, Vh = np.linalg.svd(E)
    if np.linalg.det(U) < 0:
        U[:, 2] = -U[:, 2]      # flip the singular vector (column of U) paired with the zero singular value
    if np.linalg.det(Vh) < 0:
        Vh[2, :] = -Vh[2, :]    # rows of Vh are the singular vectors
    t = U[:, 2].reshape((3, 1))
    W = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    R1 = U @ W @ Vh
    R2 = U @ W.T @ Vh
    return [(R1, t), (R1, -t), (R2, t), (R2, -t)]


def triangulate(P1, P2, pts1, pts2, eps=1e-2):
    '''
    Linear (DLT) triangulation.
    Inputs: P1, P2 projection matrices 3x4 (normalized [R|t], no K)
    pts1, pts2: 3 x M homogeneous normalized image points
    eps: |w| threshold of the unit homogeneous solution; |w| < eps means the point is
         farther than ~1/eps baselines (rays nearly parallel) -> invalid
    Outputs:
    X: 3 x M Euclidean (NaN where invalid), valid: M bool
    '''
    assert pts1.shape[0] == 3 and pts2.shape == pts1.shape, f"expected 3 x M, got {pts1.shape}, {pts2.shape}"
    _, M = pts1.shape
    all_X = np.full((3, M), np.nan)
    valid = np.ones((M,), dtype=bool)
    for i in range(M):
        p1 = pts1[:, i]
        p2 = pts2[:, i]
        A = np.array([
            p1[0] * P1[2, :] - P1[0, :],
            p1[1] * P1[2, :] - P1[1, :],
            p2[0] * P2[2, :] - P2[0, :],
            p2[1] * P2[2, :] - P2[1, :],
        ])
        _, _, Vh = np.linalg.svd(A)
        X = Vh[-1, :]
        if np.abs(X[3]) < eps:
            valid[i] = False
            continue
        all_X[:, i] = X[:3] / X[3]
    return all_X, valid


def select_pose(combinations, pts1, pts2):
    '''
    Cheirality test: keep the candidate with the most points in front of both cameras.
    Inputs:
    combinations: 4 (R, t) candidates
    pts1, pts2: 3 x M normalized homogeneous inlier points
    Outputs:
    best_R, best_t, X (3 x M, camera-1 frame), in_front mask (M,), cand_counts (4 ints)
    '''
    best_R, best_t, best_X, best_mask = None, None, None, None
    best_count = 0
    cand_counts = []
    P1 = np.concatenate((np.eye(3), np.zeros((3, 1))), axis=1)
    for R, t in combinations:
        P2 = np.concatenate((R, t), axis=1)
        all_X, valid = triangulate(P1, P2, pts1, pts2)
        depth1 = all_X[2]
        depth2 = (R @ all_X + t)[2]
        in_front = valid & (depth1 > 0) & (depth2 > 0)
        total_in_front = int(np.count_nonzero(in_front))
        if total_in_front > best_count:
            best_count = total_in_front
            best_R, best_t, best_X, best_mask = R, t, all_X, in_front
        cand_counts.append(total_in_front)
    return best_R, best_t, best_X, best_mask, cand_counts


def triangulation_angles(X, R, t):
    '''Angle (deg) at each point between the rays to camera 1 (origin) and camera 2 (C2 = -R^T t).'''
    C2 = -R.T @ t
    r1 = X / np.linalg.norm(X, axis=0)
    r2 = (X - C2) / np.linalg.norm(X - C2, axis=0)
    return np.degrees(np.arccos(np.clip((r1 * r2).sum(axis=0), -1, 1)))


def estimate_pair_poses(adj_list, keypoints, inv_K):
    '''
    select_pose on every undirected edge (i < j).
    Output: pose_results[(i, j)] = dict(R, t, X, in_front, cand_counts, num_inliers,
                                        front_ratio, median_tri_angle_deg)
    '''
    pose_results = {}
    for i in range(len(adj_list)):
        for j, edge in adj_list[i].items():
            if i > j:
                continue
            pts1, pts2 = edge_points(keypoints, inv_K, i, j, edge["inlier_pairs"])
            R, t, X, in_front, cand_counts = select_pose(decompose_essential(edge["E"]), pts1, pts2)
            M = edge["inlier_pairs"].shape[0]
            if R is None:  # no candidate put any point in front
                pose_results[(i, j)] = dict(R=None, t=None, X=None, in_front=np.zeros(M, bool),
                                            cand_counts=cand_counts, num_inliers=M,
                                            front_ratio=0.0, median_tri_angle_deg=0.0)
                continue
            angles = triangulation_angles(X[:, in_front], R, t)
            pose_results[(i, j)] = dict(
                R=R, t=t, X=X, in_front=in_front, cand_counts=cand_counts, num_inliers=M,
                front_ratio=float(in_front.sum()) / M,
                median_tri_angle_deg=float(np.median(angles)) if angles.size else 0.0,
            )
    return pose_results


def filter_edges(adj_list, pose_results, min_front_ratio=0.7):
    '''Copy of adj_list without edges whose best pose has front_ratio < min_front_ratio.
    Returns (filtered adj_list, list of removed (i, j)).'''
    removed = [(i, j) for (i, j), r in pose_results.items() if r["front_ratio"] < min_front_ratio]
    bad = set(removed) | {(j, i) for i, j in removed}
    filtered = [{j: e for j, e in nbrs.items() if (i, j) not in bad} for i, nbrs in enumerate(adj_list)]
    return filtered, removed


def rank_initial_pairs(pose_results, min_front_ratio=0.9, min_angle_deg=5.0):
    '''Candidate initial pairs: front_ratio and median angle above thresholds, sorted by #points in front.'''
    cands = [(k, r) for k, r in pose_results.items()
             if r["front_ratio"] >= min_front_ratio and r["median_tri_angle_deg"] >= min_angle_deg]
    return sorted(cands, key=lambda kr: -int(kr[1]["in_front"].sum()))
