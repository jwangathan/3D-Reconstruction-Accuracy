"""
Build multi-view tracks from pairwise inlier matches with union-find.

A track = all observations (image index, keypoint index) of one physical point.

Usage (in sfm.ipynb, after the RANSAC / adjacency cell):

    from tracks import build_tracks
    tracks, track_of, stats = build_tracks(adj_list)

Outputs:
    tracks:   list; tracks[tid] = [(img, kp), ...]   (sorted by image, one entry per image)
    track_of: dict; track_of[(img, kp)] = tid        (missing key -> keypoint is in no track)
    stats:    dict with counts and the track-length histogram
"""

from collections import Counter


class UnionFind:
    """Disjoint sets over hashable keys, e.g. (img, kp) tuples."""

    def __init__(self):
        self.parent = {}

    def find(self, x):
        # first time we see x: it is its own root
        self.parent.setdefault(x, x)
        # walk up to the root
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        # path compression: point every node on the path straight at the root
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra

    def groups(self):
        """root -> list of members, for every key ever seen."""
        out = {}
        for x in self.parent:
            out.setdefault(self.find(x), []).append(x)
        return out


def build_tracks(adj_list, min_length=2):
    """
    adj_list[i][j] = {"inlier_pairs": M x 2 array (col 0 = keypoint in image i, col 1 = in image j), ...}
    Each undirected pair is read once (i < j).
    Tracks that contain two different keypoints of the same image are dropped as conflicts.
    """
    uf = UnionFind()
    n_unions = 0
    for i in range(len(adj_list)):
        for j, edge in adj_list[i].items():
            if j < i:
                continue
            for a, b in edge["inlier_pairs"]:
                uf.union((i, int(a)), (j, int(b)))
                n_unions += 1

    tracks, n_conflicts, n_short = [], 0, 0
    for members in uf.groups().values():
        images = [img for img, _ in members]
        if len(set(images)) != len(members):  # same image twice -> not one physical point
            n_conflicts += 1
            continue
        if len(members) < min_length:
            n_short += 1
            continue
        tracks.append(sorted(members))

    track_of = {obs: tid for tid, members in enumerate(tracks) for obs in members}

    lengths = Counter(len(t) for t in tracks)
    stats = {
        "num_match_pairs_used": n_unions,
        "num_observations_matched": len(uf.parent),
        "num_tracks": len(tracks),
        "num_conflicting_tracks_dropped": n_conflicts,
        "num_short_tracks_dropped": n_short,
        "mean_track_length": (sum(len(t) for t in tracks) / len(tracks)) if tracks else 0.0,
        "track_length_histogram": dict(sorted(lengths.items())),
    }
    return tracks, track_of, stats


def _self_test():
    import numpy as np

    adj = [{} for _ in range(3)]

    def add(i, j, pairs):
        pairs = np.array(pairs, dtype=np.int32)
        adj[i][j] = {"inlier_pairs": pairs}
        adj[j][i] = {"inlier_pairs": pairs[:, ::-1].copy()}

    # chain 1 -> one consistent track {(0,5), (1,9), (2,4)}
    # chain 2 -> conflict: (0,6) reaches image 2 as kp 7 (via image 1) and as kp 8 (directly)
    add(0, 1, [(5, 9), (6, 2)])
    add(1, 2, [(9, 4), (2, 7)])
    add(0, 2, [(5, 4), (6, 8)])

    tracks, track_of, stats = build_tracks(adj)
    assert tracks == [[(0, 5), (1, 9), (2, 4)]], tracks
    assert stats["num_conflicting_tracks_dropped"] == 1, stats
    assert track_of == {(0, 5): 0, (1, 9): 0, (2, 4): 0}, track_of
    assert (0, 6) not in track_of
    print("self-test passed:", stats)


if __name__ == "__main__":
    _self_test()
