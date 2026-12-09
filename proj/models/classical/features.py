"""SIFT features, descriptor matching (ratio test + mutual nearest neighbour), and match plots."""

import cv2
import numpy as np
from matplotlib import pyplot as plt


def feature_detector(image, n_features=15000, contrast_threshold=0.04):
    '''
    extract keypoints and descriptors using SIFT
    Input:
    image (BGR uint8 or float32 in [0, 1])
    Output:
    keypoints (list of cv2.KeyPoint) and descriptors N x 128
    contrast_threshold: OpenCV default 0.04; lower (e.g. 0.02) finds more keypoints on low-texture walls
    '''
    if image.dtype == 'float32':
        image = (image * 255).astype(np.uint8)
    image_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(nfeatures=n_features, contrastThreshold=contrast_threshold)
    kps, descs = sift.detectAndCompute(image_gray, None)
    return kps, descs


def extract_features(images, n_features=15000, contrast_threshold=0.04):
    '''
    Run SIFT on every image.
    Outputs:
    keypoints:   B x N x 4 (x, y, size, angle), zero-padded
    descriptors: B x N x 128, zero-padded
    counts:      B, number of real keypoints per image
    all_kps:     list of cv2.KeyPoint lists (only needed for cv2 drawing)
    '''
    B, N = len(images), n_features
    keypoints = np.zeros((B, N, 4), dtype=np.float32)
    descriptors = np.zeros((B, N, 128), dtype=np.float32)
    counts = np.zeros(B, dtype=int)
    all_kps = []
    for i, img in enumerate(images):
        kps, descs = feature_detector(img, n_features, contrast_threshold)
        if descs is not None and len(kps) > 0:
            count = min(len(kps), N)
            counts[i] = count
            keypoints[i, :count] = np.array([(kp.pt[0], kp.pt[1], kp.size, kp.angle) for kp in kps[:count]],
                                            dtype=np.float32)
            descriptors[i, :count] = descs[:count]
            all_kps.append(kps[:count])
        else:
            all_kps.append([])  # keep all_kps[i] aligned with image i
    return keypoints, descriptors, counts, all_kps


def feature_match(des1, des2, ratio=0.75, mutual=True):
    '''
    Inputs:
    des1, des2: descriptors N1 x 128, N2 x 128
    Outputs:
    good_matches: list of DMatch (queryIdx -> des1, trainIdx -> des2) passing Lowe's ratio test
                  and (if mutual) the mutual nearest neighbour check
    '''
    bf = cv2.BFMatcher(cv2.NORM_L2)
    matches = bf.knnMatch(des1, des2, k=2)  # 2 nearest neighbours in image 2 for each descriptor in image 1

    back_best = None
    if mutual:
        back_matches = bf.match(des2, des1)  # reverse direction, k=1 (queryIdx -> des2, trainIdx -> des1)
        back_best = np.full(len(des2), -1, dtype=np.int64)  # best keypoint in image 1 for each keypoint in image 2
        for m in back_matches:
            back_best[m.queryIdx] = m.trainIdx

    good_matches = []
    for pair in matches:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance:  # Lowe's ratio test
            if back_best is None or back_best[m.trainIdx] == m.queryIdx:  # mutual check
                good_matches.append(m)
    if mutual:
        assert len({m.trainIdx for m in good_matches}) == len(good_matches)
    return good_matches


def candidate_pairs(B, window=None):
    '''All (i, j), i < j. window=None -> exhaustive; window=W -> only j - i <= W (capture-order neighbours).'''
    if window is None:
        return [(i, j) for i in range(B) for j in range(i + 1, B)]
    return [(i, j) for i in range(B) for j in range(i + 1, min(B, i + 1 + window))]


def match_pairs(descriptors, counts, pairs, min_matches=20, ratio=0.75, mutual=True):
    '''
    Match every candidate pair; keep pairs with at least min_matches good matches.
    Output: all_matches dict (i, j) -> list of DMatch
    '''
    all_matches = {}
    for i, j in pairs:
        if counts[i] < 8 or counts[j] < 8:
            continue
        matches = feature_match(descriptors[i, :counts[i]], descriptors[j, :counts[j]], ratio, mutual)
        if len(matches) >= min_matches:
            all_matches[(i, j)] = matches
    return all_matches


def display_keypoints(image, kps):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    img_out = cv2.drawKeypoints(image, kps, None)
    plt.figure()
    plt.imshow(img_out)
    plt.axis("off")


def display_matches(img1, img2, kps1, kps2, matches, max_show=50):
    matched_image = cv2.drawMatches(img1, kps1, img2, kps2, matches[:max_show], None,
                                    flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    plt.figure(figsize=(12, 6))
    plt.imshow(cv2.cvtColor(matched_image, cv2.COLOR_BGR2RGB))
    plt.axis("off")
