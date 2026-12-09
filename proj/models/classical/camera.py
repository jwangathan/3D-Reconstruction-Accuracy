"""Image loading, intrinsics, and pixel <-> normalized coordinate helpers."""

from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def load_images(img_dir, limit=None):
    """Load images (BGR, EXIF orientation applied by cv2) in sorted file-name order.
    Returns (images, names)."""
    img_dir = Path(img_dir)
    images, names = [], []
    for file_path in sorted(img_dir.glob("*")):
        if file_path.suffix.lower() in IMAGE_EXTS:
            img = cv2.imread(str(file_path))
            if img is not None:
                images.append(img)
                names.append(file_path.name)
        if limit is not None and len(images) >= limit:
            break
    assert len(images) > 0, f"no images found in {img_dir}"
    return images, names


def intrinsics_from_sensor(image_shape, f_mm=5.96, sensor_w_mm=6.0, sensor_h_mm=8.0):
    """
    K from the physical focal length and sensor size (iPhone 17 main camera, portrait images).
    f_px = f_mm * size_px / size_mm, principal point at the image center.
    Returns K, inv_K, f (mean focal length in px, used to convert pixel thresholds).
    """
    h_px, w_px = image_shape[:2]
    f_x = (f_mm * w_px) / sensor_w_mm
    f_y = (f_mm * h_px) / sensor_h_mm
    f = 0.5 * (f_x + f_y)
    c_x = w_px / 2
    c_y = h_px / 2
    K = np.array([[f_x, 0, c_x], [0, f_y, c_y], [0, 0, 1]])
    return K, np.linalg.inv(K), f


def normalize_points(xy_px, inv_K):
    """M x 2 pixel coordinates -> 3 x M homogeneous normalized coordinates (K^-1 [u, v, 1]^T)."""
    xy_px = np.asarray(xy_px, dtype=np.float64)
    assert xy_px.ndim == 2 and xy_px.shape[1] == 2, f"expected M x 2, got {xy_px.shape}"
    return inv_K @ np.vstack([xy_px.T, np.ones(len(xy_px))])


def edge_points(keypoints, inv_K, i, j, inlier_pairs):
    """Normalized 3 x M points of an edge's inliers: (pts in image i, pts in image j)."""
    pts1 = normalize_points(keypoints[i, inlier_pairs[:, 0], :2], inv_K)
    pts2 = normalize_points(keypoints[j, inlier_pairs[:, 1], :2], inv_K)
    return pts1, pts2
