"""
Pick a well-spread, sharp subset of the captured photos and write resized copies + a manifest.

How it chooses:
  1. Read EXIF of every image; keep only the majority camera setup (same lens, 35mm focal, size),
     so one shared K is valid. Others are excluded and listed in the manifest.
  2. Sort by capture time (EXIF DateTimeOriginal + subseconds; falls back to file name).
  3. Sharpness = variance of the Laplacian on a downscaled grayscale copy. Images below
     --min-sharpness-ratio x median are dropped as blurry.
  4. Split the remaining sequence into `count` contiguous bins and take the sharpest image of
     each bin. Because you walked through the room while shooting, even spacing in capture order
     is a stand-in for even spacing in viewpoint, and it keeps neighbours overlapping.
  5. Apply EXIF orientation, resize to --long-side px, save as JPEG WITHOUT metadata (strips GPS).

Output dir contains the images and manifest.json with:
  image_names (capture order), K (for the resized images), sizes, scale, per-image sharpness,
  excluded images with reasons, and all parameters.

Usage (project env, from proj/):
  python scripts/select_images.py --src data/inputs_original --dst data/images_50 --count 50
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

EXIF_IFD = 0x8769
TAG_ORIENTATION = 274
TAG_DATETIME_ORIGINAL = 36867
TAG_SUBSEC_ORIGINAL = 37521
TAG_FOCAL_35MM = 41989
TAG_LENS_MODEL = 42036
FULL_FRAME_DIAG_MM = 43.27  # diagonal of a 36 x 24 mm sensor

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def read_info(path):
    """EXIF fields we need, plus the displayed (orientation-corrected) size."""
    with Image.open(path) as im:
        exif = im.getexif()
        sub = exif.get_ifd(EXIF_IFD)
        orientation = exif.get(TAG_ORIENTATION, 1)
        w, h = im.size
        if orientation in (5, 6, 7, 8):  # 90-degree rotations swap width and height
            w, h = h, w
    dt = sub.get(TAG_DATETIME_ORIGINAL)
    subsec = str(sub.get(TAG_SUBSEC_ORIGINAL, "0")).strip() or "0"
    t = None
    if dt:
        try:
            t = datetime.strptime(dt, "%Y:%m:%d %H:%M:%S").timestamp() + float("0." + subsec)
        except ValueError:
            t = None
    f35 = sub.get(TAG_FOCAL_35MM)
    return {
        "name": path.name,
        "time": t,
        "f35": float(f35) if f35 else None,
        "lens": str(sub.get(TAG_LENS_MODEL, "")).strip(),
        "size": (w, h),
        "orientation": int(orientation),
    }


def sharpness(path, work_long_side=800):
    """Variance of the Laplacian on a grayscale copy with a fixed long side (comparable across images)."""
    with Image.open(path) as im:
        im.draft("L", (work_long_side, work_long_side))  # fast JPEG decode at reduced size
        im = ImageOps.exif_transpose(im).convert("L")
        s = work_long_side / max(im.size)
        im = im.resize((round(im.width * s), round(im.height * s)), Image.Resampling.BILINEAR)
        g = np.asarray(im, dtype=np.float32)
    return float(cv2.Laplacian(g, cv2.CV_32F).var())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="folder with original photos")
    ap.add_argument("--dst", required=True, help="output folder (must be empty or not exist)")
    ap.add_argument("--count", type=int, default=50, help="number of images to select")
    ap.add_argument("--long-side", type=int, default=1600, help="resize so the long side is this many px")
    ap.add_argument("--min-sharpness-ratio", type=float, default=0.3,
                    help="drop images with sharpness below this fraction of the median")
    ap.add_argument("--quality", type=int, default=95, help="JPEG quality of the output")
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    if dst.exists() and any(dst.iterdir()):
        raise SystemExit(f"{dst} is not empty; choose a new folder or empty it yourself")

    paths = sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not paths:
        raise SystemExit(f"no images found in {src}")
    infos = [read_info(p) for p in paths]
    excluded = []

    # 1. keep the majority camera setup
    keys = [(i["lens"], i["f35"], i["size"]) for i in infos]
    uniq, counts = np.unique(np.array([str(k) for k in keys]), return_counts=True)
    major = uniq[np.argmax(counts)]
    keep = []
    for info, k in zip(infos, keys):
        if str(k) == major and info["f35"]:
            keep.append(info)
        else:
            excluded.append({"name": info["name"], "reason": f"camera setup {k} differs from majority {major}"})
    lens, f35, (W, H) = keep[0]["lens"], keep[0]["f35"], keep[0]["size"]
    print(f"{len(paths)} images, {len(keep)} share the majority setup: {lens}, {f35} mm equiv, {W}x{H}")

    # 2. capture order
    if all(i["time"] is not None for i in keep):
        keep.sort(key=lambda i: (i["time"], i["name"]))
        order_by = "exif_time"
    else:
        keep.sort(key=lambda i: i["name"])
        order_by = "file_name"

    # 3. sharpness filter
    for i in keep:
        i["sharpness"] = sharpness(src / i["name"])
    med = float(np.median([i["sharpness"] for i in keep]))
    candidates = []
    for i in keep:
        if i["sharpness"] < args.min_sharpness_ratio * med:
            excluded.append({"name": i["name"], "reason": f"blurry: sharpness {i['sharpness']:.1f} < "
                                                          f"{args.min_sharpness_ratio} x median {med:.1f}"})
        else:
            candidates.append(i)
    print(f"sharpness median {med:.1f}; {len(keep) - len(candidates)} dropped as blurry")

    # 4. evenly spaced bins, sharpest per bin
    n = min(args.count, len(candidates))
    if n < args.count:
        print(f"WARNING: only {len(candidates)} usable images, selecting all of them")
    bins = np.array_split(np.arange(len(candidates)), n)
    selected = [candidates[b[np.argmax([candidates[k]["sharpness"] for k in b])]] for b in bins]

    # 5. write resized copies without metadata
    s = args.long_side / max(W, H)
    w_out, h_out = round(W * s), round(H * s)
    dst.mkdir(parents=True, exist_ok=True)
    out_names = []
    for i in selected:
        with Image.open(src / i["name"]) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            assert im.size == (W, H), f"{i['name']}: unexpected size {im.size}"
            im = im.resize((w_out, h_out), Image.Resampling.LANCZOS)
            out_name = Path(i["name"]).stem + ".jpg"
            im.save(dst / out_name, "JPEG", quality=args.quality)  # no exif= argument -> metadata dropped
        out_names.append(out_name)

    # K for the resized images, from the 35mm-equivalent focal length (diagonal definition)
    f = f35 / FULL_FRAME_DIAG_MM * np.hypot(w_out, h_out)
    K = [[f, 0.0, w_out / 2.0], [0.0, f, h_out / 2.0], [0.0, 0.0, 1.0]]

    manifest = {
        "image_names": out_names,
        "source_names": [i["name"] for i in selected],
        "K": K,
        "K_note": "f = f35 / 43.27 * image diagonal (35mm-equivalent defined on the diagonal); "
                  "principal point at image center. Estimate, not calibrated.",
        "width": w_out,
        "height": h_out,
        "original_width": W,
        "original_height": H,
        "scale_from_original": s,
        "camera": {"lens": lens, "focal_35mm": f35},
        "order_by": order_by,
        "sharpness": {n_: round(i["sharpness"], 2) for n_, i in zip(out_names, selected)},
        "sharpness_median_all": round(med, 2),
        "excluded": excluded,
        "params": vars(args),
    }
    (dst / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {len(out_names)} images ({w_out}x{h_out}) and manifest.json to {dst}")
    print(f"K: f = {f:.1f}, cx = {w_out / 2:.1f}, cy = {h_out / 2:.1f}")


if __name__ == "__main__":
    main()
