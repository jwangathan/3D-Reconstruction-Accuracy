"""
Click the two endpoints of a tape-measured length in several images and save the pixel
coordinates to a JSON annotation file, keyed by image FILE NAME (so the same annotations
work for every method and image ordering).

Click a measurement (run from proj/):
    python scripts/annotate_points.py --img-dir data/inputs_large \
        --out data/annotations/inputs_large.json --name door_height --length 80.0 --unit in \
        --images "IMG_0082 Large.jpeg" "IMG_0089 Large.jpeg" "IMG_0143 Large.jpeg"

Check what you saved (draws the stored clicks on each image):
    python scripts/annotate_points.py --img-dir data/inputs_large \
        --out data/annotations/inputs_large.json --name door_height --show

The length is saved as "length_<unit>" (e.g. "length_in"), matching the notebook.

In each window, for endpoint A and then endpoint B:
    - zoom with the toolbar magnifier, then click the magnifier again to leave zoom mode
      (clicks are ignored while zoom/pan is active)
    - left-click the point; right-click undoes it
    - press Enter to confirm, or press Enter without clicking if the point is not visible
Re-running with the same --name replaces that measurement; other measurements are kept.

Images are read with cv2.imread, the same as the pipeline, so the coordinates match `images`.
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

LABELS = ("A", "B")


def load_rgb(img_dir, name):
    img = cv2.imread(str(Path(img_dir) / name))
    if img is None:
        raise FileNotFoundError(Path(img_dir) / name)
    return img[:, :, ::-1]


def length_str(meas):
    keys = [k for k in meas if k.startswith("length_")]
    return ", ".join(f"{meas[k]} {k[len('length_'):]}" for k in keys) or "no length"


def click_endpoints(img_dir, img_name, meas_name):
    """Returns ({"A": [u, v] or None, "B": ...}, (H, W))."""
    img = load_rgb(img_dir, img_name)
    fig, ax = plt.subplots(figsize=(9, 12))
    ax.imshow(img)
    pts = {}
    for lab in LABELS:
        ax.set_title(f"{meas_name} - {img_name}\nclick endpoint {lab}, then Enter "
                     f"(right-click = undo, Enter alone = not visible)")
        fig.canvas.draw()
        clicked = fig.ginput(n=1, timeout=0, mouse_add=1, mouse_pop=3, mouse_stop=None)
        if clicked:
            u, v = clicked[0]
            pts[lab] = [round(float(u), 2), round(float(v), 2)]
            ax.plot(u, v, "r+", ms=25, mew=1.5)
            ax.annotate(lab, (u, v), color="red", xytext=(10, -10), textcoords="offset points")
        else:
            pts[lab] = None
    ax.set_title(f"{meas_name} - {img_name}: saved {pts}")
    fig.canvas.draw()
    plt.pause(1.0)  # a moment to see what was recorded
    plt.close(fig)
    return pts, img.shape[:2]


def show(img_dir, meas_name, meas):
    for img_name, pts in meas["views"].items():
        img = load_rgb(img_dir, img_name)
        fig, ax = plt.subplots(figsize=(9, 12))
        ax.imshow(img)
        for lab, p in pts.items():
            if p is not None:
                ax.plot(*p, "r+", ms=25, mew=1.5)
                ax.annotate(lab, p, color="red", xytext=(10, -10), textcoords="offset points")
        ax.set_title(f"{meas_name} ({length_str(meas)}) - {img_name}: {pts}")
    plt.show()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--img-dir", required=True)
    p.add_argument("--out", required=True, help="annotation JSON (created or updated)")
    p.add_argument("--name", required=True, help="measurement name, e.g. door_top")
    p.add_argument("--length", type=float, help="tape-measured length")
    p.add_argument("--unit", default="in", choices=["in", "cm"], help="unit of --length (default: in)")
    p.add_argument("--images", nargs="+", help="image file names to click in")
    p.add_argument("--show", action="store_true", help="draw the saved clicks instead of clicking")
    args = p.parse_args()

    out = Path(args.out)
    data = json.loads(out.read_text()) if out.exists() else {"img_dir": args.img_dir, "measurements": {}}

    if args.show:
        if args.name not in data["measurements"]:
            p.error(f"no measurement named '{args.name}' in {out}; have: {list(data['measurements'])}")
        show(args.img_dir, args.name, data["measurements"][args.name])
        return

    if args.length is None or not args.images:
        p.error("--length and --images are required when clicking")

    views, sizes = {}, set()
    for img_name in args.images:
        pts, hw = click_endpoints(args.img_dir, img_name, args.name)
        views[img_name] = pts
        sizes.add(tuple(hw))
        print(f"{img_name}: A={pts['A']}  B={pts['B']}")

    for lab in LABELS:
        n = sum(v[lab] is not None for v in views.values())
        if n < 2:
            print(f"warning: endpoint {lab} is visible in only {n} image(s); it needs at least 2 to triangulate")

    data["measurements"][args.name] = {
        f"length_{args.unit}": args.length,
        "image_size_hw": list(sizes.pop()) if len(sizes) == 1 else [list(s) for s in sizes],
        "views": views,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2))
    print(f"saved '{args.name}' to {out}")


if __name__ == "__main__":
    main()
