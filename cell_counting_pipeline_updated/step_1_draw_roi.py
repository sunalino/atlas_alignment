"""Step 1: define the tissue ROI BEFORE running Cellpose.

Flow:
  1. If roi.json exists next to the tiles, load it as the starting polygon.
  2. Otherwise auto-detect tissue on the downsampled image (blur -> Otsu ->
     close -> fill holes -> largest component) and simplify to a polygon.
  3. Show it in an editable PolygonSelector (drag vertices, shift+click to
     move the whole polygon, ctrl+click to insert, Esc to start a new polygon).
  4. Press ENTER (or close the window) to save:
       roi.json            vertices in downsampled + full-res coordinates
       roi_mask.png        rasterized mask at downsampled resolution
       polygon_vertices.csv  same columns the old step 2 wrote
"""
import json
import tkinter as tk
from pathlib import Path
from tkinter import filedialog

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.widgets import PolygonSelector
from PIL import Image
from skimage import filters, measure, morphology
from skimage.draw import polygon as draw_polygon

from roi_utils import load_roi, paths_for

# ---- auto-detection parameters ----
BLUR_SIGMA = 3
CLOSE_RADIUS = 8        # ds pixels; bridges small gaps inside tissue
MIN_OBJECT_PX = 500     # ds pixels; drops specks
SIMPLIFY_TOL = 4        # ds pixels; larger = fewer vertices


def auto_tissue_polygon(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img  ##converts to greyscale and blur
    gray = filters.gaussian(gray.astype(float), sigma=BLUR_SIGMA)
    mask = gray > filters.threshold_otsu(gray)
    # Tissue should be the minority class: if most border pixels are "on", invert
    border = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    if border.mean() > 0.5:
        mask = ~mask
    mask = morphology.binary_closing(mask, morphology.disk(CLOSE_RADIUS))
    mask = morphology.remove_small_objects(mask, MIN_OBJECT_PX)
    from scipy.ndimage import binary_fill_holes
    mask = binary_fill_holes(mask)

    labels = measure.label(mask)
    if labels.max() == 0:
        return None
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    mask = labels == sizes.argmax()

    contour = max(measure.find_contours(mask.astype(float), 0.5), key=len)
    contour = measure.approximate_polygon(contour, SIMPLIFY_TOL)[:-1]
    return contour[:, ::-1]  # (row, col) -> (x, y)


def main():
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    p = filedialog.askopenfilename(
        title="Select the ORIGINAL image (from Step 0)",
        filetypes=[("Image files", "*.tif *.tiff *.png *.jpg"), ("All files", "*.*")],
    )
    root.destroy()
    if not p:
        print("No image selected, exiting.")
        return
    raw_img_path = Path(p)
    fovs_dir, manifest, ds_path = paths_for(raw_img_path)
    ds_factor = float(manifest.get("downsample_factor", 10))

    img = np.array(Image.open(ds_path))
    h, w = img.shape[:2]

    start, _ = load_roi(fovs_dir)
    source = "saved roi.json"
    if start is None:
        start = auto_tissue_polygon(img)
        source = "auto-detected tissue"
    if start is None:
        start = np.array([[w * .1, h * .1], [w * .9, h * .1], [w * .9, h * .9], [w * .1, h * .9]])
        source = "default box (auto-detect failed)"
    print(f"Starting polygon: {source} ({len(start)} vertices)")

    fig, ax = plt.subplots(figsize=(14, 10))
    ax.imshow(img, cmap="gray" if img.ndim == 2 else None)
    ax.set_title(f"ROI ({source}) - drag vertices to edit, ENTER or close window to save\n"
                 "Esc = start a new polygon from scratch")
    ax.axis("off")

    selector = PolygonSelector(ax, lambda v: None, useblit=False,
                               props=dict(color="red", linewidth=2),
                               handle_props=dict(markersize=8, markerfacecolor="red"))
    selector.verts = [tuple(v) for v in start]

    def save_and_close(_event=None):
        verts = np.array(selector.verts, dtype=float)
        if len(verts) < 3:
            print("Need at least 3 vertices - not saved.")
            return
        rr, cc = draw_polygon(verts[:, 1], verts[:, 0], shape=(h, w))
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[rr, cc] = 255
        Image.fromarray(mask).save(fovs_dir / "roi_mask.png")

        full = verts * ds_factor
        with open(fovs_dir / "roi.json", "w") as f:
            json.dump({"downsample_factor": ds_factor, "vertices_ds": verts.tolist(),
                       "vertices_full": full.tolist(), "image_shape_ds": [h, w]}, f, indent=2)
        pd.DataFrame({"stitched_x": verts[:, 0], "stitched_y": verts[:, 1],
                      "full_res_x": full[:, 0], "full_res_y": full[:, 1]}
                     ).to_csv(fovs_dir / "polygon_vertices.csv", index=False)
        print(f"Saved ROI ({len(verts)} vertices, {int((mask > 0).sum())} ds px) to {fovs_dir}")
        plt.close(fig)

    fig.canvas.mpl_connect("key_press_event",
                           lambda e: save_and_close() if e.key == "enter" else None)
    # closing the window with the X also saves
    closed = {"done": False}

    def on_close(_e):
        if not (fovs_dir / "roi_mask.png").exists() or not closed["done"]:
            if len(selector.verts) >= 3 and not closed["done"]:
                closed["done"] = True
                save_and_close()

    fig.canvas.mpl_connect("close_event", on_close)
    plt.show()


if __name__ == "__main__":
    main()
