"""Step 2: run Cellpose ONLY on tiles that touch the ROI, then filter centroids
with the rasterized ROI mask. Replaces the old step 1 (Cellpose) + step 2 (ROI).

Outputs in the *_fovs folder:
  cell_data.csv            every cell from processed tiles, with in_roi flag
  cell_data_filtered.csv   in_roi & area >= MIN_CELL_AREA  (feed this to step 3)
  cell_overlay.png         QC overlay
  cell_analysis.png            6-panel QC figure, all detected cells (old step 1)
  cell_analysis_filtered.png   6-panel QC figure, ROI/size-filtered cells (old step 2)
  cell_overlay_fullres.png     overlay at full downsampled-image resolution (old step 2)
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import shutil
import tkinter as tk
from pathlib import Path
from tkinter import filedialog

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from cellpose import models
from cellpose.io import imread
from PIL import Image
from skimage.measure import regionprops

from roi_utils import load_roi, paths_for

# ---- parameters ----
CELLPOSE = dict(
    diameter=25,                         # 30 for BF
    flow_threshold=0.4,                  # 0.8 for BF
    cellprob_threshold=0,                # -2 for BF
    normalize={"percentile": [1.0, 99.0]},  # [2, 98] for BF
    niter=200,
)
MIN_CELL_AREA = 0        # px, applied at filter time (cheap to change later)
ZERO_FOCUS_BELOW = 1
ZERO_CELLS_ABOVE = 10000
MIN_ROI_FRACTION = 0.0   # tile is processed if > this fraction of it is inside ROI


def tiles_touching_roi(mask, n_tiles, grid_cols, fov_size, ds_factor, min_frac):
    t = fov_size / ds_factor
    keep = []
    for idx in range(n_tiles):
        r, c = divmod(idx, grid_cols)
        y0, y1 = int(np.floor(r * t)), int(np.ceil((r + 1) * t))
        x0, x1 = int(np.floor(c * t)), int(np.ceil((c + 1) * t))
        sub = mask[y0:y1, x0:x1]
        if sub.size and sub.any() and sub.mean() > min_frac:
            keep.append(idx)
    return set(keep)


def plot_analysis_all(df, results, path):
    """Original step 1 figure: every detected cell + per-FOV focus/cell-count scatter."""
    focuses = [r[0] for r in results]
    cells = [r[1] for r in results]
    zeroed_flags = [r[2] for r in results]

    fig, axes = plt.subplots(2, 3, figsize=(20, 10))
    fig.suptitle(f"Total Cells Detected: {len(df)}", fontsize=16, fontweight="bold")

    # 1. Focus vs cell count
    ax = axes[0, 0]
    for flag, label, color in [(False, "Kept", "#4CAF50"), (True, "Zeroed", "#F44336")]:
        x = [f for f, c, z in zip(focuses, cells, zeroed_flags) if z == flag]
        y = [c for f, c, z in zip(focuses, cells, zeroed_flags) if z == flag]
        ax.scatter(x, y, c=color, label=label, alpha=0.7, edgecolors="white", s=60)
    ax.axvline(10, color="gray", linestyle="--", alpha=0.5, label="focus = 10")
    ax.axhline(350, color="gray", linestyle=":", alpha=0.5, label="cells = 350")
    ax.set_xlabel("Focus Score (Laplacian Variance)")
    ax.set_ylabel("Cells Detected")
    ax.set_title("Focus vs Cell Count")
    ax.legend()

    # 2. Cell area histogram
    ax = axes[0, 1]
    ax.hist(df["area_px"], bins=80, range=(0, 5000), color="#4CAF50", edgecolor="white", alpha=0.8)
    ax.axvline(df["area_px"].median(), color="red", linestyle="--",
               label=f"Median: {df['area_px'].median():.0f} px")
    ax.set_xlabel("Cell Area (px)")
    ax.set_ylabel("Count")
    ax.set_title("Cell Area Distribution")
    ax.legend()

    # 3. Cells per FOV
    ax = axes[0, 2]
    cells_per_fov = df.groupby("fov_id").size()
    ax.hist(cells_per_fov, bins=40, color="#2196F3", edgecolor="white", alpha=0.8)
    ax.axvline(cells_per_fov.median(), color="red", linestyle="--",
               label=f"Median: {cells_per_fov.median():.0f}")
    ax.set_xlabel("Cells per FOV")
    ax.set_ylabel("Count (FOVs)")
    ax.set_title("Cells per FOV Distribution")
    ax.legend()

    # 4. Mean cell area vs focus
    ax = axes[1, 0]
    fov_stats = df.groupby("fov_id").agg(
        mean_area=("area_px", "mean"),
        focus=("focus_score", "first"),
        n_cells=("cell_label", "count"),
    ).reset_index()
    sc = ax.scatter(fov_stats["focus"], fov_stats["mean_area"], c=fov_stats["n_cells"],
                    cmap="viridis", alpha=0.7, edgecolors="white", s=60)
    plt.colorbar(sc, ax=ax, label="Cell count")
    ax.set_xlabel("Focus Score")
    ax.set_ylabel("Mean Cell Area (px)")
    ax.set_title("Mean Cell Area vs Focus Score")

    # 5. Area, full range, log scale
    ax = axes[1, 1]
    ax.hist(df["area_px"], bins=80, color="#FF9800", edgecolor="white", alpha=0.8)
    ax.set_xlabel("Cell Area (px)")
    ax.set_ylabel("Count")
    ax.set_title("Cell Area (full range, log scale)")
    ax.set_yscale("log")

    # 6. Focus score histogram
    ax = axes[1, 2]
    ax.hist(focuses, bins=40, color="#9C27B0", edgecolor="white", alpha=0.8)
    ax.axvline(10, color="red", linestyle="--", label="focus = 10")
    ax.set_xlabel("Focus Score")
    ax.set_ylabel("Count (FOVs)")
    ax.set_title("Focus Score Distribution")
    ax.legend()

    plt.tight_layout()
    plt.savefig(str(path), dpi=150)
    plt.close(fig)
    print(f"Plot saved to {path}")


def plot_analysis_filtered(df, filt, ds_img, verts, min_area, path):
    """Original step 2 figure: filtered cells, with ROI overlay on the downsampled image."""
    excluded = df.drop(filt.index)
    closed = np.vstack([verts, verts[:1]])

    fig, axes = plt.subplots(2, 3, figsize=(20, 10))
    fig.suptitle(f"Filtered Cells: {len(filt)} / {len(df)} total", fontsize=16, fontweight="bold")

    # 1. Cells on image with ROI
    a = axes[0, 0]
    a.imshow(ds_img, cmap="gray" if ds_img.ndim == 2 else None)
    a.scatter(excluded["stitch_x"], excluded["stitch_y"], s=0.5, alpha=0.3, c="red",
              linewidths=0, label="Excluded")
    a.scatter(filt["stitch_x"], filt["stitch_y"], s=0.5, alpha=0.4, c="black",
              linewidths=0, label="Kept")
    a.plot(closed[:, 0], closed[:, 1], "r-", linewidth=1.5)
    a.set_title("Cell Positions with ROI")
    a.legend(markerscale=10)
    a.axis("off")

    # 2. Cell area histogram
    a = axes[0, 1]
    a.hist(filt["area_px"], bins=80, range=(0, 5000), color="#4CAF50", edgecolor="white", alpha=0.8)
    a.axvline(filt["area_px"].median(), color="red", linestyle="--",
              label=f"Median: {filt['area_px'].median():.0f} px")
    if min_area > 0:
        a.axvline(min_area, color="black", linestyle=":", linewidth=1.5,
                  label=f"Min area: {min_area} px")
    a.set_xlabel("Cell Area (px)")
    a.set_ylabel("Count")
    a.set_title("Cell Area Distribution")
    a.legend()

    # 3. Cells per FOV
    a = axes[0, 2]
    cells_per_fov = filt.groupby("fov_id").size()
    a.hist(cells_per_fov, bins=40, color="#2196F3", edgecolor="white", alpha=0.8)
    a.axvline(cells_per_fov.median(), color="red", linestyle="--",
              label=f"Median: {cells_per_fov.median():.0f}")
    a.set_xlabel("Cells per FOV")
    a.set_ylabel("Count (FOVs)")
    a.set_title("Cells per FOV Distribution")
    a.legend()

    # 4. Mean area vs focus
    a = axes[1, 0]
    fov_stats = filt.groupby("fov_id").agg(
        mean_area=("area_px", "mean"),
        focus=("focus_score", "first"),
        n_cells=("cell_label", "count"),
    ).reset_index()
    sc = a.scatter(fov_stats["focus"], fov_stats["mean_area"], c=fov_stats["n_cells"],
                   cmap="viridis", alpha=0.7, edgecolors="white", s=60)
    plt.colorbar(sc, ax=a, label="Cell count")
    a.set_xlabel("Focus Score")
    a.set_ylabel("Mean Cell Area (px)")
    a.set_title("Mean Cell Area vs Focus Score")

    # 5. Area log scale
    a = axes[1, 1]
    a.hist(filt["area_px"], bins=80, color="#FF9800", edgecolor="white", alpha=0.8)
    a.set_xlabel("Cell Area (px)")
    a.set_ylabel("Count")
    a.set_title("Cell Area (full range, log scale)")
    a.set_yscale("log")

    # 6. Focus score histogram
    a = axes[1, 2]
    focus_scores = filt.groupby("fov_id")["focus_score"].first()
    a.hist(focus_scores, bins=40, color="#9C27B0", edgecolor="white", alpha=0.8)
    a.set_xlabel("Focus Score")
    a.set_ylabel("Count (FOVs)")
    a.set_title("Focus Score Distribution")

    plt.tight_layout()
    plt.savefig(str(path), dpi=150)
    plt.close(fig)
    print(f"Figure saved to {path}")


def save_fullres_overlay(ds_img, filt, verts, path):
    """Original step 2 overlay: one pixel of figure per pixel of the downsampled image."""
    print("Generating full resolution overlay...")
    dpi = 150
    h, w = ds_img.shape[:2]
    closed = np.vstack([verts, verts[:1]])
    fig, ax = plt.subplots(figsize=(w / dpi, h / dpi), dpi=dpi)
    ax.imshow(ds_img, cmap="gray")
    ax.scatter(filt["stitch_x"], filt["stitch_y"], s=1, alpha=0.6, c="red", linewidths=0)
    ax.plot(closed[:, 0], closed[:, 1], "r-", linewidth=1.5)
    ax.axis("off")
    ax.set_position([0, 0, 1, 1])
    plt.savefig(str(path), dpi=dpi, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    print(f"Full resolution overlay saved to {path}")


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

    verts, mask = load_roi(fovs_dir)
    if mask is None:
        print("No ROI found - run step_1_draw_roi.py first.")
        return

    grid_cols = int(manifest["grid_cols"])
    grid_rows = int(manifest["grid_rows"])
    fov_size = int(manifest["fov_size"])
    ds_factor = float(manifest["downsample_factor"])
    n_tiles = int(manifest["n_tiles"])
    mask_h, mask_w = mask.shape

    keep = tiles_touching_roi(mask, n_tiles, grid_cols, fov_size, ds_factor, MIN_ROI_FRACTION)
    print(f"{len(keep)} / {n_tiles} tiles touch the ROI - skipping {n_tiles - len(keep)}.")

    zeroed_dir = fovs_dir / "zeroed_originals"
    zeroed_dir.mkdir(exist_ok=True)
    model = models.CellposeModel(gpu=True)

    rows = []
    results = []   # (focus, n_cells, zeroed) per processed tile, for the QC figures
    for img_path in sorted(fovs_dir.glob("*.jpg")):
        fov_id = img_path.stem[-5:]
        idx = int(fov_id)
        if idx not in keep:
            continue

        img = imread(str(img_path))
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
        focus = cv2.Laplacian(gray, cv2.CV_64F).var()

        masks, _, _ = model.eval(img, **CELLPOSE)
        n_cells = int(masks.max())

        zeroed = focus < ZERO_FOCUS_BELOW and n_cells > ZERO_CELLS_ABOVE
        results.append((focus, n_cells, zeroed, img_path.name))

        if zeroed:
            print(f"{img_path.name}: ZEROED (focus={focus:.1f}, cells={n_cells})")
            shutil.copy2(img_path, zeroed_dir / img_path.name)
            masks = np.zeros(img.shape[:2], dtype=np.uint16)
        else:
            print(f"{img_path.name}: OK (focus={focus:.1f}, cells={n_cells})")
            row, col = divmod(idx, grid_cols)
            for prop in regionprops(masks):
                y, x = prop.centroid
                gx, gy = col * fov_size + x, row * fov_size + y
                sx, sy = gx / ds_factor, gy / ds_factor
                ix, iy = int(sx), int(sy)
                in_roi = 0 <= iy < mask_h and 0 <= ix < mask_w and bool(mask[iy, ix])
                rows.append({
                    "fov_id": fov_id, "image_name": img_path.name,
                    "cell_label": prop.label,
                    "centroid_x": round(x, 1), "centroid_y": round(y, 1),
                    "area_px": prop.area, "focus_score": round(focus, 1),
                    "global_x": gx, "global_y": gy,
                    "stitch_x": sx, "stitch_y": sy, "in_roi": in_roi,
                })
        tifffile.imwrite(str(img_path.with_name(img_path.stem + "_masks.tif")), masks)

    df = pd.DataFrame(rows)
    df.to_csv(fovs_dir / "cell_data.csv", index=False)
    filt = df[df["in_roi"] & (df["area_px"] >= MIN_CELL_AREA)]
    filt.to_csv(fovs_dir / "cell_data_filtered.csv", index=False)
    print(f"\n{len(df)} cells detected, {len(filt)} kept "
          f"({int((~df['in_roi']).sum())} outside ROI, "
          f"{int((df['in_roi'] & (df['area_px'] < MIN_CELL_AREA)).sum())} too small)")

    print(f"{sum(r[2] for r in results)} images zeroed, originals saved to {zeroed_dir}")

    if df.empty:
        print("No cells detected - skipping QC figures.")
        return

    ds_img = np.array(Image.open(ds_path))

    # 6-panel QC figures (same as the original pipeline)
    plot_analysis_all(df, results, fovs_dir / "cell_analysis.png")
    if len(filt):
        plot_analysis_filtered(df, filt, ds_img, verts, MIN_CELL_AREA,
                               fovs_dir / "cell_analysis_filtered.png")
        save_fullres_overlay(ds_img, filt, verts, fovs_dir / "cell_overlay_fullres.png")
    else:
        print("No cells kept after ROI/size filtering - skipping filtered figures.")

    # QC overlay
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.imshow(ds_img, cmap="gray" if ds_img.ndim == 2 else None)
    out = df[~df["in_roi"]]
    ax.scatter(out["stitch_x"], out["stitch_y"], s=1, c="red", alpha=0.4, linewidths=0, label="Outside ROI")
    ax.scatter(filt["stitch_x"], filt["stitch_y"], s=1, c="lime", alpha=0.5, linewidths=0, label="Kept")
    closed = np.vstack([verts, verts[:1]])
    ax.plot(closed[:, 0], closed[:, 1], "y-", linewidth=1.5)
    ax.legend(markerscale=8, loc="upper right")
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(fovs_dir / "cell_overlay.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()