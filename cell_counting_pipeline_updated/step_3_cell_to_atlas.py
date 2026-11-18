import sys
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog, messagebox
import ants
from matplotlib.colors import ListedColormap

# ============================================================
# FILE SELECTION
# ============================================================
root = tk.Tk()
root.withdraw()
root.attributes('-topmost', True)

###Loading in Cell Data

print("Select cell data CSV from Step 1 or Step 2")
cells_csv = filedialog.askopenfilename(
    title="Select cell data csv",
    filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
)
if not cells_csv:
    print("No file selected, exiting.")
    sys.exit()
cells_csv = Path(cells_csv)

###Loading in ANTs transform
print("Select the ANTs AFFINE transform (.mat) for this slice")
affine_path = filedialog.askopenfilename(
    title="Select affine transform (.mat) from registration (slice number matters)",
    filetypes=[("ANTs affine", "*.mat"), ("All files", "*.*")]
)
if not affine_path:
    print("No affine transform selected, exiting.")
    sys.exit()
affine_path = Path(affine_path)

print("Select the ANTs INVERSE WARP field")
invwarp_path = filedialog.askopenfilename(
    title="Select InverseWarp.nii.gz (NOT the forward Warp)",
    filetypes=[
    ("Image files", "*.png *.nii *.nii.gz *.tif *.tiff"),
    ("All files", "*.*")])
if not invwarp_path:
    print("No inverse warp selected, exiting.")
    sys.exit()
invwarp_path = Path(invwarp_path)
if "inverse" not in invwarp_path.name.lower():
    proceed = messagebox.askyesno(
        "Check file",
        f"'{invwarp_path.name}' doesn't look like an InverseWarp file.\n\n"
        "Mapping cells from histology -> atlas needs the INVERSE warp field "
        "(ANTs generates it alongside the forward Warp.nii.gz during "
        "registration, usually named e.g. '...1InverseWarp.nii.gz').\n\n"
        "Continue with this file anyway?"
    )
    if not proceed:
        sys.exit()

print("Select the ATLAS region segmentation image for this slice")
label_path = filedialog.askopenfilename(
    title="Select atlas region segmentation",
    filetypes=[
    ("Image files", "*.png *.nii *.nii.gz *.tif *.tiff"),
    ("All files", "*.*")
]
)
if not label_path:
    print("No label image selected, exiting.")
    sys.exit()
label_path = Path(label_path)

print("Select the region lookup table (ID -> name -> color), e.g. your .ctbl file")
color_path = filedialog.askopenfilename(
    title="Select region ID -> name/color lookup table",
    filetypes=[("Color table", "*.ctbl *.csv *.txt"), ("All files", "*.*")]
)
if not color_path:
    print("No color table selected, exiting.")
    sys.exit()
color_path = Path(color_path)

root.destroy()

print(f"\nCell data:        {cells_csv}")
print(f"Affine transform:  {affine_path}")
print(f"Inverse warp:      {invwarp_path}")
print(f"Atlas labels:      {label_path}")
print(f"Region lookup:     {color_path}")

# ============================================================
# PARSE THE REGION LOOKUP TABLE (.ctbl)
# Format per line: <id> <name> <r> <g> <b> <a>, whitespace separated,
# comment lines start with '#'. Matches BMA2.0-style .ctbl files.
# ============================================================
def load_region_table(table_path):
    id_to_name = {}
    id_to_color = {}
    pattern = re.compile(r'^\s*(\d+)\s+"?([^"]+?)"?\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$')
    with open(table_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            m = pattern.match(line)
            if not m:
                continue
            rid, name, r, g, b, a = m.groups()
            rid = int(rid)
            id_to_name[rid] = name
            id_to_color[rid] = (int(r) / 255.0, int(g) / 255.0, int(b) / 255.0)
    return id_to_name, id_to_color

id_to_name, id_to_color = load_region_table(color_path)
if not id_to_name:
    print(f"WARNING: parsed 0 regions from {color_path} -- check the file format.")
    sys.exit()

max_id = max(id_to_name.keys())
n_labels = max_id + 1

colors = np.full((n_labels, 3), 0.5, dtype=np.float32)  # gray = unnamed/unknown ID
for rid, rgb in id_to_color.items():
    colors[rid] = rgb
colors[0] = [0, 0, 0]  # background
cmap = ListedColormap(colors)

print(f"Loaded {len(id_to_name)} named regions (max ID {max_id}) from {color_path.name}")

# ============================================================
# LOAD CELL DATA
# ============================================================
df = pd.read_csv(cells_csv)

if {"stitch_x", "stitch_y"}.issubset(df.columns):
    # Preferred: these are cell coordinates in the SAME pixel grid as the
    # downsampled/stitched histology image from Step 2, which is almost
    # certainly the image that was actually fed into antsRegistration.
    x_col, y_col = "stitch_x", "stitch_y"
    print("Using 'stitch_x'/'stitch_y' (registration-resolution coordinates).")
elif {"global_x", "global_y"}.issubset(df.columns):
    x_col, y_col = "global_x", "global_y"
    print(
        "WARNING: 'stitch_x'/'stitch_y' not found in this CSV, falling back to "
        "'global_x'/'global_y' (FULL-resolution mosaic coordinates).\n"
        "If registration was run on a DOWNSAMPLED histology image (typical), "
        "these coordinates are the wrong scale and cells will land in the "
        "wrong regions. Prefer selecting 'cell_data_filtered.csv' from Step 2, "
        "which includes stitch_x/stitch_y."
    )
else:
    print(
        f"Could not find stitch_x/stitch_y or global_x/global_y columns in "
        f"{cells_csv}. Available columns: {list(df.columns)}"
    )
    sys.exit()

points = pd.DataFrame({"x": df[x_col].values, "y": df[y_col].values})

# ============================================================
# LOAD ATLAS LABEL IMAGE
# ============================================================
label_img = ants.image_read(str(label_path))
if label_img.dimension != 2:
    print(
        f"WARNING: label image has {label_img.dimension} dimensions. This "
        "script assumes a 2D per-slice atlas segmentation matched to a 2D "
        "slice-specific histology registration. A full 3D atlas volume "
        "needs a known slice z-position and is not handled here."
    )

label_arr = label_img.numpy()
print(f"Label image shape: {label_arr.shape}, dtype: {label_arr.dtype}")

# ============================================================
# TRANSFORM CELL POINTS: HISTOLOGY (moving) -> ATLAS (fixed)
#
# Point transforms move OPPOSITE to image transforms in ANTs. To map a
# point that lives in the moving (histology) image into the fixed (atlas)
# image's space, you use the same transform pair that would be used to
# warp the FIXED image into the MOVING image's space:
#     [Affine (inverted), InverseWarp (not inverted)]
# ============================================================
transformlist = [str(affine_path), str(invwarp_path)]
whichtoinvert = [True, False]

print("\nTransforming cell coordinates into atlas space...")
warped_points = ants.apply_transforms_to_points(
    dim=2,
    points=points,
    transformlist=transformlist,
    whichtoinvert=whichtoinvert,
)

df["atlas_x"] = warped_points["x"].values
df["atlas_y"] = warped_points["y"].values

# ============================================================
# LOOK UP THE REGION ID AT EACH TRANSFORMED CELL POSITION
# ============================================================
n_cells = len(df)
region_ids = np.full(n_cells, -1, dtype=np.int64)
atlas_ix = np.full(n_cells, -1, dtype=np.int64)
atlas_iy = np.full(n_cells, -1, dtype=np.int64)
in_bounds = np.zeros(n_cells, dtype=bool)

print(f"Looking up region for {n_cells} cells...")
for i in range(n_cells):
    if i and i % 5000 == 0:
        print(f"  {i}/{n_cells}")
    px = float(df["atlas_x"].iat[i])
    py = float(df["atlas_y"].iat[i])
    idx = ants.transform_physical_point_to_index(label_img, (px, py))
    #idx = label_img.transform_physical_point_to_index((px, py))
    ix, iy = int(round(idx[0])), int(round(idx[1]))
    atlas_ix[i] = ix
    atlas_iy[i] = iy
    if 0 <= ix < label_arr.shape[0] and 0 <= iy < label_arr.shape[1]:
        region_ids[i] = int(label_arr[ix, iy])
        in_bounds[i] = True

df["atlas_ix"] = atlas_ix
df["atlas_iy"] = atlas_iy
df["region_id"] = region_ids
df["in_atlas_bounds"] = in_bounds
df["region_name"] = [
    id_to_name.get(rid, "Background") if rid == 0
    else id_to_name.get(rid, f"Unknown ID {rid}") if rid >= 0
    else "Outside atlas bounds"
    for rid in df["region_id"]
]

n_out = int((~in_bounds).sum())
n_bg = int(((region_ids == 0) & in_bounds).sum())
print(f"\n{n_out} / {n_cells} cells landed outside the atlas image bounds after warping.")
print(f"{n_bg} / {n_cells} cells landed on background (region ID 0).")
if n_out + n_bg > 0.5 * n_cells:
    print(
        "NOTE: more than half of cells are unassigned. This usually means "
        "either the wrong coordinate columns were used, the wrong "
        "transform/direction was applied, or the wrong slice's label image "
        "was selected. Check the QC overlay figure before trusting the counts."
    )

# ============================================================
# SAVE PER-CELL ASSIGNMENTS AND REGION COUNTS
# ============================================================
output_dir = cells_csv.parent

assigned_path = output_dir / "cells_with_region.csv"
df.to_csv(assigned_path, index=False)
print(f"\nPer-cell region assignments saved to {assigned_path}")

counts = (
    df[df["in_atlas_bounds"]]
    .groupby(["region_id", "region_name"])
    .size()
    .reset_index(name="cell_count")
    .sort_values("cell_count", ascending=False)
)
counts_path = output_dir / "region_cell_counts.csv"
counts.to_csv(counts_path, index=False)
print(f"Region cell counts saved to {counts_path}")

print("\nTop regions by cell count:")
print(counts.head(20).to_string(index=False))

unassigned_path = output_dir / "cells_unassigned.csv"
df[~df["in_atlas_bounds"]].to_csv(unassigned_path, index=False)
print(f"\n{n_out} unassigned (out-of-bounds) cells saved separately to {unassigned_path} for manual review.")

# ============================================================
# QC FIGURE: verify the warp landed cells in sensible places
# If the scatter does not line up with the region map below, try swapping
# atlas_ix/atlas_iy in the scatter call -- this is a common axis-order
# mismatch between ANTs (ITK) index order and numpy array axis order.
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(16, 8))

a = axes[0]
a.imshow(label_arr, cmap=cmap, vmin=0, vmax=n_labels - 1)
a.set_title("Atlas region segmentation")
a.axis("off")

a = axes[1]
a.imshow(label_arr, cmap=cmap, vmin=0, vmax=n_labels - 1, alpha=0.5)
in_df = df[df["in_atlas_bounds"]]
out_df = df[~df["in_atlas_bounds"]]
a.scatter(in_df["atlas_iy"], in_df["atlas_ix"], s=2, c="black", alpha=0.6, label="Assigned")
if len(out_df):
    # clip out-of-bounds points to the edges just so they're visible for QC
    clip_x = out_df["atlas_iy"].clip(0, label_arr.shape[1] - 1)
    clip_y = out_df["atlas_ix"].clip(0, label_arr.shape[0] - 1)
    a.scatter(clip_x, clip_y, s=2, c="red", alpha=0.6, label="Out of bounds (clipped)")
a.set_title(f"Warped cell positions ({len(in_df)}/{n_cells} in bounds)")
a.legend(markerscale=5, loc="upper right")
a.axis("off")

plt.tight_layout()
qc_path = output_dir / "step3_qc_overlay.png"
plt.savefig(str(qc_path), dpi=150)
plt.show()
print(f"QC overlay saved to {qc_path}")