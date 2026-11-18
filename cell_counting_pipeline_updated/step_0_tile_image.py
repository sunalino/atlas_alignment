import numpy as np
import tifffile
from PIL import Image
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, simpledialog, messagebox


import sys
print(sys.executable)

# === SELECT FILE ===
root = tk.Tk()
root.withdraw()
root.attributes('-topmost', True)

raw_img_path = filedialog.askopenfilename(
    title="Select raw image to split into FOVs",
    filetypes=[("Image files", "*.tif *.tiff *.png *.jpg"), ("All files", "*.*")]
)
if not raw_img_path:
    print("No image selected, exiting.")
    exit()
raw_img_path = Path(raw_img_path)
print(f"Selected image: {raw_img_path}")

# === PARAMETERS ===
# Uses the default FOV size with no user prompt.
fov_size = 2048

# How to handle edges that don't divide evenly into fov_size
# Defaults to padding (Yes) with no user prompt.
pad_edges = True

out_ext = ".jpg"           # Step 1 globs for .jpg
overlap = 0                # set >0 (pixels) if you want overlapping tiles
jpg_quality = 95

root.destroy()

# === OUTPUT FOLDER ===
out_dir = raw_img_path.parent / (raw_img_path.stem + "_fovs")
out_dir.mkdir(exist_ok=True)
print(f"Output folder: {out_dir}")

# === INSPECT BEFORE LOADING (sanity check, no full read) ===
file_bytes = raw_img_path.stat().st_size
print(f"\n--- File inspection ---")
print(f"  file size on disk : {file_bytes / 1e9:.2f} GB")

if raw_img_path.suffix.lower() in (".tif", ".tiff"):
    with tifffile.TiffFile(str(raw_img_path)) as tf:
        page = tf.pages[0]
        is_big = tf.is_bigtiff
        print(f"  format            : {'BigTIFF' if is_big else 'classic TIFF'}")
        print(f"  pages / IFDs      : {len(tf.pages)}")
        print(f"  page shape        : {page.shape}  dtype={page.dtype}")
        try:
            compression = page.compression.name
        except AttributeError:
            compression = str(page.compression)
        print(f"  compression       : {compression}")
        # Warn about the known failure modes from the docs
        if not is_big and file_bytes > 4_000_000_000:
            print("  WARNING: file is >4 GB but NOT BigTIFF — may be corrupt/unreadable.")
        if "jpeg" in compression.lower() and max(page.shape[:2]) > 65536:
            print("  WARNING: JPEG-compressed with a dimension >65536 — libjpeg may fail.")
else:
    Image.MAX_IMAGE_PIXELS = None  # disable Pillow decompression-bomb guard for big inputs
    with Image.open(raw_img_path) as probe:
        print(f"  format            : {probe.format}  mode={probe.mode}")
        print(f"  size (W x H)      : {probe.width} x {probe.height}")

# === LOAD IMAGE ===
# tifffile for TIFFs (handles big/multipage better), PIL otherwise
print("Loading full image into memory...")
if raw_img_path.suffix.lower() in (".tif", ".tiff"):
    img = tifffile.imread(str(raw_img_path))
else:
    img = np.array(Image.open(raw_img_path))

# If multipage/stack, take the first plane
if img.ndim > 3:
    print(f"Image has shape {img.shape}; using first plane along axis 0.")
    img = img[0]

img_h, img_w = img.shape[:2]
print(f"Image loaded: {img_w} x {img_h}, dtype={img.dtype}, ndim={img.ndim}")

# === OPTIONAL PAD ===
step = fov_size - overlap
if step <= 0:
    print("Overlap must be smaller than FOV size, exiting.")
    exit()

if pad_edges:
    # pad so (dim - fov_size) is a multiple of step, i.e. last tile lands flush
    def padded_dim(d):
        if d <= fov_size:
            return fov_size
        n = int(np.ceil((d - fov_size) / step))
        return fov_size + n * step

    new_h = padded_dim(img_h)
    new_w = padded_dim(img_w)
    if (new_h, new_w) != (img_h, img_w):
        pad_h = new_h - img_h
        pad_w = new_w - img_w
        pad_spec = [(0, pad_h), (0, pad_w)] + [(0, 0)] * (img.ndim - 2)
        img = np.pad(img, pad_spec, mode="constant", constant_values=0)
        img_h, img_w = img.shape[:2]
        print(f"Padded to: {img_w} x {img_h} (added {pad_w}px right, {pad_h}px bottom)")

# === COMPUTE TILE GRID (row-major, matching Step 2) ===
# Top-left origins of each tile
y_starts = list(range(0, max(img_h - fov_size, 0) + 1, step))
x_starts = list(range(0, max(img_w - fov_size, 0) + 1, step))

# If not padding and the image is larger than the last covered position,
# the leftover strip is simply cropped (dropped).
grid_rows = len(y_starts)
grid_cols = len(x_starts)
n_tiles = grid_rows * grid_cols
print(f"Grid: {grid_cols} cols x {grid_rows} rows  ->  {n_tiles} FOVs")

# === WRITE TILES ===
# Sequential, zero-padded, row-major. Step 1 takes fov_id = stem[-5:],
# so we pad to 5 digits and put the index at the END of the name.
pad_width = max(5, len(str(n_tiles - 1)))
idx = 0
for row, y0 in enumerate(y_starts):
    for col, x0 in enumerate(x_starts):
        tile = img[y0:y0 + fov_size, x0:x0 + fov_size]

        # Convert to 8-bit for .jpg, but don't rescale if already in 0-255
        save_tile = tile
        if save_tile.dtype != np.uint8:
            if save_tile.max() <= 255 and save_tile.min() >= 0:
                save_tile = save_tile.astype(np.uint8)   # values already fine
            else:
                t = save_tile.astype(np.float64)
                tmax = t.max()
                if tmax > 0:
                    t = t / tmax * 255.0
                save_tile = t.astype(np.uint8)

        fov_str = str(idx).zfill(pad_width)
        out_name = f"{raw_img_path.stem}_fov{fov_str}{out_ext}"
        Image.fromarray(save_tile).save(out_dir / out_name, quality=jpg_quality)
        idx += 1

print(f"\nWrote {idx} FOV tiles to {out_dir}")
print(f"FOV size: {fov_size}px  overlap: {overlap}px")
print(f"\n--- For Step 2, use these grid dimensions ---")
print(f"  Grid Columns (X): {grid_cols}")
print(f"  Grid Rows    (Y): {grid_rows}")

# Save a small manifest so you don't have to remember the grid later
manifest = out_dir / "tiling_manifest.txt"
with open(manifest, "w") as f:
    f.write(f"source_image = {raw_img_path}\n")
    f.write(f"fov_size = {fov_size}\n")
    f.write(f"overlap = {overlap}\n")
    f.write(f"pad_edges = {pad_edges}\n")
    f.write(f"image_w_after_pad = {img_w}\n")
    f.write(f"image_h_after_pad = {img_h}\n")
    f.write(f"grid_cols = {grid_cols}\n")
    f.write(f"grid_rows = {grid_rows}\n")
    f.write(f"n_tiles = {n_tiles}\n")
    f.write(f"tile_order = row-major (left-to-right, top-to-bottom)\n")
print(f"Manifest saved to {manifest}")

# === DOWNSAMPLED REFERENCE IMAGE ===
# Built from the PADDED full-res array, so its dimensions are exactly the
# padded grid size / downsample_factor. This guarantees Step 2's scale math
# (full_width / stitch_w) resolves to exactly the downsample factor, keeping
# the reference perfectly aligned with the tile grid.
downsample_factor = 10
print(f"\nGenerating {downsample_factor}x downsampled reference...")

# Convert to 8-bit first using the same rule as the tiles, so the reference
# matches their appearance.
ds_src = img
if ds_src.dtype != np.uint8:
    if ds_src.max() <= 255 and ds_src.min() >= 0:
        ds_src = ds_src.astype(np.uint8)
    else:
        t = ds_src.astype(np.float64)
        tmax = t.max()
        if tmax > 0:
            t = t / tmax * 255.0
        ds_src = t.astype(np.uint8)

ds_w = img_w // downsample_factor
ds_h = img_h // downsample_factor
ds_img = Image.fromarray(ds_src).resize((ds_w, ds_h), Image.LANCZOS)

# Save next to the ORIGINAL image (not in the tiles folder) with _downsampled suffix
ds_path = raw_img_path.parent / f"{raw_img_path.stem}_{grid_cols}_{grid_rows}_downsampled.tif"
ds_img.save(ds_path)
print(f"Downsampled reference ({ds_w} x {ds_h}) saved to {ds_path}")

# Append downsample info to the manifest
with open(manifest, "a") as f:
    f.write(f"downsample_factor = {downsample_factor}\n")
    f.write(f"downsampled_w = {ds_w}\n")
    f.write(f"downsampled_h = {ds_h}\n")
    f.write(f"downsampled_path = {ds_path}\n")
