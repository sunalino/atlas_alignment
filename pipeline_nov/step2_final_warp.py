import os
import numpy as np
import nibabel as nib
import cv2
import ants
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
import tifffile
import tkinter as tk
from matplotlib.colors import ListedColormap
from tkinter import filedialog, messagebox
#set paths
atlas_path      = globals().get("ATLAS_PATH", r"C:\Users\9band\Documents\atlas\bma-1-nissl.nii.gz")
label_path      = globals().get("LABEL_PATH", r"C:\Users\9band\Documents\atlas\bma-1-region_seg.nii.gz")
histology_path  = globals().get("HISTOLOGY_PATH", r"C:\Users\9band\Documents\Chloe\HermesA_15_10_batch_28_18_downsampled.tif")
output_dir      = globals().get("OUTPUT_DIR", r"C:\Users\9band\Documents\tests\bma1_test_hermesA")

print("select atlas color table")
cltb_path = Path(globals().get("CTBL_PATH") or filedialog.askopenfilename(title="Open atlas color table file",
                              filetypes = [("CTBL files", "*.ctbl"), ("All files", "*.*")]))

histo_path = Path(histology_path)
output_path = Path(output_dir)
idx = globals().get("SLICE_IDX", 257)

histology_background_is_bright = True
#loading 3d Vols
ref = nib.load(atlas_path)
volume = np.squeeze(ref.get_fdata())

sag_slices = []
for i in range(volume.shape[0]):
    img = volume[i, :, :]
    img = np.squeeze(img)
    if img.ndim == 3:
        img = img.mean(axis=-1)
    img = np.fliplr(np.rot90(img))
    sag_slices.append(img)

def get_bbox(mask):
    ys, xs = np.where(mask)
    if len(ys) == 0:
        raise ValueError("Mask is empty - thresholding found no foreground pixels.")
    return ys.min(), ys.max(), xs.min(), xs.max()

def norm01(a):
    a = a.astype(np.float32)
    rng = a.max() - a.min()
    return (a - a.min()) / rng if rng > 0 else a

#loading in with voxel/.nii spacing consideration
lab_nii = nib.load(label_path)
lab_volume = np.squeeze(lab_nii.get_fdata())

lab_slices = []
for i in range(lab_volume.shape[0]):
    img = lab_volume[i, :, :]
    img = np.squeeze(img)
    img = np.fliplr(np.rot90(img))  # same orientation op, no channel averaging (labels have no channel dim)
    lab_slices.append(img)

#processing histology
histology = cv2.imread(histology_path, cv2.IMREAD_GRAYSCALE)
if histology is None:
    raise FileNotFoundError(f"Could not read PNG at {histology_path}")

hist_n = norm01(histology)
fixed = ants.from_numpy(hist_n, spacing=(1.0, 1.0))

_, otsu = cv2.threshold(histology, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
if histology_background_is_bright:
    hist_tissue_mask = otsu == 0
else:
    hist_tissue_mask = otsu == 255

hr0, hr1, hc0, hc1 = get_bbox(hist_tissue_mask)

#building segemented slice with same visual limitations
atlas_slice_np = sag_slices[idx]
atlas_mask = atlas_slice_np > (atlas_slice_np.max() * 0.02)
ar0, ar1, ac0, ac1 = get_bbox(atlas_mask)

target_h = hr1 - hr0 + 1
target_w = hc1 - hc0 + 1

label_slice_np = lab_slices[idx]
label_crop = label_slice_np[ar0:ar1 + 1, ac0:ac1 + 1]
label_crop_resized = cv2.resize(label_crop, (target_w, target_h), interpolation=cv2.INTER_NEAREST)

label_canvas = np.zeros(histology.shape, dtype=np.float32)
label_canvas[hr0:hr1 + 1, hc0:hc1 + 1] = label_crop_resized

moving_labels = ants.from_numpy(label_canvas, spacing=(1.0, 1.0))

#retrieving and applying transformations
fwd_transforms = [os.path.join(output_dir, f"reg_syn_{idx}_1Warp.nii.gz"),
                  os.path.join(output_dir, f"reg_syn_{idx}_0GenericAffine.mat"),]
warped_labels = ants.apply_transforms(fixed=fixed, moving=moving_labels,transformlist=fwd_transforms,
                                      interpolator="genericLabel",  )

#exporting + visualizing preview
out_path = os.path.join(output_dir, f"warped_labels_slice{idx}.nii.gz")
ants.image_write(warped_labels, out_path)
print(f"Saved warped label slice to: {out_path}")

warped_np = warped_labels.numpy()
n_labels = int(lab_volume.max()) + 1

#maintaining same color tables
import re
def load_ctbl_color(ctbl_path, n_labels):
    colors = np.full((n_labels,3), 0.5, dtype=np.float32)
    seen = set()
    pattern = re.compile(r'^\s*(\d+)\s+"?([^"]+?)"?\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$')
    with open(ctbl_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            m = pattern.match(line)
            if not m:
                continue
            rid, name, r, g, b, a = m.groups()
            if int(rid) < n_labels:
                colors[int(rid)] = [int(r) / 255.0, int(g) / 255.0, int(b)/255.0]
                seen.add(rid)
    colors[0] = [0,0,0]
    return colors

colors = load_ctbl_color(cltb_path, n_labels)
cmap = ListedColormap(colors)

# rng = np.random.default_rng(42)
# colors = rng.random((n_labels, 3))
# colors[0] = [0, 0, 0]
# cmap = ListedColormap(colors)
masked = np.ma.masked_where(warped_np == 0, warped_np)

# Load the warped NISSL (atlas intensity) image saved by the original registration script
warped_nissl_path = os.path.join(output_dir, f"warped_atlas_slice{idx}.nii.gz")
warped_nissl = ants.image_read(warped_nissl_path)
warped_nissl_n = norm01(warped_nissl.numpy())

# Normalize label image to 0-1 for the red/cyan overlay (nonzero labels -> visible in cyan)
warped_labels_n = norm01(warped_np) if warped_np.max() > 0 else warped_np

overlay_nissl_labels = np.zeros((*warped_nissl_n.shape, 3), dtype=np.float32)
overlay_nissl_labels[..., 0] = warped_nissl_n     # red = warped nissl
overlay_nissl_labels[..., 1] = warped_labels_n    # cyan = warped segmentation
overlay_nissl_labels[..., 2] = warped_labels_n

fig, ax = plt.subplots(1, 3, figsize=(30, 10))
ax[0].imshow(histology, cmap="gray")
ax[0].set_title("Histology")
ax[1].imshow(histology, cmap="gray")
ax[1].imshow(masked, cmap=cmap, vmin=0, vmax=n_labels - 1, alpha=0.5, interpolation="none")
ax[1].set_title(f"Histology + warped atlas labels (slice {idx})")
ax[2].imshow(overlay_nissl_labels)
ax[2].set_title(f"Warped Nissl vs Warped Labels (slice {idx})\n(red=nissl, cyan=labels, white/gray=overlap)")
plt.tight_layout()
plt.show()

#exporting the as a down-sized PNG, and a full native resolution TIFF
hist_norm = (histology - histology.min()) / (np.ptp(histology) + 1e-8)
hist_rgb = (np.stack([hist_norm]*3, axis=-1) * 255).astype(np.uint8)
hist_img = Image.fromarray(hist_rgb).convert("RGBA")

rgba = cmap(masked / (n_labels - 1))
rgba[..., 3] = 0.5                             # match your alpha=0.5
rgba[masked == 0, 3] = 0.0                     # background fully transparent

label_img = Image.fromarray((rgba * 255).astype(np.uint8), mode="RGBA")

composite = Image.alpha_composite(hist_img, label_img)
composite.save(output_path / f"{histo_path.stem}_slice{idx}_overlay.png")

label_rgb = (rgba[..., :3] * 255).astype(np.uint8)   # colored labels, alpha dropped
tifffile.imwrite(
    output_path / f"{histo_path.stem}_slice{idx}_stack.tif",
    np.stack([hist_rgb, label_rgb]),
    photometric="rgb"
)

label_rgb = (rgba[..., :3] * 255).astype(np.uint8)

unique_colors = np.unique(label_rgb.reshape(-1, 3), axis=0)
print("num regions: ", len(unique_colors))

Image.fromarray(label_rgb, mode="RGB").save(
    output_path / f"{histo_path.stem}_slice{idx}_labels.png"
)
