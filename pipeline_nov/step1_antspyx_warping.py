import os
import numpy as np
import nibabel as nib
import cv2
import ants
import matplotlib.pyplot as plt
import json
# =========================================================
# 0. USER-SET PARAMETERS
# =========================================================
atlas_path      = globals().get("ATLAS_PATH", r"C:\Users\9band\Documents\atlas\bma-1-nissl.nii.gz")
histology_path  = globals().get("HISTOLOGY_PATH", r"C:\Users\9band\Documents\Chloe\HermesA_15_10_batch_28_18_downsampled.tif")
output_dir      = globals().get("OUTPUT_DIR", r"C:\Users\9band\Documents\tests\bma1_test_hermes")
choices = [(258, np.int64(71)), (276, np.int64(71)), (257, np.int64(68)), 
           (283, np.int64(66))]


candidate_indices = list(globals().get("CANDIDATES", [num for num, slices in choices]))

# Histology background convention
histology_background_is_bright = True
os.makedirs(output_dir, exist_ok=True)

# 1. LOAD ATLAS VOLUME
ref = nib.load(atlas_path)
volume = np.squeeze(ref.get_fdata())
print("Atlas volume shape:", volume.shape)

vx, vy, vz = ref.header.get_zooms()[:3]
print(f"Voxel spacing: vx={vx}, vy={vy}, vz={vz}")

sag_slices = []
for i in range(volume.shape[0]):
    img = volume[i, :,:]
    img = np.squeeze(img)
    if img.ndim == 3:
        img = img.mean(axis=-1)
    img = np.fliplr(np.rot90(img))
    sag_slices.append(img)

def get_sag_slice(vol, idx):
    return sag_slices[idx]

def get_bbox(mask):
    """Return (r0, r1, c0, c1) inclusive bounding box of nonzero mask pixels."""
    ys, xs = np.where(mask)
    if len(ys) == 0:
        raise ValueError("Mask is empty - thresholding found no foreground pixels.")
    return ys.min(), ys.max(), xs.min(), xs.max()

def norm01(a):
    a = a.astype(np.float32)
    rng = a.max() - a.min()
    return (a - a.min()) / rng if rng > 0 else a


# 2. LOAD HISTOLOGY 
histology = cv2.imread(histology_path, cv2.IMREAD_GRAYSCALE)
if histology is None:
    raise FileNotFoundError(f"Could not read PNG at {histology_path}")

hist_n = norm01(histology)
fixed = ants.from_numpy(hist_n, spacing=(1.0, 1.0)) 

# tissue mask + bbox for histology (used to place the atlas at the right
# initial scale/position before registration)
_, otsu = cv2.threshold(histology, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
if histology_background_is_bright:
    hist_tissue_mask = otsu == 0
else:
    hist_tissue_mask = otsu == 255

hr0, hr1, hc0, hc1 = get_bbox(hist_tissue_mask)
print(f"Histology tissue bbox: rows {hr0}-{hr1}, cols {hc0}-{hc1}")

fixed_mask = ants.from_numpy(hist_tissue_mask.astype(np.float32), spacing=(1.0, 1.0))
plt.figure(figsize=(6, 6))
plt.imshow(histology, cmap="gray")
plt.gca().add_patch(plt.Rectangle((hc0, hr0), hc1 - hc0, hr1 - hr0,edgecolor="lime", facecolor="none", linewidth=2))
plt.title("Histology with detected tissue bounding box")
plt.show()

# 3. BUILD MOVING (ATLAS) IMAGE + MASK FOR A GIVEN SLICE
#    Crop the atlas slice to its own tissue bbox, resize it to fit the
#    histology's tissue bbox, and place it on a canvas the same shape as
#    the histology. This gives affine/SyN a much closer starting point
#    than a naive full-canvas resize.
def build_moving_for_slice(atlas_slice_np):
    atlas_mask = atlas_slice_np > (atlas_slice_np.max() * 0.02)
    ar0, ar1, ac0, ac1 = get_bbox(atlas_mask)
    atlas_crop = atlas_slice_np[ar0:ar1 + 1, ac0:ac1 + 1]
    target_h = hr1 - hr0 + 1
    target_w = hc1 - hc0 + 1
    atlas_crop_resized = cv2.resize(atlas_crop, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros(histology.shape, dtype=np.float32)
    canvas[hr0:hr1 + 1, hc0:hc1 + 1] = atlas_crop_resized
    canvas_mask = np.zeros(histology.shape, dtype=bool)
    canvas_mask[hr0:hr1 + 1, hc0:hc1 + 1] = True
    return norm01(canvas), canvas_mask

def slice_to_slicer_mm(idx, affine, sag_axis):
    coord = np.zeros(3)
    coord[sag_axis] = idx
    world_ras = nib.affines.apply_affine(affine, coord)
    world_axis = int(np.argmax(np.abs(affine[:3, sag_axis])))
    val = world_ras[world_axis]
    if world_axis in (0, 1):
        val = -val
    return val
# 4. OVERLAY / DISPLAY HELPER
def show_registration_result(fixed_img, warped_img, title_suffix="", aspect=1.0):
    fixed_n = norm01(fixed_img.numpy())
    warped_n = norm01(warped_img.numpy())

    fig, ax = plt.subplots(1, 3, figsize=(15, 5))

    ax[0].imshow(fixed_n, cmap="gray", aspect=aspect)
    ax[0].set_title(f"Histology {title_suffix}")
   
    ax[1].imshow(warped_n, cmap="gray", aspect=aspect)
    ax[1].set_title(f"Warped atlas {title_suffix}")

    overlay = np.zeros((*fixed_n.shape, 3), dtype=np.float32)
    overlay[..., 0] = fixed_n     # red = histology
    overlay[..., 1] = warped_n    # cyan = warped atlas
    overlay[..., 2] = warped_n
    ax[2].imshow(overlay, aspect=aspect)
    ax[2].set_title(f"Overlay {title_suffix}\n(red=histology, cyan=atlas, white/gray=match)")

    plt.tight_layout()
    plt.show()

# 5. REGISTER ATLAS -> HISTOLOGY FOR EACH CANDIDATE SLICE
results = []

for idx in candidate_indices:
    print(f"\n--- Warping atlas slice {idx} onto histology ---")

    atlas_slice_np = get_sag_slice(sag_slices, idx)
    moving_np, moving_mask_np = build_moving_for_slice(atlas_slice_np)
    moving = ants.from_numpy(moving_np, spacing=(1.0, 1.0))
    moving_mask = ants.from_numpy(moving_mask_np.astype(np.float32), spacing=(1.0, 1.0))

    # Stage 1: affine only, masked (sanity check gross alignment)
    reg_affine = ants.registration(
        fixed=fixed,
        moving=moving,
        type_of_transform="Affine",
        mask=fixed_mask,
        moving_mask=moving_mask,
        outprefix=os.path.join(output_dir, f"reg_affine_{idx}_"),
    )
    print(f"  Affine-only preview for slice {idx}:")
    show_registration_result(fixed, reg_affine["warpedmovout"],
                              title_suffix=f"(slice {idx}, affine only)")

    # Stage 2: rigid + affine + SyN, masked
    reg = ants.registration(fixed=fixed,moving=moving,type_of_transform="SyNRA",mask=fixed_mask,moving_mask=moving_mask,outprefix=os.path.join(output_dir, f"reg_syn_{idx}_"),)
    warped_atlas = reg["warpedmovout"]
    score = ants.image_similarity(fixed, warped_atlas, metric_type="MattesMutualInformation")
    print(f"Slice {idx}: similarity (MI, lower is better) = {score:.4f}")
    show_registration_result(fixed, warped_atlas, title_suffix=f"(slice {idx}, SyN)")

    # Save warped atlas (now in histology's pixel grid) as its own image
    out_path = os.path.join(output_dir, f"warped_atlas_slice{idx}.nii.gz")
    ants.image_write(warped_atlas, out_path)

    results.append({"index": idx,"score": score,"warped_atlas": warped_atlas,"reg": reg,"out_path": out_path,})


# 6. PICK BEST SCORING SLICE AND SHOW IT
best = sorted(results, key=lambda r: r["score"])[:3]
min_mm = -14.9
max_mm = 15.0
num_slices = 300

for result in best:

    idx = result["index"]
    score = result["score"]
    warped = result["warped_atlas"]
    x_mm = min_mm + (idx / (num_slices - 1)) * (max_mm - min_mm)
    plt.figure(figsize=(18,8))
    plt.subplot(1,3,1)
    plt.imshow(histology, cmap="gray")
    plt.title("Histology")
    plt.subplot(1,3,2)
    plt.imshow(warped.numpy(), cmap="gray", aspect=vy/vz)
    plt.title(f"Warped Atlas\n"f"Slice {idx}\n"f"Score: {score:.4f}\n"f"3D Slicer X: {x_mm:.4f} mm")
    plt.subplot(1,3,3)

    fixed_n = norm01(histology)
    warped_n = norm01(warped.numpy())

    overlay = np.zeros((*fixed_n.shape, 3), dtype=np.float32)
    overlay[..., 0] = fixed_n
    overlay[..., 1] = warped_n
    overlay[..., 2] = warped_n

    plt.imshow(overlay)
    plt.title("Red/Cyan Overlay")

    plt.tight_layout()
    plt.show()

print(f"\nSaved warped atlas to: {best[0]['out_path']}")
print("Forward transforms (atlas -> histology space):", best[0]["reg"]["fwdtransforms"])
print("Inverse transforms (histology -> atlas space):", best[0]["reg"]["invtransforms"])