# ---- notebook cell 1 ----
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
import json, os
# ---- USER: point this at your BMA2.0 nissl volume ----

#need to import run_name, ADD distinction betwene use of BMA 2 or BMA 1

outdir = globals().get("OUTDIR", os.path.join("tests", globals().get("RUN_NAME", "run"), "step0b_candidate_selection"))
ATLAS_PATH = globals().get("ATLAS_PATH", r"C:\Users\9band\Documents\atlas\BMA2.0_avg_nissl.nii.gz")
os.makedirs(outdir, exist_ok=True)

nii = nib.load(ATLAS_PATH)
axcodes = nib.aff2axcodes(nii.affine)
print("Axis codes:", axcodes)

# BMA2.0 is a different (population-based) volume from BMA1, so we can't
# assume the sagittal axis is still axis 0 like it was for bma-1-nissl.
# Detect it from the affine instead of hardcoding it.
if "R" in axcodes:
    sag_axis = axcodes.index("R")
elif "L" in axcodes:
    sag_axis = axcodes.index("L")
else:
    raise ValueError(f"Could not find a left-right axis in {axcodes}")

print(f"Sagittal axis is axis {sag_axis} ({axcodes[sag_axis]}) -> this is the axis we'll slice along")

volume = nii.get_fdata()
print("Shape:", volume.shape)

# Build the list of sagittal slices along whichever axis was detected above
if sag_axis == 0:
    sag_slices = [np.fliplr(np.rot90(volume[i, :, :])) for i in range(volume.shape[0])]
    remaining_zooms = (1, 2) 
    sag_slices = []
    for i in range(volume.shape[0]):
        img = volume[i, :,:]
        img = np.squeeze(img)
        if img.ndim == 3:
            img = img.mean(axis=-1)
        img = np.fliplr(np.rot90(img))
        sag_slices.append(img)

elif sag_axis == 1:
    sag_slices = [np.fliplr(np.rot90(volume[:, i, :])) for i in range(volume.shape[1])]
    remaining_zooms = (0, 2)
else:
    sag_slices = [np.fliplr(np.rot90(volume[:, :, i])) for i in range(volume.shape[2])]
    remaining_zooms = (0, 1)

# adjusting for voxel sizes
zooms = nii.header.get_zooms()
vy, vz = zooms[remaining_zooms[0]], zooms[remaining_zooms[1]]

mid = len(sag_slices) // 2
plt.imshow(sag_slices[mid], cmap="gray", aspect=vz / vy)
plt.title(f"Middle sagittal slice ({mid})")


# ---- notebook cell 3 ----
import cv2
import numpy as np
import matplotlib.pyplot as plt

# ---- USER: point this at your histology scan ----
HISTOLOGY_PATH = globals().get("HISTOLOGY_PATH", r"C:\Users\9band\Documents\lab_scans\HermesB.png")

histology = cv2.imread(HISTOLOGY_PATH, cv2.IMREAD_GRAYSCALE)
detector = cv2.AKAZE_create()
kp_hist, des_hist = detector.detectAndCompute(histology, None)
bf = cv2.BFMatcher(cv2.NORM_HAMMING)
scores = []

hist_draw = cv2.drawKeypoints(histology, kp_hist, None)

plt.imshow(hist_draw)
plt.title(f"{len(kp_hist)} keypoints")
plt.show()

atlas = sag_slices[mid].astype(np.float32)

atlas -= atlas.min()
atlas /= atlas.max()
atlas = (atlas * 255).astype(np.uint8)

# Resize to match histology dimensions
atlas = cv2.resize(atlas, (histology.shape[1], histology.shape[0]), interpolation=cv2.INTER_LINEAR)

kp_atlas, des_atlas = detector.detectAndCompute(atlas, None)

atlas_draw = cv2.drawKeypoints(atlas, kp_atlas, None)

plt.imshow(atlas_draw)
plt.title(f"{len(kp_atlas)} keypoints")
plt.show()


# ---- notebook cell 5 ----
i = 0
for atlas in sag_slices:
    if i % 10 == 0:
        print(f"working on slice {i}")
    i += 1
    atlas = atlas.astype(np.float32)
    atlas -= atlas.min()

    if atlas.max() > 0:
        atlas /= atlas.max()
    atlas = (atlas * 255).astype(np.uint8)

    atlas = cv2.resize(atlas, (histology.shape[1], histology.shape[0]), interpolation=cv2.INTER_LINEAR)
    kp_atlas, des_atlas = detector.detectAndCompute(atlas, None)

    if des_atlas is None:
        scores.append(0)
        continue

    matches = bf.knnMatch(des_hist, des_atlas, k=2)
    good = []

    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good.append(m)

    scores.append(len(good))

scores = np.array(scores)
best = np.argmax(scores)
print(f"\nBest slice: {best}")
print(f"Good matches: {scores[best]}")

# Plot similarity curve
plt.figure(figsize=(10, 4))
plt.plot(scores)
plt.xlabel("Sagittal Slice")
plt.ylabel("AKAZE Matches")
plt.title("Atlas Slice Similarity")
plt.show()

# Show best slice
best_slice = sag_slices[best]
best_slice = best_slice.astype(np.float32)
best_slice -= best_slice.min()
best_slice /= best_slice.max()
best_slice = (255 * best_slice).astype(np.uint8)
best_slice = cv2.resize(best_slice, (histology.shape[1], histology.shape[0]))
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.imshow(histology, cmap="gray")
plt.title("Histology")
plt.subplot(1, 2, 2)
plt.imshow(best_slice, cmap="gray")
plt.title(f"Best Atlas Slice ({best})")
plt.show()


# ---- notebook cell 6 ----
#print(scores)
#print(best)
threshold = globals().get("SLICE_RANGE", (120, 180)) 
sorted_scores = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
sorted_scores = [(num, score) for num, score in sorted_scores if num < threshold[1] and num > threshold[0]]
print(sorted_scores[:11])


# ---- notebook cell 7 ----
for num, score in sorted_scores[:20]:
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(histology, cmap="gray")
    plt.title("Histology")
    plt.subplot(1, 2, 2)
    plt.imshow(sag_slices[num], cmap="gray", aspect=vz / vy)
    plt.title(f"Atlas Slice ({num}) - Matches: {score}")
    plt.show()


# ---- notebook cell 8 ----
sum_slice_num = 0
for num, score in sorted_scores[:20]:
    sum_slice_num += num
avg_slice_num = sum_slice_num / 20
print(f"Average slice number of top 20 matches: {avg_slice_num}")

top_twenty_filtered = [(num, score) for num, score in sorted_scores[:20] if num > avg_slice_num]
print(top_twenty_filtered)


# ---- notebook cell 9 ----
top20 = sorted_scores[:35]
slice_nums = np.array([num for num, _ in top20])
mean = np.mean(slice_nums)
std = np.std(slice_nums)

# Keep slices within 1 standard deviation
filtered = [(num, score) for num, score in top20 if abs(num - mean) <= std]


# ---- notebook cell 10 ----
# ---- generic slice-index -> 3D Slicer mm conversion ----
# BMA1's notebook used a hardcoded "0.03994 mm/slice, -13.54 offset" formula that
# was fit specifically to bma-1-nissl's affine. That won't be correct for BMA2.0's
# affine, so instead we compute the mm coordinate directly from the NIfTI affine
# for whichever atlas is loaded.
def slice_to_slicer_mm(idx, affine, sag_axis):
    coord = np.zeros(3)
    coord[sag_axis] = idx
    world_ras = nib.affines.apply_affine(affine, coord)
    world_axis = int(np.argmax(np.abs(affine[:3, sag_axis])))
    val = world_ras[world_axis]
    if world_axis in (0, 1):
        val = -val
    return val

top_five = filtered
five_mean = np.mean([num for num, _ in top_five])
print(f"Mean slice number of top 5 matches: {five_mean}")
five_SD = np.std([num for num, _ in top_five])
top_five = [(num, score) for num, score in top_five if abs(num - five_mean) <= five_SD * 1.5]
print(top_five)

for num, score in top_five:
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(histology, cmap="gray")
    plt.title("Histology")
    plt.subplot(1, 2, 2)
    plt.imshow(sag_slices[num], cmap="gray", aspect=vz / vy)
    mm = slice_to_slicer_mm(num, nii.affine, sag_axis)
    plt.title(f"Atlas Slice ({num}) - Matches: {score} - 3D Slicer: {round(mm, 4)}mm")
    plt.show()


# ---- notebook cell 11 ----
print(top_five[:11])

candidates = [idx for idx,_ in top_five]
with open(os.path.join(outdir, "candidates.json"), "w") as f:
    json.dump(candidates, f, indent =2 )
