# ---- notebook cell 1 ----
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
import json, os

run_name = globals().get("RUN_NAME", "HermesA_test1")
outdir = globals().get("OUTDIR", os.path.join("tests", run_name, "step0a_candidate_selection"))
os.makedirs(outdir, exist_ok=True)
# Load the NIfTI file
nii = nib.load(globals().get("ATLAS_PATH", r"C:\Users\9band\Documents\ANTsTutorial\bma-1-nissl.nii.gz"))   

# Extract voxel values as a NumPy array
print(nib.aff2axcodes(nii.affine))
print("r-axis is saggital view")
volume = nii.get_fdata()

sag_slices = [np.fliplr(np.rot90(volume[i, :, :])) for i in range(volume.shape[0])]

print("Shape:", volume.shape)

#adjusting for voxel sizes
vx, vy, vz = nii.header.get_zooms()

plt.imshow((sag_slices[300]),cmap="gray",aspect=  vz/vy)


# ---- notebook cell 3 ----
import cv2
import numpy as np
import matplotlib.pyplot as plt

print(cv2.__version__)
print(cv2.__file__)

histology = cv2.imread(globals().get("HISTOLOGY_PATH", r"C:\Users\9band\Documents\Chloe\HermesA_15_10_batch_28_18_downsampled.tif"), cv2.IMREAD_GRAYSCALE)
detector = cv2.AKAZE_create()
kp_hist, des_hist = detector.detectAndCompute(histology, None)
bf = cv2.BFMatcher(cv2.NORM_HAMMING)
scores= []

hist_draw = cv2.drawKeypoints(histology, kp_hist, None)

plt.imshow(hist_draw)
plt.title(f"{len(kp_hist)} keypoints")
plt.show()

atlas = sag_slices[300].astype(np.float32)

atlas -= atlas.min()
atlas /= atlas.max()
atlas = (atlas * 255).astype(np.uint8)

# Resize to match histology dimensions
atlas = cv2.resize(atlas,(histology.shape[1], histology.shape[0]),interpolation=cv2.INTER_LINEAR)

kp_atlas, des_atlas = detector.detectAndCompute(atlas, None)

atlas_draw = cv2.drawKeypoints(atlas, kp_atlas, None)

plt.imshow(atlas_draw)
plt.title(f"{len(kp_atlas)} keypoints")
plt.show()


# ---- notebook cell 5 ----
i = 0
for atlas in sag_slices:
    if i%10 == 0:
        print(f"working on slice {i}")
    i+=1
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
plt.figure(figsize=(10,4))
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
best_slice = cv2.resize(best_slice,(histology.shape[1], histology.shape[0]))
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.imshow(histology, cmap="gray")
plt.title("Histology")
plt.subplot(1,2,2)
plt.imshow(best_slice, cmap="gray")
plt.title(f"Best Atlas Slice ({best})")
plt.show()


# ---- notebook cell 6 ----
#print(scores)
#print(best)
sorted_scores = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
print(sorted_scores[:11])

threshold = globals().get("SLICE_RANGE", (150, 450)) 
sorted_scores = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
sorted_scores = [(num, score) for num, score in sorted_scores if num < threshold[1] and num > threshold[0]]


# ---- notebook cell 7 ----
for num, score in sorted_scores[:20]:
    plt.figure(figsize=(12,5))
    plt.subplot(1,2,1)
    plt.imshow(histology, cmap="gray")
    plt.title("Histology")
    plt.subplot(1,2,2)
    plt.imshow(sag_slices[num], cmap="gray", aspect=vz/vy)
    plt.title(f"Atlas Slice ({num}) - Matches: {score}")
    plt.show()


# ---- notebook cell 8 ----
sum_slice_num =0
for num, score in sorted_scores[:20]:
    sum_slice_num += num
avg_slice_num = sum_slice_num / 20
print(f"Average slice number of top 20 matches: {avg_slice_num}")

top_twenty_filtered = [(num,score) for num, score in sorted_scores[:20] if num > avg_slice_num]
print(top_twenty_filtered)


# ---- notebook cell 9 ----
top20 = sorted_scores[:35]
slice_nums = np.array([num for num, _ in top20])
mean = np.mean(slice_nums)
std = np.std(slice_nums)

# Keep slices within 1 standard deviation
filtered = [(num, score)for num, score in top20 if abs(num - mean) <= std]

for num, score in filtered:
    plt.figure(figsize=(12,5))
    plt.subplot(1,2,1)
    plt.imshow(histology, cmap="gray")
    plt.title("Histology")
    plt.subplot(1,2,2)
    plt.imshow(sag_slices[num], cmap="gray", aspect=vz/vy)
    plt.title(f"Atlas Slice ({num}) - Matches: {score}")
    plt.show()


# ---- notebook cell 10 ----
top_five = filtered
five_mean = np.mean([num for num, _ in top_five])
print(f"Mean slice number of top 5 matches: {five_mean}")
five_SD = np.std([num for num, _ in top_five])
top_five = [(num,score) for num,score in top_five if abs(num-five_mean) <= five_SD * 1.5]
print(top_five)

for num, score in top_five:
    plt.figure(figsize=(12,5))
    plt.subplot(1,2,1)
    plt.imshow(histology, cmap="gray")
    plt.title("Histology")
    plt.subplot(1,2,2)
    plt.imshow(sag_slices[num], cmap="gray", aspect=vz/vy)
    #0.03994 is average mm per slice given this specific atlas
    plt.title(f"Atlas Slice ({num}) - Matches: {score} - 3D Slicer: {round(num *0.03994 - 13.54, 4)}mm")
    plt.show()


# ---- notebook cell 11 ----
candidates = [idx for idx, _ in top_five]
with open(os.path.join(outdir, "candidates.json"), "w") as f:
    json.dump(candidates, f, indent=2)
