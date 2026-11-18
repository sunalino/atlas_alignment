# Automated Marmoset Atlas Registration and Cell Counting

A pipeline for taking a large histology section image, detecting cells with Cellpose inside a user-defined tissue ROI, registering the section to a sagittal slice of a brain atlas (BMA 1 or BMA 2.0) with ANTs, and assigning every detected cell to an atlas region.

The repo has two parts that meet at the end:

1. **Cell detection** (`step_0` to `step_3`): tile the image, draw an ROI, run Cellpose, map cells to atlas regions.
2. **Atlas registration** (`run_pipeline.py` and the `step0a/0b`, `step1`, `step2` files): find the best matching atlas slice and compute the warp between atlas and histology.

> Note: both parts use "step" numbering. The cell-detection scripts are named `step_0_...`, `step_1_...` (with underscores). The registration scripts are named `step0a_...`, `step1_...`, `step2_...` (without). They are separate stages.

---

## Pipeline overview

```
Raw histology image
   |
   |-- step_0_tile_image.py ----> 2048px FOV tiles + 10x downsampled image + manifest
   |-- step_1_draw_roi.py ------> roi.json, roi_mask.png (tissue ROI)
   |-- step_2_run_cellpose.py --> cell_data.csv, cell_data_filtered.csv + QC figures
   |
Downsampled image
   |
   |-- run_pipeline.py
   |      |-- step0a / step0b ---> candidate atlas slices (AKAZE matching)
   |      |-- step1 -------------> affine + SyN registration per candidate, ranked by MI
   |      |-- step2 -------------> warped atlas labels + overlay for the best slice
   |
   |-- step_3_cell_to_atlas.py -> cells_with_region.csv, region_cell_counts.csv
```

---

## Installation

Python 3.9+ is recommended. Tkinter is needed for the file dialogs (it ships with most Python installs).

```bash
pip install numpy pandas scipy matplotlib pillow tifffile opencv-python \
            scikit-image nibabel antspyx cellpose
```

- Cellpose runs on the GPU (`models.CellposeModel(gpu=True)`), so install a CUDA-enabled PyTorch build.
- `step_2_run_cellpose.py` sets `KMP_DUPLICATE_LIB_OK=TRUE` to avoid an OpenMP conflict on some Windows setups.

### Atlas files

You will need the following for the atlas you use (not included in this repo):

| Atlas | Nissl volume | Region labels |
|-------|--------------|---------------|
| BMA 1 | `bma-1-nissl.nii.gz` | `bma-1-region_seg.nii.gz` |
| BMA 2.0 | `BMA2.0_avg_nissl.nii.gz` | `BMA2.0_regions_label.nii.gz` |

Plus a region lookup table (`.ctbl`) with lines of the form `<id> <name> <r> <g> <b> <a>`.

---

## Part 1: Cell detection

All scripts open a file dialog and ask for the **original** image selected in step 0. Run them in order.

### `step_0_tile_image.py`
Splits the raw image (TIFF/PNG/JPG, BigTIFF supported) into 2048 x 2048 px FOV tiles (row-major, zero-padded names ending in `_fovNNNNN.jpg`). Edges are padded so the last tile lands flush.

Outputs, in `<image>_fovs/` next to the raw image:
- FOV tiles (`.jpg`)
- `tiling_manifest.txt` (grid size, FOV size, downsample factor, paths)
- A 10x downsampled reference image, saved next to the raw image as `<stem>_<cols>_<rows>_downsampled.tif`

Tunable settings are at the top of the script: `fov_size`, `overlap`, `pad_edges`, `jpg_quality`, `downsample_factor`.

### `step_1_draw_roi.py`
Defines the tissue ROI before Cellpose is run. It auto-detects tissue on the downsampled image (blur, Otsu, closing, hole filling, largest component) and shows the result as an editable polygon.

- Drag vertices to edit, shift+click to move the whole polygon, ctrl+click to insert a vertex
- `Esc` starts a new polygon from scratch
- `Enter` or closing the window saves

Outputs: `roi.json`, `roi_mask.png`, `polygon_vertices.csv`. If `roi.json` already exists, it is loaded as the starting polygon.

### `step_2_run_cellpose.py`
Runs Cellpose only on tiles that touch the ROI, then flags each cell as inside or outside the ROI using its centroid.

Outputs in `<image>_fovs/`:
- `cell_data.csv`: every detected cell, with an `in_roi` flag
- `cell_data_filtered.csv`: cells in the ROI with `area_px >= MIN_CELL_AREA` (**use this for step 3**)
- `*_masks.tif`: segmentation masks per tile
- `cell_analysis.png`, `cell_analysis_filtered.png`, `cell_overlay.png`, `cell_overlay_fullres.png`: QC figures
- `zeroed_originals/`: tiles discarded for being out of focus with an implausible cell count

Cellpose settings live in the `CELLPOSE` dict at the top (diameter, flow threshold, cell probability threshold, normalization). Comments in the file give the values used for brightfield.

### `roi_utils.py`
Shared helpers (manifest loading, path resolution, ROI loading) used by steps 1 and 2.

---

## Part 2: Atlas registration

`run_pipeline.py` is a thin runner that calls the step files in order, prints QC summaries between them, and optionally pauses for you to confirm choices.

```bash
python run_pipeline.py                         # asks for BMA 1 / BMA 2
python run_pipeline.py --bma 2 --no-pause
python run_pipeline.py --bma 1 --start-step 1  # reuse step 0 output
python run_pipeline.py --bma 1 --start-step 2  # reuse step 1 output
python run_pipeline.py --show                  # show plots instead of saving PNGs
```

Other options: `--histology`, `--output-root`, `--run-name`, `--slice-range LO HI`, `--max-candidates N`.

Before the first run, edit the **USER-SET PARAMETERS** block at the top of `run_pipeline.py` (`HISTOLOGY_PATH`, `OUTPUT_ROOT`, `RUN_NAME`, and the paths in `ATLAS_CONFIGS`). Use the downsampled image from step 0 as the histology input.

### Stages

| File | What it does |
|------|--------------|
| `step0a_slice_selection_bma1.py` / `step0b_slice_selection_bma2_real.py` | Scores every sagittal atlas slice against the histology using AKAZE keypoint matching, restricts to a slice window, filters outliers, and writes `candidates.json` |
| `step1_antspyx_warping.py` | For each candidate slice, runs an affine preview and a SyNRA registration (atlas to histology) with tissue masks, scores with Mattes mutual information, and saves transforms and the warped atlas |
| `step2_final_warp.py` | Applies the chosen slice's transforms to the label slice, writes the warped labels and overlay images |

### QC printed by the runner
- **Step 0:** keypoint count, best slice overall and within the window, peak-to-median match ratio, candidate table with 3D Slicer mm coordinates
- **Step 1:** candidates ranked by MI (more negative is better) with Dice overlap of the tissue mask against the warped atlas
- **Step 2:** number of regions, fraction of tissue covered by labels, label pixels spilling outside tissue, overlay path

Outputs go to `<OUTPUT_ROOT>/<RUN_NAME>/`, including `run_summary.json`.

---

## Mapping cells to atlas regions

### `step_3_cell_to_atlas.py`
Takes the cell CSV from Part 1 and the transforms from Part 2 and assigns each cell to an atlas region. It asks for:

1. Cell data CSV (`cell_data_filtered.csv`, which has `stitch_x`/`stitch_y` coordinates at the downsampled resolution used for registration)
2. ANTs affine transform (`*_0GenericAffine.mat`)
3. ANTs **inverse** warp (`*_1InverseWarp.nii.gz`, not the forward warp)
4. 2D atlas region segmentation image for the matched slice
5. Region lookup table (`.ctbl`)

Cell points are moved from histology space to atlas space with `ants.apply_transforms_to_points` (affine inverted, inverse warp not inverted), then the region ID at each position is looked up.

Outputs next to the input CSV:
- `cells_with_region.csv`: every cell with atlas coordinates, region ID and name
- `region_cell_counts.csv`: cell counts per region
- `cells_unassigned.csv`: cells that landed outside the atlas image
- `step3_qc_overlay.png`: warped cells over the region map

If more than half of cells are unassigned, the script warns that the wrong coordinate columns, transform direction or slice label image may have been used. If the QC scatter does not line up with the region map, try swapping the `atlas_ix`/`atlas_iy` axes.

---

## Typical workflow

1. `python step_0_tile_image.py`: tile and downsample the raw image
2. `python step_1_draw_roi.py`: confirm or edit the tissue ROI
3. `python step_2_run_cellpose.py`: detect cells in the ROI
4. `python run_pipeline.py --bma 1`: find the best atlas slice and compute the warp
5. `python step_3_cell_to_atlas.py`: assign cells to atlas regions

## Known limitations

- Registration steps 1 and 2 only slice along axis 0 of the atlas volume; the runner exits if step 0 detects a different sagittal axis.
- The `step_3` label image must be a 2D segmentation in the same space as the atlas slice that was registered; check the QC overlay before trusting region counts.
- Hard-coded Windows paths in `run_pipeline.py` and the step files' fallback defaults need updating for your machine.
- Registration quality depends on the slice window (`slice_range`) matching your section; adjust it per dataset.

## License

TODO: add a license.
