"""Shared helpers for the ROI-first pipeline (used by step_1 and step_2)."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def load_manifest(fovs_dir: Path) -> dict:
    manifest = {}
    with open(fovs_dir / "tiling_manifest.txt") as f:
        for line in f:
            if "=" in line:
                k, v = line.split("=", 1)
                manifest[k.strip()] = v.strip()
    return manifest


def paths_for(raw_img_path: Path):
    """Return (fovs_dir, manifest, downsampled_path)."""
    fovs_dir = raw_img_path.parent / (raw_img_path.stem + "_fovs")
    if not fovs_dir.is_dir():
        raise FileNotFoundError(f"{fovs_dir} not found - run step_0 first.")
    manifest = load_manifest(fovs_dir)
    ds_path = Path(manifest["downsampled_path"])
    if not ds_path.exists():
        matches = sorted(raw_img_path.parent.glob(f"{raw_img_path.stem}_*_downsampled.tif"))
        if not matches:
            raise FileNotFoundError("Downsampled image not found - run step_0 first.")
        ds_path = matches[0]
    return fovs_dir, manifest, ds_path


def load_roi(fovs_dir: Path):
    """Return (vertices_ds Nx2 array, mask bool array) or (None, None)."""
    roi_json = fovs_dir / "roi.json"
    mask_png = fovs_dir / "roi_mask.png"
    if not (roi_json.exists() and mask_png.exists()):
        return None, None
    with open(roi_json) as f:
        verts = np.array(json.load(f)["vertices_ds"], dtype=float)
    mask = np.array(Image.open(mask_png)) > 0
    return verts, mask
