"""
run_pipeline.py - thin runner that calls your own step files in order and
prints QC between them.

    step0a_slice_selection_bma1.py        (if you choose BMA 1)
    step0b_slice_selection_bma2_real.py   (if you choose BMA 2)
    step1_antspyx_warping.py
    step2_final_warp.py

Keep this file in the same folder as the four step files. It does NOT contain
any registration / matching logic: it hands each step its paths (the step files
read them with globals().get(...), falling back to their old hard-coded
values), runs it, then reads the variables the step left behind (scores,
results, warped_np, ...) to print a QC summary.

Usage
    python run_pipeline.py                       # asks for BMA 1 / 2
    python run_pipeline.py --bma 2 --no-pause
    python run_pipeline.py --bma 1 --start-step 1    # reuse step-0 output
    python run_pipeline.py --bma 1 --start-step 2    # reuse step-1 output
    python run_pipeline.py --show                # pop up plots (they block until closed)

Without --show, every plt.show() inside the step files is replaced by "save
all open figures as PNGs in the step's folder", so nothing blocks.
"""
import os
import sys
import re
import json
import argparse
import runpy
from pathlib import Path

import numpy as np

# =========================================================
# USER-SET PARAMETERS
# =========================================================
HISTOLOGY_PATH = r"C:\Users\9band\Documents\Chloe\HermesA_15_10_batch_28_18_downsampled.tif"
OUTPUT_ROOT    = r"C:\Users\9band\Documents\tests"
RUN_NAME       = "HermesA_test1"

# Max candidates sent to step 1 (slow). Candidates are ordered best AKAZE first.
MAX_CANDIDATES = 6

ATLAS_CONFIGS = {
    "bma1": dict(
        label="BMA 1",
        step0_file="step0a_slice_selection_bma1.py",
        step0_dirname="step0a_candidate_selection",
        atlas_path=r"C:\Users\9band\Documents\atlas\bma-1-nissl.nii.gz",
        label_path=r"C:\Users\9band\Documents\atlas\bma-1-region_seg.nii.gz",
        ctbl_path=None,            # None -> step 2 opens its file dialog
        slice_range=(150, 450),    # search window for step 0 (depends on your section!)
    ),
    "bma2": dict(
        label="BMA 2.0",
        step0_file="step0b_slice_selection_bma2_real.py",
        step0_dirname="step0b_candidate_selection",
        atlas_path=r"C:\Users\9band\Documents\atlas\BMA2.0_avg_nissl.nii.gz",
        label_path=r"C:\Users\9band\Documents\atlas\brainMINDS3D\BMA2.0_labels_and_templates\BMA2.0_regions_label.nii.gz",
        ctbl_path=None,
        slice_range=(120, 180),
    ),
}
STEP1_FILE = "step1_antspyx_warping.py"
STEP2_FILE = "step2_final_warp.py"

HERE = Path(__file__).resolve().parent
PAUSE = True


# =========================================================
# HELPERS
# =========================================================
def banner(text):
    """Print a section header between two rows of '=' characters."""
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)


def print_table(headers, rows):
    """Print a left-aligned plain-text table (used for all QC summaries)."""
    rows = [[str(c) for c in r] for r in rows]
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h)
              for i, h in enumerate(headers)]
    line = "  ".join(h.ljust(w) for h, w in zip(headers, widths))
    print(line)
    print("-" * len(line))
    for r in rows:
        print("  ".join(c.ljust(w) for c, w in zip(r, widths)))


def ask(prompt):
    """QC gate: return what the user typed, or "" (= accept default) if
    --no-pause was given or there is no terminal."""
    if not PAUSE:
        return ""
    try:
        return input(prompt).strip()
    except EOFError:
        return ""


def slice_to_slicer_mm(idx, affine, sag_axis=0):
    """Slice index -> 3D Slicer mm from the atlas affine (same maths as your
    notebook 0b). Verify one slice against 3D Slicer once."""
    import nibabel as nib
    coord = np.zeros(3)
    coord[sag_axis] = idx
    world = nib.affines.apply_affine(affine, coord)
    ax = int(np.argmax(np.abs(affine[:3, sag_axis])))
    val = world[ax]
    if ax in (0, 1):
        val = -val
    return float(val)


def mask_dice(a, b):
    """Dice overlap of two boolean masks (1.0 = identical)."""
    tot = a.sum() + b.sum()
    return float(2 * np.logical_and(a, b).sum() / tot) if tot else 0.0


class FigureSaver:
    """Replacement for plt.show(): save every open figure as a PNG, then close
    them, so the step files run without blocking on plot windows."""

    def __init__(self):
        self.folder = None
        self.prefix = "fig"
        self.count = 0

    def start(self, folder, prefix):
        os.makedirs(folder, exist_ok=True)
        self.folder, self.prefix, self.count = folder, prefix, 0

    def __call__(self, *args, **kwargs):
        import matplotlib.pyplot as plt
        for num in plt.get_fignums():
            fig = plt.figure(num)
            self.count += 1
            fig.savefig(os.path.join(self.folder, f"{self.prefix}_fig{self.count:03d}.png"),
                        dpi=100, bbox_inches="tight")
        plt.close("all")


def run_step(filename, params, label):
    """Run one step file and return the variables it defined (its namespace).
    `params` are placed in the file's globals before it runs."""
    path = HERE / filename
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - keep the step files next to run_pipeline.py")
    banner(f"RUNNING {label}  ({filename})")
    return runpy.run_path(str(path), init_globals=params, run_name="__step__")


# =========================================================
# QC AFTER EACH STEP
# =========================================================
def qc_step0(ns, cfg):
    """Print the step-0 QC summary and return (candidates, {slice: matches})."""
    lo, hi = ns.get("threshold", cfg["slice_range"])
    scores = np.asarray(ns["scores"])
    aff = ns["nii"].affine
    axis = ns.get("sag_axis", 0)

    g_best = int(np.argmax(scores))
    windowed = [(int(n), int(s)) for n, s in ns["sorted_scores"]]
    candidates = [int(c) for c in ns["candidates"]]
    akaze = {n: s for n, s in windowed}

    print("\n--- STEP 0 QC ---")
    print(f"Histology keypoints     : {len(ns['kp_hist'])}")
    print(f"Best slice overall      : {g_best}  ({scores[g_best]} good matches)")
    if windowed:
        w_i, w_s = windowed[0]
        med = float(np.median(scores)) or 1.0
        print(f"Best slice in window    : {w_i}  ({w_s} good matches)  window {lo}-{hi}")
        print(f"Peak / median matches   : {w_s / med:.1f}x   (higher = clearer peak)")
        if w_s < 10:
            print("  WARNING: very few good matches - AKAZE may not be reliable here.")
    if not (lo < g_best < hi):
        print(f"  WARNING: global best ({g_best}) is outside your window {lo}-{hi}.")
    if not candidates:
        print("  WARNING: no candidates survived the filtering.")

    rows = [[r, c, akaze.get(c, "?"), f"{slice_to_slicer_mm(c, aff, axis):.4f}"]
            for r, c in enumerate(candidates, 1)]
    print("\nBest slices (candidates, ranked by AKAZE good matches):")
    print_table(["rank", "slice", "matches", "slicer_mm"], rows)
    return candidates, akaze


def qc_step1(ns, akaze, aff, out_dir):
    """Print the step-1 QC table, save qc_step1.json, return the ranked list."""
    results = ns["results"]
    tissue = ns["hist_tissue_mask"]
    ranked = []
    for r in results:
        w = r["warped_atlas"].numpy()
        dice = mask_dice(tissue, w > 0.02 * w.max())
        ranked.append(dict(index=int(r["index"]), mi=float(r["score"]), dice=dice))
    ranked.sort(key=lambda r: r["mi"])           # MI is negative: lower = better

    print("\n--- STEP 1 QC ---")
    print("Ranked by Mattes MI from your step 1 (lower / more negative = better).")
    print("Dice = overlap of histology tissue mask with warped-atlas mask (1.0 = perfect).")
    rows = [[k, r["index"], akaze.get(r["index"], "-"), f"{r['mi']:.4f}", f"{r['dice']:.3f}",
             f"{slice_to_slicer_mm(r['index'], aff):.4f}"] for k, r in enumerate(ranked, 1)]
    print_table(["rank", "slice", "akaze", "MI", "dice", "slicer_mm"], rows)

    best = ranked[0]
    print(f"\nBest warped slice: {best['index']}  (MI={best['mi']:.4f}, dice={best['dice']:.3f})")
    if best["dice"] < 0.8:
        print("  WARNING: best slice has tissue Dice < 0.8 (rough rule of thumb) - check its overlay PNG.")
    if len(ranked) > 1 and abs(ranked[0]["mi"] - ranked[1]["mi"]) < 0.01:
        print("  NOTE: top two slices have almost identical MI - look at both overlays.")

    with open(os.path.join(out_dir, "qc_step1.json"), "w") as f:
        json.dump(ranked, f, indent=2)
    return ranked


def qc_step2(ns):
    """Print step-2 QC (label coverage etc.) and the overlay path."""
    warped = ns["warped_np"]
    tissue = ns["hist_tissue_mask"]
    lab = warped > 0
    n_regions = len(np.unique(warped[lab]))
    coverage = float(np.logical_and(lab, tissue).sum() / max(tissue.sum(), 1))
    spill = float(np.logical_and(lab, ~tissue).sum() / max(lab.sum(), 1))
    overlay = Path(ns["output_path"]) / f"{ns['histo_path'].stem}_slice{ns['idx']}_overlay.png"

    print("\n--- STEP 2 QC ---")
    print(f"Distinct regions in warped labels       : {n_regions}")
    print(f"Histology tissue covered by labels      : {coverage:.1%}")
    print(f"Label pixels falling outside the tissue : {spill:.1%}")
    if n_regions < 5:
        print("  WARNING: very few regions - labels may not have warped correctly.")
    if coverage < 0.8:
        print("  WARNING: labels cover <80% of the tissue (rough rule of thumb) - check the overlay.")
    print(f"Overlay picture: {overlay}")
    return dict(n_regions=n_regions, coverage=coverage, spill=spill, overlay=str(overlay))


# =========================================================
# MAIN
# =========================================================
def main():
    """Run step 0 -> QC gate -> step 1 -> QC gate -> step 2 -> QC."""
    global PAUSE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bma", choices=["1", "2"], help="atlas version (asked if omitted)")
    ap.add_argument("--histology", default=HISTOLOGY_PATH)
    ap.add_argument("--output-root", default=OUTPUT_ROOT)
    ap.add_argument("--run-name", default=RUN_NAME)
    ap.add_argument("--start-step", type=int, choices=[0, 1, 2], default=0)
    ap.add_argument("--slice-range", type=int, nargs=2, metavar=("LO", "HI"))
    ap.add_argument("--max-candidates", type=int, default=MAX_CANDIDATES)
    ap.add_argument("--no-pause", action="store_true")
    ap.add_argument("--show", action="store_true", help="show plots instead of saving them")
    args = ap.parse_args()
    PAUSE = not args.no_pause

    if not args.show:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    saver = FigureSaver()
    if not args.show:
        plt.show = saver

    if args.bma:
        key = f"bma{args.bma}"
    else:
        while True:
            a = input("Which atlas are you using?  [1] BMA 1   [2] BMA 2.0 : ").strip()
            if a in ("1", "2"):
                key = f"bma{a}"
                break
    cfg = dict(ATLAS_CONFIGS[key])
    slice_range = tuple(args.slice_range) if args.slice_range else cfg["slice_range"]

    run_dir = os.path.join(args.output_root, args.run_name)
    d0 = os.path.join(run_dir, cfg["step0_dirname"])
    d12 = os.path.join(run_dir, "step1_step2")        # step 2 reads step 1's transforms from here
    os.makedirs(run_dir, exist_ok=True)
    banner(f"Atlas: {cfg['label']}   |   run: {args.run_name}")
    print(f"Histology: {args.histology}\nAtlas    : {cfg['atlas_path']}\nOutput   : {run_dir}")

    # ---------------- step 0 ----------------
    akaze, aff = {}, None
    if args.start_step == 0:
        saver.start(d0, "step0")
        ns0 = run_step(cfg["step0_file"], dict(
            RUN_NAME=args.run_name, OUTDIR=d0, ATLAS_PATH=cfg["atlas_path"],
            HISTOLOGY_PATH=args.histology, SLICE_RANGE=slice_range), "STEP 0")
        axis = ns0.get("sag_axis", 0)
        if axis != 0:
            sys.exit(f"Sagittal axis is {axis}, but step 1/2 only slice along axis 0. "
                     "Those files need changing before this atlas can be used.")
        candidates, akaze = qc_step0(ns0, dict(cfg, slice_range=slice_range))
        aff = ns0["nii"].affine
    else:
        with open(os.path.join(d0, "candidates.json")) as f:
            candidates = json.load(f)
        print(f"Loaded step-0 candidates from disk: {candidates}")

    # ---------------- step 1 ----------------
    if args.start_step <= 1:
        ans = ask("\n[QC gate] Enter = warp these candidates, or type slice numbers "
                  "(comma-separated) to use your own list, q = quit: ")
        if ans.lower() == "q":
            return
        if ans:
            candidates = [int(x) for x in re.split(r"[,\s]+", ans) if x]
        if args.max_candidates:
            candidates = candidates[:args.max_candidates]
        if not candidates:
            sys.exit("No candidate slices to warp.")
        print(f"Warping slices: {candidates}")

        saver.start(d12, "step1")
        ns1 = run_step(STEP1_FILE, dict(
            ATLAS_PATH=cfg["atlas_path"], HISTOLOGY_PATH=args.histology,
            OUTPUT_DIR=d12, CANDIDATES=candidates), "STEP 1")
        if aff is None:
            import nibabel as nib
            aff = nib.load(cfg["atlas_path"]).affine
        ranked = qc_step1(ns1, akaze, aff, d12)
    else:
        with open(os.path.join(d12, "qc_step1.json")) as f:
            ranked = json.load(f)
        print(f"Loaded step-1 results from disk: best slice {ranked[0]['index']}")

    # ---------------- step 2 ----------------
    best = ranked[0]["index"]
    ans = ask(f"\n[QC gate] Enter = use best slice {best}, or type another slice from the "
              f"table, q = quit: ")
    if ans.lower() == "q":
        return
    if ans:
        best = int(ans)
        if best not in [r["index"] for r in ranked]:
            sys.exit(f"Slice {best} was not warped in step 1.")

    saver.start(d12, "step2")
    ns2 = run_step(STEP2_FILE, dict(
        ATLAS_PATH=cfg["atlas_path"], LABEL_PATH=cfg["label_path"],
        HISTOLOGY_PATH=args.histology, OUTPUT_DIR=d12,
        CTBL_PATH=cfg["ctbl_path"], SLICE_IDX=best), "STEP 2")
    s2 = qc_step2(ns2)

    with open(os.path.join(run_dir, "run_summary.json"), "w") as f:
        json.dump(dict(bma=key, final_slice=best, step2=s2), f, indent=2)
    banner("DONE")
    print(f"Final slice {best}.  Summary: {os.path.join(run_dir, 'run_summary.json')}")


if __name__ == "__main__":
    main()
