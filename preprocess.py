import argparse
import glob
import json
import os
import random
from multiprocessing import Pool

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

SIZE = 256
DZ = 2.0
MAPS = ("tmax", "cbf", "cbv", "mtt")


def load(path):
    img = nib.as_closest_canonical(nib.load(path))
    return img.get_fdata(dtype=np.float32), img.header.get_zooms()[:3]


def crop(vol, center, fill):
    out = np.full((SIZE, SIZE, vol.shape[2]), fill, dtype=vol.dtype)
    start = [int(round(c)) - SIZE // 2 for c in center]
    src, dst = [], []
    for s, n in zip(start, vol.shape[:2]):
        a, b = max(s, 0), min(s + SIZE, n)
        src.append(slice(a, b))
        dst.append(slice(a - s, b - s))
    out[dst[0], dst[1]] = vol[src[0], src[1]]
    return out


def process(sid, root, dwi):
    d = f"{root}/derivatives/{sid}/ses-01"
    paths = {
        "ncct": f"{root}/raw_data/{sid}/ses-01/{sid}_ses-01_ncct.nii.gz",
        **{m: f"{d}/perfusion-maps/{sid}_ses-01_space-ncct_{m}.nii.gz" for m in MAPS},
        "lesion": f"{dwi}/derivatives/{sid}/ses-02/{sid}_ses-02_space-ncct_lesion-msk.nii.gz",
    }
    if not all(os.path.exists(p) for p in paths.values()):
        return None

    vols, spacing = {}, None
    for k, p in paths.items():
        vols[k], z = load(p)
        spacing = spacing or z
    zoom = (float(spacing[0]), float(spacing[1]), float(spacing[2]) / DZ)
    for k in vols:
        vols[k] = ndimage.zoom(vols[k], zoom, order=0 if k == "lesion" else 1)

    brain = vols["tmax"] > -25
    brain = ndimage.binary_fill_holes(brain, structure=np.ones((3, 3, 1)))
    brain = ndimage.binary_erosion(brain, structure=np.ones((3, 3, 1)))
    zs = np.where(brain.sum((0, 1)) > 500)[0]
    if len(zs) < 3:
        return None
    center = ndimage.center_of_mass(brain)[:2]
    z0, z1 = zs[0], zs[-1] + 1
    brain = crop(brain[..., z0:z1], center, False)

    out = {}
    for k, v in vols.items():
        v = crop(v[..., z0:z1], center, -1024.0 if k == "ncct" else 0.0)
        if k in MAPS:
            v = np.where(brain, v, 0.0)
        out[k] = np.moveaxis(v, 2, 0)
    for k in ("ncct",) + MAPS:
        out[k] = np.clip(np.nan_to_num(out[k]), -6e4, 6e4).astype(np.float16)
    out["lesion"] = (out["lesion"] > 0.5).astype(np.uint8)
    out["brain"] = np.moveaxis(brain, 2, 0).astype(np.uint8)
    out["spacing"] = np.array([1.0, 1.0, DZ], dtype=np.float32)
    out["meta"] = np.array(json.dumps({"z0": int(z0), "center": [float(c) for c in center], "zoom": list(zoom)}))
    return out


def work(args):
    sid, root, dwi, out = args
    dst = f"{out}/{sid}.npz"
    if not os.path.exists(dst):
        r = process(sid, root, dwi)
        if r is None:
            return sid, None
        np.savez_compressed(dst + ".tmp.npz", **r)
        os.replace(dst + ".tmp.npz", dst)
    d = np.load(dst)
    t6 = ((d["tmax"].astype(np.float32) > 6) & (d["brain"] > 0)).sum() * np.prod(d["spacing"]) / 1000
    return sid, float(t6)


def nihss(pheno, sid):
    f = glob.glob(f"{pheno}/{sid}/ses-01/*demographic_baseline.xlsx")
    if not f:
        return np.nan
    return pd.read_excel(f[0]).iloc[0].get("NIHSS at admission", np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/train")
    ap.add_argument("--dwi", default=None)
    ap.add_argument("--out", default="prep")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()
    dwi = a.dwi or a.root
    os.makedirs(a.out, exist_ok=True)

    subjects = sorted(os.path.basename(p) for p in glob.glob(f"{a.root}/derivatives/sub-stroke*"))
    rows = []
    with Pool(a.workers) as pool:
        for sid, t6 in pool.imap_unordered(work, [(s, a.root, dwi, a.out) for s in subjects]):
            print(sid, "skipped" if t6 is None else f"{t6:.1f} ml", flush=True)
            if t6 is not None:
                rows.append({"subject": sid, "t6_ml": t6, "nihss": nihss(f"{a.root}/phenotype", sid)})
    df = pd.DataFrame(rows).sort_values("subject")
    df.to_csv(f"{a.out}/subjects.csv", index=False)

    ids = sorted(df.subject)
    random.Random(0).shuffle(ids)
    with open(f"{a.out}/splits.json", "w") as f:
        json.dump([ids[i::a.folds] for i in range(a.folds)], f, indent=1)
    print(f"{len(df)}/{len(subjects)} -> {a.out}")


if __name__ == "__main__":
    main()
