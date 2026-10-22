import argparse
import csv
import json
import os

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import LinearRegression

from data import RANGES, TMAX_THR, Slices, denorm, load_splits
from model import Generator


@torch.no_grad()
def predict_volume(G, ds, i, dev, bs=32):
    ks = [k for k, (v, _) in enumerate(ds.index) if v == i]
    out = []
    for j in range(0, len(ks), bs):
        batch = [ds[k] for k in ks[j:j + bs]]
        x = torch.stack([s["x"] for s in batch]).to(dev)
        cond = torch.stack([s["cond"] for s in batch]).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = G(x, cond)[:, 0].float()
        out.append(denorm(p, *RANGES["tmax"]).clamp(*RANGES["tmax"]).cpu())
    return torch.cat(out).numpy() * ds.vols[i]["brain"]


def to_native(vol, meta, ref):
    orig = nib.load(ref)
    can = nib.as_closest_canonical(orig)
    sx, sy, sz = can.shape[:3]
    rx, ry, rz = (int(round(n * z)) for n, z in zip((sx, sy, sz), meta["zoom"]))
    vol = np.moveaxis(vol, 0, 2)

    res = np.zeros((rx, ry, rz), np.float32)
    start = [int(round(c)) - 128 for c in meta["center"]]
    src, dst = [], []
    for s, n in zip(start, (rx, ry)):
        a, b = max(s, 0), min(s + 256, n)
        dst.append(slice(a, b))
        src.append(slice(a - s, b - s))
    z0 = meta["z0"]
    res[dst[0], dst[1], z0:z0 + vol.shape[2]] = vol[src[0], src[1]]

    t = F.interpolate(torch.from_numpy(res)[None, None], size=(sx, sy, sz), mode="trilinear", align_corners=False)
    img = nib.Nifti1Image(t[0, 0].numpy(), can.affine)
    img = img.as_reoriented(nib.orientations.ornt_transform(nib.io_orientation(can.affine),
                                                            nib.io_orientation(orig.affine)))
    img.set_qform(orig.affine, 1)
    img.set_sform(orig.affine, 1)
    return img


def target_volumes(mode, data, subjects, fold):
    table = pd.read_csv(f"{data}/subjects.csv", index_col="subject")
    if mode == "real":
        return table.loc[subjects, "t6_ml"].to_numpy()
    if mode == "nihss":
        folds = load_splits(data)
        train = [s for i, f in enumerate(folds) if i != fold for s in f]
        X = lambda ids: np.c_[table.loc[ids, "nihss"].fillna(0) / 42, table.loc[ids, "nihss"].isna()]
        reg = LinearRegression().fit(X(train), table.loc[train, "t6_ml"])
        return np.clip(reg.predict(X(subjects)), 0, None)
    return np.full(len(subjects), float(mode))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", default=None)
    ap.add_argument("--root", default="data/train")
    ap.add_argument("--subjects", nargs="*")
    ap.add_argument("--volume", default="real")
    a = ap.parse_args()

    with open(f"{a.run}/args.json") as f:
        args = json.load(f)
    data = a.data or args["data"]
    subjects = a.subjects or load_splits(data)[args["fold"]]
    dev = "cuda"

    ml = target_volumes(a.volume, data, subjects, args["fold"])
    ds = Slices(data, subjects, volumes=ml)
    G = Generator(ngf=args["ngf"], ngf_aux=args["ngf_aux"]).to(dev)
    ck = torch.load(f"{a.run}/best.pt", map_location=dev)
    G.load_state_dict(ck["G"])
    G.eval()

    out = f"{a.run}/pred" if a.volume == "real" else f"{a.run}/pred_{a.volume}"
    os.makedirs(out, exist_ok=True)
    rows = []
    for i, s in enumerate(subjects):
        meta = json.loads(str(np.load(f"{data}/{s}.npz")["meta"]))
        ref = f"{a.root}/derivatives/{s}/ses-01/perfusion-maps/{s}_ses-01_space-ncct_tmax.nii.gz"
        img = to_native(predict_volume(G, ds, i, dev), meta, ref)
        nib.save(img, f"{out}/{s}_tmax.nii.gz")
        p6 = img.get_fdata() > TMAX_THR
        nib.save(nib.Nifti1Image(p6.astype(np.uint8), img.affine), f"{out}/{s}_tmax6.nii.gz")

        brain = to_native(ds.vols[i]["brain"], meta, ref).get_fdata() > 0.5
        real = nib.load(ref)
        voxel = float(np.prod(real.header.get_zooms()[:3])) / 1000
        r6, p6 = (real.get_fdata() > TMAX_THR) & brain, p6 & brain
        dice = 2 * (r6 & p6).sum() / max(r6.sum() + p6.sum(), 1)
        mae = float(np.abs(img.get_fdata() - np.clip(real.get_fdata(), *RANGES["tmax"]))[brain].mean())
        rows.append({"subject": s, "target_ml": round(float(ml[i]), 1), "t6_true_ml": round(r6.sum() * voxel, 1),
                     "t6_pred_ml": round(p6.sum() * voxel, 1), "dice": round(float(dice), 3), "mae": round(mae, 2)})
        print(rows[-1])

    with open(f"{out}/metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
