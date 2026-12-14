import csv
import json
import argparse
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn.functional as F

from dades import TallsMNI, ESCALA_TMAX
from avalua import carrega_model, a_pacient, bootstrap, LLINDAR

ISLES = Path("C:/Desactivar_Respaldo/isles24_full/extraido/train")
VASOS = Path("vas_ocluit_i_territori.json")


@torch.no_grad()
def prediu(G, ds, cas, dev, cap_seg):
    forma = ds._volums(cas)[1].shape
    tm = np.zeros(forma, np.float32)
    pb = np.zeros(forma, np.float32)
    idx = [i for i, (c, _) in enumerate(ds.index) if c == cas]
    for k in range(0, len(idx), 16):
        bs = [ds[i] for i in idx[k:k + 16]]
        x, z, seg, costat, clin = (torch.stack([b[n] for b in bs]).to(dev) for n in ("ncct", "z", "seg", "costat", "clin"))
        gl = torch.stack([b["glob"] for b in bs]).to(dev) if len(bs[0]["glob"]) else None
        p = G(x, z, seg, costat, clin=clin, glob=gl)[0]
        pf = G(torch.flip(x, dims=[2]), z, seg, torch.tensor([1, 0, 2], device=dev)[costat], clin=clin,
               glob=None if gl is None else torch.flip(gl, dims=[3]))[0]
        p = (p + torch.flip(pf, dims=[2])) / 2
        p = F.interpolate(p, size=forma[1:], mode="bilinear", align_corners=False)
        t = p[:, 0] * ESCALA_TMAX
        if cap_seg:
            pr = torch.sigmoid(p[:, -1])
        else:
            pr = torch.sigmoid(t - LLINDAR)
        for b, ti, pi in zip(bs, t.cpu().numpy(), pr.cpu().numpy()):
            tm[int(b["z"])] = ti
            pb[int(b["z"])] = pi
    return tm, pb


def metriques(tmax, prob, real, m, ml):
    les = m & (real > LLINDAR)
    pr = (prob > 0.5) & m
    return {"mae_encefal": float(np.abs(tmax - real)[m].mean()),
            "mae_lesio": float(np.abs(tmax - real)[les].mean()) if les.any() else np.nan,
            "dice_t6": float(2 * (pr & les).sum() / (pr.sum() + les.sum())) if (pr.sum() + les.sum()) else np.nan,
            "vol_real_ml": float(les.sum() * ml), "vol_pred_ml": float(pr.sum() * ml),
            "err_vol_ml": float(abs(pr.sum() - les.sum()) * ml)}


LLINDARS = np.linspace(0.05, 0.95, 19)


def corbes(prob, real, m, ml):
    les = m & (real > LLINDAR)
    pm = prob[m]
    lm = les[m]
    vols, dices = [], []
    for t in LLINDARS:
        pr = pm > t
        vols.append(pr.sum() * ml)
        dices.append(2 * (pr & lm).sum() / max(pr.sum() + lm.sum(), 1))
    return np.array(vols), np.array(dices)


def calibra(files, crv, nom):
    fs = [f for f in files if f["model"] == nom]
    i05 = int(np.argmin(np.abs(LLINDARS - 0.5)))
    vp = np.array([crv[(nom, f["cas"])][0][i05] for f in fs])
    vr = np.array([f["vol_real_ml"] for f in fs])
    fold = np.array([f["fold"] for f in fs])
    out = []
    for i, f in enumerate(fs):
        ok = fold != f["fold"]
        b, a0 = np.polyfit(vp[ok], vr[ok], 1)
        diana = max(a0 + b * vp[i], 0)
        vols, dices = crv[(nom, f["cas"])]
        j = int(np.argmin(np.abs(vols - diana)))
        out.append({**f, "model": nom + "_cal", "dice_t6": float(dices[j]), "vol_pred_ml": float(vols[j]),
                    "err_vol_ml": float(abs(vols[j] - f["vol_real_ml"]))})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", required=True)
    ap.add_argument("--ens", default="")
    ap.add_argument("--ref", default="base")
    ap.add_argument("--exp", type=Path, default=Path("exp_cv"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ck", default="ultim.pt")
    ap.add_argument("--max_casos", type=int, default=0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    configs = a.configs.split(",")
    ens = [e.split("+") for e in a.ens.split(",") if e]
    files = []
    crv = {}
    with tempfile.TemporaryDirectory() as tmp:
        for k in range(5):
            casos = [c for c in Path(f"cv/f{k}_val.txt").read_text().split() if c]
            if a.max_casos:
                casos = casos[:a.max_casos]
            models = {}
            for n in configs:
                G, cfg = carrega_model(a.exp / f"{n}_f{k}", dev, a.ck)
                ds = TallsMNI(cfg["mni_dir"], VASOS, casos, entrada=cfg["entrada"], n_talls=int(cfg.get("n_talls", 3)),
                              global3d=cfg.get("global3d") == "True", pas_talls=int(cfg.get("pas_talls", 1)),
                              clin="+".join((["nihss"] if cfg.get("nihss") == "True" else []) +
                                            ([f"col:{cfg['colaterals']}"] if cfg.get("colaterals") else [])) or "nihss")
                models[n] = (G, ds, cfg.get("cap_seg") == "True")
            dcob = TallsMNI("mni", VASOS, casos, entrada="cap")
            for c in casos:
                ref = sitk.ReadImage(str(ISLES / "raw_data" / c / "ses-01" / f"{c}_ses-01_ncct.nii.gz"), sitk.sitkFloat32)
                real = sitk.ReadImage(str(ISLES / "derivatives" / c / "ses-01" / "perfusion-maps" /
                                          f"{c}_ses-01_space-ncct_tmax.nii.gz"), sitk.sitkFloat32)
                real = np.clip(np.nan_to_num(sitk.GetArrayFromImage(real), nan=0, posinf=0, neginf=0), 0, ESCALA_TMAX)
                ml = np.prod(ref.GetSpacing()) / 1000
                cob = np.zeros(dcob._volums(c)[1].shape, np.float32)
                for cc, z in dcob.index:
                    if cc == c:
                        cob[z] = dcob._volums(c)[2][z]
                m = (a_pacient(cob, "mni", c, ref, tmp, sitk.sitkLinear) > 0.5) & (real > 0)
                pred = {}
                for n, (G, ds, cs) in models.items():
                    tm, pb = prediu(G, ds, c, dev, cs)
                    pred[n] = (a_pacient(tm, "mni", c, ref, tmp, sitk.sitkLinear),
                               a_pacient(pb, "mni", c, ref, tmp, sitk.sitkLinear))
                for e in ens:
                    pred["+".join(e)] = (np.mean([pred[n][0] for n in e], 0), np.mean([pred[n][1] for n in e], 0))
                for n, (tm, pb) in pred.items():
                    files.append({"model": n, "fold": k, "cas": c, **metriques(tm, pb, real, m, ml)})
                    crv[(n, c)] = corbes(pb, real, m, ml)
                print(k, c, flush=True)
            del models
            torch.cuda.empty_cache()

    for n in list(dict.fromkeys(f["model"] for f in files)):
        files += calibra(files, crv, n)
    np.save(a.out / "corbes.npy", {k: np.stack(v) for k, v in crv.items()}, allow_pickle=True)
    with open(a.out / "per_cas.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(files[0]))
        w.writeheader()
        w.writerows(files)
    taula = lambda n, k: np.array([f[k] for f in files if f["model"] == n], dtype=float)
    mets = ["mae_encefal", "mae_lesio", "dice_t6", "err_vol_ml"]
    noms = list(dict.fromkeys(f["model"] for f in files))
    L = [f"CV 5 folds, {len(taula(noms[0], 'dice_t6'))} casos, espai pacient, checkpoint {a.ck}\n",
         f"{'model':28s}" + "".join(f"{k:>14s}" for k in mets) + f"{'r_vol':>8s}"]
    for n in noms:
        r = np.corrcoef(taula(n, "vol_real_ml"), taula(n, "vol_pred_ml"))[0, 1]
        L.append(f"{n:28s}" + "".join(f"{np.nanmean(taula(n, k)):14.3f}" for k in mets) + f"{r:8.3f}")
    if a.ref in noms:
        L.append(f"\ndiferència pareada contra {a.ref} [IC95 bootstrap]\n")
        for n in noms:
            if n != a.ref:
                L.append(f"{n:28s} " + "  ".join("{} {:+.3f} [{:+.3f},{:+.3f}]".format(k, *bootstrap(taula(n, k), taula(a.ref, k)))
                                              for k in mets))
    text = "\n".join(L)
    (a.out / "resum.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
