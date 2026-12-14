import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as nd
from scipy.stats import spearmanr

from dades import carrega, vas_a_prompt, GRUP

CAU = Path("mni/cau")
VOX_ML = 0.002
TERR = {"caròtida_cervical": 3, "caròtida_terminal": 3, "M1": 3, "M2": 3, "ACA": 1, "ACP": 5}


def main():
    atles = carrega(Path("mni/atles_mni.nii.gz")).round().astype(np.int64).transpose(2, 0, 1)
    vasos = json.loads(Path("vas_ocluit_i_territori.json").read_text(encoding="utf-8"))
    casos = sorted(f.name[:-4] for f in CAU.glob("sub-stroke????.npy"))
    S = sum((np.load(CAU / f"{c}.npy", mmap_mode="r")[2] > 0.5).astype(np.float32) for c in casos) / len(casos)
    cerv = nd.binary_erosion(S >= 0.5, structure=np.ones((1, 7, 7), bool))
    files, out = [], {}
    for c in casos:
        vas = vasos.get(c, {}).get("vas")
        p = vas_a_prompt(vas)
        if p is None or "-" not in (vas or ""):
            continue
        seg = GRUP[vas[2:]]
        esq = vas[0] == "L"
        t = TERR[seg]
        ipsi, contra = (t, t + 1) if esq else (t + 1, t)
        hu = np.load(CAU / f"{c}_cta.npy").astype(np.float32) * 400
        par = np.median(hu[cerv & (hu > 0) & (hu < 120)])
        d = hu - par
        Mi, Mc = cerv & (atles == ipsi), cerv & (atles == contra)
        sc = {"rv": (d[Mi] > 60).mean() / max((d[Mc] > 60).mean(), 1e-6),
              "ri": np.clip(d[Mi], 0, 300).sum() / max(np.clip(d[Mc], 0, 300).sum(), 1e-6)}
        v = np.load(CAU / f"{c}.npy", mmap_mode="r")
        tmax = v[1].astype(np.float32) * 30
        cob = v[2] > 0.5
        v6 = ((tmax > 6) & cob).sum() * VOX_ML
        v10 = ((tmax > 10) & cob).sum() * VOX_ML
        fila = dict(cas=c, vas=vas, seg=seg, parenq=par, vol6=v6, hir=v10 / max(v6, 1e-3), **sc)
        oof = Path("exp_cv/oof") / f"{c}.npz"
        if oof.exists():
            pe = np.load(oof)["ens"].astype(np.float32)
            fila["vol6_ens"] = ((pe > 6) & cob).sum() * VOX_ML
            fila["err_ens"] = fila["vol6_ens"] - v6
        files.append(fila)
        out[c] = {"rv": float(sc["rv"]), "ri": float(sc["ri"])}
        print(c, vas, {k: round(x, 3) for k, x in sc.items()}, round(v6, 1), flush=True)
    df = pd.DataFrame(files)
    df.to_csv("colaterals.csv", index=False)
    Path("colaterals.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    ant = df[df.seg.isin(["caròtida_cervical", "caròtida_terminal", "M1", "M2"])]
    for nom, d in (("tots", df), ("circ. anterior", ant)):
        print(f"\n== {nom} (n={len(d)}) Spearman ==")
        for s in ("rv", "ri"):
            for y in ("vol6", "hir", "err_ens"):
                if y in d:
                    r, pv = spearmanr(d[s], d[y], nan_policy="omit")
                    print(f"  {s} vs {y:8s} rho={r:+.3f} p={pv:.3g}")


if __name__ == "__main__":
    main()
