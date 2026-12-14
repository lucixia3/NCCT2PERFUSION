import argparse
from pathlib import Path

import SimpleITK as sitk

from registra_mni import llegeix

MAPES_EXTRA = ["cbf", "cbv", "mtt"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--isles", type=Path, required=True)
    ap.add_argument("--mni_dir", type=Path, required=True)
    ap.add_argument("--casos", type=Path, required=True)
    a = ap.parse_args()
    ref = sitk.ReadImage(str(a.mni_dir / "atles_mni.nii.gz"))
    for c in [c for c in a.casos.read_text().split() if c]:
        T = sitk.ReadTransform(str(a.mni_dir / f"{c}_mni_a_pacient.tfm"))
        for m in MAPES_EXTRA:
            out = a.mni_dir / f"{c}_{m}.nii.gz"
            if out.exists():
                continue
            im = llegeix(a.isles / "derivatives" / c / "ses-01" / "perfusion-maps" / f"{c}_ses-01_space-ncct_{m}.nii.gz")
            im = sitk.Threshold(im, 0.0, 1e5, 0.0)
            sitk.WriteImage(sitk.Resample(im, ref, T, sitk.sitkLinear, 0.0), str(out))
        print(c, flush=True)


if __name__ == "__main__":
    main()
