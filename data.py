import json
import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

RANGES = {"tmax": (0.0, 20.0), "cbf": (0.0, 100.0), "cbv": (0.0, 20.0), "mtt": (0.0, 25.0)}
HU = (0.0, 80.0)
TMAX_THR = 6.0


def norm(x, lo, hi):
    x = np.nan_to_num(x, nan=lo, posinf=hi, neginf=lo)
    return np.clip((x - lo) / (hi - lo), 0, 1) * 2 - 1


def denorm(x, lo, hi):
    return (x + 1) / 2 * (hi - lo) + lo


def tmax_to_norm(s):
    lo, hi = RANGES["tmax"]
    return (s - lo) / (hi - lo) * 2 - 1


def encode_volume(ml):
    return (np.log1p(np.asarray(ml, dtype=np.float64)) - 4.9) / 0.7


def load_splits(root):
    with open(f"{root}/splits.json") as f:
        return json.load(f)


class Slices(Dataset):
    def __init__(self, root, subjects, augment=False, volumes=None):
        self.augment = augment
        if volumes is None:
            table = pd.read_csv(f"{root}/subjects.csv", index_col="subject")
            volumes = table.loc[subjects, "t6_ml"].to_numpy()
        cond = encode_volume(volumes).astype(np.float32)
        self.vols, self.index = [], []
        for s, c in zip(subjects, cond):
            d = np.load(f"{root}/{s}.npz")
            v = {"ncct": norm(d["ncct"].astype(np.float32), *HU)}
            for m, r in RANGES.items():
                v[m] = norm(d[m].astype(np.float32), *r)
            v["lesion"] = d["lesion"].astype(np.float32)
            v["brain"] = d["brain"].astype(np.float32)
            v["cond"] = np.array([c], np.float32)
            v["voxel_ml"] = float(np.prod(d["spacing"])) / 1000
            self.index += [(len(self.vols), z) for z in range(v["ncct"].shape[0])]
            self.vols.append(v)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        i, z = self.index[k]
        v = self.vols[i]
        nz = v["ncct"].shape[0]
        nc = v["ncct"][[max(z - 1, 0), z, min(z + 1, nz - 1)]]
        x = np.concatenate([nc, nc[1:2, ::-1, :], v["lesion"][z][None] * 2 - 1], 0)
        y = np.stack([v[m][z] for m in RANGES])
        brain = v["brain"][z][None]
        lesion = v["lesion"][z][None]

        if self.augment:
            if random.random() < 0.5:
                x, y, brain, lesion = (a[:, ::-1, :] for a in (x, y, brain, lesion))
                x[3] = x[1, ::-1, :]
            x[:4] += random.uniform(-0.06, 0.06)

        t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
        return {"x": t(x), "y": t(y), "brain": t(brain), "lesion": t(lesion),
                "cond": t(v["cond"]), "vol": i, "z": z}
