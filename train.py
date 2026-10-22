import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader

from data import RANGES, TMAX_THR, Slices, denorm, load_splits, tmax_to_norm
from model import Generator, PatchGAN, init_weights

THR = tmax_to_norm(TMAX_THR)


def masked_l1(pred, target, mask):
    return (torch.abs(pred - target) * mask).sum() / mask.sum().clamp(min=1)


def soft_dice(pred, target, mask, tau=0.05):
    p = torch.sigmoid((pred - THR) / tau) * mask
    t = (target > THR).float() * mask
    inter = (p * t).sum((1, 2, 3))
    return 1 - ((2 * inter + 1) / (p.sum((1, 2, 3)) + t.sum((1, 2, 3)) + 1)).mean()


@torch.no_grad()
def augment(x, y, brain, lesion, s=0.6):
    n, dev = x.shape[0], x.device
    ang = (torch.rand(n, device=dev) * 2 - 1) * np.pi / 12 * s
    scale = 1 + (torch.rand(n, device=dev) * 2 - 1) * 0.1 * s
    shift = (torch.rand(n, 2, device=dev) * 2 - 1) * 0.1 * s
    c, sn = torch.cos(ang) / scale, torch.sin(ang) / scale
    theta = torch.stack([torch.stack([c, -sn, shift[:, 0]], 1), torch.stack([sn, c, shift[:, 1]], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    warp = lambda a: F.grid_sample(a + 1, grid, "bilinear", "zeros", align_corners=False) - 1
    nearest = lambda a: F.grid_sample(a, grid, "nearest", "zeros", align_corners=False)
    x, y, brain, lesion = warp(x), warp(y), nearest(brain), nearest(lesion)
    x[:, 4:5] = lesion * 2 - 1
    contrast = 1 + (torch.rand(n, 1, 1, 1, device=dev) * 2 - 1) * 0.1
    x[:, :3] = ((x[:, :3] + 1) * contrast - 1).clamp(-1, 1)
    x[:, 3] = x[:, 1].flip(-2)
    return x, y, brain, lesion


@torch.no_grad()
def validate(G, dl, dev):
    G.eval()
    n = len(dl.dataset.vols)
    ae = nvox = inter = total = 0.0
    v_true, v_pred = np.zeros(n), np.zeros(n)
    for b in dl:
        x, y, brain = b["x"].to(dev), b["y"].to(dev), b["brain"].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = G(x, b["cond"].to(dev)).float()
        ps, ts = denorm(p[:, :1], *RANGES["tmax"]), denorm(y[:, :1], *RANGES["tmax"])
        ae += (torch.abs(ps - ts) * brain).sum().item()
        nvox += brain.sum().item()
        pm, tm = (ps > TMAX_THR) & (brain > 0), (ts > TMAX_THR) & (brain > 0)
        inter += (pm & tm).sum().item()
        total += pm.sum().item() + tm.sum().item()
        for i, v in enumerate(b["vol"].tolist()):
            ml = dl.dataset.vols[v]["voxel_ml"]
            v_pred[v] += pm[i].sum().item() * ml
            v_true[v] += tm[i].sum().item() * ml
    G.train()
    return {
        "mae": ae / max(nvox, 1),
        "dice": 2 * inter / max(total, 1),
        "vol_mae": float(np.abs(v_true - v_pred).mean()),
        "vol_r": float(np.corrcoef(v_true, v_pred)[0, 1]) if n > 2 else float("nan"),
    }


@torch.no_grad()
def save_samples(G, ds, dev, path, n=6):
    G.eval()
    area = [ds.vols[i]["lesion"][z].sum() for i, z in ds.index]
    batch = [ds[i] for i in np.argsort(area)[::-1][: n * 20 : 20]]
    x = torch.stack([s["x"] for s in batch]).to(dev)
    cond = torch.stack([s["cond"] for s in batch]).to(dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        p = G(x, cond).float().cpu()
    G.train()
    fig, ax = plt.subplots(n, 4, figsize=(12, 3 * n))
    for i, s in enumerate(batch):
        bg = s["brain"][0] == 0
        panels = [(s["x"][1], "gray", -1, "NCCT"), (s["lesion"][0], "gray", 0, "lesion"),
                  (s["y"][0].masked_fill(bg, -1), "jet", -1, "Tmax"),
                  (p[i, 0].masked_fill(bg, -1), "jet", -1, "synthetic Tmax")]
        for j, (im, cmap, vmin, title) in enumerate(panels):
            ax[i, j].imshow(np.rot90(im.numpy()), cmap=cmap, vmin=vmin, vmax=1)
            ax[i, j].set_title(title)
            ax[i, j].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="prep")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--w_l1", type=float, default=100.0)
    ap.add_argument("--w_aux", type=float, default=25.0)
    ap.add_argument("--w_adv", type=float, default=1.0)
    ap.add_argument("--w_dice", type=float, default=10.0)
    ap.add_argument("--ngf", type=int, default=48)
    ap.add_argument("--ngf_aux", type=int, default=24)
    ap.add_argument("--aug", type=float, default=0.6)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--max_subjects", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.fold)
    dev = "cuda"
    out = os.path.join(a.out, f"fold{a.fold}")
    os.makedirs(f"{out}/samples", exist_ok=True)
    with open(f"{out}/args.json", "w") as f:
        json.dump(vars(a), f, indent=1)

    folds = load_splits(a.data)
    val = folds[a.fold]
    train = [s for i, f in enumerate(folds) if i != a.fold for s in f]
    if a.max_subjects:
        train, val = train[:a.max_subjects], val[:max(a.max_subjects // 4, 3)]
    ds_tr = Slices(a.data, train, augment=True)
    ds_va = Slices(a.data, val)
    print(f"train {len(train)} / {len(ds_tr)} slices, val {len(val)} / {len(ds_va)}")
    dl_tr = DataLoader(ds_tr, a.bs, shuffle=True, drop_last=True)
    dl_va = DataLoader(ds_va, 32)

    G = Generator(ngf=a.ngf, ngf_aux=a.ngf_aux).to(dev)
    D = PatchGAN().to(dev)
    G.apply(init_weights)
    D.apply(init_weights)
    G_ema = AveragedModel(G, multi_avg_fn=get_ema_multi_avg_fn(a.ema), use_buffers=True)
    opt_g = torch.optim.Adam(G.parameters(), a.lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), a.lr, betas=(0.5, 0.999))
    half = a.epochs // 2
    decay = lambda e: 1.0 - max(0, e - half) / (a.epochs - half + 1)
    sched = [torch.optim.lr_scheduler.LambdaLR(o, decay) for o in (opt_g, opt_d)]
    bce = torch.nn.BCEWithLogitsLoss()

    best, log = -1.0, []
    for ep in range(a.epochs):
        t0, run = time.time(), {}
        for b in dl_tr:
            x, y, cond = b["x"].to(dev), b["y"].to(dev), b["cond"].to(dev)
            x, y, brain, _ = augment(x, y, b["brain"].to(dev), b["lesion"].to(dev), a.aug)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = G(x, cond)
                d_real = D(x, y[:, :1])
                d_fake = D(x, p[:, :1].detach())
                loss_d = 0.5 * (bce(d_real, torch.ones_like(d_real)) + bce(d_fake, torch.zeros_like(d_fake)))
            opt_d.zero_grad(set_to_none=True)
            loss_d.backward()
            opt_d.step()

            with torch.autocast("cuda", dtype=torch.bfloat16):
                d_gen = D(x, p[:, :1])
            p, d_gen = p.float(), d_gen.float()
            losses = {
                "adv": bce(d_gen, torch.ones_like(d_gen)) * a.w_adv,
                "l1": masked_l1(p[:, :1], y[:, :1], brain) * a.w_l1,
                "aux": masked_l1(p[:, 1:], y[:, 1:], brain.expand_as(p[:, 1:])) * a.w_aux,
                "dice": soft_dice(p[:, :1], y[:, :1], brain) * a.w_dice,
            }
            loss_g = sum(losses.values())
            opt_g.zero_grad(set_to_none=True)
            loss_g.backward()
            opt_g.step()
            G_ema.update_parameters(G)

            losses["d"] = loss_d
            for k, v in losses.items():
                run[k] = run.get(k, 0.0) + v.item() / len(dl_tr)
        for s in sched:
            s.step()

        m = validate(G_ema.module, dl_va, dev)
        log.append({"epoch": ep, **run, **m})
        with open(f"{out}/log.json", "w") as f:
            json.dump(log, f, indent=1)
        print(f"ep {ep:3d} {time.time() - t0:4.0f}s | " + " ".join(f"{k} {v:.3f}" for k, v in run.items())
              + f" | mae {m['mae']:.2f}s dice {m['dice']:.3f} vol_mae {m['vol_mae']:.1f}ml r {m['vol_r']:.2f}",
              flush=True)
        torch.save({"G": G.state_dict(), "G_ema": G_ema.module.state_dict(), "D": D.state_dict(), "epoch": ep},
                   f"{out}/last.pt")
        if m["dice"] > best:
            best = m["dice"]
            torch.save({"G": G_ema.module.state_dict(), "epoch": ep, **m}, f"{out}/best.pt")
        save_samples(G_ema.module, ds_va, dev, f"{out}/samples/ep{ep:03d}.png")


if __name__ == "__main__":
    main()
