import torch
import torch.nn as nn


def down(cin, cout, bn=True):
    layers = [nn.Conv2d(cin, cout, 4, 2, 1, bias=not bn)]
    if bn:
        layers.append(nn.BatchNorm2d(cout))
    layers.append(nn.LeakyReLU(0.2, inplace=True))
    return nn.Sequential(*layers)


def up(cin, cout, dropout=False):
    layers = [nn.ConvTranspose2d(cin, cout, 4, 2, 1, bias=False), nn.BatchNorm2d(cout)]
    if dropout:
        layers.append(nn.Dropout(0.5))
    layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class Encoder(nn.Module):
    def __init__(self, cin, ngf):
        super().__init__()
        self.channels = [ngf, ngf * 2, ngf * 4] + [ngf * 8] * 5
        self.layers = nn.ModuleList()
        prev = cin
        for i, c in enumerate(self.channels):
            self.layers.append(down(prev, c, bn=0 < i < len(self.channels) - 1))
            prev = c

    def forward(self, x):
        feats = []
        for layer in self.layers:
            x = layer(x)
            feats.append(x)
        return feats


class Decoder(nn.Module):
    def __init__(self, enc_channels, ngf, emb_dim):
        super().__init__()
        enc = enc_channels[::-1]
        self.channels = [ngf * 8] * 4 + [ngf * 4, ngf * 2, ngf]
        self.film = nn.Linear(emb_dim, 2 * sum(self.channels))
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.layers = nn.ModuleList()
        prev = enc[0]
        for i, c in enumerate(self.channels):
            self.layers.append(up(prev, c, dropout=i < 3))
            prev = c + enc[i + 1]
        self.out = nn.Sequential(nn.ConvTranspose2d(prev, 1, 4, 2, 1), nn.Tanh())

    def forward(self, feats, emb):
        feats = feats[::-1]
        mods = torch.split(self.film(emb), [c for c in self.channels for _ in (0, 1)], 1)
        x = feats[0]
        for i, (layer, skip) in enumerate(zip(self.layers, feats[1:])):
            g, b = mods[2 * i][:, :, None, None], mods[2 * i + 1][:, :, None, None]
            x = torch.cat([layer(x) * (1 + g) + b, skip], 1)
        return self.out(x)


class Generator(nn.Module):
    heads = ("tmax", "cbf", "cbv", "mtt")

    def __init__(self, cin=5, ngf=48, ngf_aux=24, n_cond=1, emb_dim=128):
        super().__init__()
        self.encoder = Encoder(cin, ngf)
        self.emb = nn.Sequential(nn.Linear(n_cond, emb_dim), nn.ReLU(inplace=True),
                                 nn.Linear(emb_dim, emb_dim), nn.ReLU(inplace=True))
        self.decoders = nn.ModuleDict({
            h: Decoder(self.encoder.channels, ngf if h == "tmax" else ngf_aux, emb_dim) for h in self.heads
        })

    def forward(self, x, cond):
        feats = self.encoder(x)
        emb = self.emb(cond)
        return torch.cat([self.decoders[h](feats, emb) for h in self.heads], 1)


class PatchGAN(nn.Module):
    def __init__(self, cin=6, ndf=64):
        super().__init__()
        self.net = nn.Sequential(
            down(cin, ndf, bn=False),
            down(ndf, ndf * 2),
            down(ndf * 2, ndf * 4),
            nn.Conv2d(ndf * 4, ndf * 8, 4, 1, 1, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 8, 1, 4, 1, 1),
        )

    def forward(self, x, tmax):
        return self.net(torch.cat([x, tmax], 1))


def init_weights(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0.0, 0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)
