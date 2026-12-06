#!/usr/bin/env python3
"""Train the mNESt digit classifier and export integer weights for the ROM.

The network is a multilayer perceptron built so that every operation is cheap
and exact on a 6502:

  input   24x24 centre window of the 28x28 image, 1 bit per pixel
  layer 1 acc1[j] = b1[j] + sum over ink pixels p of W1[p][j]   (adds only)
          a1[j]   = clamp(acc1[j] >> S1, 0, 255)
  layer 2 acc2[k] = b2[k] + sum_j a1[j] * W2[k][j]              (8x8 multiplies)
          a2[k]   = clamp(acc2[k] >> 8, 0, 255)                 (if a 2nd hidden layer)
  output  out[c]  = b3[c] + sum_k a2[k] * W3[c][k];  answer = argmax

All weights are signed 8-bit.  Training runs in float with the same clamps and
rounding simulated (straight-through estimators), then `infer_int` below - the
bit-exact reference for the ROM - is used to report the real accuracy.
"""
import argparse, json, math, os, sys
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import mnist
from intnet import WIN, crop, infer_int, predict

AUG = 1.0


def warp(x, gen):
    """Random small rotation / scale / shear / shift of grey images [N,1,28,28]."""
    n, dev = x.shape[0], x.device
    r = lambda lo, hi: torch.empty(n, device=dev).uniform_(lo, hi, generator=gen)
    k = AUG
    ang = r(-0.26 * k, 0.26 * k)
    sx, sy = r(1 - 0.15 * k, 1 + 0.18 * k), r(1 - 0.15 * k, 1 + 0.18 * k)
    sh = r(-0.25 * k, 0.25 * k)
    tx, ty = r(-0.11 * k, 0.11 * k), r(-0.11 * k, 0.11 * k)
    cos, sin = torch.cos(ang), torch.sin(ang)
    theta = torch.stack([
        torch.stack([cos / sx, (sin + sh) / sx, tx], 1),
        torch.stack([-sin / sy, cos / sy, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def augment(x, gen):
    """x: float [N,1,28,28] in 0..1 (grey).  Returns binary [N,1,28,28]."""
    y = warp(x, gen)
    k = AUG
    thr = torch.empty(x.shape[0], 1, 1, 1, device=x.device).uniform_(0.5 - 0.25 * k, 0.5 + 0.20 * k, generator=gen)
    return (y >= thr).float()      # the random threshold varies stroke thickness


class Teacher(nn.Module):
    """A small convolutional network whose soft answers guide the cartridge-sized one."""
    def __init__(self):
        super().__init__()
        c = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
        self.f = nn.Sequential(c(1, 32), c(32, 32), nn.MaxPool2d(2), c(32, 64), c(64, 64), nn.MaxPool2d(2),
                               nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * 49, 256), nn.ReLU(), nn.Linear(256, 10))

    def forward(self, x):
        return self.f(x)


class Net(nn.Module):
    def __init__(self, h1, h2, s1):
        super().__init__()
        self.s1 = s1
        self.d1 = 1.0 / (255 * 2 ** s1)       # float value of one W1 LSB
        self.m1 = 127 * self.d1
        self.d2 = 1.0 / 256                   # W2 LSB when followed by >>8
        self.h2 = h2
        self.l1 = nn.Linear(WIN * WIN, h1)
        if h2:
            self.l2 = nn.Linear(h1, h2)
            self.l3 = nn.Linear(h2, 10)
        else:
            self.l3 = nn.Linear(h1, 10)
        nn.init.uniform_(self.l1.weight, -self.m1 / 4, self.m1 / 4)
        self.m3 = 1.0
        self.quant = False

    def clamp_weights(self):
        with torch.no_grad():
            self.l1.weight.clamp_(-self.m1, self.m1)
            # keep every unit's largest possible sum inside 16 bits
            lim = 30000 * self.d1
            w, b = self.l1.weight, self.l1.bias
            neg = -(w.clamp(max=0).sum(1) + b.clamp(max=0))
            pos = w.clamp(min=0).sum(1) + b.clamp(min=0)
            fn = (lim / neg.clamp(min=1e-9)).clamp(max=1).unsqueeze(1)
            fp = (lim / pos.clamp(min=1e-9)).clamp(max=1).unsqueeze(1)
            w.copy_(torch.where(w < 0, w * fn, w * fp))
            if self.h2:
                self.l2.weight.clamp_(-127 * self.d2, 127 * self.d2)

    @staticmethod
    def _fq(w, d):
        return w + (torch.round(w / d) * d - w).detach()

    @staticmethod
    def _act(z):
        a = z.clamp(0, 1)
        return a + (torch.floor(a * 255) / 255 - a).detach()

    def d3(self):
        return float(self.l3.weight.detach().abs().max()) / 127

    def forward(self, x):
        q = self.quant
        w1 = self._fq(self.l1.weight, self.d1) if q else self.l1.weight
        a = F.linear(x, w1, self.l1.bias)
        a = self._act(a) if q else a.clamp(0, 1)
        if self.h2:
            w2 = self._fq(self.l2.weight, self.d2) if q else self.l2.weight
            a = F.linear(a, w2, self.l2.bias)
            a = self._act(a) if q else a.clamp(0, 1)
        w3 = self._fq(self.l3.weight, self.d3()) if q else self.l3.weight
        return F.linear(a, w3, self.l3.bias)

    def export(self):
        """Integer parameters, exactly as stored in the ROM."""
        g = lambda t: t.detach().cpu().double().numpy()
        p = {"s1": self.s1, "win": WIN}
        p["W1"] = np.round(g(self.l1.weight) / self.d1).astype(np.int32).T.copy()  # [P,H1]
        p["b1"] = np.round(g(self.l1.bias) / self.d1).astype(np.int32)
        if self.h2:
            p["W2"] = np.round(g(self.l2.weight) / self.d2).astype(np.int32)       # [H2,H1]
            p["b2"] = np.round(g(self.l2.bias) * 255 / self.d2).astype(np.int32)
        d3 = self.d3()
        p["W3"] = np.round(g(self.l3.weight) / d3).astype(np.int32)                # [10,Hlast]
        p["b3"] = np.round(g(self.l3.bias) * 255 / d3).astype(np.int32)
        return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h1", type=int, default=192)
    ap.add_argument("--h2", type=int, default=0)
    ap.add_argument("--s1", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--qat", type=int, default=40, help="final epochs with quantization simulated")
    ap.add_argument("--aug", type=float, default=1.0, help="augmentation strength")
    ap.add_argument("--ls", type=float, default=0.05, help="label smoothing")
    ap.add_argument("--drawn", default="", help="npz from make_drawn.py to mix into training")
    ap.add_argument("--teacher-epochs", type=int, default=0, help="train a CNN teacher first and distil from it")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    global AUG
    AUG = a.aug
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator(device=dev); gen.manual_seed(a.seed)
    xtr, ytr = mnist.load("train")
    xte, yte = mnist.load("t10k")
    xtr_g = torch.tensor(xtr, device=dev).float().div(255).unsqueeze(1)
    ytr_t = torch.tensor(ytr.astype(np.int64), device=dev)
    bte = mnist.binarize(xte)
    xte_t = torch.tensor(crop(bte), device=dev).float().flatten(1)
    yte_t = torch.tensor(yte.astype(np.int64), device=dev)

    drawn = None
    if a.drawn:
        d = np.load(a.drawn)
        drawn = torch.tensor(np.unpackbits(d["imgs"], axis=1).reshape(-1, 1, 28, 28), device=dev)
        drawn_y = torch.tensor(d["labs"].astype(np.int64), device=dev)
        print("drawn-style training images:", len(drawn))
    bs = 256

    def batch(idx):
        """Half plain augmented MNIST, half drawing-style images (if available)."""
        if drawn is None:
            return augment(xtr_g[idx], gen), ytr_t[idx]
        h = len(idx) // 2
        j = torch.randint(len(drawn), (len(idx) - h,), device=dev, generator=gen)
        return (torch.cat([augment(xtr_g[idx[:h]], gen), drawn[j].float()]),
                torch.cat([ytr_t[idx[:h]], drawn_y[j]]))

    teacher = None
    if a.teacher_epochs:
        teacher = Teacher().to(dev)
        topt = torch.optim.AdamW(teacher.parameters(), lr=1e-3, weight_decay=1e-4)
        tsched = torch.optim.lr_scheduler.OneCycleLR(topt, 3e-3, total_steps=a.teacher_epochs * math.ceil(len(xtr) / bs))
        for ep in range(a.teacher_epochs):
            teacher.train()
            perm = torch.randperm(len(xtr), device=dev, generator=gen)
            for i in range(0, len(xtr), bs):
                xb, yb = batch(perm[i:i + bs])
                loss = F.cross_entropy(teacher(xb), yb, label_smoothing=0.05)
                topt.zero_grad(set_to_none=True); loss.backward(); topt.step(); tsched.step()
        teacher.eval()
        with torch.no_grad():
            tb = torch.tensor(bte, device=dev).float().unsqueeze(1)
            print(f"teacher test accuracy {(teacher(tb).argmax(1) == yte_t).float().mean().item()*100:.2f}%", flush=True)

    net = Net(a.h1, a.h2, a.s1).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = a.epochs * math.ceil(len(xtr) / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps, pct_start=0.15)
    for ep in range(a.epochs):
        net.train()
        net.quant = ep >= a.epochs - a.qat
        perm = torch.randperm(len(xtr), device=dev, generator=gen)
        tot = 0.0
        for i in range(0, len(xtr), bs):
            idx = perm[i:i + bs]
            xf, yb = batch(idx)
            out = net(crop(xf).flatten(1))
            loss = F.cross_entropy(out, yb, label_smoothing=a.ls)
            if teacher is not None:
                with torch.no_grad():
                    soft = F.softmax(teacher(xf) / 2, 1)
                loss = 0.3 * loss + 0.7 * 4 * F.kl_div(F.log_softmax(out / 2, 1), soft, reduction="batchmean")
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            net.clamp_weights()
            tot += loss.item() * len(yb)
        if ep % 10 == 9 or ep == a.epochs - 1:
            net.eval()
            with torch.no_grad():
                acc = (net(xte_t).argmax(1) == yte_t).float().mean().item()
            print(f"ep {ep+1:3d} loss {tot/len(xtr):.4f} test(float{'/q' if net.quant else ''}) {acc*100:.2f}%", flush=True)

    p = net.export()
    pred = predict(p, bte)
    acc = (pred == yte).mean()
    ptr = predict(p, mnist.binarize(xtr))
    print(f"INTEGER reference: test {int((pred==yte).sum())}/10000 = {acc*100:.2f}%   train {(ptr==ytr).mean()*100:.2f}%")
    fd = os.path.join(mnist.DATA, "..", "build", "fake_draw.npz")
    if os.path.exists(fd):
        d = np.load(fd)
        print(f"simulated drawings (held-out test digits): {(predict(p, d['imgs']) == d['lab']).mean()*100:.2f}%")
    w1 = p["W1"]
    print("W1 range", w1.min(), w1.max(), "sat frac", (abs(w1) == 127).mean(),
          "worst-case acc1", (np.maximum(w1, 0).sum(0) + p["b1"]).max(), (np.minimum(w1, 0).sum(0) + p["b1"]).min())
    if a.out:
        np.savez(a.out, **p)
        print("saved", a.out)


if __name__ == "__main__":
    main()
