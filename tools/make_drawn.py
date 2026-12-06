#!/usr/bin/env python3
"""Build extra training data that looks like controller drawings.

Each MNIST training digit is warped a little, re-rendered on the 48x48 canvas
at a random size, position and stroke weight, then passed through the exact
normalisation the ROM applies (tools/ref.py).  The classifier trains on these
alongside the plain images, so it sees what the cartridge will really feed it.
"""
import argparse, os
import numpy as np, torch
import mnist, ref, train

ap = argparse.ArgumentParser()
ap.add_argument("--variants", type=int, default=4)
ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "build", "drawn_train.npz"))
a = ap.parse_args()

# Held-out check set: test digits as simulated drawings (canvas, normalised image, label).
xt, yt = mnist.load("t10k")
rng = np.random.default_rng(1)
cv = [ref.fake_drawing(xt[i], rng) for i in range(1500)]
nm = [ref.normalize(c) for c in cv]
ok = [i for i in range(1500) if nm[i] is not None]
np.savez(os.path.join(os.path.dirname(a.out), "fake_draw.npz"), canvas=np.stack(cv),
         imgs=np.stack([nm[i] for i in ok]), lab=yt[:1500][ok])

x, y = mnist.load("train")
dev = "cuda" if torch.cuda.is_available() else "cpu"
gen = torch.Generator(device=dev); gen.manual_seed(123)
rng = np.random.default_rng(123)
xg = torch.tensor(x, device=dev).float().div(255).unsqueeze(1)
imgs, labs = [], []
for v in range(a.variants):
    warped = torch.cat([train.warp(xg[i:i + 4096], gen) for i in range(0, len(xg), 4096)])
    warped = (warped.clamp(0, 1) * 255).byte().squeeze(1).cpu().numpy()
    for g, l in zip(warped, y):
        if g.max() < 64:
            continue
        n = ref.normalize_fast(ref.fake_drawing(g, rng))
        if n is not None:
            imgs.append(np.packbits(n)); labs.append(l)
    print("variant", v + 1, "done:", len(imgs), "images", flush=True)
np.savez(a.out, imgs=np.stack(imgs), labs=np.array(labs, np.uint8))
