#!/usr/bin/env python3
"""Run build/mnest.nes headlessly on several emulator cores and check it against
the Python integer reference.

  1. Test-set mode: every image's answer must equal the reference's, and the
     final on-cart tally must equal the reference accuracy.
  2. Drawing mode: canvases are written into RAM; the ROM's normalised 28x28
     image and its answer must equal tools/ref.py + the reference network.
  3. A digit is drawn with scripted controller input.
"""
import argparse, os, sys, time
import numpy as np
import intnet, mnist, ref, retro

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def labels():
    return {l.split()[2][1:]: int(l.split()[1], 16) for l in open(os.path.join(ROOT, "build/mnest.lbl"))}


def word(r, a):
    return r[a] | r[a + 1] << 8


def test_set(core, rom, model, n, shots):
    L = labels()
    x, y = mnist.load("t10k")
    want = intnet.predict(model, mnist.binarize(x))
    e = retro.Emu(core, rom); r = e.ram
    e.run(30)
    e.press("A")
    last, bad, t = 0, 0, time.time()
    while last < n:
        e.run(1)
        i = word(r, L["idx"])
        if i != last:
            if i != last + 1 or r[L["guess"]] != want[i - 1]:
                bad += 1
            last = i
        if e.frames > 200 * n + 1000:
            return False, f"stalled at image {last}"
    if n < len(y):
        e.press("START")           # pause so the tally stops moving
    e.run(90)
    done = word(r, L["idx"])
    correct = word(r, L["ncorrect"])
    ref_correct = int((want[:done] == y[:done]).sum())
    bad += int((want[n:done] != [r[L["guess"]]] * (done - n)).sum()) if done - n == 1 else int(done != n)
    if shots:
        e.screenshot(os.path.join(shots, f"{core}_testset.png"))
    ok = bad == 0 and correct == ref_correct
    return ok, (f"{done} images, {correct} correct on cart vs {ref_correct} in reference, "
                f"{bad} differing answers, {e.frames / done:.1f} frames/image, {time.time() - t:.0f}s")


def enter_draw(e):
    e.run(30); e.press("DOWN"); e.press("A"); e.run(10)


def test_canvas(core, rom, model, n):
    L = labels()
    d = np.load(os.path.join(ROOT, "build/fake_draw.npz"))
    e = retro.Emu(core, rom, video=False); r = e.ram
    enter_draw(e)
    rng = np.random.default_rng(5)
    bad = 0
    for t in range(n):
        c = d["canvas"][t].copy()
        if t % 7 == 3:        # stress: speckle, half and completely full canvases
            c = (rng.random((48, 48)) < rng.choice([0.01, 0.05, 0.5, 1.0])).astype(np.uint8)
        if t % 11 == 5:       # a single dot
            c[:] = 0; c[rng.integers(48), rng.integers(48)] = 1
        for i, v in enumerate(np.packbits(c, axis=1).reshape(-1)):
            r[L["canvas"] + i] = int(v)
        r[L["guess"]] = 99
        r[L["dirty"]] = 1
        e.run(260)
        w = ref.normalize(c)
        if w is None:
            bad += r[L["guess"]] != 99
            continue
        got = np.unpackbits(np.array(r[L["img"]:L["img"] + 112], dtype=np.uint8)).reshape(28, 32)[:, :28]
        bad += bool((got != w).any() or r[L["guess"]] != intnet.predict(model, w[None])[0])
    return bad == 0, f"{n} canvases, {bad} differing"


def test_pad(core, rom, shots):
    """Draw a 7 with the controller."""
    L = labels()
    e = retro.Emu(core, rom); r = e.ram
    e.run(30)
    if shots:
        e.screenshot(os.path.join(shots, f"{core}_menu.png"))
    e.press("DOWN"); e.press("A"); e.run(10)
    e.run(40, hold=["UP"]); e.run(30, hold=["LEFT"])
    e.run(3, hold=["A"])
    e.run(60, hold=["A", "RIGHT"])
    for _ in range(16):
        e.run(4, hold=["A", "DOWN"]); e.run(2, hold=["A", "LEFT"]); e.run(2, hold=["A"])
    e.run(60, hold=["A", "DOWN"])
    e.run(2, hold=["A"])
    e.run(90)
    if shots:
        e.screenshot(os.path.join(shots, f"{core}_draw.png"))
    ink = sum(bin(r[L["canvas"] + i]).count("1") for i in range(288))
    g = r[L["guess"]]
    return g == 7 and ink > 100, f"drew a 7 with the pad ({ink} canvas pixels), cart says {g}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cores", default="fceumm,nestopia,mesen")
    ap.add_argument("--images", type=int, default=10000)
    ap.add_argument("--canvases", type=int, default=150)
    ap.add_argument("--rom", default=os.path.join(ROOT, "build/mnest.nes"))
    ap.add_argument("--model", default=os.path.join(ROOT, "model/model.npz"))
    ap.add_argument("--shots", default=os.path.join(ROOT, "build/shots"))
    a = ap.parse_args()
    os.makedirs(a.shots, exist_ok=True)
    model = dict(np.load(a.model))
    allok = True
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    for core in a.cores.split(","):
        # One fresh process per test: some cores keep global state between loads.
        for name, fn, args in (("pad", test_pad, (core, a.rom, a.shots)),
                               ("canvas", test_canvas, (core, a.rom, model, a.canvases)),
                               ("testset", test_set, (core, a.rom, model, a.images, a.shots))):
            with ctx.Pool(1) as pool:
                ok, msg = pool.apply(fn, args)
            allok &= bool(ok)
            print(f"[{'PASS' if ok else 'FAIL'}] {core:9s} {name:8s} {msg}", flush=True)
    sys.exit(0 if allok else 1)


if __name__ == "__main__":
    main()
