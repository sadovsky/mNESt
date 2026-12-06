"""Bit-exact Python model of what the ROM does to a drawing before classifying it.

The 48x48 canvas is cropped to its ink, scaled so the longer side is 20 pixels,
and placed in a 28x28 frame with its centre of mass in the middle - the same
recipe that produced the MNIST images.  `normalize` mirrors src/main.s
(guess_drawing) step for step, integer for integer.
"""
import numpy as np

N = 48


def normalize(canvas):
    """canvas: [48,48] array of 0/1.  Returns [28,28] uint8, or None if blank."""
    c = np.asarray(canvas).astype(bool)
    rows = np.where(c.any(1))[0]
    if len(rows) == 0:
        return None
    cols = np.where(c.any(0))[0]
    by0, by1, bx0, bx1 = rows[0], rows[-1], cols[0], cols[-1]
    side = int(max(bx1 - bx0, by1 - by0)) + 1
    edge = [(i * side) // 20 for i in range(21)]
    sc = np.zeros((20, 20), np.uint8)
    for r in range(20):
        ya, yb = edge[r], edge[r + 1]
        if yb == ya:
            yb += 1
        for q in range(20):
            xa, xb = edge[q], edge[q + 1]
            if xb == xa:
                xb += 1
            cnt = 0
            for y in range(ya, yb):
                for x in range(xa, xb):
                    if by0 + y < N and bx0 + x < N and c[by0 + y, bx0 + x]:
                        cnt += 1
            if cnt >= ((yb - ya) * (xb - xa) + 3) // 4:
                sc[r, q] = 1
    n = int(sc.sum())
    if n == 0:
        return None

    def centre(s):
        num = 29 * n - 2 * s
        return 0 if num < 0 else min(num // (2 * n), 8)

    ox = centre(int((sc.sum(0) * np.arange(20)).sum()))
    oy = centre(int((sc.sum(1) * np.arange(20)).sum()))
    img = np.zeros((28, 28), np.uint8)
    img[oy:oy + 20, ox:ox + 20] = sc
    return img


def normalize_fast(canvas):
    """Same result as `normalize`, using a summed-area table (for bulk use)."""
    c = np.asarray(canvas).astype(bool)
    rows = np.where(c.any(1))[0]
    if len(rows) == 0:
        return None
    cols = np.where(c.any(0))[0]
    by0, bx0 = rows[0], cols[0]
    side = int(max(cols[-1] - bx0, rows[-1] - by0)) + 1
    pad = np.zeros((2 * N + 4, 2 * N + 4), np.int32)
    pad[:N - by0, :N - bx0] = c[by0:, bx0:]
    sat = np.zeros((pad.shape[0] + 1, pad.shape[1] + 1), np.int32)
    sat[1:, 1:] = pad.cumsum(0).cumsum(1)
    e = (np.arange(21) * side) // 20
    a, b = e[:-1], np.maximum(e[1:], e[:-1] + 1)
    cnt = sat[b][:, b] - sat[a][:, b] - sat[b][:, a] + sat[a][:, a]
    area = np.outer(b - a, b - a)
    sc = (cnt >= (area + 3) // 4).astype(np.uint8)
    n = int(sc.sum())
    if n == 0:
        return None

    def centre(s):
        num = 29 * n - 2 * s
        return 0 if num < 0 else min(num // (2 * n), 8)

    ox = centre(int((sc.sum(0) * np.arange(20)).sum()))
    oy = centre(int((sc.sum(1) * np.arange(20)).sum()))
    img = np.zeros((28, 28), np.uint8)
    img[oy:oy + 20, ox:ox + 20] = sc
    return img


def fake_drawing(grey, rng):
    """Turn a grey 28x28 MNIST digit into a plausible 48x48 canvas drawing:
    random size, position and stroke weight."""
    from PIL import Image
    b = grey >= 128
    if not b.any():
        b = grey >= max(1, grey.max())
    rows = np.where(b.any(1))[0]; cols = np.where(b.any(0))[0]
    g = grey[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    h, w = g.shape
    side = int(rng.integers(18, 47))
    k = side / max(h, w)
    nh, nw = max(1, round(h * k)), max(1, round(w * k))
    big = np.asarray(Image.fromarray(g).resize((nw, nh), Image.BILINEAR))
    ink = big >= rng.uniform(0.3, 0.8) * 255
    canvas = np.zeros((N, N), np.uint8)
    y0 = int(rng.integers(0, N - nh + 1)); x0 = int(rng.integers(0, N - nw + 1))
    canvas[y0:y0 + nh, x0:x0 + nw] = ink
    return canvas
