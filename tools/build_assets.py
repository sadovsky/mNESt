#!/usr/bin/env python3
"""Turn the trained model + MNIST test set into everything the assembler needs.

Outputs (in build/):
  chr.bin     8 KiB of tile graphics
  data.bin    62 x 8 KiB switchable PRG banks: layer-1 weights, then test images
  bankc.bin   fixed $C000 bank: multiply tables + the big second-layer matrix
  gen.inc     constants and small tables
"""
import argparse, os, sys
import numpy as np
import mnist
from font import GLYPHS

BANK = 8192
NBANKS = 62               # switchable 8 KiB banks (64 total minus the two fixed ones)


# ---------------------------------------------------------------- graphics
def tile_from_rows(rows, colour=1):
    """rows: 8 lists of 8 colour indices (0-3) -> 16 bytes of NES 2bpp."""
    p0 = bytes(sum(((px & 1) << (7 - x)) for x, px in enumerate(r)) for r in rows)
    p1 = bytes(sum((((px >> 1) & 1) << (7 - x)) for x, px in enumerate(r)) for r in rows)
    return p0 + p1


def build_chr():
    tiles = [[[0] * 8 for _ in range(8)] for _ in range(512)]
    # $00-$0F: "quad" tiles, four 4x4 fat pixels; bits = TL TR BL BR
    for i in range(16):
        for y in range(8):
            for x in range(8):
                bit = 3 - ((y // 4) * 2 + x // 4)
                tiles[i][y][x] = (i >> bit) & 1
    # $10-$17: frame pieces (colour 2): top, bottom, left, right, TL, TR, BL, BR
    def frame(t, b, l, r):
        return [[2 if ((t and y >= 6) or (b and y < 2) or (l and x >= 6) or (r and x < 2)) else 0
                 for x in range(8)] for y in range(8)]
    tiles[0x10] = frame(1, 0, 0, 0)
    tiles[0x11] = frame(0, 1, 0, 0)
    tiles[0x12] = frame(0, 0, 1, 0)
    tiles[0x13] = frame(0, 0, 0, 1)
    corner = lambda fy, fx: [[2 if (fy(y) and fx(x)) else 0 for x in range(8)] for y in range(8)]
    hi, lo = (lambda v: v >= 6), (lambda v: v < 2)
    tiles[0x14] = corner(hi, hi)
    tiles[0x15] = corner(hi, lo)
    tiles[0x16] = corner(lo, hi)
    tiles[0x17] = corner(lo, lo)
    # $18-$1F: score bar filled 1..8 eighths (colour 1 on a colour-3 track)
    for n in range(1, 9):
        tiles[0x17 + n] = [[(1 if x < n else 3) if 2 <= y <= 5 else 0 for x in range(8)] for y in range(8)]
    # $1E is 7/8, $1F full.  Empty track:
    tiles[0x7F] = [[3 if 2 <= y <= 5 else 0 for x in range(8)] for y in range(8)]
    # ASCII font at its own code point
    for ch, g in GLYPHS.items():
        if ch in "mt":
            continue
        t = tiles[ord(ch)]
        for y in range(7):
            for x in range(5):
                t[y][x + 1] = 1 if g[y][x] else 0
    # sprite table ($1000): tile 0 = cursor corner
    c = tiles[256]
    for i in range(6):
        c[0][i] = 1
        c[i][0] = 1
    for i in range(1, 6):
        c[1][i] = 2
        c[i][1] = 2
    return b"".join(tile_from_rows(t) for t in tiles)


def big_glyph(ch):
    """A font glyph drawn with fat pixels: 3 tiles wide, 4 tall -> 12 quad-tile ids."""
    g = [[False] * 6 for _ in range(8)]
    for y in range(7):
        for x in range(5):
            g[y][x] = GLYPHS[ch][y][x]
    out = []
    for ty in range(4):
        for tx in range(3):
            out.append(g[2*ty][2*tx] << 3 | g[2*ty][2*tx+1] << 2 | g[2*ty+1][2*tx] << 1 | g[2*ty+1][2*tx+1])
    return out


# ---------------------------------------------------------------- test images
def pack_image(b, label):
    """One record: 3 header bytes + the ink bounding box, 1 bit per pixel."""
    rows = np.where(b.any(1))[0]; cols = np.where(b.any(0))[0]
    assert len(rows), "blank image"
    y0, x0 = int(rows[0]), int(cols[0])
    h, w = int(rows[-1]) - y0 + 1, int(cols[-1]) - x0 + 1
    assert w <= 28 and h <= 28 and (w - 1) < 31
    h1 = h - 1
    hdr = bytes([x0 | (label & 7) << 5,
                 y0 | (label >> 3) << 5 | (h1 >> 3) << 6,
                 (w - 1) | (h1 & 7) << 5])
    assert hdr[2] != 0xFF
    return hdr + np.packbits(b[y0:y0 + h, x0:x0 + w].reshape(-1)).tobytes()


def pack_images(imgs, labels):
    banks, cur = [], bytearray()
    for b, l in zip(imgs, labels):
        rec = pack_image(b, int(l))
        if len(cur) + len(rec) > BANK - 3:        # keep room for the end marker
            banks.append(cur); cur = bytearray()
        cur += rec
    banks.append(cur)
    return b"".join(bytes(c) + b"\xff" * (BANK - len(c)) for c in banks), len(banks)


# ---------------------------------------------------------------- assembler text
def bytes_table(name, vals, per=16):
    vals = [int(v) & 0xFF for v in vals]
    lines = [f"{name}:"]
    for i in range(0, len(vals), per):
        lines.append("    .byte " + ",".join(f"${v:02X}" for v in vals[i:i + per]))
    return "\n".join(lines)


def record(name, x, y, text):
    """A VRAM record: address hi, lo, length, tile bytes."""
    addr = 0x2000 + y * 32 + x
    data = text if isinstance(text, (bytes, list)) else text.encode("ascii")
    return bytes_table(name, [addr >> 8, addr & 255, len(data)] + list(data), per=40)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "build"))
    a = ap.parse_args()
    out = lambda n: os.path.join(a.out, n)
    p = dict(np.load(a.model))
    W1, b1 = p["W1"], p["b1"]
    P, H1 = W1.shape
    win = int(p["win"]); S1 = int(p["s1"])
    has2 = "W2" in p
    H2 = p["W2"].shape[0] if has2 else 0
    assert P == win * win and H1 <= 255 and abs(W1).max() <= 127
    # No input can have more than 400 ink pixels (a full 20x20 box), so the
    # 16-bit layer-1 sums are safe if the 400 largest weights of a sign fit.
    srt = np.sort(W1, 0)
    hi = np.maximum(srt[-400:], 0).sum(0) + b1; lo = np.minimum(srt[:400], 0).sum(0) + b1
    assert hi.max() <= 32767 and lo.min() >= -32768, "layer-1 sums could overflow 16 bits"

    open(out("chr.bin"), "wb").write(build_chr())

    # --- layer-1 weights: one row of H1 unsigned (w+128) bytes per pixel
    per_bank = BANK // H1
    w1_banks = -(-P // per_bank)
    blob = bytearray()
    for bk in range(w1_banks):
        rows = (W1[bk * per_bank:(bk + 1) * per_bank] + 128).astype(np.uint8).tobytes()
        blob += rows + b"\xff" * (BANK - len(rows))

    # --- test images
    xte, yte = mnist.load("t10k")
    bte = mnist.binarize(xte)
    img_blob, img_banks = pack_images(bte, yte)
    assert w1_banks + img_banks <= NBANKS, f"need {w1_banks}+{img_banks} banks, have {NBANKS}"
    blob += img_blob
    blob += b"\xff" * ((NBANKS - w1_banks - img_banks) * BANK)
    open(out("data.bin"), "wb").write(blob)

    # --- fixed $C000 bank: quarter-square multiply tables, then the big dense matrix
    sq1 = [(i * i) // 4 for i in range(512)]
    sq2 = [((i - 255) * (i - 255)) // 4 for i in range(512)]
    bankc = bytes([v & 255 for v in sq1] + [(v >> 8) & 255 for v in sq1] +
                  [v & 255 for v in sq2] + [(v >> 8) & 255 for v in sq2])
    big = p["W2"] if has2 else p["W3"]             # [M, H1]
    assert abs(big).max() <= 127
    bankc += (big.T + 128).astype(np.uint8).tobytes()   # stored per input: [H1][M]
    assert len(bankc) <= BANK
    open(out("bankc.bin"), "wb").write(bankc + b"\xff" * (BANK - len(bankc)))

    # --- score-bar scaling: the typical winning margin should fill most of the bar
    import intnet
    o = np.sort(intnet.infer_int(p, bte), 1)
    margin = np.median(o[:, -1] - o[:, -2])
    bar_shift = max(0, int(np.ceil(np.log2(margin / 20))))

    b24 = lambda name, v: "\n".join(bytes_table(f"{name}_{i}", (v.astype(np.int64) >> (8 * i)) & 255) for i in range(3))
    g = []
    g.append("; generated by tools/build_assets.py - do not edit")
    g.append(f"H1 = {H1}\nH2 = {H2}\nS1 = {S1}\nWIN = {win}")
    g.append(f"PIX_PER_BANK = {per_bank}\nW1_BANKS = {w1_banks}\nIMG_BANK0 = {w1_banks}\nIMG_BANKS = {img_banks}")
    g.append(f"NUM_IMAGES = {len(bte)}\nBAR_SHIFT = {bar_shift}")
    g.append(".macro GEN_TABLES")
    g.append(bytes_table("b1_lo", b1 & 255))
    g.append(bytes_table("b1_hi", (b1 >> 8) & 255))
    if has2:
        g.append(b24("b2", p["b2"]))
        g.append(bytes_table("w3t", (p["W3"].T + 128).reshape(-1)))
    g.append(b24("b3", p["b3"]))
    bd = []
    for ch in "0123456789":
        bd += big_glyph(ch)
    bd += [0] * 12                                   # index 10: blank
    g.append(bytes_table("bigdig", bd, per=12))
    title = [big_glyph(c) for c in "mNESt"]
    for r in range(4):
        g.append(record(f"title_row{r}", 8, 4 + r, [t[r * 3 + c] for t in title for c in range(3)]))
    arch = f"{P}-{H1}-" + (f"{H2}-" if has2 else "") + "10"
    s = f"NETWORK {arch}"
    g.append(record("str_arch", (32 - len(s)) // 2, 21, s))
    s = f"{len(bte)} TEST IMAGES ON CART"
    g.append(record("str_nimg", (32 - len(s)) // 2, 23, s))
    g.append(".endmacro")
    open(out("gen.inc"), "w").write("\n".join(g) + "\n")
    print(f"layer-1: {w1_banks} banks ({per_bank} pixels each); images: {img_banks} banks "
          f"; free banks: {NBANKS - w1_banks - img_banks}; "
          f"bankc used {len(bankc)}/{BANK}; bar_shift {bar_shift}")


if __name__ == "__main__":
    main()
