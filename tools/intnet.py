"""The cartridge's network in NumPy integers: the bit-exact reference for the ROM."""
import numpy as np

WIN = 24            # centre window edge
OFF = (28 - WIN) // 2


def crop(b):
    return b[..., OFF:OFF + WIN, OFF:OFF + WIN]


def infer_int(p, b):
    """Bit-exact integer reference.  b: uint8 [N,28,28] of 0/1.  Returns out [N,10] int64."""
    x = crop(b).reshape(len(b), -1).astype(np.int64)
    acc = x @ p["W1"].astype(np.int64) + p["b1"]
    assert acc.min() >= -32768 and acc.max() <= 32767, "layer-1 accumulator overflow"
    a = np.clip(acc >> p["s1"], 0, 255)
    if "W2" in p:
        acc = a @ p["W2"].T.astype(np.int64) + p["b2"]
        assert abs(acc).max() < 2 ** 23
        a = np.clip(acc >> 8, 0, 255)
    out = a @ p["W3"].T.astype(np.int64) + p["b3"]
    assert abs(out).max() < 2 ** 23
    return out


def predict(p, b):
    out = infer_int(p, b)
    # ties resolve to the lowest digit, matching the ROM's argmax
    return out.argmax(1)
