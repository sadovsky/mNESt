"""MNIST loading helpers shared by the training and ROM-building scripts."""
import gzip, os
import numpy as np

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
THRESHOLD = 128  # a pixel is "ink" when its grey value is >= THRESHOLD


def _read(name):
    with gzip.open(os.path.join(DATA, name), "rb") as f:
        return f.read()


def load(split):
    """Return (images uint8 [N,28,28], labels uint8 [N]) for 'train' or 't10k'."""
    img = np.frombuffer(_read(f"{split}-images-idx3-ubyte.gz"), np.uint8, offset=16)
    lab = np.frombuffer(_read(f"{split}-labels-idx1-ubyte.gz"), np.uint8, offset=8)
    return img.reshape(-1, 28, 28), lab


def binarize(img):
    return (img >= THRESHOLD).astype(np.uint8)
