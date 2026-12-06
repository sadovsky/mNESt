#!/bin/sh
# Fetch everything the build and the tests need that is not in this folder:
# the cc65 assembler, three libretro NES cores, and the MNIST files.
set -e
cd "$(dirname "$0")/.."
mkdir -p third_party data build
cd third_party
[ -d cc65 ]            || git clone --depth 1 https://github.com/cc65/cc65.git
[ -d libretro-fceumm ] || git clone --depth 1 https://github.com/libretro/libretro-fceumm.git
[ -d nestopia ]        || git clone --depth 1 https://github.com/libretro/nestopia.git
[ -d mesen ]           || git clone --depth 1 https://github.com/libretro/Mesen.git mesen
make -C cc65 -j"$(nproc)"
make -C libretro-fceumm -f Makefile.libretro -j"$(nproc)"
make -C nestopia/libretro -j"$(nproc)"
make -C mesen/Libretro -j"$(nproc)"
cd ../data
for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
    [ -f "$f.gz" ] || curl -sSfLO "https://ossci-datasets.s3.amazonaws.com/mnist/$f.gz"
done
