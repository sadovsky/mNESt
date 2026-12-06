# mNESt build.  `make` assembles build/mnest.nes from the committed model;
# `make train` retrains the network first (needs PyTorch).
CC65   ?= third_party/cc65/bin
MODEL  ?= model/model.npz
H2     ?= 0
ROM     = build/mnest.nes
ASSETS  = build/gen.inc build/chr.bin build/data.bin build/bankc.bin

all: $(ROM)

$(ASSETS) &: $(MODEL) tools/build_assets.py tools/font.py tools/mnist.py
	@mkdir -p build
	python3 tools/build_assets.py $(MODEL) --out build

build/main.o: src/main.s $(ASSETS)
	$(CC65)/ca65 -g -o $@ src/main.s

$(ROM): build/main.o src/mmc3.cfg
	$(CC65)/ld65 -C src/mmc3.cfg -m build/mnest.map -Ln build/mnest.lbl -o $@ build/main.o

build/drawn_train.npz: tools/make_drawn.py tools/ref.py
	@mkdir -p build
	python3 tools/make_drawn.py

train: build/drawn_train.npz
	python3 tools/train.py --h1 192 --h2 $(H2) --s1 2 --aug 0.8 --ls 0.02 --epochs 200 --qat 60 \
	    --drawn build/drawn_train.npz --teacher-epochs 15 --out $(MODEL)

test: $(ROM)
	python3 tools/test_rom.py

clean:
	rm -f build/*.o build/*.bin build/*.inc build/*.nes build/*.map build/*.lbl

.PHONY: all train test clean
