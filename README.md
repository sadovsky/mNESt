# mNESt

Handwritten digit recognition on the Nintendo Entertainment System.

- **Test-set mode** runs the whole MNIST test set (all 10,000 images are on the
  cartridge) through a neural network on the console's 1.79 MHz 6502 and keeps
  score.
- **Draw mode** lets you draw a digit with the controller; the cartridge says
  what it thinks it is each time you lift the pen.

The network is trained on a PC. Everything else, including the image
normalisation for drawings, happens on the NES in integer arithmetic.

The idea and name for this project come from David Baur.

| | | |
|---|---|---|
| ![menu](docs/menu.png) | ![test set](docs/testset.png) | ![draw](docs/draw.png) |

A prebuilt ROM is in [`rom/mnest.nes`](rom/mnest.nes).

## Results

With the model in `model/model.npz` (576-192-10, S = 2):

| | |
|---|---|
| MNIST test set, on the cartridge | **9862 / 10000 = 98.62%** |
| Same model in the Python integer reference | 9862 / 10000, the same answer on every image |
| Simulated controller drawings (1,500 held-out test digits, Python reference) | 96.9% |
| Time per test image (NTSC) | about 0.47 s (28.4 frames, measured in emulation, including unpacking and display) |
| Whole test set on a real console | about 79 minutes |

Verified on three emulators (FCEUmm, Nestopia, Mesen, as libretro cores). On
each one: all 10,000 test-set answers equal the reference, 150 drawing
canvases give the reference's normalised image and answer, and a 7 drawn with
scripted controller input is read as a 7.

Not yet run on a real console or flash cartridge.

## The cartridge

| | |
|---|---|
| Mapper | MMC3 (iNES mapper 4), as used by Kirby's Adventure, Mega Man 3-6, SMB3 |
| PRG-ROM | 512 KiB (64 banks of 8 KiB) |
| CHR-ROM | 8 KiB |
| Cartridge RAM | none; only the console's 2 KiB is used |
| Extras | no IRQs, no expansion audio, standard controller on port 1 |

PRG banks: 14 hold the first-layer weights, 48 hold the test images (bounding
box of the ink at 1 bit per pixel, about 39 bytes per image), one holds the
multiply tables and second-layer weights, and the last holds the program.

## Controls

| Screen | Buttons |
|---|---|
| Menu | Up/Down choose, A or Start confirm |
| Test set | Start pause/resume, A single-step while paused, Select restart, B menu |
| Draw | D-pad move, A draw, B erase, Select clear, Start menu |

On real hardware the full test set takes about 79 minutes (0.47 s per image);
use your emulator's fast-forward.

## How it works without floating point

(The exact formulas are in [The math](#the-math) below.)

The network is a small multilayer perceptron: 576 inputs (the central 24x24 of
the 28x28 image), 192 hidden units, 10 outputs.

1. **One bit per pixel.** Images are thresholded (grey >= 128 is ink).
2. **Layer 1 is additions only.** Each hidden unit has a signed 8-bit weight
   per pixel. Since inputs are 0 or 1, the weighted sum is just "for every ink
   pixel, add that pixel's 192 weights to 192 running 16-bit sums". Weights are
   stored as `w + 128`, so each add is an unsigned 8-bit add with carry;
   `128 x (ink pixels)` is subtracted once at the end.
3. **Activation is shift and clamp.** Negative sums become 0, the rest are
   shifted right S bits (1 or 2, fixed per model) and capped at 255: one byte per hidden unit.
4. **Layer 2 multiplies bytes with a lookup table.** The 6502 cannot multiply,
   so `a x b` is read from a 2 KiB table of quarter squares:
   `a*b = floor((a+b)^2/4) - floor((a-b)^2/4)`, exact for integers. Sums are
   24-bit. Hidden units at zero are skipped.
5. **The answer** is the largest of the ten 24-bit scores.

Training (`tools/train.py`) is ordinary float PyTorch, arranged so that one
weight step and one activation step correspond exactly to integer steps on the
cartridge; for the last part of training the rounding and clamping are
simulated in the forward pass. The exported integers are then run through
`tools/intnet.py`, a NumPy copy of the cartridge arithmetic, which is what the
ROM is tested against.

### Drawings

The 48x48 canvas is turned into an MNIST-style image the same way MNIST itself
was made: crop to the ink, scale so the longer side is 20 pixels, and place it
in the 28x28 frame with its centre of mass in the middle. On the NES this is
done by counting ink in each source cell and by repeated subtraction instead
of division (`guess_drawing` in `src/main.s`; `tools/ref.py` is the identical
Python version).

## Training

`make train` reproduces the committed model's recipe: augmented MNIST, mixed
half and half with 240,000 training digits re-rendered as "drawings" (random
size, position and stroke weight) and pushed through the ROM's own
normalisation. A small convolutional network (99.6% on the test set) is
trained first and the cartridge network also learns from its soft answers
(knowledge distillation).

The drawing-style data is what makes draw mode usable: an earlier model
trained on augmented MNIST alone scored 98.66% on the test set but only about
90% on the simulated drawings, against 98.62% and 96.9% now. The effect of the
teacher on its own was not measured.

## The math

Everything below is integer arithmetic. $`x_p \in \{0,1\}`$ is pixel $`p`$ of the
24x24 window, $`n = \sum_p x_p`$ the number of ink pixels.

**Layer 1.** Weights $`W_{pj} \in [-127, 127]`$, biases $`b_j`$ 16-bit:

```math
s_j \;=\; b_j + \sum_{p} x_p\,W_{pj} \;=\; b_j + \sum_{p\,:\,x_p = 1} W_{pj}
```

The ROM stores $`U_{pj} = W_{pj} + 128 \in [1, 255]`$ so that every addition is
unsigned, and removes the offset afterwards. All of it is modulo $`2^{16}`$,
which is safe because the true $`s_j`$ always fits in 16 signed bits:

```math
s_j \;\equiv\; b_j + \sum_{p\,:\,x_p = 1} U_{pj} \;-\; 128\,n \pmod{2^{16}}
```

**Activation.** One unsigned byte per hidden unit:

```math
h_j \;=\; \min\!\left(255,\ \left\lfloor \frac{\max(s_j, 0)}{2^{S}} \right\rfloor\right)
```

**Layer 2.** Weights $`V_{kj} \in [-127,127]`$, 24-bit biases $`c_k`$, again stored
with a +128 offset that is taken out at the end:

```math
z_k \;=\; c_k + \sum_j h_j V_{kj} \;=\; c_k + \sum_j h_j\,(V_{kj} + 128) \;-\; 128 \sum_j h_j
```

**Multiplying two bytes without a multiplier.** For integers $`a, b`$,
$`(a+b)^2 - (a-b)^2 = 4ab`$, and $`a+b`$ and $`a-b`$ are both even or both odd,
so the two floors below discard the same fraction (0 or 1/4):

```math
a\,b \;=\; \left\lfloor \frac{(a+b)^2}{4} \right\rfloor - \left\lfloor \frac{(a-b)^2}{4} \right\rfloor
```

With $`q(i) = \lfloor i^2/4 \rfloor`$ tabulated for $`i = 0 \dots 510`$ (two bytes
each), a product is two table reads and a 16-bit subtraction.

**Answer.** $`\hat{y} = \arg\max_k z_k`$, ties to the smaller digit. No
softmax is needed: it would not change which score is largest.

**Why this equals the trained float network.** Training uses float weights
$`w = W\delta`$ with step $`\delta = \dfrac{1}{255 \cdot 2^{S}}`$ and a hidden
activation clamped to $`[0, 1]`$:

```math
a_j = \mathrm{clamp}\!\Big(\beta_j + \sum_p x_p\,w_{pj},\ 0,\ 1\Big),
\qquad s_j = \frac{1}{\delta}\Big(\beta_j + \sum_p x_p\,w_{pj}\Big)
\ \Rightarrow\ h_j = \lfloor 255\,a_j \rfloor
```

So the integer $`h_j`$ is exactly the float activation quantised to 255 levels.
The output layer is scaled by a positive constant, which leaves the arg max
unchanged. During the last 60 of 200 epochs the forward pass uses the rounded
weights and floored activations, while gradients flow as if the rounding were
not there (a straight-through estimator), so the network adapts to the
rounding before export.

**Normalising a drawing.** With the ink's bounding box at $`(x_0, y_0)`$ and
longer side $`L`$, the source edges of the 20 destination cells are
$`e_i = \lfloor iL/20 \rfloor`$ (built by repeated addition). Destination cell
$`(r, c)`$ covers source rows $`e_r \dots e_{r+1}-1`$ and columns
$`e_c \dots e_{c+1}-1`$ (at least one of each) and becomes ink when at least a
quarter of it is:

```math
4 \cdot \text{count}(r, c) \;\ge\; \text{area}(r, c)
```

The 20x20 result, with $`m`$ ink pixels and coordinate sums $`\Sigma_x, \Sigma_y`$,
is placed in the 28x28 frame at the offset that puts its centre of mass at 14:

```math
o_x \;=\; \mathrm{clamp}\!\left(\left\lfloor \frac{29\,m - 2\,\Sigma_x}{2\,m} \right\rfloor,\ 0,\ 8\right)
\;=\; \mathrm{round}\!\Big(14 - \frac{\Sigma_x}{m}\Big)\ \text{clamped}
```

The quotient is at most 8, so the division is a loop of up to eight
subtractions.

**Cost on the 6502.** Layer 1 does $`192\,n`$ additions at about 27 CPU cycles
each; a typical digit has $`n \approx 105`$ ink pixels, so about 550,000 cycles,
0.31 s at 1.79 MHz. Layer 2 is about 100 non-zero hidden units x 10 outputs x
70 cycles, 0.04 s. (These two are estimates from cycle counts; the 0.47 s per
image above is measured and includes unpacking and drawing the image.)

## Building

```sh
tools/setup.sh     # once: fetches and builds cc65 and three emulator cores, downloads MNIST
make               # assembles build/mnest.nes from model/model.npz
make test          # runs the ROM on FCEUmm, Nestopia and Mesen and checks it
make train         # retrain the network (PyTorch; a GPU helps)
```

`make test` runs the ROM headlessly through a small libretro frontend
(`tools/retro.py`) and checks, on each emulator:

- every one of the 10,000 answers equals the Python reference, and the tally on
  screen equals the reference accuracy;
- 150 canvases written into RAM (simulated drawings plus stress cases such as
  a completely full canvas and a single dot) give the same normalised image
  and the same answer as the reference;
- a 7 drawn with scripted controller input is read as a 7.

## Files

| | |
|---|---|
| `src/main.s`, `src/mmc3.cfg` | the program (ca65 assembly) and cartridge layout |
| `tools/train.py`, `tools/intnet.py` | training and quantisation; the integer reference network |
| `tools/build_assets.py` | packs weights, test images, graphics and tables for the assembler |
| `tools/ref.py`, `tools/make_drawn.py` | drawing normalisation reference; drawing-style training data |
| `tools/retro.py`, `tools/test_rom.py` | headless emulator harness and tests |
| `model/model.npz` | the trained integer weights |

## Licence

MIT, see [LICENSE](LICENSE). The MNIST images packed into the ROM come from
the MNIST database (LeCun, Cortes, Burges) and are not covered by this licence.
