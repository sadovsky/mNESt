; =============================================================================
;  mNESt - handwritten digit recognition for the NES
;
;  Cartridge: MMC3 (iNES mapper 4), 512 KiB PRG-ROM, 8 KiB CHR-ROM, no RAM on
;  the cartridge.  Everything runs in the console's own 2 KiB of RAM.
;
;  PRG layout (8 KiB banks):
;     0 .. W1_BANKS-1      layer-1 weights, switched in at $8000
;     IMG_BANK0 ..         the MNIST test set, switched in at $A000
;     62 (fixed, $C000)    multiply tables + second-layer weights
;     63 (fixed, $E000)    this program
;
;  The network (see tools/train.py for the exact arithmetic):
;     24x24 one-bit input -> H1 hidden -> [H2 hidden] -> 10 scores
; =============================================================================

.p02
.include "../build/gen.inc"

; ----------------------------------------------------------------- hardware
PPUCTRL   = $2000
PPUMASK   = $2001
PPUSTATUS = $2002
OAMADDR   = $2003
PPUSCROLL = $2005
PPUADDR   = $2006
PPUDATA   = $2007
DMCFREQ   = $4010
OAMDMA    = $4014
APUSTATUS = $4015
JOY1      = $4016
APUFRAME  = $4017

MMC3_SELECT  = $8000
MMC3_DATA    = $8001
MMC3_MIRROR  = $A000
MMC3_RAMPROT = $A001
MMC3_IRQOFF  = $E000

BTN_A      = $80
BTN_B      = $40
BTN_SELECT = $20
BTN_START  = $10
BTN_UP     = $08
BTN_DOWN   = $04
BTN_LEFT   = $02
BTN_RIGHT  = $01

; ----------------------------------------------------------------- tiles
T_FRAME_T  = $10
T_FRAME_B  = $11
T_FRAME_L  = $12
T_FRAME_R  = $13
T_FRAME_TL = $14
T_FRAME_TR = $15
T_FRAME_BL = $16
T_FRAME_BR = $17
T_BAR      = $17            ; + 1..8 eighths
T_BAR_NONE = $7F

; ----------------------------------------------------------------- fixed bank tables
SQ1_LO = $C000              ; floor(i*i/4), i = 0..511
SQ1_HI = $C200
SQ2_LO = $C400              ; floor((i-255)^2/4)
SQ2_HI = $C600
WBIG   = $C800              ; [H1][M] second-layer weights, +128

; ----------------------------------------------------------------- layout
CANVAS_N   = 48             ; drawing canvas is 48x48 fat pixels
CANVAS_COL = 2              ; top-left tile of the canvas on screen
CANVAS_ROW = 3
NMI_BUDGET = 56             ; VRAM bytes (+4 per record) the NMI may copy per frame

.assert H1 <= 255, error, "H1 must fit the 8-bit loop counter"
.assert WIN = 24, error, "code assumes the 24x24 centre window"

; =============================================================================
.segment "HEADER"
    .byte "NES", $1A
    .byte 32                ; 32 x 16 KiB PRG-ROM = 512 KiB
    .byte 1                 ; 1 x 8 KiB CHR-ROM
    .byte $40               ; mapper 4 (low nibble)
    .byte $08               ; mapper high nibble 0, NES 2.0 header
    .byte $00               ; submapper 0
    .byte $00, $00, $00     ; no size extensions, no PRG-RAM, no CHR-RAM
    .byte $00               ; NTSC timing (runs on PAL too)
    .byte $00, $00
    .byte $01               ; standard controllers

.segment "DATA"
    .incbin "../build/data.bin"

.segment "BANKC"
    .incbin "../build/bankc.bin"

.segment "CHR"
    .incbin "../build/chr.bin"

; =============================================================================
.segment "ZEROPAGE"
frame_ctr:   .res 1         ; incremented by every NMI
ppu_busy:    .res 1         ; non-zero: main code owns the PPU, NMI keeps off
mask_shadow: .res 1         ; value the NMI writes to PPUMASK
vq_head:     .res 1         ; VRAM queue read index (NMI)
vq_tail:     .res 1         ; VRAM queue write index (main)
vq_w:        .res 1
vq_need:     .res 1
vq_hi:       .res 1
vq_lo:       .res 1
vq_len:      .res 1
nmi_budget:  .res 1
nmi_tmp:     .res 1
pad_held:    .res 1         ; buttons down right now
pad_latch:   .res 1         ; buttons pressed since main last looked
pad_new:     .res 1         ; main's copy of pad_latch
pad_prev:    .res 1

ptr:         .res 2         ; general pointer
wptr:        .res 2         ; weight pointer
iptr:        .res 2         ; read position in the image bank
cptr:        .res 2         ; canvas row pointer
p1lo:        .res 2         ; multiply table pointers
p1hi:        .res 2
p2lo:        .res 2
p2hi:        .res 2
t0:          .res 1
t1:          .res 1
t2:          .res 1
t3:          .res 1
u0:          .res 1
u1:          .res 1
u2:          .res 1
u3:          .res 1
tile:        .res 1
cnt:         .res 1
cnt2:        .res 1
rowoff:      .res 1
pib:         .res 1         ; pixels left in the current weight bank
w1_bank:     .res 1
img_bank:    .res 1
npix:        .res 2
corr_lo:     .res 1
corr_hi:     .res 1
suma:        .res 2
jidx:        .res 1
guess:       .res 1         ; network's answer, 0-9
label:       .res 1         ; true digit of the current test image
ix0:         .res 1
iy0:         .res 1
iw:          .res 1
ih:          .res 1
bitbuf:      .res 1
bitcnt:      .res 1
xcur:        .res 1
ycur:        .res 1
idx:         .res 2         ; number of test images classified so far
ncorrect:    .res 2
running:     .res 1
menu_sel:    .res 1
div_r:       .res 3
bar_addr:    .res 2         ; where the score bars go
big_addr:    .res 2         ; where the big digit goes
; drawing
cx:          .res 1
cy:          .res 1
rep_timer:   .res 1
last_dirs:   .res 1
dirty:       .res 1
moved:       .res 1
paint_op:    .res 1         ; $FF = draw, $00 = erase
px:          .res 1
py:          .res 1
tx:          .res 1
ty:          .res 1
tx0:         .res 1
tx1:         .res 1
ty1:         .res 1
; normalising a drawing
bx0:         .res 1
bx1:         .res 1
by0:         .res 1
by1:         .res 1
side:        .res 1
ya:          .res 1
yb:          .res 1
xa:          .res 1
xb:          .res 1
dy:          .res 1
dr:          .res 1         ; destination row / column
dc:          .res 1
count:       .res 1
thr:         .res 1
inkn:        .res 2
sumx:        .res 2
sumy:        .res 2
num:         .res 2
den:         .res 2
ox:          .res 1
oy:          .res 1
colmask:     .res 6

.segment "OAM"
oam:         .res 256

.segment "BSS"
vqueue:      .res 256       ; ring buffer of VRAM records (must be page aligned)
acc_lo:      .res H1        ; layer-1 sums, later the hidden activations
acc_hi:      .res H1
a1 = acc_lo
canvas:      .res CANVAS_N * CANVAS_N / 8
img:         .res 28 * 4    ; 28x28 input, one row = 4 bytes, MSB = left
o0:          .res 32        ; 24-bit sums of a dense layer
o1:          .res 32
o2:          .res 32
a2:          .res 32
sc:          .res 20 * 3    ; drawing scaled into a 20x20 box
edge:        .res 21
dec_tested:  .res 5
dec_correct: .res 5
dec_errors:  .res 5
acc_txt:     .res 7

.assert <vqueue = 0, error, "vqueue must be page aligned"

; =============================================================================
.segment "CODE"

; A VRAM record is: address high, address low, length, tile bytes.
.macro REC col, row, text
    .byte >($2000 + (row) * 32 + (col)), <($2000 + (row) * 32 + (col))
    .byte .strlen(text), text
.endmacro

GEN_TABLES

palette:
    .byte $0F, $30, $10, $00    ; white ink, grey frame
    .byte $0F, $2A, $10, $00    ; green: right answer
    .byte $0F, $16, $10, $00    ; red:   wrong answer
    .byte $0F, $28, $10, $00    ; yellow
    .byte $0F, $28, $0F, $30    ; sprites: yellow cursor with a black edge
    .byte $0F, $28, $0F, $30
    .byte $0F, $28, $0F, $30
    .byte $0F, $28, $0F, $30

mmc3_init:                      ; registers R0-R7
    .byte 0, 2, 4, 5, 6, 7, 0, IMG_BANK0

bitmask:
    .byte $80, $40, $20, $10, $08, $04, $02, $01

; ----------------------------------------------------------------- reset
.proc reset
    sei
    cld
    ldx #$40
    stx APUFRAME                ; no APU frame interrupts
    ldx #$FF
    txs
    inx
    stx PPUCTRL
    stx PPUMASK
    stx DMCFREQ
    stx APUSTATUS
    sta MMC3_IRQOFF
    bit PPUSTATUS
:   bit PPUSTATUS
    bpl :-
    txa
:   sta $00,x
    sta $0100,x
    sta $0300,x
    sta $0400,x
    sta $0500,x
    sta $0600,x
    sta $0700,x
    inx
    bne :-
    lda #$FF
:   sta oam,x
    inx
    bne :-
:   bit PPUSTATUS
    bpl :-

    ldx #7
:   stx MMC3_SELECT
    lda mmc3_init,x
    sta MMC3_DATA
    dex
    bpl :-
    lda #0
    sta MMC3_MIRROR
    sta MMC3_RAMPROT
    sta MMC3_IRQOFF

    lda #>SQ1_LO
    sta p1lo+1
    lda #>SQ1_HI
    sta p1hi+1
    lda #>SQ2_LO
    sta p2lo+1
    lda #>SQ2_HI
    sta p2hi+1

    lda #1
    sta ppu_busy
    lda #$3F
    sta PPUADDR
    lda #$00
    sta PPUADDR
    ldx #0
:   lda palette,x
    sta PPUDATA
    inx
    cpx #32
    bne :-
    lda #$88                    ; NMI on, sprites use the second pattern table
    sta PPUCTRL
    jmp menu
.endproc

; ----------------------------------------------------------------- NMI
.proc nmi
    pha
    txa
    pha
    tya
    pha
    lda ppu_busy
    bne pads
    sta OAMADDR
    lda #>oam
    sta OAMDMA
    bit PPUSTATUS
    lda #NMI_BUDGET
    sta nmi_budget
next:
    ldx vq_head
    cpx vq_tail
    beq flushed
    lda vqueue,x
    sta PPUADDR
    inx
    lda vqueue,x
    sta PPUADDR
    inx
    ldy vqueue,x
    inx
    tya
    clc
    adc #4
    sta nmi_tmp
    lda nmi_budget
    sec
    sbc nmi_tmp
    sta nmi_budget
copy:
    lda vqueue,x
    sta PPUDATA
    inx
    dey
    bne copy
    stx vq_head
    lda nmi_budget
    bpl next
flushed:
    lda mask_shadow
    sta PPUMASK
    lda #$88
    sta PPUCTRL
    lda #0
    sta PPUSCROLL
    sta PPUSCROLL
pads:
    lda pad_held
    sta nmi_tmp
    lda #1
    sta JOY1
    sta pad_held
    lsr a
    sta JOY1
:   lda JOY1
    and #3
    cmp #1
    rol pad_held
    bcc :-
    lda nmi_tmp
    eor #$FF
    and pad_held
    ora pad_latch
    sta pad_latch
    inc frame_ctr
    pla
    tay
    pla
    tax
    pla
    rti
.endproc

.proc irq
    rti
.endproc

.proc wait_frame
    lda frame_ctr
:   cmp frame_ctr
    beq :-
    rts
.endproc

; Fetch the buttons pressed since the last call.
.proc get_pad
    lda pad_latch
    ldx #0
    stx pad_latch
    sta pad_new
    rts
.endproc

; ----------------------------------------------------------------- VRAM queue
; vq_begin: A = address high, X = address low, Y = number of bytes that follow.
; Waits until the NMI has made room, so the display must be on.
.proc vq_begin
    sta vq_hi
    stx vq_lo
    sty vq_len
    tya
    clc
    adc #3
    sta vq_need
wait:
    lda vq_head
    clc
    sbc vq_tail                 ; free = head - tail - 1
    cmp vq_need
    bcc wait
    ldx vq_tail
    lda vq_hi
    sta vqueue,x
    inx
    lda vq_lo
    sta vqueue,x
    inx
    lda vq_len
    sta vqueue,x
    inx
    stx vq_w
    rts
.endproc

; vq_put: append A.  Keeps Y, clobbers X.
.proc vq_put
    ldx vq_w
    sta vqueue,x
    inc vq_w
    rts
.endproc

.proc vq_commit
    lda vq_w
    sta vq_tail
    rts
.endproc

; vq_record: queue the ROM record at A (low) / X (high).
.proc vq_record
    sta ptr
    stx ptr+1
    ldy #2
    lda (ptr),y
    sta cnt
    dey
    lda (ptr),y
    tax
    dey
    lda (ptr),y
    ldy cnt
    jsr vq_begin
    ldy #3
:   lda (ptr),y
    jsr vq_put
    iny
    dec cnt
    bne :-
    jmp vq_commit
.endproc

.macro QUEUE_REC rec
    lda #<(rec)
    ldx #>(rec)
    jsr vq_record
.endmacro

; ----------------------------------------------------------------- full-screen redraw
; screen_begin: blank the display and clear the nametable.
.proc screen_begin
:   lda vq_head                 ; let pending updates finish
    cmp vq_tail
    beq :+
    lda mask_shadow
    bne :-
:   lda #0
    sta mask_shadow
    jsr wait_frame
    lda #1
    sta ppu_busy
    lda #0
    sta PPUMASK
    sta vq_head
    sta vq_tail
    ldx #0
    lda #$FF
:   sta oam,x
    inx
    bne :-
    lda #$20
    sta PPUADDR
    lda #$00
    sta PPUADDR
    lda #0
    ldy #4
:   sta PPUDATA
    inx
    bne :-
    dey
    bne :-
    rts
.endproc

; screen_records: write the list of records at A/X straight to the PPU
; (list ends with a zero byte).
.proc screen_records
    sta ptr
    stx ptr+1
next:
    ldy #0
    lda (ptr),y
    beq done
    sta PPUADDR
    iny
    lda (ptr),y
    sta PPUADDR
    iny
    lda (ptr),y
    tax
    iny
:   lda (ptr),y
    sta PPUDATA
    iny
    dex
    bne :-
    tya
    clc
    adc ptr
    sta ptr
    bcc next
    inc ptr+1
    bne next
done:
    rts
.endproc

; screen_frame: draw a box outline.  X/Y = tile column/row of the top-left
; corner, t0 = inner width, t1 = inner height.
.proc screen_frame
    stx u0
    sty u1
    jsr set_addr
    lda #T_FRAME_TL
    sta PPUDATA
    lda #T_FRAME_T
    jsr run
    lda #T_FRAME_TR
    sta PPUDATA
    lda t1
    sta cnt
sides:
    inc u1
    ldx u0
    ldy u1
    jsr set_addr
    lda #T_FRAME_L
    sta PPUDATA
    lda u0
    sec
    adc t0
    tax
    ldy u1
    jsr set_addr
    lda #T_FRAME_R
    sta PPUDATA
    dec cnt
    bne sides
    inc u1
    ldx u0
    ldy u1
    jsr set_addr
    lda #T_FRAME_BL
    sta PPUDATA
    lda #T_FRAME_B
    jsr run
    lda #T_FRAME_BR
    sta PPUDATA
    rts
run:
    ldx t0
:   sta PPUDATA
    dex
    bne :-
    rts
.endproc

; tile_addr: X = column, Y = row -> u2 = address high, u3 = address low
.proc tile_addr
    lda #0
    sta u2
    tya
    asl a
    asl a
    asl a
    asl a
    rol u2
    asl a
    rol u2
    sta u3
    txa
    ora u3
    sta u3
    lda u2
    ora #$20
    sta u2
    rts
.endproc

.proc set_addr
    jsr tile_addr
    lda u2
    sta PPUADDR
    lda u3
    sta PPUADDR
    rts
.endproc

.proc screen_end
    lda #0
    sta ppu_busy
    lda #$1E
    sta mask_shadow
    jmp wait_frame
.endproc

; =============================================================================
;  Menu
; =============================================================================
menu_text:
    .byte $23, $C8, 8, $FF, $FF, $FF, $FF, $FF, $FF, $FF, $FF   ; yellow logo
    REC 4, 10, "HANDWRITTEN DIGIT READER"
    REC 8, 14, "RUN MNIST TEST SET"
    REC 8, 16, "DRAW A DIGIT"
    REC 5, 26, "UP/DOWN:CHOOSE  A:START"
    .byte 0
menu_logo:
    .addr title_row0, title_row1, title_row2, title_row3, str_arch, str_nimg

.proc menu
    jsr screen_begin
    lda #<menu_text
    ldx #>menu_text
    jsr screen_records
    lda #0
    sta cnt2
:   ldx cnt2
    lda menu_logo,x
    sta ptr
    lda menu_logo+1,x
    sta ptr+1
    ldy #0
    lda (ptr),y
    sta PPUADDR
    iny
    lda (ptr),y
    sta PPUADDR
    iny
    lda (ptr),y
    tax
    iny
:   lda (ptr),y
    sta PPUDATA
    iny
    dex
    bne :-
    inc cnt2
    inc cnt2
    lda cnt2
    cmp #12
    bne :--
    jsr screen_end
    jsr get_pad
show:
    ldx #6
    ldy #14
    jsr tile_addr
    lda u2
    ldx u3
    ldy #1
    jsr vq_begin
    lda #'>'
    ldy menu_sel
    beq :+
    lda #' '
:   jsr vq_put
    jsr vq_commit
    ldx #6
    ldy #16
    jsr tile_addr
    lda u2
    ldx u3
    ldy #1
    jsr vq_begin
    lda #' '
    ldy menu_sel
    beq :+
    lda #'>'
:   jsr vq_put
    jsr vq_commit
loop:
    jsr wait_frame
    jsr get_pad
    lda pad_new
    and #BTN_UP | BTN_DOWN | BTN_SELECT
    beq :+
    lda menu_sel
    eor #1
    sta menu_sel
    jmp show
:   lda pad_new
    and #BTN_A | BTN_START
    beq loop
    lda menu_sel
    bne :+
    jmp test_mode
:   jmp draw_mode
.endproc

; =============================================================================
;  The network
; =============================================================================

.proc set_w1_bank
    lda #6
    sta MMC3_SELECT
    lda w1_bank
    sta MMC3_DATA
    lda #<($8000 - 1)           ; rows are indexed 1..H1
    sta wptr
    lda #>($8000 - 1)
    sta wptr+1
    lda #PIX_PER_BANK
    sta pib
    rts
.endproc

; infer: classify the 28x28 bitmap in img.  Result in guess, scores in o0/o1/o2.
.proc infer
    ; ---- layer 1: every ink pixel adds its row of weights to the sums
    ldx #H1
:   lda b1_lo-1,x
    sta acc_lo-1,x
    lda b1_hi-1,x
    sta acc_hi-1,x
    dex
    bne :-
    stx npix
    stx npix+1
    stx w1_bank
    jsr set_w1_bank
    lda #2 * 4                  ; rows 2..25
    sta rowoff
row:
    ldx rowoff
    lda img,x
    sta t0
    lda img+1,x
    sta t1
    lda img+2,x
    sta t2
    lda img+3,x
    sta t3
    asl t3                      ; skip columns 0 and 1
    rol t2
    rol t1
    rol t0
    asl t3
    rol t2
    rol t1
    rol t0
    lda #WIN
    sta cnt
col:
    asl t3
    rol t2
    rol t1
    rol t0
    bcc nopix
    inc npix
    bne :+
    inc npix+1
:   ldy #H1
    clc
add:
    lda (wptr),y                ; weight + 128
    adc acc_lo-1,y
    sta acc_lo-1,y
    bcc :+
    lda acc_hi-1,y
    adc #0
    sta acc_hi-1,y
    clc
:   dey
    bne add
nopix:
    dec pib
    bne samebank
    inc w1_bank
    jsr set_w1_bank
    jmp nextcol
samebank:
    clc
    lda wptr
    adc #H1
    sta wptr
    bcc nextcol
    inc wptr+1
nextcol:
    dec cnt
    bne col
    lda rowoff
    clc
    adc #4
    sta rowoff
    cmp #26 * 4
    bne row

    ; ---- remove the +128 offsets (128 * npix), then ReLU, >>S1, clamp to 255
    lda npix+1
    lsr a
    lda npix
    ror a
    sta corr_hi
    lda #0
    ror a
    sta corr_lo
    ldx #H1
act1:
    sec
    lda acc_lo-1,x
    sbc corr_lo
    sta t0
    lda acc_hi-1,x
    sbc corr_hi
    bmi zero
    .repeat ::S1
    lsr a
    ror t0
    .endrepeat
    tay
    bne sat
    lda t0
    jmp store
sat:
    lda #255
    bne store
zero:
    lda #0
store:
    sta a1-1,x
    dex
    bne act1

.if ::H2 > 0
    jsr dense_hidden
    ldx #H2-1
act2:                           ; a2 = clamp(sum >> 8, 0, 255)
    lda o2,x
    bmi z2
    bne s2
    lda o1,x
    jmp st2
s2: lda #255
    bne st2
z2: lda #0
st2:
    sta a2,x
    dex
    bpl act2
.endif
    jsr dense_out

    ; ---- argmax of the ten signed 24-bit scores (ties: lowest digit)
    ldy #0
    ldx #1
cmpk:
    lda o2,x
    eor #$80
    sta t0
    lda o2,y
    eor #$80
    cmp t0
    bcc newbest
    bne nextk
    lda o1,y
    cmp o1,x
    bcc newbest
    bne nextk
    lda o0,y
    cmp o0,x
    bcs nextk
newbest:
    txa
    tay
nextk:
    inx
    cpx #10
    bne cmpk
    sty guess
    rts
.endproc

; DENSE: sums[k] = bias[k] + sum_j in[j] * w[j][k]   (weights stored +128)
; Unsigned 8x8 multiplies by table: a*b = floor((a+b)^2/4) - floor((a-b)^2/4).
.macro DENSE invec, N, wt, M, bias
    .local init, jloop, kloop, skip, fix
    ldx #M-1
init:
    lda bias+0*M,x
    sta o0,x
    lda bias+1*M,x
    sta o1,x
    lda bias+2*M,x
    sta o2,x
    dex
    bpl init
    lda #<(wt)
    sta wptr
    lda #>(wt)
    sta wptr+1
    lda #0
    sta suma
    sta suma+1
    sta jidx
jloop:
    ldx jidx
    lda invec,x
    beq skip
    sta p1lo
    sta p1hi
    eor #$FF
    sta p2lo
    sta p2hi
    lda invec,x
    clc
    adc suma
    sta suma
    bcc :+
    inc suma+1
:   ldx #M-1
kloop:
    txa
    tay
    lda (wptr),y
    tay
    sec
    lda (p1lo),y
    sbc (p2lo),y
    sta t0
    lda (p1hi),y
    sbc (p2hi),y
    sta t1
    clc
    lda t0
    adc o0,x
    sta o0,x
    lda t1
    adc o1,x
    sta o1,x
    bcc :+
    inc o2,x
:   dex
    bpl kloop
skip:
    clc
    lda wptr
    adc #M
    sta wptr
    bcc :+
    inc wptr+1
:   inc jidx
    lda jidx
    cmp #N
    bne jloop
    lsr suma+1                  ; subtract 128 * sum(in)
    ror suma
    lda #0
    ror a
    sta t0
    ldx #M-1
fix:
    sec
    lda o0,x
    sbc t0
    sta o0,x
    lda o1,x
    sbc suma
    sta o1,x
    lda o2,x
    sbc suma+1
    sta o2,x
    dex
    bpl fix
.endmacro

.if H2 > 0
.proc dense_hidden
    DENSE a1, H1, WBIG, H2, b2_0
    rts
.endproc
.proc dense_out
    DENSE a2, H2, w3t, 10, b3_0
    rts
.endproc
.else
.proc dense_out
    DENSE a1, H1, WBIG, 10, b3_0
    rts
.endproc
.endif

; =============================================================================
;  Shared display pieces
; =============================================================================

; show_big: draw big digit A (10 = blank) at big_addr.
.proc show_big
    sta t0
    asl a
    adc t0                      ; *3
    asl a
    asl a                       ; *12
    sta t1
    lda big_addr
    sta u2
    lda big_addr+1
    sta u3
    lda #4
    sta cnt
rowl:
    lda u2
    ldx u3
    ldy #3
    jsr vq_begin
    ldy t1
    lda bigdig,y
    jsr vq_put
    lda bigdig+1,y
    jsr vq_put
    lda bigdig+2,y
    jsr vq_put
    jsr vq_commit
    lda t1
    clc
    adc #3
    sta t1
    lda u3
    clc
    adc #32
    sta u3
    bcc :+
    inc u2
:   dec cnt
    bne rowl
    rts
.endproc

; show_bars: one bar per digit at bar_addr; length falls with the distance
; of that digit's score from the winner's.
.proc show_bars
    lda bar_addr
    sta u2
    lda bar_addr+1
    sta u3
    lda #0
    sta cnt2
digit:
    ldx cnt2
    ldy guess
    sec
    lda o0,y
    sbc o0,x
    sta t0
    lda o1,y
    sbc o1,x
    sta t1
    lda o2,y
    sbc o2,x
    sta t2
    ldx #BAR_SHIFT
    beq noshift
:   lsr t2
    ror t1
    ror t0
    dex
    bne :-
noshift:
    lda #0                      ; bar = max(24 - distance, 0)
    ldx t2
    bne gotlen
    ldx t1
    bne gotlen
    ldx t0
    cpx #24
    bcs gotlen
    lda #24
    sec
    sbc t0
gotlen:
    sta t0
    lda u2
    ldx u3
    ldy #3
    jsr vq_begin
    lda #3
    sta cnt
seg:
    lda t0
    beq empty
    cmp #8
    bcc part
    sbc #8
    sta t0
    lda #T_BAR + 8
    bne put
part:
    adc #T_BAR                  ; carry is clear: T_BAR + 1..7
    ldx #0
    stx t0
    beq put
empty:
    lda #T_BAR_NONE
put:
    jsr vq_put
    dec cnt
    bne seg
    jsr vq_commit
    lda u3
    clc
    adc #32
    sta u3
    bcc :+
    inc u2
:   inc cnt2
    lda cnt2
    cmp #10
    beq :+
    jmp digit
:   rts
.endproc

; clear_bars: empty tracks (used when there is nothing to classify).
.proc clear_bars
    lda bar_addr
    sta u2
    lda bar_addr+1
    sta u3
    lda #10
    sta cnt2
:   lda u2
    ldx u3
    ldy #3
    jsr vq_begin
    lda #T_BAR_NONE
    jsr vq_put
    jsr vq_put
    jsr vq_put
    jsr vq_commit
    lda u3
    clc
    adc #32
    sta u3
    bcc :+
    inc u2
:   dec cnt2
    bne :--
    rts
.endproc

; screen_digits: (display off) write "0".."9" down a column at X/Y.
.proc screen_digits
    stx u0
    sty u1
    lda #'0'
    sta cnt
:   ldx u0
    ldy u1
    jsr set_addr
    lda cnt
    sta PPUDATA
    inc u1
    inc cnt
    lda cnt
    cmp #'9'+1
    bne :-
    rts
.endproc

; =============================================================================
;  Test-set mode
; =============================================================================
TEST_COL   = 2                  ; digit preview (14x14 tiles)
TEST_ROW   = 4
TEST_GUESS = $2000 + 8 * 32 + 26
TEST_LABEL = $2000 + 8 * 32 + 19
TEST_BARS  = $2000 + 13 * 32 + 21

test_text:
    REC 2, 1, "MNIST TEST SET"
    REC 18, 4, "IMAGE 00000"
    REC 18, 6, "LABEL"
    REC 25, 6, "GUESS"
    REC 2, 20, "CORRECT  00000"
    REC 2, 22, "ERRORS   00000"
    REC 2, 24, "ACCURACY   -.--%"
    REC 2, 26, "START:PAUSE  A:STEP"
    REC 2, 28, "SELECT:RESTART  B:MENU"
    .byte 0
rec_done:
    REC 18, 1, "ALL DONE!"
rec_paused:
    REC 18, 1, "PAUSED   "
rec_running:
    REC 18, 1, "         "

.proc test_mode
    jsr screen_begin
    lda #<test_text
    ldx #>test_text
    jsr screen_records
    ldx #TEST_COL-1
    ldy #TEST_ROW-1
    lda #14
    sta t0
    sta t1
    jsr screen_frame
    ldx #19
    ldy #13
    jsr screen_digits
    jsr screen_end

    lda #0
    sta idx
    sta idx+1
    sta ncorrect
    sta ncorrect+1
    ldx #14
:   sta dec_tested,x
    dex
    bpl :-
    lda #IMG_BANK0
    sta img_bank
    jsr set_img_bank
    lda #<TEST_BARS
    sta bar_addr+1
    lda #>TEST_BARS
    sta bar_addr
    lda #1
    sta running
    jsr get_pad
loop:
    lda running
    bne :+
    jsr wait_frame
:   jsr get_pad
    lda pad_new
    and #BTN_B
    beq :+
    jmp menu
:   lda pad_new
    and #BTN_SELECT
    beq :+
    jmp test_mode
:   lda idx+1                   ; finished?
    cmp #>NUM_IMAGES
    bne :+
    lda idx
    cmp #<NUM_IMAGES
    beq loop
:   lda pad_new
    and #BTN_START
    beq nostart
    lda running
    eor #1
    sta running
    beq :+
    QUEUE_REC rec_running
    jmp nostart
:   QUEUE_REC rec_paused
nostart:
    lda running
    bne step
    lda pad_new
    and #BTN_A
    beq loop
step:
    jsr test_step
    lda idx+1
    cmp #>NUM_IMAGES
    bne loop
    lda idx
    cmp #<NUM_IMAGES
    bne loop
    lda #0
    sta running
    QUEUE_REC rec_done
    jmp loop
.endproc

.proc set_img_bank
    lda #7
    sta MMC3_SELECT
    lda img_bank
    sta MMC3_DATA
    lda #<$A000
    sta iptr
    lda #>$A000
    sta iptr+1
    rts
.endproc

; getbit: next bit of the image stream in carry.
.proc getbit
    dec bitcnt
    bpl :+
    ldy #0
    lda (iptr),y
    sta bitbuf
    inc iptr
    bne *+4
    inc iptr+1
    lda #7
    sta bitcnt
:   asl bitbuf
    rts
.endproc

; decode_image: unpack the next test image into img, its digit into label.
.proc decode_image
    ldy #2
    lda (iptr),y
    cmp #$FF                    ; end-of-bank marker
    bne :+
    inc img_bank
    jsr set_img_bank
    ldy #2
    lda (iptr),y
:   sta t0
    and #$1F
    sta iw
    inc iw
    lda t0
    lsr a
    lsr a
    lsr a
    lsr a
    lsr a
    sta ih                      ; low 3 bits of height-1
    dey
    lda (iptr),y
    sta t0
    and #$1F
    sta iy0
    lda t0
    asl a                       ; bits 7-6 -> height-1 bits 4-3
    rol a
    rol a
    and #3
    asl a
    asl a
    asl a
    ora ih
    sta ih
    inc ih
    lda t0
    lsr a
    lsr a
    and #8
    sta label
    dey
    lda (iptr),y
    sta t0
    and #$1F
    sta ix0
    lda t0
    lsr a
    lsr a
    lsr a
    lsr a
    lsr a
    ora label
    sta label
    clc
    lda iptr
    adc #3
    sta iptr
    bcc :+
    inc iptr+1
:
    lda #0
    ldx #28 * 4 - 1
:   sta img,x
    dex
    bpl :-
    sta bitcnt
    lda iy0
    asl a
    asl a
    sta rowoff
rowl:
    lda ix0
    sta xcur
    lda iw
    sta cnt
coll:
    jsr getbit
    bcc :+
    lda xcur
    lsr a
    lsr a
    lsr a
    clc
    adc rowoff
    tax
    lda xcur
    and #7
    tay
    lda bitmask,y
    ora img,x
    sta img,x
:   inc xcur
    dec cnt
    bne coll
    lda rowoff
    clc
    adc #4
    sta rowoff
    dec ih
    bne rowl
    rts
.endproc

; show_digit: queue the 28x28 image as 14 rows of quad tiles.
.proc show_digit
    lda #>($2000 + TEST_ROW * 32 + TEST_COL)
    sta u2
    lda #<($2000 + TEST_ROW * 32 + TEST_COL)
    sta u3
    lda #0
    sta rowoff
rowl:
    lda u2
    ldx u3
    ldy #14
    jsr vq_begin
    ldx rowoff
    ldy #0
:   lda img,x
    sta t0,y                    ; t0-t3 = upper row, u0.. can't be used (u2/u3 busy)
    inx
    iny
    cpy #4
    bne :-
    ldy #0
:   lda img,x
    sta colmask,y               ; lower row
    inx
    iny
    cpy #4
    bne :-
    stx rowoff
    lda #14
    sta cnt
tilel:
    lda #0
    sta tile
    jsr shift_hi
    jsr shift_hi
    jsr shift_lo
    jsr shift_lo
    lda tile
    jsr vq_put
    dec cnt
    bne tilel
    jsr vq_commit
    lda u3
    clc
    adc #32
    sta u3
    bcc :+
    inc u2
:   lda rowoff
    cmp #28 * 4
    bne rowl
    rts
shift_hi:
    asl t3
    rol t2
    rol t1
    rol t0
    rol tile
    rts
shift_lo:
    asl colmask+3
    rol colmask+2
    rol colmask+1
    rol colmask
    rol tile
    rts
.endproc

; inc_dec: add one to the 5-digit decimal counter whose last digit is at X.
.proc inc_dec
:   inc dec_tested,x
    lda dec_tested,x
    cmp #10
    bcc :+
    lda #0
    sta dec_tested,x
    dex
    bpl :-
:   rts
.endproc

; show_dec: queue the 5 digits starting at dec_tested+Y to address A/X.
.proc show_dec
    sty cnt2
    ldy #5
    jsr vq_begin
    lda #5
    sta cnt
    ldy cnt2
:   lda dec_tested,y
    ora #'0'
    jsr vq_put
    iny
    dec cnt
    bne :-
    jmp vq_commit
.endproc

.macro SHOW_DEC col, row, which
    lda #>($2000 + (row) * 32 + (col))
    ldx #<($2000 + (row) * 32 + (col))
    ldy #(which - dec_tested)
    jsr show_dec
.endmacro

.proc test_step
    jsr decode_image
    jsr infer
    jsr show_digit              ; picture and verdict appear together

    inc idx
    bne :+
    inc idx+1
:   ldx #4
    jsr inc_dec
    lda guess
    cmp label
    bne wrong
    inc ncorrect
    bne :+
    inc ncorrect+1
:   ldx #9
    jsr inc_dec
    lda #$44                    ; palette 1 (green) under the guess
    ldx #$11
    bne colour
wrong:
    ldx #14
    jsr inc_dec
    lda #$88                    ; palette 2 (red)
    ldx #$22
colour:
    sta t0
    stx t1
    lda #$23
    ldx #$D6
    ldy #2
    jsr vq_begin
    lda t0
    jsr vq_put
    lda t1
    jsr vq_put
    jsr vq_commit

    lda #>TEST_LABEL
    sta big_addr
    lda #<TEST_LABEL
    sta big_addr+1
    lda label
    jsr show_big
    lda #>TEST_GUESS
    sta big_addr
    lda #<TEST_GUESS
    sta big_addr+1
    lda guess
    jsr show_big
    jsr show_bars

    SHOW_DEC 24, 4, dec_tested
    SHOW_DEC 11, 20, dec_correct
    SHOW_DEC 11, 22, dec_errors

    ; ---- accuracy = ncorrect / idx as "xxx.xx"
    lda ncorrect
    sta div_r
    lda ncorrect+1
    sta div_r+1
    lda #0
    sta div_r+2
    lda ncorrect
    cmp idx
    bne frac
    lda ncorrect+1
    cmp idx+1
    bne frac
    ldx #5
:   lda hundred,x
    sta acc_txt,x
    dex
    bpl :-
    bmi showacc
frac:
    lda #' '
    sta acc_txt
    ldx #1
digl:
    cpx #3
    bne :+
    lda #'.'
    sta acc_txt,x
    inx
:   ; div_r *= 10
    asl div_r
    rol div_r+1
    rol div_r+2
    lda div_r
    sta t0
    lda div_r+1
    sta t1
    lda div_r+2
    sta t2
    asl div_r
    rol div_r+1
    rol div_r+2
    asl div_r
    rol div_r+1
    rol div_r+2
    clc
    lda div_r
    adc t0
    sta div_r
    lda div_r+1
    adc t1
    sta div_r+1
    lda div_r+2
    adc t2
    sta div_r+2
    ldy #'0'
subl:
    sec
    lda div_r
    sbc idx
    sta t0
    lda div_r+1
    sbc idx+1
    sta t1
    lda div_r+2
    sbc #0
    bcc subdone
    sta div_r+2
    lda t0
    sta div_r
    lda t1
    sta div_r+1
    iny
    bne subl
subdone:
    tya
    sta acc_txt,x
    inx
    cpx #6
    bne digl
    lda acc_txt+1               ; " 0x.xx" -> "  x.xx"
    cmp #'0'
    bne showacc
    lda #' '
    sta acc_txt+1
showacc:
    lda #>($2000 + 24 * 32 + 11)
    ldx #<($2000 + 24 * 32 + 11)
    ldy #6
    jsr vq_begin
    ldy #0
:   lda acc_txt,y
    jsr vq_put
    iny
    cpy #6
    bne :-
    jmp vq_commit
hundred:
    .byte "100.00"
.endproc

; =============================================================================
;  Drawing mode
; =============================================================================
DRAW_BIG  = $2000 + 4 * 32 + 27
DRAW_BARS = $2000 + 9 * 32 + 28

draw_text:
    .byte $23, $CE, 2, $CC, $33         ; yellow guess
    REC 2, 1, "DRAW A DIGIT"
    REC 16, 1, "START:MENU"
    REC 27, 2, "IT'S"
    REC 2, 28, "A:DRAW B:ERASE SEL:CLEAR"
    .byte 0

.proc draw_mode
    lda #CANVAS_N / 2
    sta cx
    sta cy
restart:
    jsr screen_begin
    lda #<draw_text
    ldx #>draw_text
    jsr screen_records
    ldx #CANVAS_COL-1
    ldy #CANVAS_ROW-1
    lda #CANVAS_N / 2
    sta t0
    sta t1
    jsr screen_frame
    ldx #27
    ldy #9
    jsr screen_digits
    ; empty score tracks
    lda #9
    sta u1
:   ldx #28
    ldy u1
    jsr set_addr
    lda #T_BAR_NONE
    sta PPUDATA
    sta PPUDATA
    sta PPUDATA
    inc u1
    lda u1
    cmp #19
    bne :-
    ldx #0
    txa
:   sta canvas,x
    sta canvas+(CANVAS_N*CANVAS_N/8-256),x
    inx
    bne :-
    sta dirty
    sta last_dirs
    lda #<DRAW_BARS
    sta bar_addr+1
    lda #>DRAW_BARS
    sta bar_addr
    lda #<DRAW_BIG
    sta big_addr+1
    lda #>DRAW_BIG
    sta big_addr
    jsr place_cursor
    jsr screen_end
    jsr get_pad
loop:
    jsr wait_frame
    jsr get_pad
    lda pad_new
    and #BTN_START
    beq :+
    jmp menu
:   lda pad_new
    and #BTN_SELECT
    beq :+
    jmp restart
:
    ; ---- cursor movement with auto-repeat
    lda #0
    sta moved
    lda pad_held
    and #$0F
    bne :+
    sta last_dirs
    beq nomove
:   cmp last_dirs
    beq held
    sta last_dirs
    lda #12                     ; delay before repeating
    bne domove
held:
    dec rep_timer
    bne nomove
    lda #2                      ; repeat every 2 frames
domove:
    sta rep_timer
    lda last_dirs
    and #BTN_UP
    beq :+
    lda cy
    beq :+
    dec cy
    inc moved
:   lda last_dirs
    and #BTN_DOWN
    beq :+
    lda cy
    cmp #CANVAS_N-1
    beq :+
    inc cy
    inc moved
:   lda last_dirs
    and #BTN_LEFT
    beq :+
    lda cx
    beq :+
    dec cx
    inc moved
:   lda last_dirs
    and #BTN_RIGHT
    beq :+
    lda cx
    cmp #CANVAS_N-1
    beq :+
    inc cx
    inc moved
:
nomove:
    jsr place_cursor
    ; ---- pen
    lda pad_held
    and #BTN_A | BTN_B
    beq penup
    ldx #$FF
    and #BTN_A
    bne :+
    inx
:   stx paint_op
    lda moved
    bne :+
    lda pad_new
    and #BTN_A | BTN_B
    beq idle
:   jsr paint
    lda #1
    sta dirty
idle:
    jmp loop
penup:
    lda dirty
    beq idle
    lda #0
    sta dirty
    jsr guess_drawing
    jsr get_pad                 ; drop presses made while thinking
    jmp loop
.endproc

; place_cursor: four corner sprites around the 3x3 brush.
.proc place_cursor
    lda cy
    asl a
    asl a
    clc
    adc #CANVAS_ROW * 8 - 4 - 1 ; sprites are drawn one line low
    sta oam+0
    sta oam+4
    adc #4
    sta oam+8
    sta oam+12
    lda cx
    asl a
    asl a
    clc
    adc #CANVAS_COL * 8 - 4
    sta oam+3
    sta oam+11
    adc #4
    sta oam+7
    sta oam+15
    lda #0
    sta oam+1
    sta oam+5
    sta oam+9
    sta oam+13
    sta oam+2
    lda #$40
    sta oam+6
    lda #$80
    sta oam+10
    lda #$C0
    sta oam+14
    rts
.endproc

; canvas_row: Y = canvas row -> cptr
.proc canvas_row
    lda canvas_lo,y
    sta cptr
    lda canvas_hi,y
    sta cptr+1
    rts
.endproc

canvas_lo:
    .repeat CANVAS_N, i
    .byte <(canvas + i * CANVAS_N / 8)
    .endrepeat
canvas_hi:
    .repeat CANVAS_N, i
    .byte >(canvas + i * CANVAS_N / 8)
    .endrepeat

; paint: set or clear the 3x3 brush at the cursor and refresh its tiles.
.proc paint
    ldx cy
    dex
    stx py
    lda #3
    sta cnt
prow:
    lda py
    cmp #CANVAS_N               ; also rejects -1
    bcs pnext
    tay
    jsr canvas_row
    ldx cx
    dex
    stx px
    lda #3
    sta cnt2
pcol:
    lda px
    cmp #CANVAS_N
    bcs pskip
    lsr a
    lsr a
    lsr a
    tay
    lda px
    and #7
    tax
    lda bitmask,x
    bit paint_op
    bmi pset
    eor #$FF
    and (cptr),y
    jmp pput
pset:
    ora (cptr),y
pput:
    sta (cptr),y
pskip:
    inc px
    dec cnt2
    bne pcol
pnext:
    inc py
    dec cnt
    bne prow

    ; tiles touched: columns (cx-1)/2..(cx+1)/2, rows likewise, clipped
    ldx cx
    beq :+
    dex
:   txa
    lsr a
    sta tx0
    ldx cx
    cpx #CANVAS_N-1
    beq :+
    inx
:   txa
    lsr a
    sta tx1
    ldx cy
    beq :+
    dex
:   txa
    lsr a
    sta ty
    ldx cy
    cpx #CANVAS_N-1
    beq :+
    inx
:   txa
    lsr a
    sta ty1
trow:
    lda tx0
    sta tx
tcol:
    jsr canvas_tile
    lda tx
    clc
    adc #CANVAS_COL
    tax
    lda ty
    clc
    adc #CANVAS_ROW
    tay
    jsr tile_addr
    lda u2
    ldx u3
    ldy #1
    jsr vq_begin
    lda tile
    jsr vq_put
    jsr vq_commit
    lda tx
    cmp tx1
    beq :+
    inc tx
    bne tcol
:   lda ty
    cmp ty1
    beq :+
    inc ty
    bne trow
:   rts
.endproc

; canvas_tile: tile = quad tile for canvas tile (tx, ty).
.proc canvas_tile
    lda #0
    sta tile
    lda ty
    asl a
    tay
    jsr half
    lda ty
    asl a
    tay
    iny
half:
    jsr canvas_row
    lda tx
    lsr a
    lsr a
    tay
    lda tx
    and #3
    tax
    lda (cptr),y
    cpx #0
    beq :++
:   asl a
    asl a
    dex
    bne :-
:   asl a
    rol tile
    asl a
    rol tile
    rts
.endproc

; -----------------------------------------------------------------------------
; guess_drawing: turn the canvas into an MNIST-style 28x28 image and classify.
;   1. find the bounding box of the ink
;   2. scale it (keeping its shape) so the longer side becomes 20 pixels
;   3. place it in the 28x28 frame with its centre of mass in the middle
; This is the recipe the MNIST images themselves were made with.
; -----------------------------------------------------------------------------
.proc guess_drawing
    ; ---- 1. bounding box
    lda #$FF
    sta by0
    ldx #5
    lda #0
:   sta colmask,x
    dex
    bpl :-
    ldy #0
    sty py
brow:
    ldy py
    jsr canvas_row
    ldy #5
    lda #0
    sta t0
:   lda (cptr),y
    tax
    ora t0
    sta t0
    txa
    ora colmask,y
    sta colmask,y
    dey
    bpl :-
    lda t0
    beq :++
    lda py
    sta by1
    lda by0
    bpl :+
    lda py
    sta by0
:
:   inc py
    lda py
    cmp #CANVAS_N
    bne brow
    lda by0
    bpl :+
    lda #10                     ; nothing drawn
    jsr show_big
    jmp clear_bars
:   ldx #0                      ; leftmost ink column
:   stx px
    jsr colbit
    bne :+
    ldx px
    inx
    bne :-
:   lda px
    sta bx0
    ldx #CANVAS_N-1             ; rightmost
:   stx px
    jsr colbit
    bne :+
    ldx px
    dex
    bpl :-
:   lda px
    sta bx1

    ; ---- 2. scale: side = max(width, height); source edges for 20 cells
    sec
    lda bx1
    sbc bx0
    sta side
    sec
    lda by1
    sbc by0
    cmp side
    bcc :+
    sta side
:   inc side
    lda #0
    sta edge
    sta t0                      ; running remainder
    sta t1                      ; running quotient
    ldx #1
:   lda t0
    clc
    adc side
:   cmp #20
    bcc :+
    sbc #20
    inc t1
    bne :-
:   sta t0
    lda t1
    sta edge,x
    inx
    cpx #21
    bne :---

    ldx #59
    lda #0
:   sta sc,x
    dex
    bpl :-
    sta inkn
    sta inkn+1
    sta sumx
    sta sumx+1
    sta sumy
    sta sumy+1
    sta dr
    sta rowoff                  ; dr * 3
srow:
    ldx dr
    lda edge,x
    sta ya
    lda edge+1,x
    cmp ya
    bne :+
    adc #0                      ; carry is set: +1
:   sta yb
    lda #0
    sta dc
scol:
    ldx dc
    lda edge,x
    sta xa
    lda edge+1,x
    cmp xa
    bne :+
    adc #0
:   sta xb
    ; count ink in source rows ya..yb-1, columns xa..xb-1
    lda #0
    sta count
    sta dy
    lda ya
    sta py
cy_loop:
    inc dy
    lda py
    clc
    adc by0
    cmp #CANVAS_N
    bcs cy_next
    tay
    jsr canvas_row
    lda xa
    sta px
cx_loop:
    lda px
    clc
    adc bx0
    cmp #CANVAS_N
    bcs cx_next
    tax
    lsr a
    lsr a
    lsr a
    tay
    txa
    and #7
    tax
    lda bitmask,x
    and (cptr),y
    beq cx_next
    inc count
cx_next:
    inc px
    lda px
    cmp xb
    bne cx_loop
cy_next:
    inc py
    lda py
    cmp yb
    bne cy_loop
    ; ink if at least a quarter of the cell is covered
    sec
    lda xb
    sbc xa                      ; 1..3
    ldx dy
:   dex
    beq :+
    clc
    adc #3
    bne :-
:   tax
    lda count
    cmp thr_tab-1,x
    bcc snext
    ; set sc[dr][dc]; update the centre-of-mass sums
    lda dc
    lsr a
    lsr a
    lsr a
    clc
    adc rowoff
    tay
    lda dc
    and #7
    tax
    lda bitmask,x
    ora sc,y
    sta sc,y
    inc inkn
    bne :+
    inc inkn+1
:   clc
    lda sumx
    adc dc
    sta sumx
    bcc :+
    inc sumx+1
:   clc
    lda sumy
    adc dr
    sta sumy
    bcc :+
    inc sumy+1
:
snext:
    inc dc
    lda dc
    cmp #20
    beq :+
    jmp scol
:   lda rowoff
    clc
    adc #3
    sta rowoff
    inc dr
    lda dr
    cmp #20
    beq :+
    jmp srow
:
    lda inkn                    ; only specks too small to survive scaling
    ora inkn+1
    bne :+
    lda #10
    jsr show_big
    jmp clear_bars
:
    ; ---- 3. centre of mass -> offsets
    lda sumx
    ldx sumx+1
    jsr centre
    sta ox
    lda sumy
    ldx sumy+1
    jsr centre
    sta oy

    ldx #28 * 4 - 1
    lda #0
:   sta img,x
    dex
    bpl :-
    lda oy
    asl a
    asl a
    tax                         ; img offset
    ldy #0                      ; sc offset
place:
    lda sc,y
    sta t0
    lda sc+1,y
    sta t1
    lda sc+2,y
    sta t2
    lda #0
    sta t3
    lda ox
    beq :++
    sta cnt
:   lsr t0
    ror t1
    ror t2
    ror t3
    dec cnt
    bne :-
:   lda t0
    sta img,x
    lda t1
    sta img+1,x
    lda t2
    sta img+2,x
    lda t3
    sta img+3,x
    inx
    inx
    inx
    inx
    iny
    iny
    iny
    cpy #60
    bne place

    jsr infer
    lda guess
    jsr show_big
    jmp show_bars

; colbit: Z clear if column px has ink (uses colmask)
colbit:
    lda px
    lsr a
    lsr a
    lsr a
    tay
    lda px
    and #7
    tax
    lda bitmask,x
    and colmask,y
    rts

; centre: A/X = sum of coordinates.  Returns the offset that puts the mean
; at 14: floor((29*n - 2*sum) / (2*n)), clamped to 0..8.
centre:
    asl a
    sta den
    txa
    rol a
    sta den+1                   ; den = 2*sum for now
    lda #0
    sta num
    sta num+1
    ldx #29
:   clc
    lda num
    adc inkn
    sta num
    lda num+1
    adc inkn+1
    sta num+1
    dex
    bne :-
    sec
    lda num
    sbc den
    sta num
    lda num+1
    sbc den+1
    sta num+1
    bcs :+
    lda #0                      ; mean is right of centre already
    rts
:   lda inkn
    asl a
    sta den
    lda inkn+1
    rol a
    sta den+1
    ldx #0
:   sec
    lda num
    sbc den
    tay
    lda num+1
    sbc den+1
    bcc :+
    sta num+1
    sty num
    inx
    cpx #8
    bne :-
:   txa
    rts

thr_tab:                        ; (rows*cols + 3) / 4 for 1..3 rows and columns
    .byte 1, 1, 1,  1, 1, 2,  1, 2, 3
.endproc

; =============================================================================
.segment "VECTORS"
    .addr nmi, reset, irq
