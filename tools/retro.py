"""Minimal headless libretro frontend (ctypes) used to test the ROM on several
emulator cores: scripted joypad input, RAM peek/poke, PNG screenshots."""
import ctypes as C, os, struct, zlib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
CORES = {
    "fceumm": "third_party/libretro-fceumm/fceumm_libretro.so",
    "nestopia": "third_party/nestopia/libretro/nestopia_libretro.so",
    "mesen": "third_party/mesen/Libretro/mesen_libretro.so",
}
BUTTONS = {"B": 0, "SELECT": 2, "START": 3, "UP": 4, "DOWN": 5, "LEFT": 6, "RIGHT": 7, "A": 8}

ENV_CB = C.CFUNCTYPE(C.c_bool, C.c_uint, C.c_void_p)
VIDEO_CB = C.CFUNCTYPE(None, C.c_void_p, C.c_uint, C.c_uint, C.c_size_t)
AUDIO_CB = C.CFUNCTYPE(None, C.c_int16, C.c_int16)
AUDIOB_CB = C.CFUNCTYPE(C.c_size_t, C.c_void_p, C.c_size_t)
POLL_CB = C.CFUNCTYPE(None)
STATE_CB = C.CFUNCTYPE(C.c_int16, C.c_uint, C.c_uint, C.c_uint, C.c_uint)
LOG_CB = C.CFUNCTYPE(None, C.c_int, C.c_char_p)


class GameInfo(C.Structure):
    _fields_ = [("path", C.c_char_p), ("data", C.c_void_p), ("size", C.c_size_t), ("meta", C.c_char_p)]


class Variable(C.Structure):
    _fields_ = [("key", C.c_char_p), ("value", C.c_char_p)]


class LogCallback(C.Structure):
    _fields_ = [("log", LOG_CB)]


class Emu:
    def __init__(self, core, rom, video=True):
        self.core_name = core
        self.lib = lib = C.CDLL(os.path.join(ROOT, CORES[core]))
        self.pressed = set()
        self.fmt = 0            # 0 = 0RGB1555, 1 = XRGB8888, 2 = RGB565
        self.frame = None
        self.want_video = video
        self.frames = 0
        self._dirs = C.create_string_buffer(b"/tmp")
        self._log = LogCallback(LOG_CB(lambda lvl, msg: None))
        self._cbs = [ENV_CB(self._env), VIDEO_CB(self._video), AUDIO_CB(lambda l, r: None),
                     AUDIOB_CB(lambda d, n: n), POLL_CB(lambda: None), STATE_CB(self._state)]
        lib.retro_get_memory_data.restype = C.c_void_p
        lib.retro_get_memory_size.restype = C.c_size_t
        lib.retro_load_game.restype = C.c_bool
        lib.retro_set_environment(self._cbs[0])
        lib.retro_init()
        lib.retro_set_video_refresh(self._cbs[1])
        lib.retro_set_audio_sample(self._cbs[2])
        lib.retro_set_audio_sample_batch(self._cbs[3])
        lib.retro_set_input_poll(self._cbs[4])
        lib.retro_set_input_state(self._cbs[5])
        self._rom = open(rom, "rb").read()
        self._rompath = os.path.abspath(rom).encode()
        gi = GameInfo(self._rompath, C.cast(C.c_char_p(self._rom), C.c_void_p), len(self._rom), None)
        if not lib.retro_load_game(C.byref(gi)):
            raise RuntimeError(f"{core}: retro_load_game failed")
        n = lib.retro_get_memory_size(2)
        p = lib.retro_get_memory_data(2)
        if not p or n < 0x800:
            raise RuntimeError(f"{core}: no system RAM exposed")
        self.ram = (C.c_uint8 * n).from_address(p)

    def _env(self, cmd, data):
        cmd &= 0xFFFF
        if cmd == 10:      # SET_PIXEL_FORMAT
            self.fmt = C.cast(data, C.POINTER(C.c_int))[0]
            return True
        if cmd in (9, 31, 30):   # system / save / core-assets directory
            C.cast(data, C.POINTER(C.c_char_p))[0] = C.cast(self._dirs, C.c_char_p)
            return True
        if cmd == 27:      # GET_LOG_INTERFACE
            C.memmove(data, C.byref(self._log), C.sizeof(self._log))
            return True
        if cmd == 15:      # GET_VARIABLE -> use core defaults
            C.cast(data, C.POINTER(Variable))[0].value = None
            return False
        if cmd == 17:      # GET_VARIABLE_UPDATE
            C.cast(data, C.POINTER(C.c_bool))[0] = False
            return True
        if cmd == 3:       # GET_CAN_DUPE
            C.cast(data, C.POINTER(C.c_bool))[0] = True
            return True
        return False

    def _video(self, data, w, h, pitch):
        if data and self.want_video:
            self.frame = (C.string_at(data, pitch * h), w, h, pitch)

    def _state(self, port, device, index, ident):
        return 1 if (port == 0 and device == 1 and ident in self.pressed) else 0

    def run(self, frames=1, hold=()):
        self.pressed = {BUTTONS[b] for b in hold}
        for _ in range(frames):
            self.lib.retro_run()
        self.frames += frames
        self.pressed = set()

    def press(self, button, frames=3, gap=3):
        self.run(frames, hold=[button] if isinstance(button, str) else button)
        self.run(gap)

    def rgb(self):
        raw, w, h, pitch = self.frame
        out = bytearray(w * h * 3)
        for y in range(h):
            row = raw[y * pitch:y * pitch + w * (4 if self.fmt == 1 else 2)]
            if self.fmt == 1:
                out[y * w * 3:(y + 1) * w * 3] = bytes(
                    b for i in range(0, w * 4, 4) for b in (row[i + 2], row[i + 1], row[i]))
            else:
                px = struct.unpack(f"<{w}H", row)
                if self.fmt == 2:
                    out[y * w * 3:(y + 1) * w * 3] = bytes(
                        b for p in px for b in ((p >> 11) * 255 // 31, ((p >> 5) & 63) * 255 // 63, (p & 31) * 255 // 31))
                else:
                    out[y * w * 3:(y + 1) * w * 3] = bytes(
                        b for p in px for b in (((p >> 10) & 31) * 255 // 31, ((p >> 5) & 31) * 255 // 31, (p & 31) * 255 // 31))
        return bytes(out), w, h

    def screenshot(self, path, scale=2):
        data, w, h = self.rgb()
        from PIL import Image
        im = Image.frombytes("RGB", (w, h), data)
        if scale != 1:
            im = im.resize((w * scale, h * scale), Image.NEAREST)
        im.save(path)

    def close(self):
        self.lib.retro_unload_game()
        self.lib.retro_deinit()
