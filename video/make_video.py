#!/usr/bin/env python3
"""Make a narrated video from a JSON file. No editor, no API key, no stock media.

    pip install -r requirements.txt
    python make_video.py examples/words.json                 # -> out/words.mp4
    python make_video.py examples/words.json --size 16:9     # long-form shape
    python make_video.py examples/words.json --still 5       # one PNG at 5 s
    python make_video.py examples/words.json --no-voice      # skip narration

Pictures are drawn with Pillow, the voice is Kokoro (runs offline after one
download), the music is synthesised below, and FFmpeg encodes the result.
See README.md for the JSON format.
"""
import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
CACHE = Path.home() / ".cache" / "make_video"
SIZES = {"9:16": (1080, 1920), "16:9": (1920, 1080), "1:1": (1080, 1080)}
FPS = 30
SR = 24000                      # sample rate of the voice and the whole mix
LEAD, TAIL = 0.30, 0.40         # silence before / after speech in a scene
SENTENCE_GAP = 0.18
WIPE = 0.40                     # scene change, seconds
MODEL_URL = "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main/"
VOICE_LANG = {"a": "en-us", "b": "en-gb", "e": "es", "f": "fr-fr",
              "h": "hi", "i": "it", "p": "pt-br"}
SCENE_KEYS = {"title": ["text"], "list": ["items"], "bars": ["bars"],
              "dots": ["value", "total"]}


# ---------------------------------------------------------------- input

def load_spec(path):
    try:
        spec = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        sys.exit(f"File not found: {path}")
    except json.JSONDecodeError as e:
        sys.exit(f"{path} is not valid JSON: line {e.lineno}, column {e.colno}: {e.msg}")
    if not spec.get("scenes"):
        sys.exit(f'{path} needs a non-empty "scenes" list')
    for n, s in enumerate(spec["scenes"], 1):
        kind = s.get("type")
        if kind not in SCENE_KEYS:
            sys.exit(f'Scene {n}: "type" must be one of {", ".join(SCENE_KEYS)} (got {kind!r})')
        for key in SCENE_KEYS[kind]:
            if not s.get(key):
                sys.exit(f'Scene {n} ({kind}): "{key}" is missing or empty')
        if kind == "bars" and max(b["value"] for b in s["bars"]) <= 0:
            sys.exit(f"Scene {n} (bars): at least one value must be above zero")
    return spec


# ---------------------------------------------------------------- voice

def fetch(name):
    dest = CACHE / Path(name).name
    if not dest.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {name} (first run only)...", flush=True)
        part = dest.with_suffix(".part")
        try:
            with urllib.request.urlopen(MODEL_URL + name) as r, open(part, "wb") as f:
                shutil.copyfileobj(r, f)
        except OSError as e:
            sys.exit(f"Could not download {name}: {e}\nCheck the voice name, or use --no-voice.")
        part.replace(dest)
    return dest


class Voice:
    def __init__(self, name, speed):
        if name[:1] not in VOICE_LANG:
            sys.exit(f"Voice {name!r} is not supported here; see README.md for the languages.")
        self.name, self.speed, self.engine = name, speed, None

    def say(self, text):
        key = hashlib.sha1(f"{self.name}|{self.speed}|{text}".encode()).hexdigest()[:16]
        cached = CACHE / "speech" / f"{key}.npy"
        if cached.exists():
            return np.load(cached)
        if self.engine is None:
            try:
                from kokoro_onnx import Kokoro
            except ImportError:
                sys.exit("The voice needs: pip install kokoro-onnx   (or run with --no-voice)")
            model, raw = fetch("onnx/model.onnx"), fetch(f"voices/{self.name}.bin")
            packed = CACHE / f"{self.name}.npz"
            np.savez(packed, **{self.name: np.fromfile(raw, np.float32).reshape(-1, 1, 256)})
            self.engine = Kokoro(str(model), str(packed))
        audio, _ = self.engine.create(text, voice=self.name, speed=self.speed,
                                      lang=VOICE_LANG[self.name[0]])
        audio = np.asarray(audio, np.float32).ravel()
        cached.parent.mkdir(parents=True, exist_ok=True)
        np.save(cached, audio)
        return audio


def caption_chunks(sentence):
    """Split a sentence into balanced groups of at most five words."""
    words = sentence.split()
    n = math.ceil(len(words) / 5)
    cuts = [round(i * len(words) / n) for i in range(n + 1)]
    return [" ".join(words[a:b]) for a, b in zip(cuts, cuts[1:])]


def build_timeline(spec, voice):
    """Return (scenes with start/dur, captions, speech track)."""
    t, scenes, captions, clips = 0.0, [], [], []
    for s in spec["scenes"]:
        s = dict(s, start=t)
        cur = t + LEAD
        for sentence in re.split(r"(?<=[.!?])\s+", s.get("say", "").strip()):
            if not sentence:
                continue
            if voice:
                audio = voice.say(sentence)
                length = len(audio) / SR
                clips.append((cur, audio))
            else:
                length = len(sentence.split()) / 2.6
            chunks = caption_chunks(sentence)
            total, at = sum(len(c) + 1 for c in chunks), cur
            for c in chunks:
                end = at + length * (len(c) + 1) / total
                captions.append((at, end, c))
                at = end
            cur += length + SENTENCE_GAP
        s["dur"] = max(cur - t - SENTENCE_GAP + TAIL, s.get("seconds", 0 if s.get("say") else 3))
        t += s["dur"]
        scenes.append(s)
    # The last frame holds a little so the video does not end on the last word.
    scenes[-1]["dur"] += 0.6
    speech = np.zeros(int((t + 0.6) * SR) + 1, np.float32)
    for at, audio in clips:
        i = int(at * SR)
        speech[i:i + len(audio)] += audio[:len(speech) - i]
    return scenes, captions, speech


# ---------------------------------------------------------------- music

def make_music(n):
    """A quiet plucked loop, generated here, so nobody else owns the copyright."""
    beat = 60 / 96
    out = np.zeros(n + SR * 3, np.float32)

    def pluck(at, midi, gain, decay):
        t = np.arange(int(SR * decay * 5)) / SR
        f = 440 * 2 ** ((midi - 69) / 12)
        tone = sum(np.sin(2 * np.pi * f * h * t) * np.exp(-t * h / decay) / h ** 2 for h in (1, 2, 3))
        tone *= np.minimum(t / 0.006, 1) * gain
        i = int(at * SR)
        if i < n:
            out[i:i + len(tone)] += tone[:len(out) - i]

    chords = [(45, 60, 64, 67, 72), (41, 60, 65, 69, 72), (48, 60, 64, 67, 76), (43, 59, 62, 67, 74)]
    pattern = [1, 3, 2, 4, 3, 2, 4, 3]
    for bar in range(int(n / SR / (beat * 4)) + 1):
        chord = chords[bar % 4]
        pluck(bar * beat * 4, chord[0], 0.9, 0.55)
        pluck(bar * beat * 4 + beat * 2.5, chord[0], 0.6, 0.4)
        for k, note in enumerate(pattern):
            pluck((bar * 4 + k / 2) * beat, chord[note], 0.32 if k % 2 else 0.45, 0.28)
    out = out[:n]
    return out / max(np.abs(out).max(), 1e-6)


def mix_audio(speech, music_level):
    if music_level <= 0:
        return speech
    loud = moving_average(np.abs(speech) > 0.02, SR // 3)
    duck = 1 - 0.6 * np.clip(loud * 2, 0, 1)
    music = make_music(len(speech)) * music_level * 0.35 * duck
    fade = int(SR * 0.8)
    music[-fade:] *= np.linspace(1, 0, fade)
    return speech + music


def moving_average(x, win):
    c = np.cumsum(np.concatenate([np.zeros(win), x.astype(np.float64), np.zeros(win)]))
    return ((c[win:] - c[:-win]) / win)[win // 2:win // 2 + len(x)]


def write_wav(path, audio):
    peak = max(1.0, np.abs(audio).max() / 0.98)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((audio / peak * 32767).astype("<i2").tobytes())


# ---------------------------------------------------------------- pictures

def ease(x):
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** 4


def number(x, target):
    """Format x with as many decimals as the value it is counting up to."""
    decimals = 0 if float(target).is_integer() else len(repr(float(target)).split(".")[1])
    return f"{x:,.{decimals}f}"


class Renderer:
    def __init__(self, scenes, captions, size, theme, fonts):
        self.scenes, self.captions, self.size = scenes, captions, size
        self.W, self.H = size
        self.bg, self.ink, self.accent = (ImageColor.getrgb(theme[k]) for k in ("bg", "ink", "accent"))
        self.fonts, self._font, self._mask, self._layout = fonts, {}, {}, {}
        W, H = size
        self.portrait = H > W
        if self.portrait:       # keep clear of the Shorts / Reels buttons and title
            self.box = (80, 250, W - 80, 1260)
            self.cap_y, self.cap_size, self.src_y = 1400, 60, 180
        else:
            m = int(W * 0.065)
            self.box = (m, int(H * 0.13), W - m, int(H * 0.77))
            self.cap_y, self.cap_size, self.src_y = int(H * 0.88), 48, int(H * 0.06)

    # text helpers
    def font(self, weight, size):
        key = (weight, int(size))
        if key not in self._font:
            self._font[key] = ImageFont.truetype(str(self.fonts[weight]), int(size))
        return self._font[key]

    def width(self, text, weight, size):
        return self.font(weight, size).getlength(text)

    def fit_line(self, text, weight, size, max_w):
        while size > 20 and self.width(text, weight, size) > max_w:
            size -= 2
        return size

    def layout(self, text, w, h, max_size, weight="bold"):
        """Largest size at which text wraps inside w x h. *stars* mark a highlight."""
        key = (text, w, h, max_size, weight)
        if key in self._layout:
            return self._layout[key]
        words, on = [], False
        for raw in text.split():
            on = on or raw.startswith("*")
            words.append((raw.replace("*", ""), on))
            if "*" in raw[1:]:
                on = False
        size = max_size
        while True:
            space, pad = self.width(" ", weight, size), size * 0.12
            lines, line, x = [], [], 0
            for word, hl in words:
                ww = self.width(word, weight, size)
                if line and x + ww + pad > w:
                    lines.append(line)
                    line, x = [], 0
                if hl and not (line and line[-1][3]):
                    x += pad            # room for the highlight box
                line.append((word, x, ww, hl))
                x += ww + space
            lines.append(line)
            widest = max(l[-1][1] + l[-1][2] + pad for l in lines)
            if (widest <= w and len(lines) * size * 1.12 <= h) or size <= 24:
                break
            size -= 4
        self._layout[key] = (size, lines)
        return size, lines

    def word(self, img, text, x, y, weight, size, color, p=1.0):
        """Draw text whose line box starts at y, rising into place as p goes 0 -> 1."""
        if p <= 0 or not text:
            return
        key = (text, weight, size)
        if key not in self._mask:
            f = self.font(weight, size)
            m = Image.new("L", (int(f.getlength(text)) + 12, int(size * 1.3)), 0)
            ImageDraw.Draw(m).text((4, size), text, fill=255, font=f, anchor="ls")
            self._mask[key] = m
        m = self._mask[key]
        off = int((1 - p) * m.height)
        if off:
            m = m.crop((0, 0, m.width, m.height - off))
        img.paste(color, (int(x) - 4, int(y) + off), m)

    def text_block(self, img, text, x, y, w, h, max_size, t, ink, bg, center=False, stagger=0.07):
        size, lines = self.layout(text, w, h, max_size)
        lh = size * 1.12
        if center:
            y += (h - len(lines) * lh) / 2
        d, n = ImageDraw.Draw(img), 0
        for row, line in enumerate(lines):
            top = y + row * lh
            marked = [i for i, l in enumerate(line) if l[3]]
            if marked:
                a, b = line[marked[0]], line[marked[-1]]
                x0, x1 = a[1] - size * 0.12, b[1] + b[2] + size * 0.12
                p = ease((t - (n + marked[0]) * stagger) / 0.45)
                if p > 0:
                    d.rectangle((x + x0, top + size * 0.12, x + x0 + (x1 - x0) * p, top + size * 1.25), fill=ink)
            for word, wx, _, hl in line:
                self.word(img, word, x + wx, top, "bold", size, bg if hl else ink,
                          ease((t - n * stagger) / 0.5))
                n += 1
        return y + len(lines) * lh

    # scenes: each draws itself at t seconds after it started
    def title(self, img, s, t, ink, bg):
        x0, y0, x1, y1 = self.box
        self.text_block(img, s["text"], x0, y0, x1 - x0, y1 - y0, 210 if self.portrait else 190,
                        t, ink, bg, center=True)

    def heading(self, img, s, t, ink, bg):
        x0, y0, x1, y1 = self.box
        if not s.get("text"):
            return y0
        return self.text_block(img, s["text"], x0, y0, x1 - x0, (y1 - y0) * 0.28, 120, t, ink, bg) + 50

    def list(self, img, s, t, ink, bg):
        x0, _, x1, y1 = self.box
        y = self.heading(img, s, t, ink, bg)
        items, d = s["items"], ImageDraw.Draw(img)
        rh = min((y1 - y) / len(items), 230)
        size = min(self.fit_line(i, "bold", int(rh * 0.62), x1 - x0) for i in items)
        gap = max(0.12, (s["dur"] * 0.65 - 0.5) / len(items))
        for k, item in enumerate(items):
            p = ease((t - 0.4 - k * gap) / 0.5)
            top = y + k * rh
            if p > 0:
                d.rectangle((x0, top, x0 + (x1 - x0) * p, top + 5), fill=ink)
            self.word(img, item, x0, top + (rh - size * 1.2) / 2, "bold", size, ink, p)

    def bars(self, img, s, t, ink, bg):
        x0, _, x1, y1 = self.box
        y = self.heading(img, s, t, ink, bg)
        bars, d = s["bars"], ImageDraw.Draw(img)
        top_v = max(b["value"] for b in bars)
        rh = min((y1 - y) / len(bars), 270)
        lab, val = int(min(rh * 0.24, 56)), int(rh * 0.34)
        room = max(self.width(number(b["value"], b["value"]), "bold", val) for b in bars) + 30
        for k, b in enumerate(bars):
            p = ease((t - 0.4 - k * 0.35) / 0.9)
            top = y + k * rh
            self.word(img, b["label"], x0, top, "semi", lab, ink, ease((t - 0.3 - k * 0.35) / 0.4))
            if p <= 0:
                continue
            by, bh = top + lab * 1.45, rh * 0.42
            end = x0 + (x1 - x0 - room) * b["value"] / top_v * p
            d.rectangle((x0, by, end, by + bh), fill=self.accent if b.get("accent") else ink)
            self.word(img, number(b["value"] * p, b["value"]), end + 22, by + (bh - val * 1.28) / 2, "bold", val, ink)

    def dots(self, img, s, t, ink, bg):
        x0, y0, x1, y1 = self.box
        W, first = x1 - x0, not s["_continues"]
        lit = s["_from"] + (s["value"] - s["_from"]) * ease((t - 0.25) / 1.5)
        full = f"{s['total']:,}"
        if self.portrait:
            tw, gx, gy, gw = W, x0, y0 + 500, W
        else:
            tw = W * 0.44
            gx, gy, gw = x0 + W * 0.50, y0, W * 0.50
        size = self.fit_line(full, "bold", 300, tw)
        self.word(img, number(lit, s["value"]), x0 - size * 0.04, y0 - size * 0.18, "bold", size, ink,
                  ease(t / 0.5) if first else 1)
        self.text_block(img, s.get("text", ""), x0, y0 + size * 1.0, tw,
                        (gy - y0 - size - 40) if self.portrait else 300, 84, t - 0.15, ink, bg, stagger=0.04)
        # the grid: one mark per `per_dot`, filled left to right, top to bottom
        n = math.ceil(s["total"] / s.get("per_dot", 1))
        gh = y1 - gy
        cols = max(1, round(math.sqrt(n * gw / gh)))
        while math.ceil(n / cols) * (gw / cols) > gh:
            cols += 1
        pitch = gw / cols
        r = pitch * 0.40
        on = lit / s.get("per_dot", 1)
        off = tuple(int(b + (i - b) * 0.20) for i, b in zip(ink, bg))
        ss = 2                          # draw at 2x for smooth circles
        layer = Image.new("RGB", (int(gw) * ss, int(gh) * ss), bg)
        d = ImageDraw.Draw(layer)
        shown = n * ease(t / 0.8) if first else n
        for i in range(int(shown)):
            cx, cy = (i % cols + 0.5) * pitch * ss, (i // cols + 0.5) * pitch * ss
            d.ellipse((cx - r * ss, cy - r * ss, cx + r * ss, cy + r * ss), fill=self.accent if i < on else off)
        img.paste(layer.resize((int(gw), int(gh)), Image.BOX), (int(gx), int(gy)))
        if s.get("note"):
            size = self.fit_line(s["note"], "semi", 34, gw)
            self.word(img, s["note"], gx, y1 + 8, "semi", size, ink)

    def scene(self, i, t):
        s = self.scenes[i]
        ink, bg = (self.bg, self.ink) if s.get("invert") else (self.ink, self.bg)
        img = Image.new("RGB", self.size, bg)
        getattr(self, s["type"])(img, s, t, ink, bg)
        if s.get("source"):
            size = self.fit_line(s["source"], "semi", 36, self.box[2] - self.box[0])
            self.word(img, s["source"], self.box[0], self.src_y, "semi", size, ink)
        return img, ink

    def frame(self, n):
        now = n / FPS
        i = max(k for k, s in enumerate(self.scenes) if s["start"] <= now + 1e-6)
        s = self.scenes[i]
        t = now - s["start"]
        img, ink = self.scene(i, t)
        if i and t < WIPE and not s.get("_continues"):
            old, _ = self.scene(i - 1, self.scenes[i - 1]["dur"])
            edge = int(self.H * (1 - ease(t / WIPE)))
            old.paste(img.crop((0, edge, self.W, self.H)), (0, edge))
            img = old
            if edge > self.cap_y:
                ink = self.bg if self.scenes[i - 1].get("invert") else self.ink
        for a, b, text in self.captions:
            if a <= now < b:
                size = self.fit_line(text, "semi", self.cap_size, self.W * 0.86)
                self.word(img, text, (self.W - self.width(text, "semi", size)) / 2, self.cap_y, "semi", size, ink)
        return img


def link_dots(scenes):
    """Consecutive dot scenes with the same grid carry on counting from each other."""
    for prev, s in zip([None] + scenes, scenes):
        if s["type"] == "dots":
            s["_continues"] = bool(prev and prev["type"] == "dots" and all(
                prev.get(k) == s.get(k) for k in ("total", "per_dot", "invert")))
            s["_from"] = prev["value"] if s["_continues"] else 0


_renderer = None


def _init(*args):
    global _renderer
    _renderer = Renderer(*args)


def _frame(n):
    return _renderer.frame(n).tobytes()


# ---------------------------------------------------------------- output

def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        sys.exit("FFmpeg not found. Run: pip install imageio-ffmpeg")


def main():
    ap = argparse.ArgumentParser(description="Make a narrated video from a JSON file.")
    ap.add_argument("spec", help="JSON file describing the video")
    ap.add_argument("-o", "--out", help="output file (default: out/<name>.mp4)")
    ap.add_argument("--size", choices=SIZES, help="override the shape set in the JSON")
    ap.add_argument("--voice", help="override the voice, e.g. af_heart")
    ap.add_argument("--no-voice", action="store_true", help="no narration, captions only")
    ap.add_argument("--still", type=float, metavar="SECONDS", help="save one frame as PNG and stop")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="parallel processes")
    a = ap.parse_args()

    spec = load_spec(a.spec)
    shape = a.size or spec.get("size", "9:16")
    if shape not in SIZES:
        sys.exit(f'"size" must be one of {", ".join(SIZES)}')
    size = SIZES[shape]
    theme = {"bg": "#FFC928", "ink": "#17130C", "accent": "#C8231B", **spec.get("theme", {})}
    fonts = {"bold": HERE / "fonts/InterDisplay-Black.otf", "semi": HERE / "fonts/InterDisplay-SemiBold.otf",
             **spec.get("fonts", {})}
    name = a.voice or spec.get("voice")
    voice = Voice(name, float(spec.get("speed", 1.0))) if name and not a.no_voice else None

    scenes, captions, speech = build_timeline(spec, voice)
    link_dots(scenes)
    total = sum(s["dur"] for s in scenes)
    frames = math.ceil(total * FPS)
    args = (scenes, captions, size, theme, fonts)
    out = Path(a.out) if a.out else Path("out") / f"{Path(a.spec).stem}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)

    if a.still is not None:
        png = out.with_suffix(".png")
        Renderer(*args).frame(min(max(int(a.still * FPS), 0), frames - 1)).save(png)
        print(png)
        return

    print(f"{total:.1f} s, {frames} frames, {size[0]}x{size[1]}", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "audio.wav"
        write_wav(wav, mix_audio(speech, float(spec.get("music", 0.5))))
        cmd = [find_ffmpeg(), "-y", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}", "-r", str(FPS), "-i", "-",
               "-i", str(wav),
               "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
               "-c:v", "libx264", "-preset", "medium", "-crf", "17",
               "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
               "-af", "loudnorm=I=-14:TP=-1.5:LRA=11", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
               "-t", f"{frames / FPS:.3f}", "-movflags", "+faststart", str(out)]
        enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        with mp.Pool(max(1, a.jobs), _init, args) as pool:
            try:
                for n, data in enumerate(pool.imap(_frame, range(frames), chunksize=4), 1):
                    enc.stdin.write(data)
                    if n % 60 == 0 or n == frames:
                        print(f"\r{n}/{frames} frames", end="", flush=True)
                enc.stdin.close()
            except BrokenPipeError:
                pass                    # FFmpeg already printed the reason
        if enc.wait():
            sys.exit("\nFFmpeg failed; see the message above.")
    print(f"\n{out}")


if __name__ == "__main__":
    main()
