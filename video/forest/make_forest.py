#!/usr/bin/env python3
"""Make a one-minute film of a misty autumn forest. Free: no account, no key, no stock footage.

    pip install numpy ziglang imageio-ffmpeg
    python make_forest.py                      # good:  full HD, 1920x1080
    python make_forest.py --quality draft      # quick look, 480x270
    python make_forest.py --quality best       # full HD, cleanest, about twice as slow
    python make_forest.py --vertical           # for Shorts / Reels

The film is saved in the folder "out". You can stop at any time (Ctrl+C) and run
the same command again: finished shots are kept.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
FPS, SR = 24, 48000
SHOTS = [11, 8, 8, 11, 8, 14]           # seconds; the same numbers are in forest.cpp (LEN)
SIZES = {"draft": (480, 270, 2), "good": (1920, 1080, 4), "best": (1920, 1080, 10)}
#         stream birds wind rush : how loud each sound is in each shot
MIX = [(1.0, .7, .5, 0), (.25, 1.0, .6, 0), (.12, .8, 1.0, 0), (.15, .45, .7, 1.0), (1.2, .6, .4, 0), (.10, .7, 1.3, 0)]


def need(module):
    try:
        return __import__(module)
    except ImportError:
        sys.exit("Please install the free tools first:\n    pip install numpy ziglang imageio-ffmpeg")


def make_sound(path):
    np = need("numpy")
    n = sum(SHOTS) * SR
    t, rng = np.arange(n) / SR, np.random.default_rng(5)

    def noise(lo, hi, tilt):
        f = np.fft.rfftfreq(n, 1 / SR)
        shape = 1 / np.maximum(f, 20) ** tilt / (1 + (lo / np.maximum(f, 1)) ** 4) / (1 + (f / hi) ** 4)
        x = np.stack([np.fft.irfft(np.fft.rfft(rng.normal(size=n)) * shape, n) for _ in range(2)], 1)
        return x / x.std()

    def slow(rate, lo, hi):
        k = int(n / SR * rate) + 3
        u = t * rate
        i = u.astype(int)
        f = u - i
        f = f * f * (3 - 2 * f)
        p = rng.uniform(lo, hi, k)
        return (p[i] * (1 - f) + p[i + 1] * f)[:, None]

    def put(track, at, sound, pan, gain):
        i = int(at * SR)
        m = min(len(sound), n - i)
        if m > 0:
            track[i:i + m] += sound[:m, None] * [gain * np.sqrt(1 - pan), gain * np.sqrt(pan)]

    # the stream: thousands of small bubbles over a soft hiss
    stream = noise(300, 2600, .7) * slow(3, .5, 1) * .035
    for _ in range(sum(SHOTS) * 95):
        f, d = np.exp(rng.normal(6.75, .5)), rng.uniform(.012, .05)
        q = np.arange(int(d * 5 * SR)) / SR
        put(stream, rng.uniform(0, n / SR), np.sin(2 * np.pi * f * (q + q * q * rng.uniform(1, 7))) * np.exp(-q / d) * np.minimum(q / .002, 1), rng.uniform(.15, .85), .028 * rng.random() ** 2)

    # birds: a few singers, each with its own phrase
    birds = np.zeros((n, 2))
    for _ in range(7):
        base, pan, gain = rng.uniform(2300, 5200), rng.uniform(.08, .92), rng.uniform(.008, .034)
        phrase = [(rng.uniform(.04, .16), rng.uniform(.8, 1.3), rng.uniform(-.25, .25), rng.uniform(0, .05), rng.uniform(.03, .12)) for _ in range(rng.integers(3, 8))]
        at = rng.uniform(0, 6)
        while at < n / SR:
            c = at
            for d, k, bend, vib, gap in phrase:
                q = np.arange(int(d * SR)) / SR
                f = base * k * (1 + bend * q / d + vib * np.sin(2 * np.pi * 38 * q))
                note = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * q / d) ** 1.4
                for echo, level in ((0, 1), (.09, .22), (.21, .12), (.37, .06)):     # the wood answers
                    put(birds, c + echo, note, pan if not echo else 1 - pan, gain * level)
                c += d + gap
            at = c + rng.uniform(1.6, 7)

    wind = noise(130, 700, .9) * slow(.35, .15, 1) * .030 + noise(1800, 7000, .3) * slow(.5, .1, 1) * .012
    rush = noise(150, 1300, .8) * slow(2, .5, 1) * .075
    edges = np.cumsum([0] + SHOTS)
    knots = np.ravel([(a + .15, b - .15) for a, b in zip(edges, edges[1:])])
    out = sum(track * np.interp(t, knots, np.repeat([m[k] for m in MIX], 2))[:, None] for k, track in enumerate((stream, birds, wind, rush)))
    out *= (np.clip(t / 1.2, 0, 1) * np.clip((n / SR - t) / 2, 0, 1))[:, None]
    out *= .8 / np.abs(out).max()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((out * 32767).astype("<i2").tobytes())


def run(cmd):
    r = subprocess.run([str(c) for c in cmd], stderr=subprocess.PIPE, text=True)
    if r.returncode:
        sys.exit(f"This step failed: {Path(str(cmd[0])).name}\n{r.stderr[-2000:]}")


def render(exe, ff, shot, size, target, light, done, total):
    w, h, spp = size
    part, log = target.with_suffix(".part.mp4"), target.with_suffix(".log")
    with open(log, "w") as err:
        film = subprocess.Popen([str(exe), str(shot), "0", str(SHOTS[shot] * FPS - 1), str(w), str(h), str(spp)],
                                stdout=subprocess.PIPE, stderr=err, env={**os.environ, "LIGHT": str(light)})
        enc = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
                                "-c:v", "libx264", "-crf", "11", "-pix_fmt", "yuv444p", str(part)], stdin=film.stdout)
        film.stdout.close()
        try:
            while film.poll() is None:
                time.sleep(2)
                times = [float(x) for x in re.findall(r"frame \d+ ([\d.]+) s", log.read_text())]
                if times:
                    left = (total - done - len(times)) * sum(times[-24:]) / len(times[-24:]) / 60
                    print(f"\rShot {shot + 1} of {len(SHOTS)}: {100 * (done + len(times)) / total:5.1f}% of the film, about {left:.0f} min left   ", end="", flush=True)
        except KeyboardInterrupt:
            film.kill()
            enc.wait()
            sys.exit("\nStopped. Run the same command again to continue.")
        if enc.wait() or film.returncode:
            sys.exit(f"\nRendering shot {shot + 1} failed. Details: {log}")
    part.replace(target)


def main():
    ap = argparse.ArgumentParser(description="Make a one-minute film of a misty autumn forest.")
    ap.add_argument("--quality", choices=SIZES, default="good")
    ap.add_argument("--vertical", action="store_true", help="9:16, for Shorts and Reels")
    ap.add_argument("--out", type=Path, default=Path("out"))
    a = ap.parse_args()
    for m in ("numpy", "ziglang"):
        need(m)
    ff = shutil.which("ffmpeg") or need("imageio_ffmpeg").get_ffmpeg_exe()
    w, h, spp = SIZES[a.quality]
    if a.vertical:
        w, h = h, w
    name = f"forest_{w}x{h}"
    work = a.out / name
    work.mkdir(parents=True, exist_ok=True)
    src, exe = HERE / "forest.cpp", (a.out / ("forest.exe" if os.name == "nt" else "forest")).resolve()
    light = (a.out / "light.bin").resolve()
    if not exe.exists() or exe.stat().st_mtime < src.stat().st_mtime:
        print("Preparing the renderer (about a minute, first time only)...", flush=True)
        light.unlink(missing_ok=True)
        for old in a.out.glob("forest_*/shot*.mp4"):     # made by an older version of forest.cpp
            old.unlink()
        run([sys.executable, "-m", "ziglang", "c++", "-O3", "-ffast-math", "-std=c++17", "-o", exe, src])
    todo = [s for s in range(len(SHOTS)) if not (work / f"shot{s}.mp4").exists()]
    total = sum(SHOTS) * FPS
    if todo and not light.exists():
        print("Growing the forest and working out the light (first time only)...", flush=True)
    for s in todo:
        done = sum(SHOTS[k] for k in range(len(SHOTS)) if (work / f"shot{k}.mp4").exists()) * FPS
        render(exe, ff, s, (w, h, spp), work / f"shot{s}.mp4", light, done, total)
    print("\nMaking the sound...", flush=True)
    make_sound(work / "sound.wav")
    (work / "list.txt").write_text("".join(f"file shot{s}.mp4\n" for s in range(len(SHOTS))))
    big = "1080:1920" if a.vertical else "1920:1080"
    film = a.out / f"{name}.mp4"
    run([ff, "-y", "-loglevel", "error", "-f", "concat", "-i", work / "list.txt", "-i", work / "sound.wav",
         "-vf", f"scale={big}:flags=lanczos:out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset", "slow", "-crf", "21",
         "-maxrate", "24M", "-bufsize", "48M", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-af", "loudnorm=I=-18:TP=-1.5",
         "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest", "-movflags", "+faststart", film])
    print(f"Done: {film.resolve()}")


if __name__ == "__main__":
    main()
