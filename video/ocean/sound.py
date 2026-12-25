#!/usr/bin/env python3
"""Wind, sea and bow impacts for the film, synthesised from the renderer's bow log.
    sound.py bow.txt out.wav      (bow.txt: one bow-effort value 0..1 per frame)"""
import sys
import wave
import numpy as np

SR, FPS = 48000, 24
bow = np.loadtxt(sys.argv[1])
n = int(len(bow) / FPS * SR)
t = np.arange(n) / SR
rng = np.random.default_rng(3)
SHOTS = [9, 8, 7, 8, 9, 9, 10]
#        wind  sea  bow : how close each camera is to the action
LEVEL = [(.8, .8, .55), (.7, 1, 1), (.7, .9, 1.1), (1.1, .5, .2), (.6, .8, .25), (1.1, .8, 1.1), (.9, .7, .4)]


def noise(lo, hi, tilt=0.5):
    """Stereo noise between lo and hi Hz, falling as f^-tilt."""
    f = np.fft.rfftfreq(n, 1 / SR)
    shape = 1 / np.maximum(f, 20) ** tilt / (1 + (lo / np.maximum(f, 1)) ** 4) / (1 + (f / hi) ** 4)
    a, b = (np.fft.irfft(np.fft.rfft(rng.normal(size=n)) * shape, n) for _ in range(2))
    x = np.stack([a + .35 * b, b + .35 * a], 1)
    return x / x.std()


def slow(rate, lo, hi):
    """Smooth random level changes, `rate` per second."""
    k = int(n / SR * rate) + 4
    x = np.arange(k) / rate
    p = np.interp(t, x, rng.uniform(lo, hi, k))
    w = int(SR / rate / 2)
    c = np.cumsum(np.concatenate([np.full(w, p[0]), p, np.full(w, p[-1])]))
    return ((c[2 * w:] - c[:-2 * w]) / (2 * w))[:n, None]


edges = np.cumsum([0] + SHOTS)
lev = np.zeros((n, 3))
for k in range(3):                      # short crossfades at the cuts
    lev[:, k] = np.interp(t, np.ravel([(a + .06, b - .06) for a, b in zip(edges, edges[1:])]),
                          np.repeat([l[k] for l in LEVEL], 2))
b = np.interp(t, np.arange(len(bow)) / FPS, bow)[:, None]
rise = np.clip(np.gradient(b[:, 0]) * SR, 0, None)
thump_env = np.zeros(n)
for i in range(1, len(bow) - 1):        # a low thud where the bow lands
    d = bow[i] - bow[i - 1]
    if d > .10 and d >= bow[i + 1] - bow[i]:
        s = int(i / FPS * SR)
        m = min(n - s, SR)
        q = np.arange(m) / SR
        thump_env[s:s + m] += d * np.sin(2 * np.pi * (62 * q - 14 * q * q)) * np.exp(-q * 6) * np.minimum(q / .012, 1)

x = lev[:, :1] * (noise(90, 420, .9) * slow(.7, .25, 1) * .10 + noise(500, 1500, .8) * slow(1.1, .1, .9) * .030)
x += lev[:, 1:2] * (noise(40, 260, 1.0) * slow(.35, .4, 1) * .085 + noise(700, 5500, .55) * slow(.5, .3, 1) * .032)
x += lev[:, 2:] * (noise(250, 7500, .45) * (.012 + .16 * b ** 1.3) + noise(60, 320, .8) * b * .10 + thump_env[:, None] * .75)
fade = np.minimum(np.clip(t / .8, 0, 1), np.clip((n / SR - t) / 1.8, 0, 1))[:, None]
x = np.tanh(x * 1.5) * fade
x *= .85 / np.abs(x).max()
with wave.open(sys.argv[2], "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((x * 32767).astype("<i2").tobytes())
