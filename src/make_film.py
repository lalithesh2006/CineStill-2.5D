#!/usr/bin/env python3
"""
make_film.py — 45-second procedural 2.5D cinematic short from a single reference still.

Fully offline, zero AI/ML models required:
* Camera: slow dolly-in, orbital drift with parallax, close-up push, pull-back, Gaussian-smoothed keyframes.
* Environment: drifting clouds, swaying trees, fluttering leaves, floating petals at multiple depths,
  dust motes, moving volumetric god-rays, and sunset-to-lavender colour grade progression.
* Characters: wind in hair/dress/curls and gentle breathing via soft local displacement fields,
  keeping original faces, clothes, and embrace intact.
* Cinematography: depth-of-field with focus pull (his face -> her face -> foreground petals -> wide),
  bloom, vignette, film grain, fade-in from black, fade-out through deep amber.
* Sound: original 45s stereo instrumental score synthesised in NumPy (piano + ambience,
  delicate strings, cellos, warm pad, wind, distant birds, algorithmic reverb, ending on D-major).
* Output: H.264 + AAC MP4 muxed through ffmpeg.

Usage:
    pip install numpy opencv-python-headless imageio-ffmpeg
    python make_film.py --image Sunset_Embrace_on_the_Rooftop.png --out film.mp4
    python make_film.py --image Sunset_Embrace_on_the_Rooftop.png --preview
    python make_film.py --audio-only
"""

import argparse
import math
import os
import shutil
import subprocess
import sys
import wave
import cv2
import numpy as np

DURATION = 45.0
SR = 44100

# Normalised (0-1) positions measured on the reference image
SUN = (0.19, 0.44)
FACE_MAN = (0.575, 0.355)
FACE_WOMAN = (0.695, 0.385)


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def box(u, v, x0, x1, y0, y1, soft=0.03):
    a = smoothstep((u - x0) / soft) * (1.0 - smoothstep((u - x1) / soft))
    b = smoothstep((v - y0) / soft) * (1.0 - smoothstep((v - y1) / soft))
    return a * b


def blob(u, v, cx, cy, rx, ry):
    return np.exp(-(((u - cx) / rx) ** 2 + ((v - cy) / ry) ** 2))


def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        sys.exit("ffmpeg not found. Install it or run: pip install imageio-ffmpeg")


# (time s, zoom, centre x, centre y, rotation deg)
CAM_KEYS = [
    (0.0, 1.00, 0.50, 0.50, 0.0),    # establishing
    (8.0, 1.08, 0.52, 0.49, 0.0),    # slow dolly-in
    (16.0, 1.14, 0.46, 0.48, -1.2),  # orbital drift left
    (24.0, 1.85, 0.63, 0.40, 0.4),   # close-up on the faces
    (32.0, 1.50, 0.60, 0.42, 0.9),   # drift right, sun touches horizon
    (40.0, 1.12, 0.52, 0.48, 0.3),   # pull back
    (45.0, 1.00, 0.50, 0.50, 0.0),   # held wide
]


def build_camera(fps, n):
    t = np.arange(n) / fps
    keys = np.array(CAM_KEYS)
    raw = np.stack([np.interp(t, keys[:, 0], keys[:, k]) for k in range(1, 5)], axis=1)
    sigma = 1.3 * fps  # Gaussian smoothing => no stop-and-go at keyframes
    rad = int(4 * sigma)
    x = np.arange(-rad, rad + 1)
    g = np.exp(-x ** 2 / (2 * sigma ** 2))
    g /= g.sum()
    pad = np.pad(raw, ((rad, rad), (0, 0)), mode="edge")
    sm = np.stack([np.convolve(pad[:, k], g, mode="valid") for k in range(4)], axis=1)
    sm[:, 0] = np.maximum(sm[:, 0], 1.0 + 0.02 * np.abs(sm[:, 3]))
    half = 0.5 / sm[:, 0]
    sm[:, 1] = np.clip(sm[:, 1], half, 1.0 - half)
    sm[:, 2] = np.clip(sm[:, 2], half, 1.0 - half)
    return sm


def forward(u, v, cam, W, H):
    z, cx, cy, rot = cam
    th = math.radians(rot)
    c, s = math.cos(th), math.sin(th)
    du, dv = (u - cx) * W, (v - cy) * H
    return z * (c * du - s * dv) + W / 2, z * (s * du + c * dv) + H / 2


def displacement(u, v, t, par):
    """Return (du, dv) sampling offsets in normalised source coordinates."""
    tw = 2 * np.pi * t
    du = np.zeros_like(u)
    dv = np.zeros_like(u)

    # clouds drift slowly + gentle billow
    sky = 1.0 - smoothstep((v - 0.395) / 0.04)
    du += -0.035 * (t / DURATION) * sky
    du += 0.0012 * np.sin(tw * 0.07 + 9 * u + 5 * v) * sky

    # trees sway, leaves flutter independently
    trees = np.maximum(
        box(u, v, 0.0, 0.40, 0.465, 0.625),
        box(u, v, 0.72, 1.0, 0.48, 0.63),
    )
    crown = np.clip((v - 0.46) / 0.1, 0, 1)
    du += trees * (
        0.0028 * (1 - 0.6 * crown) * np.sin(tw * 0.33 + 7 * u)
        + 0.0009 * np.sin(tw * 1.7 + 45 * u + 60 * v)
    )
    dv += trees * 0.0007 * np.sin(tw * 0.9 + 30 * u + 20 * v)

    # her long hair
    hair = blob(u, v, 0.855, 0.50, 0.055, 0.075)
    du += hair * 0.0045 * np.sin(tw * 0.5 - 9 * v + 2 * u)
    dv += hair * 0.0020 * np.sin(tw * 0.62 + 6 * v)

    # her dress / trailing fabric and sleeve
    fab = np.maximum(
        blob(u, v, 0.27, 0.68, 0.17, 0.09),
        blob(u, v, 0.35, 0.78, 0.16, 0.10),
    )
    ph = tw * 0.55 - 11 * u + 5 * v
    du += fab * 0.0032 * np.sin(ph)
    dv += fab * 0.0022 * np.cos(ph * 0.8 + 1)

    slv = blob(u, v, 0.70, 0.43, 0.09, 0.05)
    du += slv * 0.0016 * np.sin(tw * 0.6 + 4 * u)
    dv += slv * 0.0012 * np.sin(tw * 0.5 + 3)

    # his curls and shirt hem
    curls = blob(u, v, 0.57, 0.325, 0.065, 0.045)
    du += curls * 0.0016 * np.sin(tw * 0.45 + 25 * u + 12 * v)
    dv += curls * 0.0010 * np.sin(tw * 0.7 + 18 * u)

    hem = blob(u, v, 0.50, 0.80, 0.20, 0.045)
    du += hem * 0.0014 * np.sin(tw * 0.4 - 8 * u)

    # breathing
    chest = blob(u, v, 0.62, 0.50, 0.22, 0.12)
    dv += chest * 0.0014 * np.sin(tw * 0.22)

    # parallax: sky far, skyline/wall mid, couple near
    couple = np.clip(
        1.4 * np.maximum.reduce([
            blob(u, v, 0.57, 0.78, 0.22, 0.28),
            blob(u, v, 0.52, 0.60, 0.36, 0.14),
            blob(u, v, 0.58, 0.36, 0.12, 0.12),
        ]),
        0,
        1,
    )
    depth = np.clip(
        0.30 * smoothstep((v - 0.43) / 0.03)
        + 0.25 * smoothstep((v - 0.62) / 0.03)
        + 0.45 * couple,
        0,
        1,
    )
    du += par * (depth - 0.5)
    return du.astype(np.float32), dv.astype(np.float32)


class Rays:
    """Volumetric god-rays radiating from the sun, plus a soft halo."""

    def __init__(self, W, H, seed=3):
        rng = np.random.default_rng(seed)
        self.n = 720
        noise = rng.random(self.n).astype(np.float32)
        k = np.exp(-np.linspace(-3, 3, 25) ** 2 / 2)
        k /= k.sum()
        sm = np.convolve(np.r_[noise[-12:], noise, noise[:12]], k, "valid")
        sm = (sm - sm.min()) / (sm.max() - sm.min())
        self.lut = (sm ** 2.2).astype(np.float32)
        self.W, self.H = W, H
        lw, lh = W // 4, H // 4
        self.xs = (np.arange(lw) * 4 + 2).astype(np.float32)[None, :]
        self.ys = (np.arange(lh) * 4 + 2).astype(np.float32)[:, None]

    def render(self, sx, sy, t, strength):
        dx, dy = self.xs - sx, self.ys - sy
        ang = np.arctan2(dy, dx)
        shift = int(t * 2.5)
        idx = (((ang + np.pi) / (2 * np.pi) * self.n).astype(np.int32) + shift) % self.n
        dist = np.sqrt(dx * dx + dy * dy) / self.H
        ray = self.lut[idx] * np.exp(-dist * 1.6) * strength
        ray += np.exp(-dist * 5.5) * 0.22 * strength / 0.3  # halo
        return cv2.resize(ray.astype(np.float32), (self.W, self.H), interpolation=cv2.INTER_LINEAR)


class Dust:
    """Floating golden dust motes with gentle twinkle."""

    def __init__(self, W, H, n=110, seed=11):
        rng = np.random.default_rng(seed)
        self.W, self.H, self.sc = W, H, W / 1080.0
        self.x0, self.y0 = rng.random(n), rng.random(n)
        self.vx = rng.uniform(-0.004, 0.012, n)
        self.vy = rng.uniform(-0.006, 0.002, n)
        self.z = rng.random(n)
        self.f = rng.uniform(0.2, 0.7, n)
        self.ph = rng.uniform(0, 2 * math.pi, n)

    def render(self, t):
        layer = np.zeros((self.H, self.W), np.uint8)
        for i in range(len(self.x0)):
            x = (self.x0[i] + self.vx[i] * t + 0.01 * math.sin(0.4 * t + self.ph[i])) % 1.0
            y = (self.y0[i] + self.vy[i] * t) % 1.0
            tw = 0.5 + 0.5 * math.sin(2 * math.pi * self.f[i] * t + self.ph[i])
            b = int(np.clip((70 + 160 * tw) * (0.4 + 0.6 * self.z[i]), 0, 255))
            r = max(1, int((0.8 + 2.2 * self.z[i] ** 2) * self.sc))
            cv2.circle(layer, (int(x * self.W), int(y * self.H)), r, b, -1)
        layer = cv2.GaussianBlur(layer, (0, 0), 1.0 * self.sc + 0.3)
        return layer.astype(np.float32) / 255.0


class Petals:
    """Floating petals at near/far depth planes with independent defocus."""

    def __init__(self, W, H, n=22, seed=7):
        rng = np.random.default_rng(seed)
        self.W, self.H, self.sc = W, H, W / 1080.0
        self.p = []
        for i in range(n):
            z = rng.random() ** 1.3
            self.p.append(dict(
                ts=1.0 + i * 1.9 + rng.uniform(-0.4, 0.4),
                y0=rng.uniform(0.05, 0.72),
                vx=0.045 + 0.05 * z + rng.uniform(0, 0.015),
                vy=0.012 + 0.015 * z,
                amp=rng.uniform(0.015, 0.05),
                fr=rng.uniform(0.25, 0.5),
                ph=rng.uniform(0, 2 * math.pi),
                z=z,
                size=(7 + 24 * z) * self.sc,
                spin0=rng.uniform(0, 2 * math.pi),
                spinv=rng.uniform(-1.2, 1.2),
                flut=rng.uniform(0.6, 1.4),
                tint=rng.random(),
            ))
        self.light = np.array([170, 150, 250], np.float32)
        self.rose = np.array([120, 110, 225], np.float32)

    def composite(self, frame, t, near_sigma):
        W, H = self.W, self.H
        layers = {
            k: (np.zeros((H, W, 3), np.uint8), np.zeros((H, W), np.uint8))
            for k in ("far", "near")
        }
        used = {"near": False, "far": False}
        for p in self.p:
            dt = t - p["ts"]
            if dt < 0:
                continue
            x = -0.08 + p["vx"] * dt
            if x > 1.12:
                continue
            y = p["y0"] + p["vy"] * dt + p["amp"] * math.sin(2 * math.pi * p["fr"] * dt + p["ph"])
            cx, cy = int(x * W), int(y * H)
            flip = abs(math.cos(math.pi * p["flut"] * dt + p["ph"]))
            ax = max(2, int(p["size"]))
            ay = max(1, int(p["size"] * (0.30 + 0.70 * flip) * 0.6))
            ang = math.degrees(p["spin0"] + p["spinv"] * dt) + 25 * math.sin(2 * math.pi * p["fr"] * dt)
            alpha = 0.55 + 0.35 * p["z"]
            col = self.light * (1 - p["tint"]) + self.rose * p["tint"]
            key = "near" if p["z"] > 0.62 else "far"
            cl, ml = layers[key]
            used[key] = True
            cv2.ellipse(cl, (cx, cy), (ax, ay), ang, 0, 360, tuple(float(c * alpha) for c in col), -1)
            cv2.ellipse(ml, (cx, cy), (ax, ay), ang, 0, 360, int(255 * alpha), -1)
            hi = tuple(float(min(255, c * 1.12) * alpha) for c in col)
            cv2.ellipse(cl, (cx, cy), (max(1, ax // 2), max(1, ay // 2)), ang, 0, 360, hi, -1)

        for key, sig in (("far", 0.8 * self.sc), ("near", near_sigma)):
            if not used[key]:
                continue
            cl, ml = layers[key]
            cl = cv2.GaussianBlur(cl, (0, 0), sig)
            ml = cv2.GaussianBlur(ml, (0, 0), sig)
            a = (ml.astype(np.float32) / 255.0)[..., None]
            frame = frame * (1 - a) + cl.astype(np.float32) / 255.0
        return frame


def depth_of_field(frame, fx, fy, rx, ry, sigma, focus_strength, W, H):
    if sigma < 0.4:
        return frame
    small = cv2.resize(frame, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(small, (0, 0), sigma * 0.5)
    blur = cv2.resize(blur, (W, H), interpolation=cv2.INTER_LINEAR)
    lw, lh = W // 4, H // 4
    xs = (np.arange(lw) * 4 + 2)[None, :].astype(np.float32)
    ys = (np.arange(lh) * 4 + 2)[:, None].astype(np.float32)
    d2 = ((xs - fx) / rx) ** 2 + ((ys - fy) / ry) ** 2
    m = np.exp(-(d2 ** 1.5)) * focus_strength
    m = cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
    return blur + (frame - blur) * m


def key_interp(t, keys):
    ks = np.array(keys)
    return float(np.interp(t, ks[:, 0], ks[:, 1]))


def render_video(args, silent_path):
    src = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if src is None:
        sys.exit(f"Cannot read image: {args.image}")
    W, H = args.width, args.height
    fps = args.fps
    n = int(round(DURATION * fps))
    sc = W / 1080.0

    bs = 1.35
    Wb, Hb = int(W * bs), int(H * bs)
    base = cv2.resize(src, (Wb, Hb), interpolation=cv2.INTER_LANCZOS4)

    cam = build_camera(fps, n)
    rays, dust, petals = Rays(W, H), Dust(W, H), Petals(W, H)

    lw, lh = W // 4, H // 4
    xs_l = (np.arange(lw) * 4 + 2 - W / 2).astype(np.float32)[None, :]
    ys_l = (np.arange(lh) * 4 + 2 - H / 2).astype(np.float32)[:, None]
    dxg = (np.arange(W) - W / 2).astype(np.float32)[None, :]
    dyg = (np.arange(H) - H / 2).astype(np.float32)[:, None]

    yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    top_grad = (1 - yy) ** 1.6

    X = (np.arange(W, dtype=np.float32) - W / 2) / (W / 2)
    Y = (np.arange(H, dtype=np.float32) - H / 2) / (H / 2)
    vig = 1.0 - 0.38 * (np.sqrt(X[None, :] ** 2 + Y[:, None] ** 2) / 1.414) ** 2.2
    vig = vig[..., None].astype(np.float32)

    rng = np.random.default_rng(5)
    grain = [(rng.standard_normal((H, W)).astype(np.float32) * 0.016)[..., None] for _ in range(6)]

    lavender = np.array([0.75, 0.55, 0.62], np.float32)
    amber_end = np.array([0.03, 0.12, 0.22], np.float32)
    ray_col = np.array([0.30, 0.62, 1.00], np.float32)
    dust_col = np.array([0.55, 0.80, 1.00], np.float32)

    blur_keys = [(0, 0), (12, 0), (17, 0.9), (30, 1.0), (36, 0.45), (41, 0), (45, 0)]

    cmd = [
        find_ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo",
        "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast" if args.preview else "slow",
        "-crf", "23" if args.preview else "18",
        "-pix_fmt", "yuv420p", silent_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    for i in range(n):
        t = i / fps
        s = t / DURATION
        z, cx, cy, rot = cam[i]
        th = math.radians(rot)
        c, sn = math.cos(th), math.sin(th)

        # displacement at 1/4 resolution, upsampled
        u_l = cx + (c * xs_l + sn * ys_l) / z / W
        v_l = cy + (-sn * xs_l + c * ys_l) / z / H
        par = 0.06 * (cx - 0.5) + 0.003 * rot
        du_l, dv_l = displacement(u_l, v_l, t, par)
        du = cv2.resize(du_l, (W, H), interpolation=cv2.INTER_CUBIC)
        dv = cv2.resize(dv_l, (W, H), interpolation=cv2.INTER_CUBIC)

        map_x = ((cx + (c * dxg + sn * dyg) / z / W) + du) * Wb - 0.5
        map_y = ((cy + (-sn * dxg + c * dyg) / z / H) + dv) * Hb - 0.5
        frame = cv2.remap(
            base, map_x.astype(np.float32), map_y.astype(np.float32),
            cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101,
        )
        f = frame.astype(np.float32) * (1.0 / 255.0)

        # focus pull: his face -> her face -> foreground petals -> wide
        w = float(smoothstep((t - 19) / 3))
        fu = FACE_MAN[0] * (1 - w) + FACE_WOMAN[0] * w
        fv = FACE_MAN[1] * (1 - w) + FACE_WOMAN[1] * w
        back = float(smoothstep((t - 31) / 4))
        fu = fu * (1 - back) + 0.63 * back
        fv = fv * (1 - back) + 0.37 * back
        fx, fy = forward(fu, fv, (z, cx, cy, rot), W, H)
        rack = math.exp(-((t - 27.5) / 1.3) ** 2)
        sigma = key_interp(t, blur_keys) * 8 * sc * (1 + 0.2 * rack)
        f = depth_of_field(f, fx, fy, 0.17 * W * z, 0.14 * H * z, sigma, 1.0 - 0.55 * rack, W, H)

        # sunset grade: warmer, a touch dimmer, lavender sky deepening
        gain = np.array([1.0 - 0.10 * s, 1.0 - 0.05 * s, 1.0 + 0.03 * s], np.float32)
        f = f * gain
        a = top_grad * (0.12 * s)
        f = f * (1 - a) + lavender * a

        # god-rays and sun halo
        sx, sy = forward(SUN[0], SUN[1], (z, cx, cy, rot), W, H)
        strength = 0.26 + 0.10 * math.sin(2 * math.pi * t / 11.0) + 0.10 * math.exp(-((t - 31) / 5) ** 2)
        f += rays.render(sx, sy, t, strength)[..., None] * ray_col * 0.55

        # petals (own defocus, rack-focus reveals them), dust
        near_sigma = (4.0 * (1 - rack) + 0.7 * rack) * sc
        f = petals.composite(f, t, max(near_sigma, 0.3))
        f += dust.render(t)[..., None] * dust_col * 0.45

        # bloom, vignette, grain
        bright = np.clip(f - 0.72, 0, None)
        sm = cv2.GaussianBlur(cv2.resize(bright, None, fx=0.25, fy=0.25), (0, 0), 7 * sc + 1)
        f += cv2.resize(sm, (W, H)) * 0.9
        f *= vig
        f += grain[i % 6] * (0.6 + 0.4 * (1 - vig))

        # fade in from black, fade out through deep amber
        k = float(smoothstep((t - 42.5) / 2.5))
        f = f * (1 - k) + amber_end * k
        f *= float(smoothstep(t / 1.5))

        out = np.clip(f * 255.0, 0, 255).astype(np.uint8)
        proc.stdin.write(out.tobytes())
        if i % 48 == 0:
            print(f"  frame {i}/{n} ({t:5.1f}s)", flush=True)

    proc.stdin.close()
    proc.wait()


# --- Procedural Stereo Score Synthesis ---

def midi(m):
    return 440.0 * 2 ** ((m - 69) / 12.0)


def piano_note(freq, dur, vel):
    n = int(dur * SR)
    t = np.arange(n) / SR
    sig = np.zeros(n)
    for k in range(1, 9):
        f = freq * k * math.sqrt(1 + 0.0004 * k * k)
        if f > SR / 2.2:
            break
        dec = (1.0 + 0.9 * k + 3.0 * freq / 880.0) * 0.55
        sig += (1 / k ** 1.15) * np.sin(2 * np.pi * f * t + 0.3 * k) * np.exp(-t * dec)
    sig *= 1 - np.exp(-t / 0.004)
    rel = int(0.06 * SR)
    sig[-rel:] *= np.linspace(1, 0, rel)
    return sig * vel * 0.30


def string_voice(freq, dur, att, rel):
    n = int(dur * SR)
    t = np.arange(n) / SR
    sig = np.zeros(n)
    for det, phi in ((-0.0035, 0.0), (0.0, 1.3), (0.0035, 2.1)):
        vib = 1 + 0.004 * np.sin(2 * np.pi * 5.2 * t) * smoothstep(t / 0.8)
        phase = 2 * np.pi * np.cumsum(freq * (1 + det) * vib) / SR + phi
        for k in range(1, 8):
            if freq * k < SR / 2.2:
                sig += np.sin(k * phase) / k ** 1.3
    env = smoothstep(t / att) * (1 - smoothstep((t - (dur - rel)) / rel))
    return sig * env / 3.0


def pad_voice(freq, dur, att, rel):
    n = int(dur * SR)
    t = np.arange(n) / SR
    sig = np.sin(2 * np.pi * freq * t) + 0.35 * np.sin(4 * np.pi * freq * t)
    env = smoothstep(t / att) * (1 - smoothstep((t - (dur - rel)) / rel))
    return sig * env


def put(buf, sig, start_s, gain=1.0, pan=0.0):
    s0 = int(start_s * SR)
    if s0 >= buf.shape[0]:
        return
    e = min(buf.shape[0], s0 + len(sig))
    seg = sig[:e - s0] * gain
    ang = (pan + 1) * math.pi / 4
    buf[s0:e, 0] += seg * math.cos(ang)
    buf[s0:e, 1] += seg * math.sin(ang)


def reverb(x, wet=0.35, rt=2.6, seed=21):
    rng = np.random.default_rng(seed)
    n = int(rt * SR)
    t = np.arange(n) / SR
    L = x.shape[0] + n - 1
    N = 1 << (L - 1).bit_length()
    out = np.zeros_like(x)
    for ch in range(2):
        ir = rng.standard_normal(n) * np.exp(-t * 6.9 / rt)
        ir = np.convolve(ir, np.ones(8) / 8, "same")
        ir *= np.exp(-t * 0.4)
        ir /= np.sqrt(np.sum(ir ** 2))
        conv = np.fft.irfft(np.fft.rfft(x[:, ch], N) * np.fft.rfft(ir, N), N)[:x.shape[0]]
        out[:, ch] = conv
    return x * (1 - wet * 0.5) + out * wet


def make_score(path):
    N = int(DURATION * SR)
    dry = np.zeros((N, 2))
    rng = np.random.default_rng(42)

    # (start, chord MIDI notes, bass, melody [(offset, midi)])
    D = [50, 54, 57, 61]
    Bm = [47, 50, 54, 57]
    G = [43, 47, 50, 54]
    A = [45, 52, 57, 59, 61]
    prog = [
        (0, D, 38, [(0.0, 78), (2.5, 81)]),
        (5, Bm, 35, [(0.0, 81), (2.5, 78)]),
        (10, G, 31, [(0.0, 79), (2.5, 83)]),
        (15, A, 33, [(0.0, 76), (2.5, 73)]),
        (20, D, 38, [(0.0, 78), (2.5, 81)]),
        (25, Bm, 35, [(0.0, 81), (2.5, 78)]),
        (30, G, 31, [(0.0, 79), (2.5, 83)]),
        (35, A, 33, [(0.0, 76), (2.5, 73)]),
        (40, [50, 57, 62, 66, 69, 64], 38, [(0.0, 78), (2.5, 74)]),
    ]
    pattern = [0, 1, 2, 3, 2, 1, 2, 3, 2, 1]
    string_level = {15: 0.35, 20: 0.5, 25: 0.65, 30: 0.8, 35: 0.9, 40: 0.7}

    for ts, chord, bass, mel in prog:
        final = ts == 40
        # piano: bass + gentle arpeggio
        put(dry, piano_note(midi(bass), 5.5, 0.9), ts, 1.0, -0.15)
        for j, idx in enumerate(pattern):
            note = chord[idx % len(chord)] + (12 if idx >= 2 else 0)
            put(dry, piano_note(midi(note), 3.0, 0.55 + 0.1 * (j % 2)), ts + 0.5 * j, 0.9, -0.1 + 0.2 * (j % 2))
        if ts >= 10 or final:
            for off, m in mel:
                put(dry, piano_note(midi(m), 4.0 if not final else 5.0, 0.75), ts + off, 0.95, 0.15)
        if final:  # rolled final D-major chord
            for j, m in enumerate(chord):
                put(dry, piano_note(midi(m + 12), 5.0, 0.6), ts + 0.1 * j, 0.85, -0.2 + 0.08 * j)

        # strings: delicate at 15 s, fuller after
        if ts in string_level:
            lvl = string_level[ts]
            dur = 5.0 + 1.5
            for j, m in enumerate(chord[1:4] if len(chord) > 3 else chord):
                put(dry, string_voice(midi(m + 12), dur, 1.5, 1.5), ts, 0.12 * lvl, -0.3 + 0.3 * j)
            if ts >= 25:  # cellos
                put(dry, string_voice(midi(bass + 12), dur, 1.5, 1.5), ts, 0.16 * lvl, -0.25)
                put(dry, string_voice(midi(bass + 19), dur, 1.5, 1.5), ts, 0.12 * lvl, 0.25)
            if ts >= 30:  # warm pad / orchestral bed
                put(dry, pad_voice(midi(bass + 24), dur, 2.0, 1.5), ts, 0.10 * lvl, -0.1)
                put(dry, pad_voice(midi(chord[0] + 12), dur, 2.0, 1.5), ts, 0.08 * lvl, 0.1)

    # evening ambience: soft wind (lowpassed noise) and distant birds early on
    spec = np.fft.rfft(rng.standard_normal(N))
    freqs = np.fft.rfftfreq(N, 1 / SR)
    wind = np.fft.irfft(spec / (1 + (freqs / 380.0) ** 2), N)
    wind /= np.max(np.abs(wind))
    tt = np.arange(N) / SR
    wenv = (0.55 + 0.45 * np.sin(2 * np.pi * tt / 9.9)) * (0.06 * (1 - 0.5 * tt / DURATION))
    dry[:, 0] += wind * wenv
    dry[:, 1] += np.roll(wind, 4000) * wenv

    for tb in (2.5, 4.1, 6.8, 9.7, 12.2):
        for k in range(3):
            n_b = int(0.14 * SR)
            x = np.arange(n_b) / SR
            f = 4200 - 1200 * x / 0.14
            chirp = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * x / 0.14) ** 2
            put(dry, chirp, tb + 0.18 * k, 0.025, rng.uniform(-0.8, 0.8))

    mix = reverb(dry)
    mix = np.tanh(1.1 * mix)
    mix *= 0.89 / np.max(np.abs(mix))
    mix *= smoothstep(tt / 0.8)[:, None]
    mix *= (1 - smoothstep((tt - 43.0) / 2.0))[:, None]

    pcm = (np.clip(mix, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())


def main():
    ap = argparse.ArgumentParser(description="Procedural 2.5D cinematic short from a single still image.")
    ap.add_argument("--image", default="Sunset_Embrace_on_the_Rooftop.png", help="Path to reference still image")
    ap.add_argument("--out", default="film.mp4", help="Output MP4 file path")
    ap.add_argument("--width", type=int, default=1080, help="Output width in pixels")
    ap.add_argument("--height", type=int, default=1920, help="Output height in pixels")
    ap.add_argument("--fps", type=int, default=24, help="Frames per second")
    ap.add_argument("--preview", action="store_true", help="Fast 360x640 @ 12fps draft render")
    ap.add_argument("--audio-only", action="store_true", help="Synthesise only the WAV score")

    args, _ = ap.parse_known_args()

    if args.preview:
        args.width, args.height, args.fps = 360, 640, 12
    args.width -= args.width % 2
    args.height -= args.height % 2

    wav = os.path.splitext(args.out)[0] + "_score.wav"
    print("Composing score ...")
    make_score(wav)
    if args.audio_only:
        print("Wrote", wav)
        return

    silent = os.path.splitext(args.out)[0] + "_silent.mp4"
    print("Rendering frames ...")
    render_video(args, silent)
    print("Muxing ...")
    subprocess.run(
        [
            find_ffmpeg(), "-y", "-loglevel", "error",
            "-i", silent, "-i", wav,
            "-c:v", "copy", "-c:a", "aac", "-b:a", "256k",
            "-shortest", "-movflags", "+faststart", args.out,
        ],
        check=True,
    )
    os.remove(silent)
    print("Done:", args.out)


if __name__ == "__main__":
    main()
