#!/usr/bin/env python3
"""
Cinema-grade 48 kHz 16-bit stereo SFX synthesizer for VanishCam v4.0:
  - thanos_snap.wav        : Hyper-crisp finger snap + metallic Gauntlet harmonic shimmer + deep 42Hz sub-drop
  - thanos_dust.wav        : Granular dry-ash crackling + stereo wind erosion whoosh (left -> right pan)
  - thanos_reassemble.wav  : Reverse vacuum ash-inhale sweep + emerald/gold chime + tactile solid lock thump
  - strange_open.wav       : Blazing magnesium spark ignition + resonant low-end Sling-Ring fire whoosh
  - strange_close.wav      : Reverse swirling flame suction + sharp whip-crack closure
  - strange_spark.wav      : Short crisp crackling spark burst when drawing portal in air
"""
import math
import os
import wave
import numpy as np

SFX_DIR = str(__import__("pathlib").Path(__file__).resolve().parent / "sfx")
os.makedirs(SFX_DIR, exist_ok=True)
SR = 48000


def save_wav(name: str, stereo: np.ndarray):
    """Save float32 (-1..1) (N, 2) stereo array as clean 48 kHz 16-bit PCM WAV with soft limiter."""
    stereo = np.tanh(stereo * 1.15) * 0.90
    pcm = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)
    path = os.path.join(SFX_DIR, name)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    print(f"[SFX] Built {path} ({len(stereo)/SR:.2f}s)")


def lowpass_1pole(x: np.ndarray, cutoff_hz: np.ndarray) -> np.ndarray:
    """Fast time-varying 1-pole resonant-free lowpass filter."""
    y = np.zeros_like(x)
    dt = 1.0 / SR
    rc = 1.0 / (2.0 * np.pi * np.maximum(cutoff_hz, 20.0))
    alpha = dt / (rc + dt)
    acc = 0.0
    for i in range(len(x)):
        acc += alpha[i] * (x[i] - acc)
        y[i] = acc
    return y


def make_thanos_snap():
    dur = 1.55
    n = int(SR * dur)
    t = np.linspace(0.0, dur, n, dtype=np.float64)
    rng = np.random.default_rng(101)

    # 1. Hyper-crisp dry finger snap transient (0.00..0.06s): bandpass noise burst + 2.1kHz skin slap click
    snap_env = np.exp(-t / 0.0075) * (t < 0.08)
    raw_click = rng.standard_normal(n)
    click_lp = lowpass_1pole(raw_click, np.full(n, 3800.0))
    click_hp = click_lp - lowpass_1pole(raw_click, np.full(n, 1100.0))
    snap = click_hp * snap_env * 2.4 + np.sin(2 * np.pi * 1650.0 * t) * np.exp(-t / 0.005) * 0.55

    # 2. Metallic Infinity Gauntlet resonant harmonic ring (subtle cinema weight!)
    ring = (
        np.sin(2 * np.pi * 528.0 * t) * 0.20
        + np.sin(2 * np.pi * 792.0 * t) * 0.14
        + np.sin(2 * np.pi * 1318.0 * t) * 0.09
    ) * np.exp(-t / 0.55) * (1.0 - np.exp(-t / 0.008))

    # 3. Massive cinematic sub-bass drop (110 Hz -> 36 Hz)
    f_sub = 36.0 + 78.0 * np.exp(-t / 0.16)
    ph_sub = 2.0 * np.pi * np.cumsum(f_sub) / SR
    sub = np.sin(ph_sub) * np.exp(-t / 0.72) * (1.0 - np.exp(-t / 0.012)) * 0.92

    # Wide stereo shimmer
    L = snap * 0.95 + ring * 0.85 + sub + np.sin(2 * np.pi * 531.0 * t) * np.exp(-t / 0.5) * 0.08
    R = snap * 0.95 + ring * 0.85 + sub + np.sin(2 * np.pi * 525.0 * t) * np.exp(-t / 0.5) * 0.08
    save_wav("thanos_snap.wav", np.stack([L, R], axis=1))


def make_thanos_dust():
    dur = 2.10
    n = int(SR * dur)
    t = np.linspace(0.0, dur, n, dtype=np.float64)
    rng = np.random.default_rng(202)

    # 1. Sweeping airy wind bed panning smoothly left -> right as ash blows away!
    env = np.sin(np.clip(t / dur, 0.0, 1.0) * np.pi) ** 0.75 * np.exp(-np.maximum(0.0, t - 0.6) / 1.1)
    wn_l = rng.standard_normal(n)
    wn_r = rng.standard_normal(n)
    fc = 420.0 + 1850.0 * np.sin(np.clip(t / dur, 0.0, 1.0) * np.pi) ** 1.2
    wind_l = (lowpass_1pole(wn_l, fc) - lowpass_1pole(wn_l, np.full(n, 160.0))) * env * 1.15
    wind_r = (lowpass_1pole(wn_r, fc * 1.08) - lowpass_1pole(wn_r, np.full(n, 160.0))) * env * 1.15

    # 2. Granular dry-ash crackles & fine sand grains detaching!
    grains_l = np.zeros(n)
    grains_r = np.zeros(n)
    for _ in range(380):
        pos = int(rng.uniform(0.02, dur - 0.12) * SR)
        g_len = int(rng.uniform(0.002, 0.011) * SR)
        gt = np.linspace(0.0, 1.0, g_len)
        grain = rng.standard_normal(g_len) * (gt * (1.0 - gt) * 4.0) * rng.uniform(0.12, 0.45)
        pan = np.clip((pos / float(n)) * 0.85 + rng.uniform(-0.2, 0.2), 0.05, 0.95)
        grains_l[pos:pos + g_len] += grain * (1.0 - pan)
        grains_r[pos:pos + g_len] += grain * pan

    # High-frequency brittle crackle sparkle
    g_l_hp = grains_l - lowpass_1pole(grains_l, np.full(n, 2200.0))
    g_r_hp = grains_r - lowpass_1pole(grains_r, np.full(n, 2200.0))

    # 3. Eerie hollow low drone fading away
    sub = np.sin(2 * np.pi * (58.0 - 16.0 * (t / dur)) * t) * env * 0.35

    pan_l = np.clip(1.05 - 0.85 * (t / dur), 0.25, 1.0)
    pan_r = np.clip(0.25 + 0.85 * (t / dur), 0.25, 1.0)
    L = wind_l * pan_l + g_l_hp * 1.35 + sub
    R = wind_r * pan_r + g_r_hp * 1.35 + sub
    save_wav("thanos_dust.wav", np.stack([L, R], axis=1))


def make_thanos_reassemble():
    dur = 1.65
    n = int(SR * dur)
    t = np.linspace(0.0, dur, n, dtype=np.float64)
    rng = np.random.default_rng(303)

    # Reverse ash-inhale swoosh accelerating into solid lock-in at t=1.22s!
    u = np.clip(t / 1.22, 0.0, 1.0)
    swell = (u ** 2.2) * (t <= 1.25) + np.exp(-np.maximum(0.0, t - 1.22) / 0.16) * (t > 1.25)
    fc = 260.0 + 3600.0 * (u ** 2.4)
    wn_l = rng.standard_normal(n)
    wn_r = rng.standard_normal(n)
    inhale_l = lowpass_1pole(wn_l, fc) * swell * 0.85
    inhale_r = lowpass_1pole(wn_r, fc) * swell * 0.85

    # Rising crystalline Time-Stone shimmer + punchy arrival thump at t=1.22s
    freq = 220.0 + 440.0 * (u ** 2.0)
    ph = 2.0 * np.pi * np.cumsum(freq) / SR
    shimmer = (np.sin(ph) * 0.24 + np.sin(ph * 1.5) * 0.14) * swell

    dt_hit = np.maximum(0.0, t - 1.20)
    hit_mask = (t >= 1.20)
    f_hit = 42.0 + 95.0 * np.exp(-dt_hit / 0.09)
    ph_hit = 2.0 * np.pi * np.cumsum(f_hit * hit_mask) / SR
    thump = np.sin(ph_hit) * np.exp(-dt_hit / 0.22) * hit_mask * 0.85

    L = inhale_l + shimmer + thump
    R = inhale_r + shimmer * 0.96 + thump
    save_wav("thanos_reassemble.wav", np.stack([L, R], axis=1))


def make_strange_open():
    dur = 1.70
    n = int(SR * dur)
    t = np.linspace(0.0, dur, n, dtype=np.float64)
    rng = np.random.default_rng(404)

    # 1. Blazing fire/spark whoosh ramping open + stereo swirling spin modulation
    env = (1.0 - np.exp(-t / 0.09)) * np.exp(-np.maximum(0.0, t - 0.45) / 0.68)
    spin_l = 0.65 + 0.35 * np.sin(2 * np.pi * (4.5 + 3.0 * t) * t)
    spin_r = 0.65 + 0.35 * np.cos(2 * np.pi * (4.5 + 3.0 * t) * t)
    fc = 320.0 + 2600.0 * np.exp(-t / 0.42) + 600.0 * np.sin(2 * np.pi * 6.0 * t)
    fire_l = (lowpass_1pole(rng.standard_normal(n), np.maximum(120.0, fc)) - lowpass_1pole(rng.standard_normal(n), np.full(n, 90.0))) * env * spin_l * 1.2
    fire_r = (lowpass_1pole(rng.standard_normal(n), np.maximum(120.0, fc)) - lowpass_1pole(rng.standard_normal(n), np.full(n, 90.0))) * env * spin_r * 1.2

    # 2. Intense magnesium-spark crackle spray
    sp_l = np.zeros(n)
    sp_r = np.zeros(n)
    for _ in range(260):
        pos = int(rng.uniform(0.01, dur - 0.08) * SR)
        gl = int(rng.uniform(0.0015, 0.007) * SR)
        g = rng.standard_normal(gl) * np.exp(-np.linspace(0, 5, gl)) * rng.uniform(0.25, 0.70)
        pan = rng.uniform(0.1, 0.9)
        sp_l[pos:pos + gl] += g * (1.0 - pan)
        sp_r[pos:pos + gl] += g * pan
    sp_l = sp_l - lowpass_1pole(sp_l, np.full(n, 2800.0))
    sp_r = sp_r - lowpass_1pole(sp_r, np.full(n, 2800.0))

    # 3. Mystic Sling-Ring metallic bell resonance + deep fire ignition boom
    f_boom = 44.0 + 95.0 * np.exp(-t / 0.14)
    boom = np.sin(2 * np.pi * np.cumsum(f_boom) / SR) * np.exp(-t / 0.55) * 0.85
    chime = (
        np.sin(2 * np.pi * 392.0 * t) * 0.15
        + np.sin(2 * np.pi * 587.3 * t) * 0.12
        + np.sin(2 * np.pi * 880.0 * t) * 0.07
    ) * np.exp(-t / 0.70) * (1.0 - np.exp(-t / 0.02))

    L = fire_l + sp_l * 1.25 + boom + chime
    R = fire_r + sp_r * 1.25 + boom + chime * 0.95
    save_wav("strange_open.wav", np.stack([L, R], axis=1))


def make_strange_close():
    dur = 1.15
    n = int(SR * dur)
    t = np.linspace(0.0, dur, n, dtype=np.float64)
    rng = np.random.default_rng(505)

    # Swirling reverse flame suction accelerating to a crisp fiery whip-snap at t=0.72s!
    u = np.clip(t / 0.72, 0.0, 1.0)
    suction_env = (u ** 1.8) * (t <= 0.74) + np.exp(-np.maximum(0.0, t - 0.72) / 0.08) * (t > 0.74)
    fc = 240.0 + 3400.0 * (u ** 2.2)
    wh_l = lowpass_1pole(rng.standard_normal(n), fc) * suction_env * 1.0
    wh_r = lowpass_1pole(rng.standard_normal(n), fc * 1.06) * suction_env * 1.0

    # Sharp snap-shut crack + sub-punch at t=0.72s
    dt = np.maximum(0.0, t - 0.71)
    m = (t >= 0.71)
    crack = rng.standard_normal(n) * np.exp(-dt / 0.012) * m * 1.4
    sub = np.sin(2 * np.pi * np.cumsum((120.0 * np.exp(-dt / 0.06) + 38.0) * m) / SR) * np.exp(-dt / 0.18) * m * 0.95

    save_wav("strange_close.wav", np.stack([wh_l + crack + sub, wh_r + crack + sub], axis=1))


def make_strange_spark():
    dur = 0.42
    n = int(SR * dur)
    t = np.linspace(0.0, dur, n, dtype=np.float64)
    rng = np.random.default_rng(606)
    env = np.sin(np.clip(t / dur, 0.0, 1.0) * np.pi)
    noise = rng.standard_normal(n)
    crackle = (noise - lowpass_1pole(noise, np.full(n, 3200.0))) * env * 0.65
    whoosh = lowpass_1pole(rng.standard_normal(n), np.full(n, 900.0)) * env * 0.40
    chime = np.sin(2 * np.pi * (620.0 + 260.0 * (t / dur)) * t) * env * 0.10
    save_wav("strange_spark.wav", np.stack([crackle + whoosh + chime, crackle * 0.9 + whoosh + chime], axis=1))


if __name__ == "__main__":
    make_thanos_snap()
    make_thanos_dust()
    make_thanos_reassemble()
    make_strange_open()
    make_strange_close()
    make_strange_spark()
    print("[SFX] All VanishCam v4.0 cinema SFX built OK!")
