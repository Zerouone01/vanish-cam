#!/usr/bin/env python3
"""
Cinema-grade 48 kHz 16-bit stereo SFX synthesizer for VanishCam v5.0:
  - thor_arc.wav       : High-voltage Tesla plasma crackle (while holding lightning between palms!)
  - thor_thunder.wav   : Sky-splitting lightning snap + rolling 36 Hz cinema sub-thunder rumble
  - thor_bifrost.wav   : Shimmering crystalline rainbow-beam roar + massive cosmic ground slam
  - sukuna_domain.wav  : Ominous deep Japanese temple taiko/gong impact + dark cursed wind swell
  - sukuna_slash.wav   : Rapid flurry of razor-sharp katana steel shrieks + bass space-tear drop
  - sukuna_flick.wav   : Single ultra-crisp instant Dismantle steel slash zip (for hand-swipe!)
"""
import os
import wave
import numpy as np

SFX_DIR = str(__import__("pathlib").Path(__file__).resolve().parent / "sfx")
os.makedirs(SFX_DIR, exist_ok=True)
SR = 48000


def save_wav(name: str, stereo: np.ndarray):
    stereo = np.tanh(stereo * 1.15) * 0.90
    pcm = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)
    path = os.path.join(SFX_DIR, name)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    print(f"[SFX v5] Built {path} ({len(stereo)/SR:.2f}s)")


def lp1(x: np.ndarray, cutoff_hz: np.ndarray) -> np.ndarray:
    y = np.zeros_like(x)
    dt = 1.0 / SR
    rc = 1.0 / (2.0 * np.pi * np.maximum(cutoff_hz, 20.0))
    a = dt / (rc + dt)
    acc = 0.0
    for i in range(len(x)):
        acc += a[i] * (x[i] - acc)
        y[i] = acc
    return y


def make_thor_arc():
    dur = 0.45
    n = int(SR * dur)
    t = np.linspace(0.0, dur, n)
    rng = np.random.default_rng(701)
    env = np.sin(np.clip(t / dur, 0, 1) * np.pi) ** 0.65
    # 120 Hz + 240 Hz plasma hum modulated by high-voltage crackle pops
    hum = (np.sin(2 * np.pi * 120 * t) * 0.25 + np.sin(2 * np.pi * 240 * t) * 0.18 + np.sin(2 * np.pi * 360 * t) * 0.10)
    nz = rng.standard_normal(n)
    crackle = (nz - lp1(nz, np.full(n, 2600.0))) * (0.4 + 0.6 * np.abs(np.sin(2 * np.pi * 43 * t)))
    L = (hum * 0.65 + crackle * 0.85) * env
    R = (hum * 0.65 + (rng.standard_normal(n) - lp1(rng.standard_normal(n), np.full(n, 2600.0))) * 0.85) * env
    save_wav("thor_arc.wav", np.stack([L, R], axis=1))


def make_thor_thunder():
    dur = 2.25
    n = int(SR * dur)
    t = np.linspace(0.0, dur, n)
    rng = np.random.default_rng(702)

    # 1. Blinding initial electric whip-crack (0..0.12s)
    crack_env = np.exp(-t / 0.022) + 0.55 * np.exp(-np.maximum(0.0, t - 0.045) / 0.035) * (t >= 0.045)
    c_l = (rng.standard_normal(n) - lp1(rng.standard_normal(n), np.full(n, 1400.0))) * crack_env * 1.45
    c_r = (rng.standard_normal(n) - lp1(rng.standard_normal(n), np.full(n, 1400.0))) * crack_env * 1.45

    # 2. Rolling deep cinema thunder rumble (36..190 Hz filtered stereo noise + 42Hz sub drop!)
    rum_env = (1.0 - np.exp(-t / 0.04)) * np.exp(-t / 0.95) * (0.72 + 0.28 * np.sin(2 * np.pi * 3.8 * t))
    r_l = lp1(rng.standard_normal(n), 180.0 + 480.0 * np.exp(-t / 0.35)) * rum_env * 2.1
    r_r = lp1(rng.standard_normal(n), 170.0 + 460.0 * np.exp(-t / 0.38)) * rum_env * 2.1
    f_sub = 35.0 + 88.0 * np.exp(-t / 0.14)
    sub = np.sin(2 * np.pi * np.cumsum(f_sub) / SR) * np.exp(-t / 0.72) * 0.85

    save_wav("thor_thunder.wav", np.stack([c_l + r_l + sub, c_r + r_r + sub], axis=1))


def make_thor_bifrost():
    dur = 1.85
    n = int(SR * dur)
    t = np.linspace(0.0, dur, n)
    rng = np.random.default_rng(703)

    # Massive crystalline rainbow-energy column roar + harmonic choir resonance + heavy slam!
    env = (1.0 - np.exp(-t / 0.035)) * np.exp(-np.maximum(0.0, t - 0.55) / 0.55)
    # Prismatic chord harmonics (D major 9 shimmering beam)
    freqs = [146.8, 220.0, 293.7, 370.0, 440.0, 659.3, 880.0]
    chord_l = np.zeros(n)
    chord_r = np.zeros(n)
    for k, fr in enumerate(freqs):
        w = 0.14 / (1.0 + 0.18 * k)
        chord_l += np.sin(2 * np.pi * (fr * (1.0 + 0.004 * np.sin(8 * t))) * t) * w
        chord_r += np.sin(2 * np.pi * (fr * (1.0 - 0.004 * np.cos(8 * t))) * t) * w

    beam_l = lp1(rng.standard_normal(n), 450.0 + 2800.0 * np.exp(-t / 0.45)) * env * 1.1
    beam_r = lp1(rng.standard_normal(n), 470.0 + 2800.0 * np.exp(-t / 0.45)) * env * 1.1
    f_sub = 38.0 + 115.0 * np.exp(-t / 0.10)
    slam = np.sin(2 * np.pi * np.cumsum(f_sub) / SR) * np.exp(-t / 0.62) * 0.95

    save_wav("thor_bifrost.wav", np.stack([chord_l * env + beam_l + slam, chord_r * env + beam_r + slam], axis=1))


def make_sukuna_domain():
    dur = 2.00
    n = int(SR * dur)
    t = np.linspace(0.0, dur, n)
    rng = np.random.default_rng(704)

    # 1. Deep terrifying Japanese Shrine gong / bronze bell boom + sub-drop!
    f_sub = 32.0 + 68.0 * np.exp(-t / 0.18)
    taiko = np.sin(2 * np.pi * np.cumsum(f_sub) / SR) * np.exp(-t / 0.85) * 0.95
    # Inharmonic metallic bronze shrine gong partials
    gong = (
        np.sin(2 * np.pi * 110.0 * t) * 0.32
        + np.sin(2 * np.pi * 218.5 * t) * 0.22
        + np.sin(2 * np.pi * 347.2 * t) * 0.14
        + np.sin(2 * np.pi * 512.8 * t) * 0.09
    ) * np.exp(-t / 1.15) * (1.0 - np.exp(-t / 0.01))

    # 2. Dark cursed whispering mist swell
    env_w = np.sin(np.clip(t / dur, 0, 1) * np.pi) ** 0.8
    wind_l = lp1(rng.standard_normal(n), np.full(n, 620.0)) * env_w * 0.55
    wind_r = lp1(rng.standard_normal(n), np.full(n, 660.0)) * env_w * 0.55

    save_wav("sukuna_domain.wav", np.stack([taiko + gong + wind_l, taiko + gong * 0.96 + wind_r], axis=1))


def make_sukuna_slash():
    dur = 1.45
    n = int(SR * dur)
    t = np.linspace(0.0, dur, n)
    rng = np.random.default_rng(705)

    L = np.zeros(n)
    R = np.zeros(n)
    # 14 rapid-fire overlapping razor katana steel slices panning wildly left <-> right!
    for k in range(14):
        t0 = 0.03 + k * 0.068 + rng.uniform(-0.012, 0.012)
        s_dur = 0.14
        i0 = int(t0 * SR)
        i1 = min(n, i0 + int(s_dur * SR))
        if i1 <= i0:
            continue
        lt = np.linspace(0.0, (i1 - i0) / SR, i1 - i0)
        # Pitch-swept metallic steel ring + airy blade slice hiss
        f_ring = rng.uniform(1600, 3400) * np.exp(-lt / 0.07) + 750.0
        ph = 2 * np.pi * np.cumsum(f_ring) / SR
        steel = (np.sin(ph) * 0.35 + np.sin(ph * 1.47) * 0.22) * np.exp(-lt / 0.045)
        nz = rng.standard_normal(len(lt))
        hiss = (nz - lp1(nz, np.full(len(lt), 2400.0))) * np.exp(-lt / 0.025) * 0.85
        sig = (steel + hiss) * 0.72
        pan = rng.uniform(0.1, 0.9)
        L[i0:i1] += sig * (1.0 - pan)
        R[i0:i1] += sig * pan

    # Heavy space-shatter sub bass drop at peak slice (t=0.55s)
    dt = np.maximum(0.0, t - 0.50)
    m = (t >= 0.50)
    sub = np.sin(2 * np.pi * np.cumsum((95.0 * np.exp(-dt / 0.12) + 34.0) * m) / SR) * np.exp(-dt / 0.45) * m * 0.90
    save_wav("sukuna_slash.wav", np.stack([L + sub, R + sub], axis=1))


def make_sukuna_flick():
    dur = 0.32
    n = int(SR * dur)
    t = np.linspace(0.0, dur, n)
    rng = np.random.default_rng(706)
    f_ring = 2900.0 * np.exp(-t / 0.055) + 920.0
    ph = 2 * np.pi * np.cumsum(f_ring) / SR
    steel = (np.sin(ph) * 0.45 + np.sin(ph * 1.62) * 0.28) * np.exp(-t / 0.055)
    nz = rng.standard_normal(n)
    whoosh = (nz - lp1(nz, np.full(n, 1800.0))) * np.exp(-t / 0.032) * 1.1
    sub = np.sin(2 * np.pi * 65.0 * t) * np.exp(-t / 0.08) * 0.45
    save_wav("sukuna_flick.wav", np.stack([steel + whoosh + sub, steel * 0.92 + whoosh + sub], axis=1))


if __name__ == "__main__":
    make_thor_arc()
    make_thor_thunder()
    make_thor_bifrost()
    make_sukuna_domain()
    make_sukuna_slash()
    make_sukuna_flick()
    print("[SFX v5] All Thor + Sukuna cinema SFX built OK!")
