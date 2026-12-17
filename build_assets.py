#!/usr/bin/env python3
"""
Generates all high-grade procedural 3D meshes, high-res RGBA textures, and 48kHz stereo SFX
for VanishCam (Itachi Karasu Bunshin no Jutsu):
  1. assets/crow_mesh.npz         — Anatomically sculpted 3D articulated crow with 6 notched primary wingtips
                                    per wing + baked per-vertex wing_weight, wing_side, flap_lag for GPU skinning!
  2. assets/feather_mesh.npz      — Gently arched 3D feather strip geometry
  3. assets/feather_tex.png       — 512x512 RGBA dark crow feather with rachis, barbs, notches & sheen
  4. assets/sharingan_3tomoe.png  — 512x512 RGBA glowing crimson 3-Tomoe Sharingan
  5. assets/sharingan_mangekyo.png— 512x512 RGBA glowing crimson Itachi Mangekyo Sharingan
  6. sfx/sharingan.wav, sfx/crows_vanish.wav, sfx/crows_appear.wav — 48kHz stereo anime VFX audio
"""
import os, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

BASE = str(__import__("pathlib").Path(__file__).resolve().parent)
ASSETS = os.path.join(BASE, "assets")
SFX = os.path.join(BASE, "sfx")
os.makedirs(ASSETS, exist_ok=True)
os.makedirs(SFX, exist_ok=True)


# ==============================================================================
# 1. SCULPTED 3D ARTICULATED CROW MESH (OpenGL Y-up, +Z forward, +X right)
# ==============================================================================
def build_crow_mesh():
    verts = []   # (x, y, z)
    norms = []   # (nx, ny, nz)
    weights = [] # (wing_weight, wing_side [-1/0/+1], flap_lag, part_id)
    tris = []

    def add_grid(P, W_wt, W_side, W_lag, part_id, flip=False):
        """P: (nu, nv, 3) grid -> appends smooth-normal triangles."""
        nu, nv, _ = P.shape
        # Compute smooth vertex normals from finite differences
        du = np.zeros_like(P)
        dv = np.zeros_like(P)
        du[1:-1] = P[2:] - P[:-2]
        du[0] = P[1] - P[0]
        du[-1] = P[-1] - P[-2]
        dv[:, 1:-1] = P[:, 2:] - P[:, :-2]
        dv[:, 0] = P[:, 1] - P[:, 0]
        dv[:, -1] = P[:, -1] - P[:, -2]
        N = np.cross(du, dv)
        if flip:
            N = -N
        ln = np.linalg.norm(N, axis=-1, keepdims=True) + 1e-8
        N = N / ln

        base_idx = len(verts)
        for i in range(nu):
            for j in range(nv):
                verts.append(P[i, j])
                norms.append(N[i, j])
                weights.append([W_wt[i, j], W_side[i, j], W_lag[i, j], part_id])
        for i in range(nu - 1):
            for j in range(nv - 1):
                a = base_idx + i * nv + j
                b = base_idx + (i + 1) * nv + j
                c = base_idx + (i + 1) * nv + (j + 1)
                d = base_idx + i * nv + (j + 1)
                if flip:
                    tris.append([a, c, b])
                    tris.append([a, d, c])
                else:
                    tris.append([a, b, c])
                    tris.append([a, c, d])

    # --- A. Sleek Crow Body + Neck + Head + Curved Raven Beak (revolved profile along Z) ---
    # z from -0.58 (tail root) to +0.72 (beak tip)
    profile = [
        # (z, y_center, rx, ry)
        (-0.56, -0.02, 0.04, 0.03),
        (-0.42, -0.01, 0.09, 0.07),
        (-0.24,  0.00, 0.145, 0.125),
        (-0.04,  0.01, 0.165, 0.145),  # broad chest
        ( 0.14,  0.03, 0.145, 0.130),  # shoulders
        ( 0.28,  0.06, 0.105, 0.095),  # neck
        ( 0.40,  0.095, 0.092, 0.088), # head crown
        ( 0.50,  0.090, 0.068, 0.064), # forehead
        ( 0.56,  0.075, 0.036, 0.038), # beak base
        ( 0.65,  0.060, 0.020, 0.022), # mid beak
        ( 0.74,  0.032, 0.004, 0.005), # hooked beak tip!
    ]
    nu = len(profile)
    nv = 18
    P = np.zeros((nu, nv, 3), dtype=np.float32)
    for i, (z, yc, rx, ry) in enumerate(profile):
        for j in range(nv):
            ang = 2.0 * math.pi * j / (nv - 1)
            x = rx * math.cos(ang)
            y = yc + ry * math.sin(ang)
            P[i, j] = [x, y, z]
    add_grid(P, np.zeros((nu, nv)), np.zeros((nu, nv)), np.zeros((nu, nv)), part_id=0.0)

    # --- B. Broad Fanned Wedge Crow Tail (with subtle feather-tip notches) ---
    tu, tv = 8, 17
    PT = np.zeros((tu, tv, 3), dtype=np.float32)
    WT = np.zeros((tu, tv), dtype=np.float32)
    LT = np.zeros((tu, tv), dtype=np.float32)
    for i in range(tu):
        s = i / (tu - 1)  # 0 at root -> 1 at tip
        for j in range(tv):
            t = (j / (tv - 1)) * 2.0 - 1.0  # -1..+1 left to right
            # Fan width grows toward tip, rounded wedge shape + feather notches at tip
            notch = 0.025 * math.sin(abs(t) * 5.0 * math.pi) * (s ** 3)
            z = -0.44 - s * (0.48 - 0.11 * (t ** 2) + notch)
            x = t * (0.07 + 0.24 * (s ** 0.85))
            # Gentle downward cambered arch + slight thickness ripple
            y = -0.02 - 0.025 * s - 0.02 * (t ** 2) * s
            PT[i, j] = [x, y, z]
            WT[i, j] = 0.08 * s  # slight tail stabilization bob
            LT[i, j] = 0.8
    # Double-sided thin tail (top + bottom offset by 0.008)
    add_grid(PT + np.array([0, 0.006, 0]), WT, np.zeros_like(WT), LT, part_id=1.0, flip=False)
    add_grid(PT - np.array([0, 0.006, 0]), WT, np.zeros_like(WT), LT, part_id=1.0, flip=True)

    # --- C. Sculpted Articulated Left & Right Crow Wings + 6 Splayed Primary Feather Tips ---
    for side in (-1.0, 1.0):
        # Main wing airfoil surface: span u=0..1 (shoulder -> wrist -> outer hand), chord v=0..1 (leading -> trailing edge)
        wu, wv = 20, 10
        PW_top = np.zeros((wu, wv, 3), dtype=np.float32)
        PW_bot = np.zeros((wu, wv, 3), dtype=np.float32)
        W_wt   = np.zeros((wu, wv), dtype=np.float32)
        W_side = np.full((wu, wv), side, dtype=np.float32)
        W_lag  = np.zeros((wu, wv), dtype=np.float32)

        for i in range(wu):
            u = i / (wu - 1)  # 0 shoulder -> 0.45 wrist -> 1.0 tip
            span = 0.11 + u * 1.18  # total wingspan ~ 2.6 units (dramatic raven silhouette!)
            # Leading edge sweeps slightly forward to wrist, then sharply back to tip
            z_lead = 0.16 + 0.12 * math.sin(u * math.pi * 0.9) - 0.22 * (u ** 1.8)
            # Chord broad near body/inner wing, tapering cleanly near outer primary tips
            chord = 0.48 * (1.0 - 0.52 * (u ** 1.7)) + 0.06 * math.sin(u * math.pi)
            # Slight aerodynamic dihedral arch at rest
            y_base = 0.04 + 0.07 * math.sin(u * math.pi * 0.85) - 0.04 * (u ** 2)
            # Airfoil thickness tapers from shoulder to thin feather edge
            thick = 0.036 * (1.0 - 0.82 * u) + 0.005

            for j in range(wv):
                v = j / (wv - 1)  # 0 leading edge -> 1 trailing edge
                # Trailing edge scallops/feathers along outer half
                scallop = 0.0
                if v > 0.7 and u > 0.35:
                    scallop = 0.035 * abs(math.sin(u * 14.0)) * ((v - 0.7) / 0.3)
                z = z_lead - v * chord - scallop
                x = side * span
                camber = 0.038 * math.sin(v * math.pi) * (1.0 - 0.4 * u)
                prof_t = thick * math.sin(v * math.pi)
                PW_top[i, j] = [x, y_base + camber + prof_t, z]
                PW_bot[i, j] = [x, y_base + camber - prof_t * 0.45, z]
                # Smooth wing articulation weight (0 at body joint -> 1 at outer wingtip)
                W_wt[i, j] = (u ** 1.15)
                # Phase lag increases along span AND slightly toward trailing edge -> lifelike wave!
                W_lag[i, j] = 0.85 * (u ** 1.3) + 0.18 * v

        flip_top = (side < 0)
        add_grid(PW_top, W_wt, W_side, W_lag, part_id=2.0, flip=flip_top)
        add_grid(PW_bot, W_wt, W_side, W_lag, part_id=2.0, flip=not flip_top)

        # 6 Iconic Splayed Primary Finger-Feathers projecting out from the outer wingtip!
        n_prim = 6
        for fp in range(n_prim):
            t_p = fp / (n_prim - 1)  # 0 = leading finger, 1 = trailing finger
            fu, fv = 6, 4
            PF = np.zeros((fu, fv, 3), dtype=np.float32)
            FW = np.zeros((fu, fv), dtype=np.float32)
            FS = np.full((fu, fv), side, dtype=np.float32)
            FL = np.zeros((fu, fv), dtype=np.float32)

            # Anchor point along outer wingtip (u ~ 0.85..1.0)
            u_root = 0.96 - 0.14 * t_p
            x0 = side * (0.11 + u_root * 1.16)
            z0 = 0.16 + 0.12 * math.sin(u_root * math.pi * 0.9) - 0.22 * (u_root ** 1.8) - (0.04 + 0.26 * t_p)
            y0 = 0.04 + 0.07 * math.sin(u_root * math.pi * 0.85) - 0.04 * (u_root ** 2)

            # Splay fan angle: leading primaries reach outward/forward, trailing fan back
            ang = math.radians(16.0 - 54.0 * t_p)
            flen = 0.36 - 0.09 * abs(t_p - 0.28)
            fwid = 0.032

            dx = side * math.cos(ang)
            dz = math.sin(ang)
            # Perpendicular in XZ plane
            px, pz = -dz * side, dx * side
            for i in range(fu):
                s = i / (fu - 1)
                w_cur = fwid * (1.0 - 0.85 * (s ** 1.6)) * (0.5 + 0.5 * math.sin(min(1.0, s * 2.5) * math.pi * 0.5))
                # Natural upward curl of raven primary tips under lift!
                y_curl = 0.045 * (s ** 2) * (1.0 - 0.4 * t_p)
                for j in range(fv):
                    vv = (j / (fv - 1)) * 2.0 - 1.0
                    PF[i, j] = [
                        x0 + dx * flen * s + px * w_cur * vv,
                        y0 + y_curl,
                        z0 + dz * flen * s + pz * w_cur * vv,
                    ]
                    FW[i, j] = min(1.25, u_root + 0.28 * s)
                    FL[i, j] = 0.92 + 0.28 * s + 0.06 * t_p
            add_grid(PF + np.array([0, 0.003, 0]), FW, FS, FL, part_id=3.0, flip=(side < 0))
            add_grid(PF - np.array([0, 0.003, 0]), FW, FS, FL, part_id=3.0, flip=(side > 0))

    V = np.asarray(verts, dtype=np.float32)
    N = np.asarray(norms, dtype=np.float32)
    W = np.asarray(weights, dtype=np.float32)
    F = np.asarray(tris, dtype=np.int32)
    # Normalize scale so wingspan is ~1.0 unit (makes world-space sizing super intuitive)
    scale = 1.0 / (np.max(np.abs(V[:, 0])) + 1e-6)
    V *= scale
    np.savez_compressed(os.path.join(ASSETS, "crow_mesh.npz"), vertices=V, normals=N, weights=W, faces=F)
    print(f"Built crow_mesh.npz: {len(V)} verts, {len(F)} tris")
    return V, F


# ==============================================================================
# 2. ARCHED 3D FEATHER MESH & 512x512 RGBA FEATHER TEXTURE
# ==============================================================================
def build_feather_assets():
    # Gently arched 3D feather card (6x3 grid so it catches light across its curve!)
    nu, nv = 7, 3
    verts, norms, uvs, tris = [], [], [], []
    for i in range(nu):
        u = i / (nu - 1)  # 0 base -> 1 tip
        for j in range(nv):
            v = j / (nv - 1)
            x = (v - 0.5) * 0.42
            z = (u - 0.5) * 1.0
            # Natural longitudinal arch + subtle cup across width
            y = 0.09 * math.sin(u * math.pi) - 0.025 * ((v - 0.5) * 2.0) ** 2
            verts.append([x, y, z])
            norms.append([0.0, 1.0, 0.0])
            uvs.append([v, 1.0 - u])
    for i in range(nu - 1):
        for j in range(nv - 1):
            a = i * nv + j
            b = (i + 1) * nv + j
            c = (i + 1) * nv + (j + 1)
            d = i * nv + (j + 1)
            tris.append([a, b, c])
            tris.append([a, c, d])
    np.savez_compressed(
        os.path.join(ASSETS, "feather_mesh.npz"),
        vertices=np.asarray(verts, dtype=np.float32),
        normals=np.asarray(norms, dtype=np.float32),
        uvs=np.asarray(uvs, dtype=np.float32),
        faces=np.asarray(tris, dtype=np.int32),
    )

    # High-res 512x512 RGBA realistic crow feather texture!
    S = 512
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    u = xx / (S - 1)  # 0..1 across width
    v = yy / (S - 1)  # 0=tip -> 1=quill base

    # Slight organic curve of the central shaft (rachis)
    cx = 0.5 + 0.032 * np.sin(v * math.pi * 1.15)
    dx = u - cx

    # Asymmetric natural crow feather vane envelope (tapered smoothly at both tip AND base!)
    v_norm = np.clip((v - 0.04) / 0.80, 0.0, 1.0)
    s_env = np.maximum(0.0, np.sin(v_norm * math.pi))
    half_w_l = 0.23 * (s_env ** 0.78) * (0.85 + 0.25 * (1.0 - v_norm))
    half_w_r = 0.28 * (s_env ** 0.74) * (0.85 + 0.25 * (1.0 - v_norm))
    half_w = np.where(dx < 0, half_w_l, half_w_r)

    # Authentic barb slits / notches cut at diagonal angle (~35 deg upward from shaft)
    barb_coord = v * 28.0 - np.abs(dx) * 18.0
    fine_barbs = 0.5 + 0.5 * np.sin(barb_coord * 6.0 * math.pi)

    # 5 dramatic natural crow feather notches
    notch_mask = np.ones((S, S), dtype=np.float32)
    notches = [
        (0.24,  1, 0.020, 0.46),
        (0.41, -1, 0.024, 0.52),
        (0.55,  1, 0.019, 0.40),
        (0.66, -1, 0.022, 0.46),
        (0.73,  1, 0.016, 0.36),
    ]
    for nv_pos, nside, nw, ndepth in notches:
        in_side = (dx * nside) > 0
        dist_v = np.abs((v - np.abs(dx) * 0.55) - nv_pos)
        depth_frac = np.abs(dx) / (half_w + 1e-5)
        cut = in_side & (dist_v < nw * np.clip((depth_frac - (1.0 - ndepth)) / ndepth, 0, 1))
        notch_mask = np.where(cut, 0.0, notch_mask)

    # Central quill shaft: starts inside feather tip (v=0.13) and extends cleanly out the base (v=0.96)
    shaft_w = 0.012 * (0.25 + 0.95 * v)
    shaft = (
        np.clip(1.0 - (np.abs(dx) / (shaft_w + 1e-5)) ** 2, 0, 1)
        * np.clip((0.97 - v) / 0.03, 0, 1)
        * np.clip((v - 0.13) / 0.06, 0, 1)
    )

    # Vane alpha with ragged barb edges (smooth oval taper at base, zero flat cut!)
    edge_dist = half_w - np.abs(dx) + 0.008 * (fine_barbs - 0.5)
    vane_alpha = np.clip(edge_dist / 0.014, 0, 1) * notch_mask
    vane_alpha *= np.clip((0.84 - v) / 0.04, 0, 1) * np.clip((v - 0.04) / 0.03, 0, 1)

    alpha = np.clip(np.maximum(vane_alpha, shaft), 0, 1)

    # Deep obsidian-raven coloration with subtle iridescent violet/blue barb sheen
    sheen = (0.5 + 0.5 * np.sin((v * 5.0 + np.abs(dx) * 4.0) * math.pi)) * (0.7 + 0.3 * fine_barbs)
    r = 10 + 18 * sheen + 28 * shaft
    g = 11 + 19 * sheen + 26 * shaft
    b = 17 + 34 * sheen + 34 * shaft

    rgba = np.stack([
        np.clip(r, 0, 255),
        np.clip(g, 0, 255),
        np.clip(b, 0, 255),
        np.clip(alpha * 255.0, 0, 255),
    ], axis=-1).astype(np.uint8)
    img = Image.fromarray(rgba, mode="RGBA")
    img.save(os.path.join(ASSETS, "feather_tex.png"))
    print("Built feather_mesh.npz + feather_tex.png (512x512 RGBA)")


# ==============================================================================
# 3. HIGH-RES ITACHI SHARINGAN TEXTURES (3-TOMOE & MANGEKYO — 512x512 RGBA)
# ==============================================================================
def build_sharingan_textures():
    S = 512
    cx = cy = S / 2.0
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    dx = (xx - cx) / (S * 0.44)
    dy = (yy - cy) / (S * 0.44)
    rad = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx)

    def make_base_iris():
        # Fiery glowing crimson iris with radial striations + dark limbal outer ring
        fibers = 0.08 * np.sin(ang * 36.0) + 0.05 * np.sin(ang * 61.0 + rad * 8.0)
        glow_core = np.exp(-((rad - 0.35) ** 2) / 0.12)
        r = 215 + 40 * glow_core + 28 * fibers
        g = 12 + 22 * glow_core + 8 * fibers
        b = 16 + 10 * glow_core

        # Dark outer limbal ring (0.86..1.0)
        limbal = np.clip((rad - 0.84) / 0.14, 0, 1)
        r = r * (1.0 - 0.85 * limbal)
        g = g * (1.0 - 0.92 * limbal)
        b = b * (1.0 - 0.88 * limbal)

        # Soft crimson glow edge outside iris (1.0..1.12)
        alpha = np.clip((1.06 - rad) / 0.08, 0, 1)
        return np.clip(r, 0, 255), np.clip(g, 0, 255), np.clip(b, 0, 255), alpha

    # --- A. 3-Tomoe Sharingan ---
    r, g, b, alpha = make_base_iris()
    # Thin inner black ring at rad=0.56
    ring = np.exp(-((rad - 0.56) ** 2) / (0.022 ** 2))
    # Central black pupil (rad < 0.19)
    pupil = np.clip((0.20 - rad) / 0.03, 0, 1)
    # 3 Tomoe commas along ring at 0, 120, 240 deg
    tomoe_mask = np.zeros_like(rad)
    for k in range(3):
        a0 = k * (2.0 * math.pi / 3.0) - math.pi / 2.0
        tx, ty = 0.56 * math.cos(a0), 0.56 * math.sin(a0)
        td = np.sqrt((dx - tx) ** 2 + (dy - ty) ** 2)
        head = np.clip((0.105 - td) / 0.02, 0, 1)
        # Curved tail sweeping along ring
        da = np.arctan2(np.sin(ang - a0), np.cos(ang - a0))
        tail_ang = np.clip(da / 0.52, 0, 1)
        tail_r_target = 0.56 + 0.05 * tail_ang
        tail_w = 0.072 * (1.0 - tail_ang) ** 0.85
        tail = np.where((da > 0.0) & (da < 0.52), np.clip((tail_w - np.abs(rad - tail_r_target)) / 0.015, 0, 1), 0.0)
        tomoe_mask = np.maximum(tomoe_mask, np.maximum(head, tail))

    ink = np.clip(np.maximum(np.maximum(pupil, ring * 0.88), tomoe_mask), 0, 1)
    rgba = np.stack([r * (1 - ink), g * (1 - ink), b * (1 - ink), alpha * 255.0], axis=-1).astype(np.uint8)
    Image.fromarray(rgba, "RGBA").save(os.path.join(ASSETS, "sharingan_3tomoe.png"))

    # --- B. Itachi's Iconic 3-Blade Pinwheel Mangekyo Sharingan ---
    r, g, b, alpha = make_base_iris()
    # Classic Itachi curved 3-blade shuriken-pinwheel black silhouette + glowing crimson center dot!
    # Angle twisted outward with radius creates the iconic curved blades!
    twist_ang = ang - 1.15 * (rad ** 1.15)
    blade_wave = np.cos(3.0 * twist_ang)
    # Blades thick near center, curving sharply to razor tips near rad=0.86
    blade_thresh = -0.18 + 1.05 * (rad ** 1.45)
    blades = np.clip((blade_wave - blade_thresh) / 0.08, 0, 1) * np.clip((0.88 - rad) / 0.04, 0, 1)
    # Inner black ring around glowing red center pupil!
    center_ring = np.clip((0.28 - rad) / 0.03, 0, 1)
    red_core = np.clip((0.12 - rad) / 0.025, 0, 1)
    ink = np.clip(np.maximum(blades, center_ring) * (1.0 - red_core), 0, 1)
    # Boost central crimson pinpoint glow!
    r2 = np.clip(r * (1 - ink) + 255 * red_core, 0, 255)
    g2 = np.clip(g * (1 - ink) + 45 * red_core, 0, 255)
    b2 = np.clip(b * (1 - ink) + 35 * red_core, 0, 255)
    rgba2 = np.stack([r2, g2, b2, alpha * 255.0], axis=-1).astype(np.uint8)
    Image.fromarray(rgba2, "RGBA").save(os.path.join(ASSETS, "sharingan_mangekyo.png"))
    print("Built sharingan_3tomoe.png + sharingan_mangekyo.png (512x512 RGBA)")


# ==============================================================================
# 4. ANIME STUDIO SFX (48kHz STEREO WAV — SHARINGAN + CROWS VANISH + TSUKUYOMI)
# ==============================================================================
def build_sfx():
    sr = 48000

    def save_wav(name, stereo):
        mx = np.max(np.abs(stereo)) + 1e-9
        stereo = np.tanh(stereo / max(mx, 0.9) * 1.15) * 0.88
        wavfile.write(os.path.join(SFX, name), sr, (stereo * 32767.0).astype(np.int16))

    def crow_caw(dur=0.42, base_f=760.0, seed=0):
        rng = np.random.default_rng(seed)
        n = int(dur * sr)
        t = np.linspace(0, dur, n, endpoint=False)
        # Raspy crow pitch glide (up-peak-down nasal caw)
        f_env = base_f * (0.86 + 0.24 * np.sin(np.pi * (t / dur) ** 0.7))
        # Rough glottal vibrato (~52 Hz harsh rattle!)
        rattle = 1.0 + 0.38 * np.sin(2 * np.pi * (48.0 + 12.0 * rng.random()) * t)
        phase = np.cumsum(2 * np.pi * f_env / sr)
        raw = (np.sin(phase) + 0.65 * np.sin(2 * phase + 0.4) + 0.45 * np.sin(3 * phase) + 0.25 * rng.standard_normal(n)) * rattle
        # Nasal crow formant filter (850..2600 Hz bandpass)
        sos = butter(3, [820.0 / (sr / 2), 2700.0 / (sr / 2)], btype="bandpass", output="sos")
        y = sosfilt(sos, raw)
        env = np.sin(np.pi * (t / dur) ** 0.65) ** 1.3
        return y * env

    def wing_whoosh(dur=0.22, f_hi=1400.0, seed=0):
        rng = np.random.default_rng(seed)
        n = int(dur * sr)
        t = np.linspace(0, dur, n, endpoint=False)
        noise = rng.standard_normal(n)
        sos = butter(2, [180.0 / (sr / 2), f_hi / (sr / 2)], btype="bandpass", output="sos")
        y = sosfilt(sos, noise)
        env = np.sin(np.pi * t / dur) ** 1.8
        return y * env

    # 1. sfx_sharingan.wav (iconic metallic genjutsu chime + dark sub drone)
    dur1 = 1.35
    n1 = int(dur1 * sr)
    t1 = np.linspace(0, dur1, n1, endpoint=False)
    chime_env = np.exp(-t1 * 4.2) * (1.0 - np.exp(-t1 * 180.0))
    # Shimmering metallic harmonic triad with FM ping
    fm = 0.6 * np.sin(2 * np.pi * 1975.0 * t1) * np.exp(-t1 * 9.0)
    cL = (np.sin(2 * np.pi * 1244.5 * t1 + fm) + 0.55 * np.sin(2 * np.pi * 1864.6 * t1) + 0.3 * np.sin(2 * np.pi * 2489.0 * t1)) * chime_env
    cR = (np.sin(2 * np.pi * 1249.0 * t1 + fm) + 0.55 * np.sin(2 * np.pi * 1869.0 * t1) + 0.3 * np.sin(2 * np.pi * 2494.0 * t1)) * chime_env
    # Sub genjutsu swell
    sub = np.sin(2 * np.pi * np.cumsum((68.0 - 18.0 * (t1 / dur1)) / sr)) * np.sin(np.pi * t1 / dur1) ** 0.8 * 0.55
    save_wav("sharingan.wav", np.stack([cL * 0.45 + sub, cR * 0.45 + sub], axis=1))

    # 2. sfx_crows_vanish.wav (sub drop + explosive flapping flock + 5 staggered stereo crow caws!)
    dur2 = 2.35
    n2 = int(dur2 * sr)
    t2 = np.linspace(0, dur2, n2, endpoint=False)
    out2 = np.zeros((n2, 2), dtype=np.float64)
    # Dark cinematic sub boom at t=0.05
    sub_f = 95.0 * np.exp(-t2 * 3.8) + 34.0
    sub_boom = np.sin(2 * np.pi * np.cumsum(sub_f / sr)) * np.exp(-t2 * 2.2) * (1.0 - np.exp(-t2 * 140.0)) * 0.85
    out2[:, 0] += sub_boom; out2[:, 1] += sub_boom
    # Rapid wing-flap gusts panning across stereo field
    rng = np.random.default_rng(42)
    for k in range(18):
        t0 = 0.04 + k * 0.085 + rng.uniform(-0.02, 0.02)
        w = wing_whoosh(dur=rng.uniform(0.16, 0.28), f_hi=rng.uniform(900, 2200), seed=100 + k)
        pan = rng.uniform(0.1, 0.9)
        amp = 0.36 * math.exp(-t0 * 0.85)
        i0 = int(max(0, t0 * sr)); i1 = min(n2, i0 + len(w))
        out2[i0:i1, 0] += w[:i1 - i0] * amp * (1.0 - pan)
        out2[i0:i1, 1] += w[:i1 - i0] * amp * pan
    # 5 Layered stereo crow caws!
    caw_specs = [(0.10, 0.36, 740, 0.25, 0.48), (0.28, 0.44, 670, 0.78, 0.44), (0.52, 0.38, 820, 0.40, 0.36), (0.85, 0.45, 710, 0.85, 0.30), (1.18, 0.40, 770, 0.18, 0.24)]
    for ci, (t0, cd, cf, pan, amp) in enumerate(caw_specs):
        cw = crow_caw(dur=cd, base_f=cf, seed=200 + ci)
        i0 = int(t0 * sr); i1 = min(n2, i0 + len(cw))
        out2[i0:i1, 0] += cw[:i1 - i0] * amp * (1.0 - pan)
        out2[i0:i1, 1] += cw[:i1 - i0] * amp * pan
    save_wav("crows_vanish.wav", out2)

    # 3. sfx_crows_appear.wav (reverse swirling flock buildup -> crow caws -> Tsukuyomi crimson snap at t=1.25s!)
    dur3 = 2.0
    n3 = int(dur3 * sr)
    t3 = np.linspace(0, dur3, n3, endpoint=False)
    out3 = np.zeros((n3, 2), dtype=np.float64)
    # Reverse buildup swell into t=1.22s
    sw_n = int(1.22 * sr)
    sw_t = np.linspace(0, 1.22, sw_n, endpoint=False)
    sw_noise = rng.standard_normal(sw_n)
    sos_sw = butter(2, [220.0 / (sr / 2), 2600.0 / (sr / 2)], btype="bandpass", output="sos")
    sw = sosfilt(sos_sw, sw_noise) * ((sw_t / 1.22) ** 2.6) * 0.55
    out3[:sw_n, 0] += sw; out3[:sw_n, 1] += sw * 0.95
    # Incoming crow flaps + 3 caws
    for k in range(12):
        t0 = 0.08 + k * 0.095
        w = wing_whoosh(dur=0.18, f_hi=1600, seed=300 + k)
        pan = 0.5 + 0.4 * math.sin(k * 1.3)
        i0 = int(t0 * sr); i1 = min(n3, i0 + len(w))
        out3[i0:i1, 0] += w[:i1 - i0] * 0.28 * (1.0 - pan)
        out3[i0:i1, 1] += w[:i1 - i0] * 0.28 * pan
    for ci, (t0, cf, pan) in enumerate([(0.20, 790, 0.2), (0.58, 690, 0.8), (0.92, 740, 0.45)]):
        cw = crow_caw(dur=0.35, base_f=cf, seed=400 + ci)
        i0 = int(t0 * sr); i1 = min(n3, i0 + len(cw))
        out3[i0:i1, 0] += cw[:i1 - i0] * 0.36 * (1.0 - pan)
        out3[i0:i1, 1] += cw[:i1 - i0] * 0.36 * pan
    # Tsukuyomi 120ms crimson snap at t=1.22s (metallic inverse ring + tight sub punch!)
    snap_i = int(1.22 * sr)
    st = np.linspace(0, dur3 - 1.22, n3 - snap_i, endpoint=False)
    snap_sub = np.sin(2 * np.pi * np.cumsum((120.0 * np.exp(-st * 10.0) + 40.0) / sr)) * np.exp(-st * 5.0) * 0.95
    snap_ring = (np.sin(2 * np.pi * 1568.0 * st) + 0.6 * np.sin(2 * np.pi * 2349.0 * st)) * np.exp(-st * 7.5) * 0.45
    out3[snap_i:, 0] += snap_sub + snap_ring
    out3[snap_i:, 1] += snap_sub + snap_ring * 0.95
    save_wav("crows_appear.wav", out3)
    print("Built SFX: sharingan.wav, crows_vanish.wav, crows_appear.wav (48kHz stereo)")


if __name__ == "__main__":
    build_crow_mesh()
    build_feather_assets()
    build_sharingan_textures()
    build_sfx()
