#!/usr/bin/env python3
"""
3D Flock & Feather Physics Simulator for VanishCam (Itachi Karasu Bunshin).
Analytically evaluates crow & feather 3D poses at arbitrary sub-frame timestamps `t`
so the GPU renderer can perform true multi-sample shutter motion blur with zero jitter!
"""
import math
import numpy as np


def _sample_mask_ndc(mask: np.ndarray, count: int, rng: np.random.Generator):
    """Sample `count` (x_ndc, y_ndc) points strictly inside the person segmentation mask."""
    h, w = mask.shape[:2]
    ys, xs = np.where(mask > 0.50)
    if len(xs) < 40:
        # Fallback center torso region if mask is empty
        u = rng.normal(0.50, 0.14, size=count).clip(0.15, 0.85)
        v = rng.normal(0.58, 0.20, size=count).clip(0.15, 0.95)
    else:
        idx = rng.integers(0, len(xs), size=count)
        u = xs[idx].astype(np.float32) / float(w)
        v = ys[idx].astype(np.float32) / float(h)
    # Convert image UV (0..1, top-down) -> OpenGL NDC (-1..+1, bottom-up)
    x_ndc = u * 2.0 - 1.0
    y_ndc = 1.0 - v * 2.0
    return x_ndc, y_ndc


def _ndc_to_world(x_ndc, y_ndc, depth_z, aspect=16.0 / 9.0, fov_deg=48.0):
    """Project NDC (-1..1) at distance `depth_z` (>0 in front of camera at z=0 looking down -Z)."""
    half_h = math.tan(math.radians(fov_deg * 0.5)) * depth_z
    half_w = half_h * aspect
    return x_ndc * half_w, y_ndc * half_h, -depth_z


class SwarmSimulator:
    """
    Analytical-trajectory 3D Crow + Feather simulator.
    Because positions & orientations are smooth functions of continuous time `t`,
    evaluating at `t - dt` for `motion_samples` sub-steps yields cinema-grade GPU motion blur!
    """

    def __init__(self, aspect=16.0 / 9.0, fov_deg=48.0):
        self.aspect = aspect
        self.fov_deg = fov_deg
        self.rng = np.random.default_rng(777)
        self.mode = "idle"  # "idle", "vanish", "appear"
        self.t_start = 0.0
        self.crows = None
        self.feathers = None

    def trigger_vanish(self, now: float, mask: np.ndarray, n_crows: int = 58, n_feathers: int = 260):
        self.mode = "vanish"
        self.t_start = now
        rng = self.rng

        # --- CROWS bursting outward from person silhouette ---
        x_ndc, y_ndc = _sample_mask_ndc(mask, n_crows, rng)
        z0 = rng.uniform(3.2, 4.3, size=n_crows).astype(np.float32)
        p0x, p0y, p0z = _ndc_to_world(x_ndc, y_ndc, z0, self.aspect, self.fov_deg)
        p0 = np.stack([p0x, p0y, p0z], axis=-1).astype(np.float32)

        # Radial outward + upward burst across the full 16:9 frame (centered on torso y=-0.22)!
        angles = np.arctan2((y_ndc + 0.25) + rng.uniform(-0.15, 0.45, n_crows), x_ndc + rng.uniform(-0.22, 0.22, n_crows))
        radial_spd = rng.uniform(2.3, 5.1, size=n_crows).astype(np.float32)
        vx = np.cos(angles) * radial_spd * 1.15 + rng.uniform(-0.7, 0.7, n_crows)
        # Keep vertical burst buoyant/upward so crows fill the whole upper & mid screen instead of sinking into desk!
        vy = np.maximum(-0.4, np.sin(angles) * radial_spd * 0.85) + rng.uniform(0.55, 2.0, n_crows)
        # ~45% fly aggressively toward/past the camera (+Z), others fan out sideways/upward!
        swoopers = rng.random(n_crows) < 0.45
        vz = np.where(swoopers, rng.uniform(2.9, 5.6, n_crows), rng.uniform(-1.2, 2.0, n_crows))
        vel = np.stack([vx, vy, vz], axis=-1).astype(np.float32)

        # Gentle curved aerodynamic acceleration (swirl & climb)
        acc = np.stack([
            rng.uniform(-1.5, 1.5, n_crows),
            rng.uniform(0.45, 1.95, n_crows),
            np.where(swoopers, rng.uniform(0.9, 2.5, n_crows), rng.uniform(-0.6, 0.8, n_crows)),
        ], axis=-1).astype(np.float32)

        # Guarantee 6 dramatic Hero Camera-Pass Crows swooping diagonally right past the webcam lens!
        n_hero = min(6, n_crows)
        hero_targets = [
            (-1.8,  1.2, 5.1),
            ( 1.9,  1.1, 4.9),
            (-1.1,  1.6, 5.4),
            ( 1.2,  1.5, 5.2),
            (-2.3,  0.4, 4.5),
            ( 2.2,  0.5, 4.6),
        ]
        for hi in range(n_hero):
            hx, hy, hz = hero_targets[hi]
            p0[hi] = np.array([rng.uniform(-0.35, 0.35), rng.uniform(-0.25, 0.35), -rng.uniform(3.2, 3.7)], dtype=np.float32)
            vel[hi] = np.array([hx + rng.uniform(-0.25, 0.25), hy + rng.uniform(-0.2, 0.25), hz], dtype=np.float32)
            acc[hi] = np.array([rng.uniform(-0.6, 0.6), rng.uniform(0.3, 0.9), 1.4], dtype=np.float32)

        # Staggered burst spawn times (3 rapid waves over 0.00..0.48s)
        delay = np.concatenate([
            rng.uniform(0.00, 0.14, n_crows // 2),
            rng.uniform(0.12, 0.32, n_crows // 3),
            rng.uniform(0.28, 0.48, n_crows - n_crows // 2 - n_crows // 3),
        ]).astype(np.float32)
        rng.shuffle(delay)
        for hi in range(n_hero):
            delay[hi] = 0.04 + hi * 0.055

        self.crows = {
            "p0": p0,
            "vel": vel,
            "acc": acc,
            "delay": delay,
            "life": rng.uniform(1.55, 2.50, n_crows).astype(np.float32),
            "scale": rng.uniform(0.38, 0.78, n_crows).astype(np.float32),
            "flap_freq": rng.uniform(9.5, 14.5, n_crows).astype(np.float32),
            "flap_phase": rng.uniform(0.0, 2.0 * math.pi, n_crows).astype(np.float32),
            "swirl_amp": rng.uniform(0.12, 0.42, n_crows).astype(np.float32),
            "swirl_freq": rng.uniform(1.8, 3.6, n_crows).astype(np.float32),
            "bank_bias": rng.uniform(-0.4, 0.4, n_crows).astype(np.float32),
        }

        # --- 3D FEATHERS exploding out then fluttering & drifting down slowly ---
        fx_ndc, fy_ndc = _sample_mask_ndc(mask, n_feathers, rng)
        fz0 = rng.uniform(2.6, 4.4, size=n_feathers).astype(np.float32)
        fp0x, fp0y, fp0z = _ndc_to_world(fx_ndc, fy_ndc, fz0, self.aspect, self.fov_deg)
        fp0 = np.stack([fp0x, fp0y, fp0z], axis=-1).astype(np.float32)

        fang = rng.uniform(0.0, 2.0 * math.pi, n_feathers)
        fspd = rng.uniform(0.9, 3.4, n_feathers)
        fvel = np.stack([
            np.cos(fang) * fspd,
            np.sin(fang) * fspd * 0.75 + rng.uniform(0.2, 1.4, n_feathers),
            rng.uniform(-1.0, 2.4, n_feathers),
        ], axis=-1).astype(np.float32)

        self.feathers = {
            "p0": fp0,
            "vel": fvel,
            "delay": rng.uniform(0.00, 0.58, n_feathers).astype(np.float32),
            "life": rng.uniform(2.6, 5.2, n_feathers).astype(np.float32),
            "scale": rng.uniform(0.09, 0.23, n_feathers).astype(np.float32),
            "drag": rng.uniform(2.2, 3.8, n_feathers).astype(np.float32),
            "gravity": rng.uniform(0.32, 0.78, n_feathers).astype(np.float32),
            "sway_amp": rng.uniform(0.16, 0.48, n_feathers).astype(np.float32),
            "sway_freq": rng.uniform(1.6, 3.4, n_feathers).astype(np.float32),
            "phase": rng.uniform(0.0, 2.0 * math.pi, n_feathers).astype(np.float32),
            "rot0": rng.uniform(0.0, 2.0 * math.pi, (n_feathers, 3)).astype(np.float32),
            "rot_spd": rng.uniform(-4.5, 4.5, (n_feathers, 3)).astype(np.float32),
        }

    def trigger_appear(self, now: float, mask: np.ndarray, n_crows: int = 54, n_feathers: int = 230):
        self.mode = "appear"
        self.t_start = now
        rng = self.rng

        # Destination points inside user's body silhouette!
        tx_ndc, ty_ndc = _sample_mask_ndc(mask, n_crows, rng)
        tz = rng.uniform(3.2, 4.2, size=n_crows).astype(np.float32)
        p1x, p1y, p1z = _ndc_to_world(tx_ndc, ty_ndc, tz, self.aspect, self.fov_deg)
        p1 = np.stack([p1x, p1y, p1z], axis=-1).astype(np.float32)

        # Spawn crows outside viewport perimeter + swooping in from sides/top/behind lens!
        ang = rng.uniform(0.0, 2.0 * math.pi, n_crows)
        dist = rng.uniform(3.4, 5.8, n_crows)
        p0 = np.stack([
            p1x + np.cos(ang) * dist,
            p1y + np.sin(ang) * dist * 0.75 + rng.uniform(-0.3, 1.2, n_crows),
            p1z + rng.uniform(-1.5, 3.0, n_crows),
        ], axis=-1).astype(np.float32)

        # Mid control point for dramatic vortex spiral convergence!
        mid_ang = ang + rng.choice([-1.0, 1.0], n_crows) * rng.uniform(0.55, 1.15, n_crows)
        mid_r = dist * rng.uniform(0.35, 0.65, n_crows)
        pm = np.stack([
            p1x + np.cos(mid_ang) * mid_r,
            p1y + np.sin(mid_ang) * mid_r * 0.75 + rng.uniform(-0.2, 0.7, n_crows),
            p1z + rng.uniform(-0.8, 1.8, n_crows),
        ], axis=-1).astype(np.float32)

        self.crows = {
            "p0": p0,
            "pm": pm,
            "p1": p1,
            "delay": rng.uniform(0.00, 0.28, n_crows).astype(np.float32),
            "dur": rng.uniform(0.75, 1.05, n_crows).astype(np.float32),
            "scale": rng.uniform(0.40, 0.80, n_crows).astype(np.float32),
            "flap_freq": rng.uniform(10.0, 15.0, n_crows).astype(np.float32),
            "flap_phase": rng.uniform(0.0, 2.0 * math.pi, n_crows).astype(np.float32),
        }

        # Converging + lingering feathers
        ftx, fty = _sample_mask_ndc(mask, n_feathers, rng)
        ftz = rng.uniform(2.8, 4.3, size=n_feathers).astype(np.float32)
        fp1x, fp1y, fp1z = _ndc_to_world(ftx, fty, ftz, self.aspect, self.fov_deg)
        fp1 = np.stack([fp1x, fp1y, fp1z], axis=-1).astype(np.float32)
        fang = rng.uniform(0.0, 2.0 * math.pi, n_feathers)
        fdist = rng.uniform(1.8, 4.6, n_feathers)
        fp0 = np.stack([
            fp1x + np.cos(fang) * fdist,
            fp1y + np.sin(fang) * fdist * 0.7 + rng.uniform(-0.3, 1.0, n_feathers),
            fp1z + rng.uniform(-1.2, 2.2, n_feathers),
        ], axis=-1).astype(np.float32)

        self.feathers = {
            "p0": fp0,
            "p1": fp1,
            "delay": rng.uniform(0.00, 0.30, n_feathers).astype(np.float32),
            "dur": rng.uniform(0.75, 1.25, n_feathers).astype(np.float32),
            "extra_drift": rng.uniform(0.6, 1.8, n_feathers).astype(np.float32),
            "scale": rng.uniform(0.09, 0.22, n_feathers).astype(np.float32),
            "sway_amp": rng.uniform(0.15, 0.40, n_feathers).astype(np.float32),
            "sway_freq": rng.uniform(2.0, 4.0, n_feathers).astype(np.float32),
            "phase": rng.uniform(0.0, 2.0 * math.pi, n_feathers).astype(np.float32),
            "rot0": rng.uniform(0.0, 2.0 * math.pi, (n_feathers, 3)).astype(np.float32),
            "rot_spd": rng.uniform(-5.0, 5.0, (n_feathers, 3)).astype(np.float32),
        }

    def is_active(self, now: float) -> bool:
        if self.mode == "idle":
            return False
        elapsed = now - self.t_start
        return elapsed < (5.8 if self.mode == "vanish" else 3.2)

    def eval_crows(self, now: float) -> np.ndarray:
        """
        Returns (K, 11) float32 packed instance buffer for GPU:
          [pos.x, pos.y, pos.z, fwd.x, fwd.y, fwd.z, scale, flap_phase, bank_rad, alpha, 0.0]
        """
        if self.crows is None or self.mode == "idle":
            return np.zeros((0, 11), dtype=np.float32)

        el = now - self.t_start
        c = self.crows
        if self.mode == "vanish":
            lt = el - c["delay"]
            alive = (lt > 0.0) & (lt < c["life"])
            if not np.any(alive):
                return np.zeros((0, 11), dtype=np.float32)
            t = lt[alive]
            life = c["life"][alive]
            p0 = c["p0"][alive]
            vel = c["vel"][alive]
            acc = c["acc"][alive]
            sw_a = c["swirl_amp"][alive]
            sw_f = c["swirl_freq"][alive]
            ph0 = c["flap_phase"][alive]

            # Smooth 3D position + aerodynamic swirl
            sw_x = sw_a * np.sin(t * sw_f + ph0) * np.minimum(1.0, t * 2.5)
            sw_y = sw_a * 0.6 * np.cos(t * sw_f * 1.15 + ph0) * np.minimum(1.0, t * 2.5)
            pos = p0 + vel * t[:, None] + 0.5 * acc * (t * t)[:, None]
            pos[:, 0] += sw_x
            pos[:, 1] += sw_y

            # Instantaneous velocity for exact forward heading!
            v_cur = vel + acc * t[:, None]
            v_cur[:, 0] += sw_a * sw_f * np.cos(t * sw_f + ph0)
            v_cur[:, 1] -= sw_a * 0.6 * sw_f * 1.15 * np.sin(t * sw_f * 1.15 + ph0)
            vn = np.linalg.norm(v_cur, axis=-1, keepdims=True) + 1e-6
            fwd = v_cur / vn

            # Pop-in scale (rapidly emerges from ink smoke in 0.14s) + fade out at end of life
            pop = np.clip(t / 0.14, 0.0, 1.0)
            pop = pop * pop * (3.0 - 2.0 * pop)
            sc = c["scale"][alive] * (0.28 + 0.72 * pop)
            alpha = np.clip(t / 0.07, 0.0, 1.0) * np.clip((life - t) / 0.35, 0.0, 1.0)
            # Clip crows that fly behind camera near plane (z > -0.18)
            alpha *= np.clip((-pos[:, 2] - 0.18) / 0.25, 0.0, 1.0)
            flap = ph0 + t * c["flap_freq"][alive] * 2.0 * math.pi
            bank = np.clip(-fwd[:, 0] * 0.85 + c["bank_bias"][alive], -1.1, 1.1)

        else:  # "appear" -> quadratic Bezier convergence into body!
            lt = el - c["delay"]
            dur = c["dur"]
            alive = (lt > 0.0) & (lt < dur + 0.18)
            if not np.any(alive):
                return np.zeros((0, 11), dtype=np.float32)
            t = lt[alive]
            d = dur[alive]
            u = np.clip(t / d, 0.0, 1.0)
            # Ease-in-out curve for dramatic snap into body
            ue = u * u * (3.0 - 2.0 * u)
            om = 1.0 - ue
            p0 = c["p0"][alive]; pm = c["pm"][alive]; p1 = c["p1"][alive]
            pos = (om * om)[:, None] * p0 + (2.0 * om * ue)[:, None] * pm + (ue * ue)[:, None] * p1
            # Derivative of Bezier -> exact forward flight vector!
            tan = (2.0 * om)[:, None] * (pm - p0) + (2.0 * ue)[:, None] * (p1 - pm)
            tn = np.linalg.norm(tan, axis=-1, keepdims=True) + 1e-6
            fwd = tan / tn

            shrink = np.clip((1.0 - u) / 0.20, 0.0, 1.0)
            sc = c["scale"][alive] * (0.25 + 0.75 * shrink)
            alpha = np.clip(u / 0.12, 0.0, 1.0) * np.clip((1.05 - u) / 0.16, 0.0, 1.0)
            alpha *= np.clip((-pos[:, 2] - 0.18) / 0.25, 0.0, 1.0)
            flap = c["flap_phase"][alive] + t * c["flap_freq"][alive] * 2.0 * math.pi
            bank = np.clip(-fwd[:, 0] * 0.9, -1.1, 1.1)

        out = np.zeros((len(pos), 11), dtype=np.float32)
        out[:, 0:3] = pos
        out[:, 3:6] = fwd
        out[:, 6] = sc
        out[:, 7] = flap
        out[:, 8] = bank
        out[:, 9] = alpha
        return out

    def eval_feathers(self, now: float) -> np.ndarray:
        """
        Returns (K, 8) float32 packed instance buffer for GPU:
          [pos.x, pos.y, pos.z, rot.x, rot.y, rot.z, scale, alpha]
        """
        if self.feathers is None or self.mode == "idle":
            return np.zeros((0, 8), dtype=np.float32)

        el = now - self.t_start
        f = self.feathers
        if self.mode == "vanish":
            lt = el - f["delay"]
            alive = (lt > 0.0) & (lt < f["life"])
            if not np.any(alive):
                return np.zeros((0, 8), dtype=np.float32)
            t = lt[alive]
            life = f["life"][alive]
            drag = f["drag"][alive]
            # Analytical exponential air drag integral: (1 - exp(-k*t)) / k
            drag_int = (1.0 - np.exp(-drag * t)) / drag
            pos = f["p0"][alive] + f["vel"][alive] * drag_int[:, None]
            # Gentle aerodynamic flutter sway + terminal-velocity leaf fall!
            sw = f["sway_amp"][alive]
            sf = f["sway_freq"][alive]
            ph = f["phase"][alive]
            pos[:, 0] += sw * np.sin(t * sf + ph) * np.minimum(1.0, t * 1.4)
            pos[:, 1] -= f["gravity"][alive] * np.maximum(0.0, t - 0.18) + 0.07 * np.cos(t * sf * 2.0 + ph)
            pos[:, 2] += sw * 0.35 * np.cos(t * sf * 0.8 + ph)

            rot = f["rot0"][alive] + f["rot_spd"][alive] * (drag_int * 0.8 + t * 0.35)[:, None]
            sc = f["scale"][alive]
            alpha = np.clip(t / 0.10, 0.0, 1.0) * np.clip((life - t) / 0.85, 0.0, 1.0)
            alpha *= np.clip((-pos[:, 2] - 0.22) / 0.25, 0.0, 1.0)

        else:  # "appear" -> spiral inward into body, with a few lingering feathers drifting out
            lt = el - f["delay"]
            dur = f["dur"]
            alive = (lt > 0.0) & (lt < dur + f["extra_drift"])
            if not np.any(alive):
                return np.zeros((0, 8), dtype=np.float32)
            t = lt[alive]
            d = dur[alive]
            u = np.clip(t / d, 0.0, 1.0)
            ue = u * u * (3.0 - 2.0 * u)
            sw = f["sway_amp"][alive]
            sf = f["sway_freq"][alive]
            ph = f["phase"][alive]
            pos = (1.0 - ue)[:, None] * f["p0"][alive] + ue[:, None] * f["p1"][alive]
            pos[:, 0] += sw * np.sin(t * sf + ph) * (1.0 - 0.65 * ue)
            pos[:, 1] += sw * 0.5 * np.cos(t * sf + ph) * (1.0 - 0.65 * ue) - 0.22 * np.maximum(0.0, t - d)
            rot = f["rot0"][alive] + f["rot_spd"][alive] * t[:, None] * 0.65
            sc = f["scale"][alive]
            total_l = d + f["extra_drift"][alive]
            alpha = np.clip(t / 0.12, 0.0, 1.0) * np.clip((total_l - t) / 0.55, 0.0, 1.0)
            alpha *= np.clip((-pos[:, 2] - 0.22) / 0.25, 0.0, 1.0)

        out = np.zeros((len(pos), 8), dtype=np.float32)
        out[:, 0:3] = pos
        out[:, 3:6] = rot
        out[:, 6] = sc
        out[:, 7] = alpha
        return out
