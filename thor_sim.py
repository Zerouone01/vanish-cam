#!/usr/bin/env python3
"""
Thor God of Thunder 3D Fractal Lightning & Bifrost Particle Engine for VanishCam v5.0.
Builds real-time 3D electric segments (packed as oriented glowing plasma ribbons, reusing the GPU streak shader
or dedicated lightning ribbon shader!) for:
  1. Live interactive branching 3D lightning jumping directly between Yaroslav's two real palms!
  2. Crackling fingertip sparks when one hand is raised!
  3. Sky-to-body thunderbolts + crawling shoulder electricity arcs during Thor Awakening (`STORM_ACTIVE`)!
  4. Slanted 3D storm rain streaks blowing across the background behind Yaroslav!
  5. Bifrost prismatic energy shower sparks!
"""
import math
import numpy as np


class ThorLightningSim:
    """
    Generates crisp 3D branching fractal lightning segments + storm rain + crackling sparks.
    Output format for GPU lightning segments: float32 (M, 9):
      [0..2] p0 (start 3D world pos)
      [3..5] p1 (end 3D world pos)
      [6]    thickness (world units)
      [7]    intensity (0.2..2.2)
      [8]    hue_mode (0.0 = Thor electric cyan-white, 0.5 = deep violet plasma, 1.0+ = Bifrost prismatic rainbow!)
    """

    def __init__(self, aspect: float = 16.0 / 9.0, fov_deg: float = 48.0):
        self.aspect = aspect
        self.half_h = math.tan(math.radians(fov_deg) * 0.5)
        self.half_w = self.half_h * aspect
        self.rng = np.random.default_rng(2077)

        # Persistent slanted 3D storm rain drops
        self.n_rain = 260
        self.rain_pos = np.column_stack([
            self.rng.uniform(-2.6, 2.6, self.n_rain),
            self.rng.uniform(-1.5, 1.5, self.n_rain),
            self.rng.uniform(-2.9, -1.7, self.n_rain),
        ]).astype(np.float32)
        self.rain_spd = self.rng.uniform(3.2, 5.4, self.n_rain).astype(np.float32)

        self.last_t = None
        self.storm_alpha = 0.0     # 0..1 dark storm room grade & rain intensity
        self.eye_alpha = 0.0       # 0..1 glowing electric cyan Thor eyes!
        self.bifrost_alpha = 0.0   # 0..1 massive vertical rainbow Bifrost pillar!
        self.bifrost_x = 0.50      # normalized screen X center of Bifrost pillar
        self.rune_alpha = 0.0      # 0..1 glowing charred 3D Blender Bifrost Norse rune!
        self.flash_bolt = 0.0      # brief blue-white thunder flash intensity

        # Temporary burst bolts: list of (p0_3d, p1_3d, expire_t, thick, hue, jitter)
        self.burst_bolts = []

    def uv_to_world(self, u: float, v_gl: float, z: float = -1.75) -> np.ndarray:
        ndc_x = u * 2.0 - 1.0
        ndc_y = v_gl * 2.0 - 1.0
        d = -z
        return np.array([ndc_x * d * self.half_w, ndc_y * d * self.half_h, z], dtype=np.float32)

    def _fractal_bolt(self, p0: np.ndarray, p1: np.ndarray, out_list: list,
                      depth: int = 4, jitter: float = 0.12, thick: float = 0.009,
                      intensity: float = 1.4, hue: float = 0.0, allow_branch: bool = True):
        """Midpoint-displacement recursive 3D fractal lightning with razor-sharp forked electric branches!"""
        pts = [p0, p1]
        cur_j = jitter
        for _ in range(depth):
            nxt = [pts[0]]
            for i in range(len(pts) - 1):
                a, b = pts[i], pts[i + 1]
                mid = 0.5 * (a + b)
                d = b - a
                seg_l = float(np.linalg.norm(d))
                off = self.rng.normal(0.0, cur_j * max(0.18, seg_l), 3).astype(np.float32)
                off[2] *= 0.35
                mid = mid + off
                nxt.append(mid)
                nxt.append(b)
            pts = nxt
            cur_j *= 0.52

        for i in range(len(pts) - 1):
            a, b = pts[i], pts[i + 1]
            out_list.append((a[0], a[1], a[2], b[0], b[1], b[2], thick, intensity, hue))
            if allow_branch and i > 1 and i < len(pts) - 2 and self.rng.random() < 0.22:
                dir_main = (p1 - p0)
                dir_len = float(np.linalg.norm(dir_main)) + 1e-5
                b_dir = (dir_main / dir_len) * 0.52 + self.rng.normal(0.0, 0.62, 3).astype(np.float32)
                b_len = dir_len * self.rng.uniform(0.14, 0.30)
                b_end = a + b_dir / (float(np.linalg.norm(b_dir)) + 1e-5) * b_len
                self._fractal_bolt(a, b_end, out_list, depth=2, jitter=jitter * 0.72,
                                   thick=thick * 0.50, intensity=intensity * 0.65, hue=hue, allow_branch=False)

    def spawn_sky_bolt(self, now: float, target_u: float = 0.50, target_v: float = 0.48, hue: float = 0.0, dur: float = 0.26):
        top = self.uv_to_world(target_u + float(self.rng.uniform(-0.14, 0.14)), 1.12, -1.85)
        bot = self.uv_to_world(target_u + float(self.rng.uniform(-0.08, 0.08)), target_v, -1.82)
        self.burst_bolts.append((top, bot, now + dur, 0.013, hue, 0.16))

    def step_and_build(
        self,
        now: float,
        palms_uv: list,
        body_arcs: bool = False,
        bifrost_bolts: bool = False,
        rain_active: bool = False,
    ) -> np.ndarray:
        """Advances vectorized storm rain & builds crisp razor 3D lightning segments (~2ms total!)."""
        if self.last_t is None:
            dt = 1.0 / 30.0
        else:
            dt = min(0.05, max(0.001, now - self.last_t))
        self.last_t = now

        segs = []

        # 1. LIVE INTERACTIVE RAZOR LIGHTNING BETWEEN YAROSLAV'S TWO REAL PALMS!!
        if len(palms_uv) >= 2:
            p0 = self.uv_to_world(palms_uv[0][0], palms_uv[0][1], -1.68)
            p1 = self.uv_to_world(palms_uv[1][0], palms_uv[1][1], -1.68)
            dist_w = float(np.linalg.norm(p1 - p0))
            if dist_w > 0.06:
                self._fractal_bolt(p0, p1, segs, depth=4, jitter=0.14, thick=0.0095, intensity=1.65, hue=0.0, allow_branch=True)
                self._fractal_bolt(p0, p1, segs, depth=4, jitter=0.22, thick=0.0055, intensity=1.05, hue=0.12, allow_branch=True)
                self._fractal_bolt(p0, p1, segs, depth=3, jitter=0.28, thick=0.0038, intensity=0.72, hue=0.0, allow_branch=False)
                for palm_p in (p0, p1):
                    for _ in range(3):
                        ang = float(self.rng.uniform(0, 2 * math.pi))
                        r_sp = float(self.rng.uniform(0.07, 0.20))
                        sp_end = palm_p + np.array([math.cos(ang) * r_sp, math.sin(ang) * r_sp, float(self.rng.uniform(-0.08, 0.08))], dtype=np.float32)
                        self._fractal_bolt(palm_p, sp_end, segs, depth=2, jitter=0.20, thick=0.0042, intensity=1.0, hue=0.0, allow_branch=False)
        elif len(palms_uv) == 1:
            p0 = self.uv_to_world(palms_uv[0][0], palms_uv[0][1], -1.68)
            for _ in range(4):
                ang = float(self.rng.uniform(0, 2 * math.pi))
                r_sp = float(self.rng.uniform(0.08, 0.22))
                p1 = p0 + np.array([math.cos(ang) * r_sp, math.sin(ang) * r_sp, float(self.rng.uniform(-0.1, 0.1))], dtype=np.float32)
                self._fractal_bolt(p0, p1, segs, depth=2, jitter=0.20, thick=0.0048, intensity=1.10, hue=0.0, allow_branch=False)

        # 2. Delicate crawling shoulder lightning during Thor Awakening
        if body_arcs:
            for _ in range(4):
                u0 = float(self.rng.uniform(0.32, 0.68))
                v0 = float(self.rng.uniform(0.18, 0.68))
                u1 = u0 + float(self.rng.uniform(-0.13, 0.13))
                v1 = v0 + float(self.rng.uniform(-0.13, 0.16))
                self._fractal_bolt(self.uv_to_world(u0, v0, -1.86), self.uv_to_world(u1, v1, -1.84),
                                   segs, depth=3, jitter=0.16, thick=0.0048, intensity=1.10, hue=0.0, allow_branch=False)

        # 3. Vertical Bifrost prismatic energy lightning bolts
        if bifrost_bolts:
            for k in range(5):
                xo = float(self.rng.uniform(-0.09, 0.09))
                top = self.uv_to_world(self.bifrost_x + xo, 1.15, -1.78)
                bot = self.uv_to_world(self.bifrost_x + xo * 0.85, -0.15, -1.78)
                self._fractal_bolt(top, bot, segs, depth=4, jitter=0.11, thick=0.0085, intensity=1.35, hue=1.0 + (k % 5) * 0.22, allow_branch=True)

        # 4. Active sky thunderbolts
        alive_bursts = []
        for (bp0, bp1, exp_t, bth, bhue, bjit) in self.burst_bolts:
            if now < exp_t:
                alive_bursts.append((bp0, bp1, exp_t, bth, bhue, bjit))
                fade = min(1.0, (exp_t - now) / 0.12)
                self._fractal_bolt(bp0, bp1, segs, depth=4, jitter=bjit, thick=bth, intensity=1.65 * fade, hue=bhue, allow_branch=True)
        self.burst_bolts = alive_bursts

        bolt_arr = np.array(segs, dtype=np.float32) if segs else np.zeros((0, 9), dtype=np.float32)

        # 5. Fully vectorized slanted 3D Storm Rain (sub-millisecond NumPy!)
        if rain_active and self.storm_alpha > 0.08:
            self.rain_pos[:, 1] -= self.rain_spd * dt
            self.rain_pos[:, 0] -= self.rain_spd * 0.22 * dt
            wrap = self.rain_pos[:, 1] < -1.55
            if np.any(wrap):
                cnt = int(np.sum(wrap))
                self.rain_pos[wrap, 1] = 1.55 + self.rng.uniform(0.0, 0.4, cnt)
                self.rain_pos[wrap, 0] = self.rng.uniform(-2.4, 2.8, cnt)
            rain_arr = np.empty((self.n_rain, 9), dtype=np.float32)
            rain_arr[:, 0:3] = self.rain_pos
            rain_arr[:, 3] = self.rain_pos[:, 0] - 0.022
            rain_arr[:, 4] = self.rain_pos[:, 1] - 0.11
            rain_arr[:, 5] = self.rain_pos[:, 2]
            rain_arr[:, 6] = 0.0017
            rain_arr[:, 7] = 0.18 * self.storm_alpha
            rain_arr[:, 8] = 0.35
            return np.vstack([bolt_arr, rain_arr]) if len(bolt_arr) > 0 else rain_arr

        return bolt_arr
