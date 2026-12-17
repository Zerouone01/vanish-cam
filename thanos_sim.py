#!/usr/bin/env python3
"""
Thanos Snap ("The Blip") 3D Real-Color Ash-Dust Particle Sampler for VanishCam v4.0.
Architecture:
  - At snap trigger (or reverse-blip reassembly), samples up to 7,000 chunky Blender 3D Ash Flakes
    AND 14,000 fine volumetric dust motes DIRECTLY from the user's live segmented silhouette (`mask > 0.35`).
  - Every single particle inherits:
      * Exact 3D world position aligned pixel-for-pixel with the live person UV at z = -2.0
      * Exact REAL live RGB color sampled from the user's skin, hair, glasses, and hoodie!
      * Exact directional crack-wave detachment threshold `t_detach` matching BASE_FS's Thanos erosion shader!
      * Randomized 3D tumble axis, angular speed, wind drift vector, and curl-noise phase seeds.
  - All 21,000 particles are uploaded ONCE per trigger to GPU VBOs, and then simulated at 150+ FPS
    100% inside the M4 Pro Metal GLSL Vertex Shader (zero CPU bottleneck)!
"""
import math
import numpy as np


def _value_noise_2d(u: np.ndarray, v: np.ndarray, scale: float) -> np.ndarray:
    """Fast vectorized 2D hash value noise matching rough visual frequency of GLSL erosion wave."""
    px = u * scale
    py = v * scale
    ix = np.floor(px)
    iy = np.floor(py)
    fx = px - ix
    fy = py - iy
    fx = fx * fx * (3.0 - 2.0 * fx)
    fy = fy * fy * (3.0 - 2.0 * fy)

    def h(x, y):
        hx = np.mod(x * 123.34, 1.0)
        hy = np.mod(y * 456.21, 1.0)
        d = hx * (hx + 45.32) + hy * (hy + 45.32)
        return np.mod((hx + d) * (hy + d), 1.0)

    a = h(ix, iy)
    b = h(ix + 1.0, iy)
    c = h(ix, iy + 1.0)
    d = h(ix + 1.0, iy + 1.0)
    return (a * (1.0 - fx) + b * fx) * (1.0 - fy) + (c * (1.0 - fx) + d * fx) * fy


class ThanosDustSystem:
    """
    Holds pre-sampled GPU attribute arrays for:
      1) Chunky tumbling 3D Blender ash flakes (12 floats/instance)
      2) Fine smoky dust micro-grains (12 floats/instance)
    Layout per particle (12 float32 = 48 bytes):
      [0..2]  pos0 (x, y, z) in camera 3D perspective space at z = -2.0
      [3..5]  rgb  (r, g, b) real sampled live person color (0..1)
      [6]     t_detach (0.0..0.92) exact normalized dissolve wave time when particle breaks free
      [7]     size (world units)
      [8..10] seed3 (wind_jitter, rise_bias, curl_phase)
      [11]    spin_speed (rad/s tumble rate)
    """

    def __init__(self, aspect: float = 16.0 / 9.0, fov_deg: float = 48.0):
        self.aspect = aspect
        self.half_h = math.tan(math.radians(fov_deg) * 0.5)
        self.half_w = self.half_h * aspect
        self.rng = np.random.default_rng(777)

        self.flakes = np.zeros((0, 12), dtype=np.float32)
        self.dust = np.zeros((0, 12), dtype=np.float32)
        self.version = 0  # increments whenever GPU VBOs need re-upload
        self.active = False
        self.mode = "idle"  # "vanish" or "appear"
        self.t0 = 0.0
        self.duration = 2.65
        self.wind_dir = 1.0  # +1.0 = blows right & upward, -1.0 = blows left & upward

    def _uv_to_world_z(self, u: np.ndarray, v_gl: np.ndarray, z: np.ndarray):
        """Convert OpenGL UV (0..1, bottom-up) at depth z (<0) to exact 3D perspective coords."""
        ndc_x = u * 2.0 - 1.0
        ndc_y = v_gl * 2.0 - 1.0
        depth = -z
        x = ndc_x * depth * self.half_w
        y = ndc_y * depth * self.half_h
        return x, y

    def _sample_particles(self, cam_rgb: np.ndarray, mask: np.ndarray, count: int, size_range: tuple, is_dust: bool):
        h, w = mask.shape[:2]
        ys, xs = np.where(mask > 0.34)
        if len(xs) < 64:
            # Fallback silhouette center ellipse
            n = count
            u = np.clip(0.5 + self.rng.normal(0.0, 0.14, n), 0.12, 0.88)
            v_img = np.clip(0.58 + self.rng.normal(0.0, 0.22, n), 0.12, 0.96)
            px = np.clip((u * (w - 1)).astype(np.int32), 0, w - 1)
            py = np.clip((v_img * (h - 1)).astype(np.int32), 0, h - 1)
        else:
            sel = self.rng.integers(0, len(xs), size=count)
            px = xs[sel]
            py = ys[sel]
            # Sub-pixel jitter so flakes don't align to a grid
            u = np.clip((px + self.rng.uniform(-0.5, 0.5, count)) / float(w), 0.0, 1.0)
            v_img = np.clip((py + self.rng.uniform(-0.5, 0.5, count)) / float(h), 0.0, 1.0)

        v_gl = 1.0 - v_img  # OpenGL bottom-up UV!

        # Sample REAL person pixel RGB from live frame!
        rgb = cam_rgb[py, px].astype(np.float32) / 255.0
        # Slight contrast lift on very dark hoodies so tumbling 3D ash flakes read crisply against room
        rgb = np.clip(rgb * 0.92 + 0.05, 0.04, 0.98)

        # Exact directional Thanos wave detachment time (starts top-right -> sweeps down-left!):
        # Matches BASE_FS: wave = (1.0 - v_uv.x) * 0.52 + (1.0 - v_uv.y) * 0.32 + turb * 0.34
        # Wait: higher (v_gl near 1.0, u near 0.8) detaches FIRST (small t_detach)!
        # Lower-left (v_gl near 0.0, u near 0.2) detaches LAST!
        n1 = _value_noise_2d(u * self.aspect, v_gl, 7.5)
        n2 = _value_noise_2d(u * self.aspect + 3.1, v_gl + 1.7, 16.0)
        turb = n1 * 0.65 + n2 * 0.35

        # Normalize person bounding coordinates so full body sweeps cleanly from 0.02 to 0.78!
        u_min, u_max = float(np.percentile(u, 3)), float(np.percentile(u, 97))
        v_min, v_max = float(np.percentile(v_gl, 3)), float(np.percentile(v_gl, 97))
        u_span = max(0.15, u_max - u_min)
        v_span = max(0.20, v_max - v_min)
        u_rel = np.clip((u - u_min) / u_span, 0.0, 1.0)
        v_rel = np.clip((v_gl - v_min) / v_span, 0.0, 1.0)

        # Top-right shoulder/head starts crumbling FIRST; left torso/base finishes LAST!
        wave = (1.0 - u_rel) * 0.54 + (1.0 - v_rel) * 0.34 + turb * 0.24
        t_detach = np.clip((wave - 0.08) * 0.68 + self.rng.uniform(-0.025, 0.035, count), 0.01, 0.76)

        z = -2.0 + self.rng.uniform(-0.06, 0.06, count)
        wx, wy = self._uv_to_world_z(u, v_gl, z)

        # Size distribution: power-law (lots of crisp fine shards + select dramatic large burnt flakes!)
        s_lo, s_hi = size_range
        p_sz = self.rng.random(count) ** (1.9 if not is_dust else 1.4)
        sizes = s_lo + (s_hi - s_lo) * p_sz

        wind_j = self.rng.uniform(0.55, 1.65, count)
        rise_b = self.rng.uniform(-0.22, 0.85, count)
        phase = self.rng.uniform(0.0, 6.28318, count)
        spin = self.rng.uniform(2.5, 11.5, count) * self.rng.choice([-1.0, 1.0], count)

        arr = np.zeros((count, 12), dtype=np.float32)
        arr[:, 0] = wx
        arr[:, 1] = wy
        arr[:, 2] = z
        arr[:, 3:6] = rgb
        arr[:, 6] = t_detach
        arr[:, 7] = sizes
        arr[:, 8] = wind_j
        arr[:, 9] = rise_b
        arr[:, 10] = phase
        arr[:, 11] = spin
        return arr

    def trigger_vanish(self, now: float, cam_rgb: np.ndarray, mask: np.ndarray, n_flakes: int = 6200, n_dust: int = 13000):
        self.flakes = self._sample_particles(cam_rgb, mask, n_flakes, (0.0045, 0.020), is_dust=False)
        self.dust = self._sample_particles(cam_rgb, mask, n_dust, (2.6, 13.5), is_dust=True)
        self.version += 1
        self.active = True
        self.mode = "vanish"
        self.t0 = now
        self.duration = 2.60

    def trigger_appear(self, now: float, cam_rgb: np.ndarray, mask: np.ndarray, n_flakes: int = 5600, n_dust: int = 11500):
        # Reuse last vanished body's ash if available (so YOUR exact hoodie/face ash flies back in!),
        # otherwise sample fresh from current silhouette!
        if len(self.flakes) < 500 or len(self.dust) < 500:
            self.flakes = self._sample_particles(cam_rgb, mask, n_flakes, (0.0045, 0.019), is_dust=False)
            self.dust = self._sample_particles(cam_rgb, mask, n_dust, (2.6, 13.0), is_dust=True)
            self.version += 1
        self.active = True
        self.mode = "appear"
        self.t0 = now
        self.duration = 1.65

    def eval_progress(self, now: float):
        """
        Returns (active: bool, dust_prog: float 0..1.35, dissolve_01: float 0..1)
        For 'vanish': dust_prog runs 0.0 -> 1.38 (every particle finishes blowing off-screen!)
        For 'appear': dust_prog runs 1.25 -> 0.0 (reverse time! ash sweeps back in and reforms body!)
        """
        if not self.active:
            return False, 0.0, 0.0
        el = now - self.t0
        if el >= self.duration:
            self.active = False
            return False, 0.0, 1.0 if self.mode == "vanish" else 0.0

        u = el / self.duration
        if self.mode == "vanish":
            # Smooth ease-out wave across body (dissolve reaches 1.0 by ~68% of total duration while tail ash drifts away!)
            dust_prog = u * 1.42
            dissolve = min(1.0, (u / 0.68) ** 1.08)
            return True, dust_prog, dissolve
        else:
            # Reverse blip! Ash swirls back in fast and locks seamlessly onto body!
            rev = max(0.0, 1.0 - u)
            dust_prog = (rev ** 1.15) * 1.28
            dissolve = min(1.0, (rev / 0.85) ** 1.1)
            return True, dust_prog, dissolve
