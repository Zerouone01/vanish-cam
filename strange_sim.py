#!/usr/bin/env python3
"""
Doctor Strange Sling-Ring 3D Ballistic Molten Spark Physics Engine for VanishCam v4.0.
Simulates up to 3,600+ glowing 3D velocity-streaked molten sparks at 60+ FPS using pure vectorized NumPy:
  - Tangential high-speed launch off the spinning fiery portal ring perimeter
  - True downward gravitational acceleration -> iconic parabolic Doctor Strange spark showers!
  - Simulated lower-frame desk/floor spark bounce!
  - Live hand-drawn fingertip spark stream when tracing a circle in the air!
  - Temperature cooling ramp (white-hot -> blazing gold -> deep ember orange -> dark fade)
"""
import math
import numpy as np


class StrangePortalSim:
    """
    Manages the live 3D state of Doctor Strange's Sling-Ring Portal AND its ballistic spark cloud.
    Portal coordinates are stored in OpenGL bottom-up UV space:
      center = (cx, cy) in 0..1
      radius = normalized Y-radius (e.g., 0.34 = huge dramatic portal framing torso & head!)
    """

    MAX_SPARKS = 3600

    def __init__(self, aspect: float = 16.0 / 9.0, fov_deg: float = 48.0):
        self.aspect = aspect
        self.half_h = math.tan(math.radians(fov_deg) * 0.5)
        self.half_w = self.half_h * aspect
        self.rng = np.random.default_rng(1337)

        # Portal transform state
        self.cx = 0.50
        self.cy = 0.52
        self.radius = 0.0          # current rendered radius (0.0 .. 0.38)
        self.target_radius = 0.36
        self.intensity = 0.0       # fire ring brightness (0..1.4)
        self.portal_alpha = 0.0    # inner dimension window alpha (0..1)
        self.mandala_alpha = 0.0   # 3D Blender Eldritch mandala visibility
        self.spin_angle = 0.0
        self.spin_speed = 9.5      # rad/s fiery rotation!
        self.draw_arc = 1.0        # 0..1 partial arc while drawing, 1.0 when closed full ring!
        self.is_front = False      # False = behind person (real body occlusion!), True = swallowing person!

        # Ballistic 3D Spark SoA pool (fast vectorized NumPy!)
        N = self.MAX_SPARKS
        self.pos = np.zeros((N, 3), dtype=np.float32)
        self.vel = np.zeros((N, 3), dtype=np.float32)
        self.age = np.full(N, 99.0, dtype=np.float32)
        self.life = np.ones(N, dtype=np.float32)
        self.size = np.full(N, 0.015, dtype=np.float32)
        self.heat = np.ones(N, dtype=np.float32)
        self.cursor = 0
        self.last_t = None

    def uv_to_world(self, u: float, v_gl: float, z: float = -2.0):
        ndc_x = u * 2.0 - 1.0
        ndc_y = v_gl * 2.0 - 1.0
        d = -z
        return ndc_x * d * self.half_w, ndc_y * d * self.half_h, z

    def _alloc_indices(self, count: int) -> np.ndarray:
        count = min(count, self.MAX_SPARKS)
        idx = (np.arange(count) + self.cursor) % self.MAX_SPARKS
        self.cursor = (self.cursor + count) % self.MAX_SPARKS
        return idx

    def emit_fingertip(self, u: float, v_gl: float, vx_uv: float, vy_uv: float, count: int = 24, boost: float = 1.0):
        """Emit crackling golden Sling-Ring sparks directly from Yaroslav's moving fingertip in 3D!"""
        if count <= 0:
            return
        idx = self._alloc_indices(count)
        wx, wy, wz = self.uv_to_world(u, v_gl, -1.75)

        self.pos[idx, 0] = wx + self.rng.normal(0.0, 0.016, count)
        self.pos[idx, 1] = wy + self.rng.normal(0.0, 0.016, count)
        self.pos[idx, 2] = wz + self.rng.uniform(-0.08, 0.08, count)

        # Follow fingertip tangent + fiery starburst scatter
        bvx = vx_uv * self.half_w * 2.8
        bvy = vy_uv * self.half_h * 2.8
        ang = self.rng.uniform(0.0, 2.0 * math.pi, count)
        spd = self.rng.uniform(0.35, 1.85, count) * boost
        self.vel[idx, 0] = bvx + np.cos(ang) * spd
        self.vel[idx, 1] = bvy + np.sin(ang) * spd + self.rng.uniform(0.05, 0.45, count)
        self.vel[idx, 2] = self.rng.uniform(-0.55, 0.75, count)

        self.age[idx] = 0.0
        self.life[idx] = self.rng.uniform(0.18, 0.56, count)
        self.size[idx] = self.rng.uniform(0.008, 0.022, count) * (0.85 + 0.3 * boost)
        self.heat[idx] = self.rng.uniform(0.85, 1.35, count)

    def emit_portal_ring(self, count: int = 85, burst_mult: float = 1.0, z_plane: float = -2.0):
        """Emit authentic tangential showers of molten sparks flying off the spinning portal rim!"""
        if count <= 0 or self.radius < 0.02:
            return
        idx = self._alloc_indices(count)
        cx_w, cy_w, cz_w = self.uv_to_world(self.cx, self.cy, z_plane)
        r_world = self.radius * 2.0 * (-z_plane) * self.half_h

        # Angles around active arc (full 2*pi when open, partial arc while drawing!)
        max_a = 2.0 * math.pi * max(0.12, min(1.0, self.draw_arc))
        ang = self.spin_angle + self.rng.uniform(0.0, max_a, count)
        # Slight radial thickness for multi-layered fiery ring look
        r_j = r_world * self.rng.uniform(0.955, 1.045, count)

        ca = np.cos(ang)
        sa = np.sin(ang)
        self.pos[idx, 0] = cx_w + ca * r_j
        self.pos[idx, 1] = cy_w + sa * r_j
        self.pos[idx, 2] = cz_w + self.rng.uniform(-0.10, 0.14, count)

        # Tangential velocity (-sin, cos) + slight outward centrifugal spray!
        # Doctor Strange signature: crisp individual golden needle streaks arcing under gravity!
        tan_spd = self.rng.uniform(1.35, 3.85, count) * burst_mult * (0.55 + 0.55 * (self.radius / 0.36))
        out_spd = self.rng.uniform(-0.10, 0.85, count) * burst_mult
        self.vel[idx, 0] = (-sa * tan_spd + ca * out_spd) + self.rng.normal(0.0, 0.20, count)
        self.vel[idx, 1] = (ca * tan_spd + sa * out_spd) + self.rng.normal(0.0, 0.20, count)
        self.vel[idx, 2] = self.rng.uniform(-0.40, 0.85, count) * burst_mult

        self.age[idx] = 0.0
        self.life[idx] = self.rng.uniform(0.20, 0.68, count)
        # Razor-sharp fine molten spark needles (prevents white blowout so every spark reads crisply!)
        p_sz = self.rng.random(count) ** 2.2
        self.size[idx] = 0.0038 + 0.0115 * p_sz
        self.heat[idx] = self.rng.uniform(0.55, 1.15, count)

    def emit_shock_burst(self, count: int = 360, z_plane: float = -1.90):
        """Big dramatic ignition or collapse starburst of sparks!"""
        self.emit_portal_ring(count=count, burst_mult=1.55, z_plane=z_plane)

    def step(self, now: float, active_ring_emit: int = 0, ring_z: float = -2.0):
        """Advance ballistic spark physics (gravity + drag + desk bounce) and spin angle."""
        if self.last_t is None:
            dt = 1.0 / 30.0
        else:
            dt = min(0.05, max(0.001, now - self.last_t))
        self.last_t = now

        self.spin_angle += self.spin_speed * dt

        if active_ring_emit > 0 and self.radius > 0.025:
            self.emit_portal_ring(count=active_ring_emit, burst_mult=1.0, z_plane=ring_z)

        alive = self.age < self.life
        if not np.any(alive):
            return

        self.age[alive] += dt
        # Real gravity pulls golden sparks into gorgeous parabolic Doctor Strange arcs!
        self.vel[alive, 1] -= 4.35 * dt
        # Subtle aerodynamic drag so fast streaks fan out organically
        drag = math.exp(-1.15 * dt)
        self.vel[alive] *= drag
        self.pos[alive] += self.vel[alive] * dt

        # Subtle bottom-edge floor/desk spark bounce!
        floor_y = -0.86 * (-self.pos[:, 2]) * self.half_h
        hit_floor = alive & (self.pos[:, 1] < floor_y) & (self.vel[:, 1] < 0.0)
        if np.any(hit_floor):
            self.pos[hit_floor, 1] = floor_y[hit_floor]
            self.vel[hit_floor, 1] *= -0.42
            self.vel[hit_floor, 0] *= 0.80

    def build_spark_instances(self) -> np.ndarray:
        """
        Pack all alive sparks into float32 (M, 9) array for GPU oriented streak rendering:
          [0..2] pos (x, y, z)
          [3..5] vel (vx, vy, vz) -> vertex shader stretches quad cleanly along 3D velocity vector!
          [6]    width/size
          [7]    norm_age (0..1) -> temperature color ramp & fade
          [8]    heat boost
        """
        alive = self.age < self.life
        if not np.any(alive):
            return np.zeros((0, 9), dtype=np.float32)

        p = self.pos[alive]
        v = self.vel[alive]
        s = self.size[alive]
        na = np.clip(self.age[alive] / np.maximum(self.life[alive], 0.05), 0.0, 1.0)
        h = self.heat[alive]

        out = np.empty((len(p), 9), dtype=np.float32)
        out[:, 0:3] = p
        out[:, 3:6] = v
        out[:, 6] = s
        out[:, 7] = na
        out[:, 8] = h
        return out
