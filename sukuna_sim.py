#!/usr/bin/env python3
"""
Sukuna Cleave / Dismantle 3D Slash & Malevolent Shrine Embers Simulator for VanishCam v5.0.
Manages:
  1. Blazing 3D Blender sculpted crescent blade slashes (`slash_arc_mesh.npz`) ripping across space!
     - Triggered both by rapid-fire Cleave/Dismantle barrage (vanish/appear) AND live hand-swipe flicks!
  2. Live screen-space slice offset bands (for GLSL space-cutting distortion along active slash angles!)
  3. Swirling dark crimson cursed embers rising inside Malevolent Shrine!
"""
import math
import numpy as np


class SukunaSlashSim:
    """
    Packed 3D Slash instance layout (10 floats):
      [0..2] center_pos (x, y, z) in camera 3D perspective space
      [3]    roll_angle (radians in screen plane — slash cut angle!)
      [4]    tilt_y     (3D blade pitch toward camera)
      [5]    scale_len  (world length of crescent slash)
      [6]    scale_w    (world thickness/arc depth)
      [7]    prog       (0..1 travel & flash progress)
      [8]    intensity  (brightness)
      [9]    style_id   (0.0 = blazing white-crimson Dismantle, 1.0 = deep blood-red Cleave!)
    """

    def __init__(self, aspect: float = 16.0 / 9.0, fov_deg: float = 48.0):
        self.aspect = aspect
        self.half_h = math.tan(math.radians(fov_deg) * 0.5)
        self.half_w = self.half_h * aspect
        self.rng = np.random.default_rng(666)

        self.shrine_alpha = 0.0     # 0..1 Malevolent Shrine dark crimson background intensity
        self.marks_alpha = 0.0      # 0..1 Sukuna face-tracked black cursed markings & crimson eyes
        self.slice_amount = 0.0     # 0..1 GLSL multi-band space-slicing pixel offset!
        self.slice_angle = 0.28     # radians dominant slice direction (updates on live hand swipe!)
        self.flick_slice = 0.0      # brief screen slice shock when hand-swiping!

        # Active 3D crescent slashes: list of dicts
        self.slashes = []

        # Rising glowing crimson cursed embers in Malevolent Shrine (280 floating embers!)
        self.n_embers = 280
        self.emb_pos = np.column_stack([
            self.rng.uniform(-2.4, 2.4, self.n_embers),
            self.rng.uniform(-1.4, 1.4, self.n_embers),
            self.rng.uniform(-2.6, -1.75, self.n_embers),
        ]).astype(np.float32)
        self.emb_vel = np.column_stack([
            self.rng.uniform(-0.22, 0.22, self.n_embers),
            self.rng.uniform(0.28, 0.92, self.n_embers),
            self.rng.uniform(-0.08, 0.14, self.n_embers),
        ]).astype(np.float32)
        self.emb_phase = self.rng.uniform(0.0, 6.283, self.n_embers).astype(np.float32)
        self.last_t = None

    def uv_to_world(self, u: float, v_gl: float, z: float = -1.75):
        ndc_x = u * 2.0 - 1.0
        ndc_y = v_gl * 2.0 - 1.0
        d = -z
        return ndc_x * d * self.half_w, ndc_y * d * self.half_h, z

    def spawn_slash(self, now: float, u: float, v_gl: float, angle: float,
                    length: float = 0.85, dur: float = 0.24, style: float = 0.0, z: float = -1.72):
        wx, wy, wz = self.uv_to_world(u, v_gl, z)
        self.slashes.append({
            "t0": now,
            "dur": dur,
            "pos": np.array([wx, wy, wz], dtype=np.float32),
            "angle": float(angle),
            "tilt": float(self.rng.uniform(-0.35, 0.35)),
            "len": float(length),
            "w": float(length * self.rng.uniform(0.32, 0.52)),
            "style": float(style),
        })

    def spawn_hand_flick_slash(self, now: float, u: float, v_gl: float, vx: float, vy: float):
        """Instant live Dismantle slash ripping across the screen along Yaroslav's hand swipe!"""
        ang = math.atan2(vy, vx * self.aspect)
        self.slice_angle = ang
        self.flick_slice = 1.0
        # Main razor white-crimson crescent + twin parallel shock slash!
        self.spawn_slash(now, u, v_gl, ang, length=1.35, dur=0.28, style=0.0, z=-1.62)
        self.spawn_slash(now, u + 0.03, v_gl - 0.02, ang + 0.08, length=1.05, dur=0.24, style=1.0, z=-1.65)

    def spawn_cleave_barrage(self, now: float, count: int = 18, span_sec: float = 0.65):
        """Schedules an iconic cross-hatched Sukuna Cleave / Dismantle slash storm across the body!"""
        for i in range(count):
            t_start = now + (i / float(max(1, count))) * span_sec + float(self.rng.uniform(0.0, 0.03))
            u = float(self.rng.uniform(0.28, 0.72))
            v = float(self.rng.uniform(0.18, 0.84))
            # Sharp crisscross diagonal & horizontal cuts
            base_a = self.rng.choice([-0.52, -0.22, 0.05, 0.30, 0.58, 2.65])
            ang = float(base_a + self.rng.uniform(-0.14, 0.14))
            length = float(self.rng.uniform(0.75, 1.48))
            style = 0.0 if (i % 3 != 0) else 1.0
            self.slashes.append({
                "t0": t_start,
                "dur": float(self.rng.uniform(0.20, 0.30)),
                "pos": np.array(self.uv_to_world(u, v, float(self.rng.uniform(-1.78, -1.58))), dtype=np.float32),
                "angle": ang,
                "tilt": float(self.rng.uniform(-0.38, 0.38)),
                "len": length,
                "w": length * float(self.rng.uniform(0.28, 0.46)),
                "style": style,
            })

    def step(self, now: float):
        if self.last_t is None:
            dt = 1.0 / 30.0
        else:
            dt = min(0.05, max(0.001, now - self.last_t))
        self.last_t = now

        # Decay live hand-swipe slice impulse smoothly
        self.flick_slice = max(0.0, self.flick_slice - dt * 4.5)

        # Update rising glowing crimson cursed embers
        if self.shrine_alpha > 0.04 or len(self.slashes) > 0:
            self.emb_pos[:, 0] += (self.emb_vel[:, 0] + 0.18 * np.sin(now * 2.2 + self.emb_phase)) * dt
            self.emb_pos[:, 1] += self.emb_vel[:, 1] * dt
            wrap = self.emb_pos[:, 1] > 1.48
            if np.any(wrap):
                cnt = int(np.sum(wrap))
                self.emb_pos[wrap, 1] = -1.42 - self.rng.uniform(0.0, 0.2, cnt)
                self.emb_pos[wrap, 0] = self.rng.uniform(-2.4, 2.4, cnt)

        # Prune expired slashes
        self.slashes = [s for s in self.slashes if now < s["t0"] + s["dur"]]

    def build_slash_instances(self, now: float) -> np.ndarray:
        rows = []
        for s in self.slashes:
            if now < s["t0"]:
                continue
            p = (now - s["t0"]) / max(0.05, s["dur"])
            if p >= 1.0:
                continue
            # Razor-fast flash-in, crisp streak sweep along blade normal, clean fade!
            inten = math.sin(min(1.0, p) * math.pi) ** 0.55 * 1.65
            # Slight forward travel along cut normal
            nx = -math.sin(s["angle"])
            ny = math.cos(s["angle"])
            travel = (p - 0.35) * 0.28
            px = float(s["pos"][0]) + nx * travel
            py = float(s["pos"][1]) + ny * travel
            pz = float(s["pos"][2])
            rows.append((px, py, pz, s["angle"], s["tilt"], s["len"], s["w"], p, inten, s["style"]))
        if not rows:
            return np.zeros((0, 10), dtype=np.float32)
        return np.array(rows, dtype=np.float32)

    def build_ember_segments(self) -> np.ndarray:
        """Pack crimson cursed embers into the shared 9-float streak format for HDR additive glow!"""
        if self.shrine_alpha <= 0.04:
            return np.zeros((0, 9), dtype=np.float32)
        out = np.empty((self.n_embers, 9), dtype=np.float32)
        out[:, 0:3] = self.emb_pos
        out[:, 3:6] = self.emb_vel
        out[:, 6] = 0.0075
        out[:, 7] = 0.68  # rich deep crimson-ember color end of blackbody curve!
        out[:, 8] = 0.95 * self.shrine_alpha
        return out
