#!/usr/bin/env python3
"""
ModernGL Multi-Effect Cinema GPU Renderer for VanishCam v4.0.
Runs natively on Apple Silicon M4 Pro via OpenGL 4.1 Core (Metal backend):
  - Mode 0 (Itachi)  : Eyelid-clipped Sharingan + ink dissolve + 3D Blender articulated crows & feathers (MSAA + Motion Blur) + Tsukuyomi flash
  - Mode 1 (Thanos)  : Directional charred-wave dissolve + 5,800+ real-color tumbling 3D Blender ash flakes + 12,000 fine GPU wind dust motes
  - Mode 2 (Strange) : Real-time hand-drawn Sling-Ring fire portal + IMAX Kamar-Taj 3D parallax window + true foreground body occlusion +
                       warm silhouette firelight rim + 3D Blender Eldritch Mandala + 3,600 ballistic velocity-streaked molten sparks!
"""
import math
import os
import sys
import numpy as np
from PIL import Image
import moderngl

def _resource_base() -> str:
    if getattr(sys, "frozen", False):
        return getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))

BASE = _resource_base()
ASSETS = os.path.join(BASE, "assets")


def perspective_matrix(fov_deg: float, aspect: float, near: float = 0.1, far: float = 40.0) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def _set_u(prog, name: str, val):
    if name in prog:
        prog[name].value = val


# ------------------------------------------------------------------------------
# GLSL SHADERS (OpenGL 4.1 Core — Apple Metal compatible!)
# ------------------------------------------------------------------------------
QUAD_VS = """
#version 410 core
in vec2 in_pos;
out vec2 v_uv;
void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

BASE_FS = """
#version 410 core
in vec2 v_uv;
out vec4 fragColor;

uniform sampler2D u_cam;
uniform sampler2D u_plate;
uniform sampler2D u_mask;
uniform sampler2D u_sharingan;
uniform sampler2D u_portal_world;
uniform sampler2D u_shrine_world;

uniform int   u_effect_mode;  // 0=Itachi, 1=Thanos, 2=Strange, 3=Thor, 4=Sukuna
uniform float u_time;
uniform float u_dissolve;     // 0.0 = visible, 1.0 = completely vanished into clean room plate
uniform float u_genjutsu;     // color grade / atmospheric mood intensity
uniform float u_eye_alpha;    // 0.0..1.0 Sharingan / Thor / Sukuna eye intensity
uniform float u_eye_spin;     // radians rotation
uniform vec4  u_eye_l;        // (cx, cy, iris_r_norm_y, eyelid_open_ratio) in UV (0..1, bottom-up)
uniform vec4  u_eye_r;
uniform vec4  u_face_frame;   // (cx, cy, inter_eye_scale_y, head_roll_rad)
uniform vec3  u_plate_gain;   // live per-channel exposure/AWB match for clean room plate
uniform float u_aspect;

uniform vec4  u_thanos_bounds;
uniform vec4  u_portal_geom;
uniform vec4  u_portal_fx;
uniform vec2  u_portal_par;
uniform vec4  u_thor_fx;      // (storm_alpha, thor_eye_alpha, bifrost_alpha, bifrost_x)
uniform vec4  u_sukuna_fx;    // (shrine_alpha, marks_alpha, slice_amount, slice_angle)

float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float vnoise2(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float fbm(vec2 p) {
    float v = 0.0;
    float a = 0.52;
    mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
    for (int i = 0; i < 4; i++) {
        v += a * vnoise2(p);
        p = rot * p * 2.07;
        a *= 0.5;
    }
    return v;
}

vec3 apply_sharingan(vec3 col, vec2 uv, vec4 eye, float alpha, float spin) {
    if (alpha <= 0.005 || eye.z <= 0.001 || eye.w <= 0.04) return col;
    vec2 d = uv - eye.xy;
    d.x *= u_aspect;
    float r = eye.z;
    float open_gate = smoothstep(0.04, 0.28, eye.w);
    float ey_h = max(0.10, eye.w) * r * 1.06;
    float ey_w = r * 1.88;
    float lid_oval = (d.x * d.x) / (ey_w * ey_w) + (d.y * d.y) / (ey_h * ey_h);
    float lid_mask = (1.0 - smoothstep(0.74, 1.04, lid_oval)) * open_gate;

    float dist = length(d) / r;
    float bloom = exp(-dist * dist * 2.15) * 0.28 * alpha * lid_mask;
    col += vec3(0.95, 0.05, 0.07) * bloom;

    if (dist < 1.12 && lid_mask > 0.01) {
        float c = cos(spin);
        float s = sin(spin);
        vec2 ruv = mat2(c, -s, s, c) * (d / (r * 1.08)) * 0.5 + 0.5;
        vec4 sh = texture(u_sharingan, clamp(ruv, 0.0, 1.0));
        float limbal = smoothstep(0.80, 1.02, dist) * (1.0 - smoothstep(1.02, 1.12, dist));
        vec3 iris_col = mix(sh.rgb, vec3(0.05, 0.01, 0.015), limbal * 0.68);
        float m = sh.a * alpha * lid_mask * 0.90;
        float lum = dot(col, vec3(0.299, 0.587, 0.114));
        vec3 spec = vec3(0.42) * smoothstep(0.68, 0.95, lum);
        vec3 lit_sh = iris_col * (0.94 + 0.22 * alpha) + spec;
        col = mix(col, lit_sh, m);
    }
    return col;
}

vec3 apply_glow_eye(vec3 col, vec2 uv, vec4 eye, float alpha, vec3 core_col, vec3 halo_col) {
    if (alpha <= 0.005 || eye.z <= 0.001 || eye.w <= 0.04) return col;
    vec2 d = uv - eye.xy;
    d.x *= u_aspect;
    float r = eye.z;
    float open_gate = smoothstep(0.04, 0.28, eye.w);
    float ey_h = max(0.10, eye.w) * r * 1.12;
    float ey_w = r * 1.95;
    float lid_oval = (d.x * d.x) / (ey_w * ey_w) + (d.y * d.y) / (ey_h * ey_h);
    float lid_mask = (1.0 - smoothstep(0.68, 1.05, lid_oval)) * open_gate;
    float dist = length(d) / r;

    // Electric / demonic bloom spilling subtly around socket & glasses
    float bloom = exp(-dist * dist * 0.95) * 0.55 * alpha * open_gate;
    col += halo_col * bloom;

    if (lid_mask > 0.01) {
        float iris_fill = (1.0 - smoothstep(0.65, 1.35, dist)) * lid_mask;
        float hot_center = exp(-dist * dist * 2.2) * lid_mask;
        vec3 lit = mix(halo_col * 1.15, core_col * 1.35, hot_center);
        col = mix(col, lit, clamp(iris_fill * alpha * 0.95, 0.0, 0.98));
    }
    return col;
}

vec3 apply_sukuna_marks(vec3 col, vec2 uv, vec4 ff, float alpha) {
    if (alpha <= 0.01 || ff.z <= 0.03) return col;
    vec2 d = uv - ff.xy;
    d.x *= u_aspect;
    float c = cos(-ff.w), s = sin(-ff.w);
    // Normalized face-locked space: eyes at (-0.5, 0) & (+0.5, 0), forehead +Y, nose/cheeks -Y!
    vec2 fp = (mat2(c, -s, s, c) * d) / ff.z;
    float ax = abs(fp.x);
    float fy = fp.y;

    float ink = 0.0;

    // 1. Iconic Sukuna forehead double curved crescent horns (fy ~ 0.42..0.92)
    float fh_arc1 = abs((fy - 0.52) - 0.28 * pow(ax / 0.58, 1.65));
    float fh_m1 = (1.0 - smoothstep(0.032, 0.056, fh_arc1)) * smoothstep(0.70, 0.56, ax) * smoothstep(0.10, 0.18, ax);
    ink = max(ink, fh_m1);

    // Central forehead cursed diamond / trident mark
    float ctr_d = abs(fp.x) * 1.55 + abs(fy - 0.62) * 0.82;
    float fh_ctr = 1.0 - smoothstep(0.10, 0.14, ctr_d);
    ink = max(ink, fh_ctr);

    // 2. Iconic Sukuna nose-bridge horizontal black stripe
    float nose_bar = (1.0 - smoothstep(0.16, 0.21, ax)) * (1.0 - smoothstep(0.030, 0.052, abs(fy + 0.08)));
    ink = max(ink, nose_bar);

    // 3. Secondary closed demonic under-eye curved slits (just below eyes!)
    float ue_y = (fy + 0.28) - 0.06 * pow((ax - 0.50) / 0.24, 2.0);
    float under_eye = (1.0 - smoothstep(0.022, 0.044, abs(ue_y))) * (1.0 - smoothstep(0.17, 0.24, abs(ax - 0.50)));
    ink = max(ink, under_eye);

    // 4. Twin curved cheek temple markings framing outer cheekbones
    float ch_arc = abs((ax - 0.88) + 0.16 * (fy + 0.25));
    float cheek_m = (1.0 - smoothstep(0.028, 0.050, ch_arc)) * (1.0 - smoothstep(0.24, 0.34, abs(fy + 0.34)));
    ink = max(ink, cheek_m);

    // 5. Lower cheek diagonal twin hash bars
    float ch2 = (1.0 - smoothstep(0.024, 0.044, abs((fy + 0.58) + 0.18 * (ax - 0.62)))) * (1.0 - smoothstep(0.18, 0.26, abs(ax - 0.65)));
    ink = max(ink, ch2);

    // Multiply-blend dark charcoal ink organically onto real skin shading!
    vec3 ink_col = col * vec3(0.08, 0.07, 0.09) + vec3(0.02, 0.015, 0.025);
    col = mix(col, ink_col, clamp(ink * alpha * 0.86, 0.0, 0.90));
    // Subtle crimson ember glint right inside the under-eye demonic slits!
    float slit_glow = (1.0 - smoothstep(0.008, 0.022, abs(ue_y))) * (1.0 - smoothstep(0.11, 0.16, abs(ax - 0.50)));
    col += vec3(0.95, 0.08, 0.12) * slit_glow * alpha * 0.65;
    return col;
}

void main() {
    vec2 tuv = vec2(v_uv.x, 1.0 - v_uv.y);
    vec3 cam_col   = texture(u_cam, tuv).rgb;
    vec3 plate_col = clamp(texture(u_plate, tuv).rgb * u_plate_gain, 0.0, 1.0);
    float raw_mask = texture(u_mask, tuv).r;

    // =========================================================================
    // MODE 0: ITACHI KARASU BUNSHIN (100% preserved!)
    // =========================================================================
    if (u_effect_mode == 0) {
        if (u_eye_alpha > 0.005) {
            cam_col = apply_sharingan(cam_col, v_uv, u_eye_l, u_eye_alpha, u_eye_spin);
            cam_col = apply_sharingan(cam_col, v_uv, u_eye_r, u_eye_alpha, -u_eye_spin);
        }

        vec3 col;
        if (u_dissolve <= 0.001) {
            col = cam_col;
        } else if (u_dissolve >= 0.999) {
            col = plate_col;
        } else {
            vec2 n_uv = vec2(v_uv.x * u_aspect, v_uv.y);
            float n = fbm(n_uv * 6.5 + vec2(0.0, -u_time * 1.1));
            float n2 = fbm(n_uv * 14.0 + vec2(u_time * 0.5, -u_time * 1.8));
            float turb = n * 0.68 + n2 * 0.32;

            float progress = u_dissolve * 1.32 - 0.06;
            float erode_val = raw_mask * (0.50 + 0.62 * turb) - progress;
            float person_vis = smoothstep(0.0, 0.10, erode_val);

            float smoke_band = smoothstep(-0.07, 0.01, erode_val) * (1.0 - smoothstep(0.01, 0.09, erode_val));
            smoke_band *= smoothstep(0.25, 0.72, raw_mask) * sin(clamp(u_dissolve, 0.0, 1.0) * 3.14159);

            float mask_cover = smoothstep(0.04, 0.25, raw_mask);
            float bg_mix = max(mask_cover * (1.0 - person_vis), smoothstep(0.86, 0.99, u_dissolve));
            col = mix(cam_col, plate_col, clamp(bg_mix, 0.0, 1.0));
            vec3 ink_smoke = vec3(0.025, 0.024, 0.038);
            col = mix(col, ink_smoke, clamp(smoke_band * 0.42, 0.0, 0.44));
        }

        if (u_genjutsu > 0.001) {
            float luma = dot(col, vec3(0.299, 0.587, 0.114));
            float red_keep = smoothstep(0.18, 0.45, col.r - max(col.g, col.b));
            vec3 desat = vec3(luma) * vec3(0.86, 0.89, 0.96);
            desat = clamp((desat - 0.45) * 1.24 + 0.40, 0.0, 1.0);
            float mix_g = u_genjutsu * (1.0 - 0.88 * red_keep);
            col = mix(col, desat, mix_g * 0.82);

            vec2 vc = (v_uv - 0.5) * vec2(u_aspect * 0.82, 1.0);
            float vig = smoothstep(0.32, 0.96, length(vc));
            col *= 1.0 - vig * 0.58 * u_genjutsu;
        }
        fragColor = vec4(col, 1.0);
        return;
    }

    // =========================================================================
    // MODE 1: THANOS SNAP (Directional Diagonal Cracked-Ash Erosion!)
    // =========================================================================
    if (u_effect_mode == 1) {
        vec3 col;
        if (u_dissolve <= 0.001) {
            col = cam_col;
        } else if (u_dissolve >= 0.999) {
            col = plate_col;
        } else {
            // Directional wave aligned to person bounds: top-right crumbles FIRST -> bottom-left LAST!
            float u_rel = clamp((v_uv.x - u_thanos_bounds.x) / max(0.15, u_thanos_bounds.y - u_thanos_bounds.x), 0.0, 1.0);
            float v_rel = clamp((v_uv.y - u_thanos_bounds.z) / max(0.20, u_thanos_bounds.w - u_thanos_bounds.z), 0.0, 1.0);

            vec2 n_uv = vec2(v_uv.x * u_aspect, v_uv.y);
            float coarse = fbm(n_uv * 7.5);
            float crack  = vnoise2(n_uv * 28.0) * 0.65 + vnoise2(n_uv * 64.0) * 0.35;
            float wave = (1.0 - u_rel) * 0.54 + (1.0 - v_rel) * 0.34 + coarse * 0.24 + crack * 0.08;

            // Sweep front advances cleanly from 0.0 -> 1.18 across body
            float front = u_dissolve * 1.18;
            float edge_val = wave - front;
            float person_vis = smoothstep(-0.025, 0.055, edge_val);

            // Authentic dry-ash charring strictly along active crumbling 6px fracture border!
            float char_band = (1.0 - smoothstep(0.0, 0.14, abs(edge_val))) * smoothstep(0.22, 0.72, raw_mask);
            float micro_fracture = smoothstep(0.56, 0.84, crack) * char_band;
            float luma_c = dot(cam_col, vec3(0.299, 0.587, 0.114));
            vec3 charred = mix(vec3(luma_c) * vec3(0.38, 0.35, 0.33), vec3(0.10, 0.09, 0.085), 0.58);
            // Tiny warm dusty cinder flecks deep inside active fractures (restrained & filmic!)
            vec3 ember_fleck = vec3(0.72, 0.42, 0.18) * smoothstep(0.76, 0.94, crack) * char_band * 0.38;
            vec3 eroded_person = mix(cam_col, charred, clamp(char_band * 0.85, 0.0, 0.92)) + ember_fleck;
            eroded_person = mix(eroded_person, plate_col, micro_fracture * 0.52);

            float mask_cover = smoothstep(0.04, 0.24, raw_mask);
            float bg_mix = max(mask_cover * (1.0 - person_vis), smoothstep(0.92, 0.995, u_dissolve));
            col = mix(eroded_person, plate_col, clamp(bg_mix, 0.0, 1.0));
        }

        // Subtle somber dusty Infinity-War atmospheric grade during active snap!
        if (u_genjutsu > 0.001) {
            float luma = dot(col, vec3(0.299, 0.587, 0.114));
            vec3 moody = mix(col, vec3(luma) * vec3(0.92, 0.95, 1.02), 0.34 * u_genjutsu);
            vec2 vc = (v_uv - 0.5) * vec2(u_aspect * 0.82, 1.0);
            float vig = smoothstep(0.36, 1.02, length(vc));
            col = moody * (1.0 - vig * 0.34 * u_genjutsu);
        }
        fragColor = vec4(col, 1.0);
        return;
    }

    // =========================================================================
    // MODE 2: DOCTOR STRANGE SLING-RING FIRE PORTAL
    // =========================================================================
    if (u_effect_mode == 2) {
        vec2 p_center = u_portal_geom.xy;
        float p_rad   = u_portal_geom.z;
        float p_alpha = u_portal_geom.w;
        float ring_i  = u_portal_fx.x;
        float spin    = u_portal_fx.y;
        float is_front = u_portal_fx.z;
        float draw_arc = u_portal_fx.w;

        vec2 dp = v_uv - p_center;
        vec2 dp_a = vec2(dp.x * u_aspect, dp.y);
        float dist = length(dp_a);
        float ang = atan(dp_a.y, dp_a.x);

        float ring_prox = (p_rad > 0.02) ? exp(-pow((dist - p_rad) / max(0.035, p_rad * 0.18), 2.0)) : 0.0;
        vec2 heat_off = vec2(
            vnoise2(dp_a * 18.0 + vec2(u_time * 3.8, -u_time * 2.4)) - 0.5,
            vnoise2(dp_a * 18.0 + vec2(-u_time * 2.9, u_time * 4.2)) - 0.5
        ) * 0.011 * ring_prox * ring_i;

        vec3 bg_room = clamp(texture(u_plate, clamp(tuv + heat_off, 0.0, 1.0)).rgb * u_plate_gain, 0.0, 1.0);
        vec3 live_scene = texture(u_cam, clamp(tuv + heat_off, 0.0, 1.0)).rgb;

        float edge_jitter = (fbm(vec2(ang * 3.2 - spin * 0.6, u_time * 2.2)) - 0.5) * 0.018 * ring_i;
        float eff_rad = max(0.001, p_rad + edge_jitter);
        float inside = (p_rad > 0.015) ? (1.0 - smoothstep(eff_rad - 0.014, eff_rad + 0.008, dist)) * p_alpha : 0.0;

        vec2 pw_uv = vec2(
            clamp(tuv.x + u_portal_par.x * 0.085 + heat_off.x * 0.65, 0.01, 0.99),
            clamp(tuv.y + u_portal_par.y * 0.055 + heat_off.y * 0.65, 0.01, 0.99)
        );
        vec3 portal_col = texture(u_portal_world, pw_uv).rgb;
        float inner_rim = smoothstep(0.66, 1.02, dist / eff_rad) * inside;
        portal_col *= (0.92 + 0.16 * inner_rim);
        portal_col += vec3(1.0, 0.48, 0.08) * inner_rim * 0.52 * ring_i;

        vec3 fire_glow = vec3(0.0);
        if (p_rad > 0.02 && ring_i > 0.01) {
            float norm_a = fract((ang - spin) / 6.2831853);
            float arc_m = (draw_arc >= 0.98) ? 1.0 : smoothstep(draw_arc + 0.08, max(0.0, draw_arc - 0.04), norm_a);
            float d_ring = abs(dist - eff_rad);
            float swirl = fbm(vec2(ang * 5.5 - spin * 1.5, dist * 18.0 - u_time * 3.5));
            float streaks = 0.52 + 0.48 * sin(ang * 18.0 - spin * 2.4 + swirl * 6.0);
            float core_band = exp(-pow(d_ring / (0.0052 + 0.0038 * swirl), 2.0));
            float mid_fire  = exp(-pow(d_ring / (0.022 + 0.014 * swirl), 2.0)) * (0.45 + 0.70 * swirl);
            float wide_glow = exp(-pow(d_ring / 0.090, 2.0)) * 0.34;
            vec3 c_hot  = vec3(1.0, 0.88, 0.48) * core_band * (0.95 * streaks);
            vec3 c_gold = vec3(1.0, 0.44, 0.05) * mid_fire * 0.95;
            vec3 c_warm = vec3(0.88, 0.24, 0.02) * wide_glow;
            fire_glow = (c_hot + c_gold + c_warm) * ring_i * arc_m;
        }

        float mask_cover = smoothstep(0.06, 0.30, raw_mask);
        float person_vis = 1.0;
        if (u_dissolve > 0.001) {
            if (u_dissolve >= 0.999) {
                person_vis = 0.0;
            } else {
                float swirl_n = fbm(dp_a * 8.0 + vec2(cos(spin), sin(spin)) * 1.4);
                float radial_wave = clamp(dist / max(0.18, p_rad + 0.10), 0.0, 1.0);
                float p_val = (1.0 - radial_wave * 0.45) * 0.65 + swirl_n * 0.48 - u_dissolve * 1.15;
                person_vis = smoothstep(-0.04, 0.09, p_val);
            }
        }

        vec3 room_bg = mix(live_scene, bg_room, clamp(mask_cover * (1.0 - person_vis) + smoothstep(0.85, 0.99, u_dissolve), 0.0, 1.0));
        room_bg += vec3(1.0, 0.40, 0.06) * ring_prox * 0.16 * ring_i;
        vec3 backdrop = mix(room_bg, portal_col, inside);

        vec3 person_col = cam_col;
        float sil_rim = smoothstep(0.08, 0.45, raw_mask) * (1.0 - smoothstep(0.45, 0.88, raw_mask));
        float near_portal = (p_rad > 0.02) ? (1.0 - smoothstep(p_rad * 0.4, p_rad * 1.85, dist)) : 0.0;
        person_col += vec3(1.0, 0.52, 0.12) * sil_rim * near_portal * ring_i * 0.52;

        if (u_dissolve > 0.01 && u_dissolve < 0.98) {
            float d_edge = person_vis * (1.0 - person_vis) * 4.0 * mask_cover;
            person_col += vec3(1.0, 0.62, 0.14) * d_edge * 1.35;
        }

        float fg_alpha = mask_cover * person_vis;
        vec3 col;
        if (is_front < 0.5) {
            vec3 bg_with_ring = backdrop + fire_glow * 0.92;
            col = mix(bg_with_ring, person_col, fg_alpha);
            col += fire_glow * (0.16 * (1.0 - fg_alpha * 0.55));
        } else {
            col = mix(backdrop, person_col, fg_alpha);
            col += fire_glow * 1.15;
        }
        fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
        return;
    }

    // =========================================================================
    // MODE 3: THOR GOD OF THUNDER (Electric Eyes + Dark Storm + Bifrost Pillar!)
    // =========================================================================
    if (u_effect_mode == 3) {
        float storm_a   = u_thor_fx.x;
        float th_eye_a  = u_thor_fx.y;
        float bif_a     = u_thor_fx.z;
        float bif_x     = u_thor_fx.w;

        // 1. Electric cyan-white glowing Thor God Eyes!
        if (th_eye_a > 0.005) {
            cam_col = apply_glow_eye(cam_col, v_uv, u_eye_l, th_eye_a, vec3(0.92, 0.99, 1.0), vec3(0.14, 0.72, 1.0));
            cam_col = apply_glow_eye(cam_col, v_uv, u_eye_r, th_eye_a, vec3(0.92, 0.99, 1.0), vec3(0.14, 0.72, 1.0));
        }

        float mask_cover = smoothstep(0.06, 0.28, raw_mask);
        // Upward vertical Bifrost energy beam sweep dissolve!
        float person_vis = 1.0;
        if (u_dissolve > 0.001) {
            if (u_dissolve >= 0.999) {
                person_vis = 0.0;
            } else {
                float beam_n = fbm(vec2(v_uv.x * 16.0, v_uv.y * 5.0 - u_time * 7.5));
                float v_wave = v_uv.y * 0.72 + beam_n * 0.35 - u_dissolve * 1.12;
                person_vis = smoothstep(-0.04, 0.08, v_wave);
            }
        }

        float bg_mix = max(mask_cover * (1.0 - person_vis), smoothstep(0.90, 0.995, u_dissolve));
        vec3 col = mix(cam_col, plate_col, clamp(bg_mix, 0.0, 1.0));

        // 2. Dark cinematic Nordic thunderstorm lighting behind User + electric blue rim on silhouette!
        if (storm_a > 0.005) {
            float fg_now = mask_cover * person_vis;
            vec3 storm_bg = col * vec3(0.42, 0.54, 0.80);
            float cloud_n = fbm(vec2(v_uv.x * 4.5 + u_time * 0.25, v_uv.y * 3.0));
            storm_bg += vec3(0.04, 0.12, 0.24) * cloud_n * (1.0 - fg_now);
            col = mix(col, storm_bg, storm_a * (1.0 - fg_now * 0.62));

            // Electric cyan storm rim light along the user's real shoulders & hair!
            float sil_rim = smoothstep(0.08, 0.45, raw_mask) * (1.0 - smoothstep(0.45, 0.88, raw_mask));
            col += vec3(0.28, 0.82, 1.0) * sil_rim * person_vis * storm_a * 0.62;
        }

        // 3. Towering Volumetric Bifrost Prismatic Rainbow Energy Pillar (rich chromatic bands, crisp rune contrast!)
        if (bif_a > 0.005) {
            float dx = abs(v_uv.x - bif_x) * u_aspect;
            float w_beam = 0.21 * (0.55 + 0.45 * bif_a);
            float swirl = fbm(vec2(dx * 16.0, v_uv.y * 6.0 - u_time * 9.0));
            float core = exp(-pow(dx / (w_beam * 0.36), 2.0));
            float outer = exp(-pow(dx / (w_beam * 1.15), 2.0)) * (0.50 + 0.55 * swirl);

            float ph = dx * 26.0 - u_time * 6.5 + swirl * 3.0;
            vec3 rainbow = 0.5 + 0.5 * cos(ph + vec3(0.0, 2.094, 4.188));
            rainbow = mix(vec3(0.18, 0.72, 1.0), rainbow, 0.75);

            vec3 pillar = vec3(0.88, 0.96, 1.0) * core * 0.92 + rainbow * outer * 0.88;
            float flare = exp(-abs(v_uv.y - 0.20) * 16.0) * exp(-dx * 3.2) * 0.48;
            col += (pillar + rainbow * flare) * bif_a;
        }

        fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
        return;
    }

    // =========================================================================
    // MODE 4: SUKUNA — MALEVOLENT SHRINE + CURSED FACE MARKS + SPACE SLICE!
    // =========================================================================
    float shrine_a = u_sukuna_fx.x;
    float marks_a  = u_sukuna_fx.y;
    float slice_a  = u_sukuna_fx.z;
    float slice_ang = u_sukuna_fx.w;

    // 1. Organic Multi-Band Razor Space-Slicing UV shear (NO repetitive blinds across whole sky!)
    vec2 cut_uv = v_uv;
    float seam_flash = 0.0;
    if (slice_a > 0.005) {
        vec2 n_dir = vec2(-sin(slice_ang), cos(slice_ang));
        vec2 t_dir = vec2(cos(slice_ang), sin(slice_ang));
        float proj_s = dot((v_uv - 0.5) * vec2(u_aspect, 1.0), n_dir);
        float band_f = proj_s * 5.8 + 0.42 * sin(proj_s * 13.0);
        float band_id = floor(band_f);
        float band_frac = fract(band_f);
        float rnd = hash21(vec2(band_id, 19.7)) * 2.0 - 1.0;
        float shift = rnd * 0.085 * slice_a;
        cut_uv = clamp(v_uv + t_dir * shift, 0.001, 0.999);
        // Razor thin glowing cut seam strictly along active sheared body / center impact zone!
        float seam = (1.0 - smoothstep(0.0, 0.028, band_frac)) + smoothstep(0.972, 1.0, band_frac);
        float center_focus = exp(-dot((v_uv - 0.5) * vec2(1.15, 0.95), (v_uv - 0.5) * vec2(1.15, 0.95)) * 2.6);
        seam_flash = seam * slice_a * (0.25 + 0.95 * center_focus);
    }

    vec2 ctuv = vec2(cut_uv.x, 1.0 - cut_uv.y);
    vec3 s_cam = texture(u_cam, ctuv).rgb;
    float s_mask = texture(u_mask, ctuv).r;

    // 2. Apply real-time face-tracked Sukuna forehead/nose/cheek markings + demonic crimson eyes!
    if (marks_a > 0.01) {
        s_cam = apply_sukuna_marks(s_cam, cut_uv, u_face_frame, marks_a);
        s_cam = apply_glow_eye(s_cam, cut_uv, u_eye_l, marks_a * 0.92, vec3(1.0, 0.35, 0.25), vec3(0.95, 0.04, 0.08));
        s_cam = apply_glow_eye(s_cam, cut_uv, u_eye_r, marks_a * 0.92, vec3(1.0, 0.35, 0.25), vec3(0.95, 0.04, 0.08));
    }

    // 3. Band-by-band sliced body disintegration into empty room plate!
    float mask_cov = smoothstep(0.06, 0.28, s_mask);
    float p_vis = 1.0;
    if (u_dissolve > 0.001) {
        if (u_dissolve >= 0.999) {
            p_vis = 0.0;
        } else {
            vec2 n_dir = vec2(-sin(slice_ang), cos(slice_ang));
            float proj_s = dot((cut_uv - 0.5) * vec2(u_aspect, 1.0), n_dir);
            float b_hash = hash21(vec2(floor(proj_s * 11.5), 7.3));
            float n_cr = fbm(cut_uv * 10.0);
            float cut_th = b_hash * 0.62 + n_cr * 0.38 - u_dissolve * 1.08;
            p_vis = smoothstep(-0.03, 0.06, cut_th);
        }
    }

    // 4. Malevolent Shrine dark crimson Torii backdrop BEHIND User with live 3D head parallax!
    vec3 bg_col = mix(texture(u_cam, tuv).rgb, plate_col, clamp(mask_cov * (1.0 - p_vis) + smoothstep(0.86, 0.99, u_dissolve), 0.0, 1.0));
    if (shrine_a > 0.005) {
        vec2 sh_uv = vec2(
            clamp(tuv.x + u_portal_par.x * 0.075, 0.01, 0.99),
            clamp(tuv.y + u_portal_par.y * 0.045, 0.01, 0.99)
        );
        vec3 shrine_tex = texture(u_shrine_world, sh_uv).rgb;
        // Subtle creeping crimson cursed mist wave near floor/background
        float mist = fbm(vec2(v_uv.x * 4.5 + u_time * 0.22, v_uv.y * 3.2 - u_time * 0.14));
        shrine_tex += vec3(0.28, 0.02, 0.035) * mist * smoothstep(0.75, 0.05, v_uv.y);
        bg_col = mix(bg_col, shrine_tex, shrine_a);
    }

    // Warm dark-crimson backlight rim hugging the user's real shoulders inside the Shrine!
    float s_rim = smoothstep(0.08, 0.44, s_mask) * (1.0 - smoothstep(0.46, 0.88, s_mask));
    s_cam += vec3(0.95, 0.10, 0.12) * s_rim * shrine_a * 0.65;
    // Slight moody cinematic contrast grade on User inside the dark Shrine so he sits naturally in the world!
    if (shrine_a > 0.01) {
        s_cam = mix(s_cam, s_cam * vec3(1.04, 0.88, 0.88), shrine_a * 0.32);
    }

    vec3 out_s = mix(bg_col, s_cam, mask_cov * p_vis);
    // Razor white-crimson cut seams flashing on active space slices!
    out_s += mix(vec3(0.95, 0.06, 0.10), vec3(1.0, 0.92, 0.90), 0.45) * seam_flash * 0.85;

    fragColor = vec4(clamp(out_s, 0.0, 1.0), 1.0);
}
"""

# ------------------------------------------------------------------------------
# 3D INSTANCED ARTICULATED CROW SHADER (ITACHI)
# ------------------------------------------------------------------------------
CROW_VS = """
#version 410 core
in vec3 in_pos;
in vec3 in_norm;
in vec4 in_weight;

in vec3  inst_pos;
in vec3  inst_fwd;
in float inst_scale;
in float inst_flap;
in float inst_bank;
in float inst_alpha;

uniform mat4 u_proj;

out vec3  v_norm;
out vec3  v_view_dir;
out float v_part;
out float v_alpha;
out float v_depth;

void main() {
    vec3 p = in_pos;
    vec3 n = in_norm;

    float w_wt   = in_weight.x;
    float w_side = in_weight.y;
    float w_lag  = in_weight.z;

    if (w_wt > 0.001 && abs(w_side) > 0.5) {
        float ph = inst_flap - w_lag * 0.62;
        float flap_ang = (0.76 * sin(ph) + 0.16 * sin(2.0 * ph - 0.5)) * clamp(w_wt, 0.0, 1.15);
        float fold = max(0.0, sin(ph)) * 0.14 * w_wt;
        float pivot_x = w_side * 0.075;
        vec2 rel = vec2(p.x - pivot_x, p.y - 0.02);
        float a = flap_ang * w_side;
        float ca = cos(a);
        float sa = sin(a);
        vec2 rot_p = vec2(rel.x * ca - rel.y * sa, rel.x * sa + rel.y * ca);
        p.x = pivot_x + rot_p.x * (1.0 - fold);
        p.y = 0.02 + rot_p.y;
        p.y += cos(ph) * 0.03 * w_wt * p.z;
        vec2 rot_n = vec2(n.x * ca - n.y * sa, n.x * sa + n.y * ca);
        n.x = rot_n.x;
        n.y = rot_n.y;
    } else if (w_wt > 0.001) {
        p.y += sin(inst_flap - 0.9) * 0.022 * w_wt;
    }

    vec3 fwd = normalize(inst_fwd);
    vec3 world_up = vec3(0.0, 1.0, 0.0);
    if (abs(dot(fwd, world_up)) > 0.96) world_up = vec3(0.0, 0.0, 1.0);
    vec3 right0 = normalize(cross(world_up, fwd));
    vec3 up0    = cross(fwd, right0);

    float cb = cos(inst_bank);
    float sb = sin(inst_bank);
    vec3 right = right0 * cb + up0 * sb;
    vec3 up    = -right0 * sb + up0 * cb;

    vec3 world_p = inst_pos + (right * p.x + up * p.y + fwd * p.z) * inst_scale;
    vec3 world_n = normalize(right * n.x + up * n.y + fwd * n.z);

    v_norm = world_n;
    v_view_dir = normalize(-world_p);
    v_part = in_weight.w;
    v_alpha = inst_alpha;
    v_depth = -world_p.z;

    gl_Position = u_proj * vec4(world_p, 1.0);
}
"""

CROW_FS = """
#version 410 core
in vec3  v_norm;
in vec3  v_view_dir;
in float v_part;
in float v_alpha;
in float v_depth;
out vec4 fragColor;

void main() {
    if (v_alpha <= 0.01) discard;
    vec3 N = normalize(v_norm);
    if (!gl_FrontFacing) N = -N;
    vec3 V = normalize(v_view_dir);
    vec3 L1 = normalize(vec3(-0.35, 0.85, 0.55));
    vec3 L2 = normalize(vec3(0.65, -0.25, -0.60));
    float diff1 = max(dot(N, L1), 0.0);
    float diff2 = max(dot(N, L2), 0.0);
    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 2.6);
    vec3 H = normalize(L1 + V);
    float spec = pow(max(dot(N, H), 0.0), 28.0);
    vec3 base = vec3(0.018, 0.020, 0.030);
    vec3 sheen = vec3(0.11, 0.13, 0.22) * (diff1 * 0.55 + spec * 0.85);
    vec3 rim   = vec3(0.18, 0.21, 0.34) * fresnel * (0.45 + 0.55 * diff2);
    vec3 col = base + sheen + rim;
    float near_dark = smoothstep(0.6, 2.5, v_depth);
    col *= (0.72 + 0.28 * near_dark);
    fragColor = vec4(col * v_alpha, v_alpha);
}
"""

FEATHER_VS = """
#version 410 core
in vec3 in_pos;
in vec3 in_norm;
in vec2 in_uv;

in vec3  inst_pos;
in vec3  inst_rot;
in float inst_scale;
in float inst_alpha;

uniform mat4 u_proj;

out vec2  v_uv;
out vec3  v_norm;
out vec3  v_view_dir;
out float v_alpha;

mat3 euler_xyz(vec3 r) {
    float cx = cos(r.x), sx = sin(r.x);
    float cy = cos(r.y), sy = sin(r.y);
    float cz = cos(r.z), sz = sin(r.z);
    mat3 rx = mat3(1,0,0, 0,cx,-sx, 0,sx,cx);
    mat3 ry = mat3(cy,0,sy, 0,1,0, -sy,0,cy);
    mat3 rz = mat3(cz,-sz,0, sz,cz,0, 0,0,1);
    return rz * ry * rx;
}

void main() {
    mat3 R = euler_xyz(inst_rot);
    vec3 wp = inst_pos + (R * in_pos) * inst_scale;
    v_norm = normalize(R * in_norm);
    v_view_dir = normalize(-wp);
    v_uv = in_uv;
    v_alpha = inst_alpha;
    gl_Position = u_proj * vec4(wp, 1.0);
}
"""

FEATHER_FS = """
#version 410 core
in vec2  v_uv;
in vec3  v_norm;
in vec3  v_view_dir;
in float v_alpha;
uniform sampler2D u_feather_tex;
out vec4 fragColor;

void main() {
    vec4 tex = texture(u_feather_tex, v_uv);
    float a = tex.a * v_alpha;
    if (a <= 0.04) discard;
    vec3 N = normalize(v_norm);
    if (!gl_FrontFacing) N = -N;
    vec3 V = normalize(v_view_dir);
    vec3 L = normalize(vec3(-0.3, 0.85, 0.5));
    float diff = 0.45 + 0.55 * abs(dot(N, L));
    float rim = pow(1.0 - abs(dot(N, V)), 2.2) * 0.22;
    vec3 col = tex.rgb * diff + vec3(0.12, 0.14, 0.24) * rim;
    fragColor = vec4(col * a, a);
}
"""

# ------------------------------------------------------------------------------
# MODE 1 (THANOS): 100% GPU-SIMULATED 3D BLENDER ASH FLAKES + FINE WIND DUST!
# ------------------------------------------------------------------------------
ASH_FLAKE_VS = """
#version 410 core
in vec3  in_pos;
in vec3  in_norm;
in float in_rad;

// Per-instance 12 floats from ThanosDustSystem!
in vec3  inst_pos0;
in vec3  inst_rgb;
in float inst_detach;
in float inst_size;
in vec3  inst_seed;   // (wind_jitter, rise_bias, curl_phase)
in float inst_spin;

uniform mat4  u_proj;
uniform float u_dust_prog;
uniform float u_wind_dir;

out vec3  v_norm;
out vec3  v_col;
out float v_alpha;
out float v_age;

mat3 rot_xyz(vec3 r) {
    float cx = cos(r.x), sx = sin(r.x);
    float cy = cos(r.y), sy = sin(r.y);
    float cz = cos(r.z), sz = sin(r.z);
    return mat3(cz,-sz,0, sz,cz,0, 0,0,1) * mat3(cy,0,sy, 0,1,0, -sy,0,cy) * mat3(1,0,0, 0,cx,-sx, 0,sx,cx);
}

void main() {
    float age = u_dust_prog - inst_detach;
    if (age <= 0.001 || age >= 0.88) {
        v_alpha = 0.0;
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }

    float t = age;
    float ph = inst_seed.z;
    float wj = inst_seed.x;
    float rb = inst_seed.y;

    // 3D accelerating gust wind blowing right & upward + organic swirling curl eddies!
    float accel = pow(t, 1.38);
    float gust_x = u_wind_dir * (2.65 * accel * wj + 0.22 * sin(t * 6.5 + ph) * t);
    float gust_y = (0.78 * accel * (0.65 + rb) + 0.26 * cos(t * 5.2 + ph * 1.3) * t);
    // Perspective Z drift: foreground flakes rush slightly closer to camera lens while background ones recede!
    float gust_z = (sin(ph * 2.3) * 0.85 + 0.15) * accel;

    vec3 center = inst_pos0 + vec3(gust_x, gust_y, gust_z);

    // Smooth 3D tumbling rotation + gentle shrinking as ash dissolves into thin air
    vec3 ang = vec3(ph + t * inst_spin, ph * 1.7 + t * inst_spin * 0.78, ph * 0.6 - t * inst_spin * 0.92);
    mat3 R = rot_xyz(ang);
    float sc = inst_size * (0.45 + 0.65 * smoothstep(0.0, 0.08, t)) * (1.0 - 0.55 * smoothstep(0.45, 0.88, t));

    vec3 wp = center + (R * in_pos) * sc;
    v_norm = normalize(R * in_norm);

    // Authentic Infinity War color transition: REAL hoodie/skin/hair color -> dry warm charcoal ash!
    float luma = dot(inst_rgb, vec3(0.299, 0.587, 0.114));
    vec3 ash_tone = mix(vec3(0.16, 0.145, 0.135), vec3(0.32, 0.295, 0.275), clamp(luma * 1.15, 0.0, 1.0));
    // Charred crispy dark edge along jagged flake perimeter (uses sculpted Blender radial attr!)
    v_col = mix(inst_rgb, ash_tone, smoothstep(0.015, 0.24, t)) * (1.0 - 0.24 * in_rad);
    v_age = t;

    float fade_in  = smoothstep(0.0, 0.035, t);
    float fade_out = 1.0 - smoothstep(0.48, 0.88, t);
    v_alpha = fade_in * fade_out * 0.96;

    gl_Position = u_proj * vec4(wp, 1.0);
}
"""

ASH_FLAKE_FS = """
#version 410 core
in vec3  v_norm;
in vec3  v_col;
in float v_alpha;
in float v_age;
out vec4 fragColor;

void main() {
    if (v_alpha <= 0.01) discard;
    vec3 N = normalize(v_norm);
    if (!gl_FrontFacing) N = -N;
    vec3 L1 = normalize(vec3(-0.3, 0.85, 0.55));
    vec3 L2 = normalize(vec3(0.75, 0.20, -0.50));
    float diff = 0.42 + 0.58 * max(dot(N, L1), 0.0);
    float rim  = 0.28 * max(dot(N, L2), 0.0);
    // Tiny dying ember glint right as flake tears free
    float cinder = exp(-v_age * 16.0) * 0.14;
    vec3 col = v_col * diff + vec3(0.24, 0.22, 0.20) * rim + vec3(0.85, 0.42, 0.14) * cinder;
    fragColor = vec4(col * v_alpha, v_alpha);
}
"""

DUST_MOTE_VS = """
#version 410 core
in vec3  inst_pos0;
in vec3  inst_rgb;
in float inst_detach;
in float inst_size;
in vec3  inst_seed;
in float inst_spin;

uniform mat4  u_proj;
uniform float u_dust_prog;
uniform float u_wind_dir;

out vec3  v_col;
out float v_alpha;

void main() {
    float age = u_dust_prog - inst_detach;
    if (age <= 0.001 || age >= 0.95) {
        v_alpha = 0.0;
        gl_PointSize = 0.0;
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }

    float t = age;
    float ph = inst_seed.z;
    float wj = inst_seed.x;
    float rb = inst_seed.y;
    float accel = pow(t, 1.32);

    vec3 wp = inst_pos0 + vec3(
        u_wind_dir * (3.05 * accel * wj + 0.34 * sin(t * 7.2 + ph) * t),
        (0.92 * accel * (0.55 + rb) + 0.30 * cos(t * 5.8 + ph * 1.7) * t),
        (sin(ph * 3.1) * 0.72) * accel
    );

    float luma = dot(inst_rgb, vec3(0.299, 0.587, 0.114));
    vec3 ash_mist = mix(vec3(0.20, 0.185, 0.175), vec3(0.42, 0.39, 0.36), luma);
    v_col = mix(inst_rgb * 0.88, ash_mist, smoothstep(0.02, 0.22, t));

    float fade_in  = smoothstep(0.0, 0.04, t);
    float fade_out = 1.0 - smoothstep(0.30, 0.95, t);
    v_alpha = fade_in * fade_out * 0.66;

    vec4 clip = u_proj * vec4(wp, 1.0);
    gl_Position = clip;
    // Perspective-scaled soft smoky micro-dust mote
    gl_PointSize = clamp((inst_size * (1.0 + 0.75 * t)) * (2.0 / max(0.5, -wp.z)), 1.5, 22.0);
}
"""

DUST_MOTE_FS = """
#version 410 core
in vec3  v_col;
in float v_alpha;
out vec4 fragColor;

void main() {
    if (v_alpha <= 0.008) discard;
    vec2 c = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(c, c);
    if (r2 > 1.0) discard;
    float soft = exp(-r2 * 2.65);
    float a = soft * v_alpha;
    fragColor = vec4(v_col * a, a);
}
"""

# ------------------------------------------------------------------------------
# MODE 2 (DOCTOR STRANGE): 3D BLENDER ELDRITCH MANDALA + 3D BALLISTIC SPARKS!
# ------------------------------------------------------------------------------
MANDALA_VS = """
#version 410 core
in vec3  in_pos;
in vec3  in_norm;
in float in_rad;

uniform mat4  u_proj;
uniform vec3  u_center;
uniform float u_scale;
uniform float u_spin;
uniform float u_tilt_x;
uniform float u_tilt_y;

out float v_rad;
out float v_ang;
out vec3  v_norm;

void main() {
    float ca = cos(u_spin), sa = sin(u_spin);
    vec3 p = vec3(in_pos.x * ca - in_pos.y * sa, in_pos.x * sa + in_pos.y * ca, in_pos.z);
    vec3 n = vec3(in_norm.x * ca - in_norm.y * sa, in_norm.x * sa + in_norm.y * ca, in_norm.z);

    // Subtle 3D perspective tilt so you see real 3D depth on the sacred beveled rune rings!
    float cx = cos(u_tilt_x), sx = sin(u_tilt_x);
    float cy = cos(u_tilt_y), sy = sin(u_tilt_y);
    mat3 Rx = mat3(1,0,0, 0,cx,-sx, 0,sx,cx);
    mat3 Ry = mat3(cy,0,sy, 0,1,0, -sy,0,cy);
    mat3 R = Ry * Rx;

    vec3 wp = u_center + (R * p) * u_scale;
    v_norm = normalize(R * n);
    v_rad = in_rad;
    v_ang = atan(in_pos.y, in_pos.x);
    gl_Position = u_proj * vec4(wp, 1.0);
}
"""

MANDALA_FS = """
#version 410 core
in float v_rad;
in float v_ang;
in vec3  v_norm;

uniform sampler2D u_mask;
uniform vec2  u_res;
uniform float u_behind_person;
uniform float u_rune_mode;    // 0.0 = Strange golden outer halo, 1.0 = Thor cyan-gold Bifrost Norse rune!
uniform float u_alpha;
uniform float u_time;

out vec4 fragColor;

void main() {
    if (u_alpha <= 0.01) discard;
    float rim_focus = (u_rune_mode > 0.5) ? 1.0 : smoothstep(0.865, 0.905, v_rad);
    if (rim_focus <= 0.02) discard;

    float occ = 1.0;
    if (u_behind_person > 0.5) {
        vec2 uv = gl_FragCoord.xy / u_res;
        float m = texture(u_mask, vec2(uv.x, 1.0 - uv.y)).r;
        occ = 1.0 - smoothstep(0.22, 0.58, m);
    }
    if (occ <= 0.01) discard;

    float pulse = 0.72 + 0.28 * sin(v_ang * 8.0 - u_time * 8.5);
    vec3 col;
    if (u_rune_mode > 0.5) {
        // Seared Norse Bifrost electric cyan-gold glowing burn!
        vec3 c_cyan = vec3(0.22, 0.84, 1.0);
        vec3 c_gold = vec3(1.0, 0.74, 0.28);
        col = mix(c_cyan, c_gold, smoothstep(0.35, 0.95, v_rad) * 0.65) * pulse * 1.05;
    } else {
        vec3 gold  = vec3(1.0, 0.44, 0.05);
        vec3 amber = vec3(1.0, 0.80, 0.34);
        col = mix(gold, amber, smoothstep(0.89, 1.03, v_rad) * 0.65) * pulse * 0.88;
    }
    float a = u_alpha * rim_focus * occ * (0.55 + 0.45 * pulse);
    fragColor = vec4(col * a, 0.0);
}
"""

# ------------------------------------------------------------------------------
# MODE 3 (THOR): 3D ORIENTED FRACTAL LIGHTNING PLASMA RIBBONS + STORM RAIN!
# ------------------------------------------------------------------------------
LIGHTNING_VS = """
#version 410 core
in vec2 in_quad;

in vec3  inst_p0;
in vec3  inst_p1;
in float inst_thick;
in float inst_int;
in float inst_hue;

uniform mat4 u_proj;

out vec2  v_q;
out float v_int;
out float v_hue;

void main() {
    vec3 mid = 0.5 * (inst_p0 + inst_p1);
    vec3 seg = inst_p1 - inst_p0;
    float sl = length(seg);
    vec3 dir = (sl > 1e-4) ? (seg / sl) : vec3(1.0, 0.0, 0.0);
    vec3 view_d = normalize(-mid);
    vec3 side = cross(dir, view_d);
    float side_l = length(side);
    side = (side_l > 1e-4) ? (side / side_l) : vec3(0.0, 1.0, 0.0);

    // Slight overlap past segment endpoints so sharp jagged lightning elbows seal cleanly!
    float half_l = sl * 0.54 + inst_thick * 0.65;
    vec3 wp = mid + dir * (in_quad.x * half_l) + side * (in_quad.y * inst_thick * 2.2);

    v_q = in_quad;
    v_int = inst_int;
    v_hue = inst_hue;
    gl_Position = u_proj * vec4(wp, 1.0);
}
"""

LIGHTNING_FS = """
#version 410 core
in vec2  v_q;
in float v_int;
in float v_hue;

out vec4 fragColor;

void main() {
    float dy = abs(v_q.y);
    float core = exp(-dy * dy * 34.0);
    float halo = exp(-dy * dy * 2.8) * 0.44;
    float cap  = 1.0 - smoothstep(0.88, 1.0, abs(v_q.x));
    float energy = (core + halo) * cap * v_int;
    if (energy <= 0.015) discard;

    vec3 outer_col;
    if (v_hue >= 0.90) {
        // Bifrost Prismatic Rainbow Plasma!
        outer_col = 0.5 + 0.5 * cos((v_hue * 5.2) + vec3(0.0, 2.094, 4.188));
        outer_col = mix(vec3(0.30, 0.85, 1.0), outer_col, 0.72);
    } else if (abs(v_hue - 0.35) < 0.05) {
        // Cool storm rain streak
        outer_col = vec3(0.55, 0.74, 0.95);
    } else {
        // Authentic Thor electric cyan-cobalt lightning!
        outer_col = mix(vec3(0.14, 0.66, 1.0), vec3(0.45, 0.38, 1.0), clamp(v_hue * 3.0, 0.0, 1.0));
    }

    vec3 col = mix(outer_col, vec3(0.95, 0.99, 1.0), clamp(core * 0.92, 0.0, 1.0));
    fragColor = vec4(col * energy, 0.0);
}
"""

# ------------------------------------------------------------------------------
# MODE 4 (SUKUNA): 3D BLENDER CRESCENT KATANA SLASH BLADES (`slash_arc_mesh.npz`)
# ------------------------------------------------------------------------------
SLASH_VS = """
#version 410 core
in vec3 in_pos;
in vec2 in_uv;

in vec3  inst_pos;
in float inst_ang;
in float inst_tilt;
in float inst_len;
in float inst_w;
in float inst_prog;
in float inst_int;
in float inst_style;

uniform mat4 u_proj;

out vec2  v_uv;
out float v_prog;
out float v_int;
out float v_style;

void main() {
    // Stretch tapered 3D crescent along slash length & width!
    vec3 p = vec3(in_pos.x * inst_len, in_pos.y * inst_w, in_pos.z * inst_w);
    float ct = cos(inst_tilt), st = sin(inst_tilt);
    p = vec3(p.x, p.y * ct - p.z * st, p.y * st + p.z * ct);
    float ca = cos(inst_ang), sa = sin(inst_ang);
    vec3 rp = vec3(p.x * ca - p.y * sa, p.x * sa + p.y * ca, p.z);

    vec3 wp = inst_pos + rp;
    v_uv = in_uv;
    v_prog = inst_prog;
    v_int = inst_int;
    v_style = inst_style;
    gl_Position = u_proj * vec4(wp, 1.0);
}
"""

SLASH_FS = """
#version 410 core
in vec2  v_uv;
in float v_prog;
in float v_int;
in float v_style;

out vec4 fragColor;

void main() {
    // Razor-sharp sweeping reveal along blade arc length (v_uv.x) + blazing white leading edge (v_uv.y ~ 0)!
    float edge_hot = exp(-v_uv.y * 8.5);
    float wake     = exp(-v_uv.y * 2.4) * 0.65;
    float tip_fade = sin(clamp(v_uv.x, 0.0, 1.0) * 3.14159);
    float energy = (edge_hot + wake) * pow(tip_fade, 0.7) * v_int;
    if (energy <= 0.02) discard;

    vec3 c_white   = vec3(1.0, 0.96, 0.95);
    vec3 c_crimson = (v_style < 0.5) ? vec3(1.0, 0.12, 0.16) : vec3(0.78, 0.02, 0.08);
    vec3 col = mix(c_crimson, c_white, clamp(edge_hot * (0.85 - 0.35 * v_style), 0.0, 1.0));
    fragColor = vec4(col * energy, 0.0);
}
"""

SPARK_VS = """
#version 410 core
// Unit billboard quad vertices: (-1..1, -1..1)
in vec2 in_quad;

// Per-instance 9 floats from StrangePortalSim:
in vec3  inst_pos;
in vec3  inst_vel;
in float inst_size;
in float inst_age;   // normalized 0..1
in float inst_heat;

uniform mat4 u_proj;

out vec2  v_q;
out float v_age;
out float v_heat;
out float v_depth_z;

void main() {
    vec3 vel = inst_vel;
    float spd = length(vel);
    vec3 dir = (spd > 0.04) ? (vel / spd) : vec3(0.0, 1.0, 0.0);
    vec3 view_dir = normalize(-inst_pos);
    vec3 side = cross(dir, view_dir);
    float s_len = length(side);
    side = (s_len > 0.001) ? (side / s_len) : vec3(1.0, 0.0, 0.0);

    float streak_half = inst_size * (2.2 + min(9.5, spd * 3.1));
    float width_half  = inst_size * (0.42 + 0.25 * (1.0 - inst_age));

    vec3 offset = dir * (in_quad.x * streak_half - streak_half * 0.35) + side * (in_quad.y * width_half);
    vec3 wp = inst_pos + offset;

    v_q = in_quad;
    v_age = inst_age;
    v_heat = inst_heat;
    v_depth_z = inst_pos.z;
    gl_Position = u_proj * vec4(wp, 1.0);
}
"""

SPARK_FS = """
#version 410 core
in vec2  v_q;
in float v_age;
in float v_heat;
in float v_depth_z;

uniform sampler2D u_mask;
uniform vec2  u_res;
uniform float u_behind_person;

out vec4 fragColor;

void main() {
    // True 3D depth occlusion: sparks emitted behind portal plane (-1.92) stay behind body,
    // while sparks flying forward toward camera (-1.82+) OR from the user's fingertip pass IN FRONT!
    float occ = 1.0;
    if (u_behind_person > 0.5) {
        float front_factor = smoothstep(-1.90, -1.78, v_depth_z);
        if (front_factor < 0.99) {
            vec2 uv = gl_FragCoord.xy / u_res;
            float m = texture(u_mask, vec2(uv.x, 1.0 - uv.y)).r;
            float body_block = smoothstep(0.26, 0.62, m);
            occ = mix(1.0 - body_block, 1.0, front_factor);
        }
    }
    if (occ <= 0.01) discard;

    float dist_perp = abs(v_q.y);
    float head_taper = smoothstep(-1.0, 0.55, v_q.x) * (1.0 - smoothstep(0.62, 1.0, v_q.x));
    float core = exp(-dist_perp * dist_perp * 9.5) * head_taper;
    float halo = exp(-dist_perp * dist_perp * 2.4) * (1.0 - v_q.x * v_q.x) * 0.28;
    float intensity = (core + halo) * (1.0 - smoothstep(0.50, 1.0, v_age)) * occ;
    if (intensity <= 0.015) discard;

    // Rich authentic Doctor Strange fiery orange-gold palette (NOT blown-out pure white!)
    vec3 c_white = vec3(1.0, 0.92, 0.62);
    vec3 c_gold  = vec3(1.0, 0.46, 0.06);
    vec3 c_ember = vec3(0.88, 0.16, 0.015);

    vec3 col = mix(c_white, c_gold, smoothstep(0.02, 0.28, v_age));
    col = mix(col, c_ember, smoothstep(0.32, 0.92, v_age));
    col = mix(col, vec3(1.0, 0.95, 0.72), clamp(core * 0.42 * (1.0 - v_age), 0.0, 0.55));

    vec3 out_rgb = col * intensity * v_heat * 0.88;
    fragColor = vec4(out_rgb, 0.0);
}
"""

ACCUM_FS = """
#version 410 core
in vec2 v_uv;
uniform sampler2D u_src;
uniform float u_weight;
out vec4 fragColor;
void main() {
    fragColor = texture(u_src, v_uv) * u_weight;
}
"""

FINAL_FS = """
#version 410 core
in vec2 v_uv;
uniform sampler2D u_base;
uniform sampler2D u_vfx;       // premultiplied 3D VFX (alpha=0 entries add pure HDR glow!)
uniform float u_tsukuyomi;     // 0.0..1.0 Itachi negative-crimson flash
uniform float u_flash_gold;    // 0.0..1.0 golden-white shock flash (Thanos / Strange)
uniform float u_flash_cyan;    // 0.0..1.0 electric thunder flash (Thor)
uniform float u_flash_crimson; // 0.0..1.0 blood-crimson blade flash (Sukuna)

out vec4 fragColor;

void main() {
    vec3 base = texture(u_base, v_uv).rgb;
    vec4 vfx  = texture(u_vfx, v_uv);

    // Premultiplied OVER + HDR additive glow (when vfx.a == 0, vfx.rgb adds purely on top!)
    vec3 col = vfx.rgb + base * (1.0 - clamp(vfx.a, 0.0, 1.0));

    // Hue-preserving HDR filmic shoulder above 0.86 (keeps blazing sparks fiery gold-orange instead of clipping white!)
    float peak = max(col.r, max(col.g, col.b));
    if (peak > 0.86) {
        float ex = peak - 0.86;
        float mapped = 0.86 + (0.14 * ex) / (0.14 + ex * 0.72);
        // Subtle natural desaturation only at extreme white-hot spark cores (> 2.2)
        float hot_desat = smoothstep(2.0, 5.0, peak) * 0.45;
        vec3 rolled = col * (mapped / peak);
        col = mix(rolled, vec3(mapped), hot_desat);
    }

    // Iconic 120ms Itachi Tsukuyomi crimson-negative shock punch
    if (u_tsukuyomi > 0.005) {
        float off = 0.006 * u_tsukuyomi;
        vec3 base_r = texture(u_base, v_uv + vec2(off, 0.0)).rgb;
        vec3 base_b = texture(u_base, v_uv - vec2(off, 0.0)).rgb;
        vec3 ca = vec3(base_r.r, base.g, base_b.b);
        vec3 merged = vfx.rgb + ca * (1.0 - clamp(vfx.a, 0.0, 1.0));

        float lum = dot(merged, vec3(0.299, 0.587, 0.114));
        float red_keep = smoothstep(0.20, 0.45, merged.r - max(merged.g, merged.b));
        vec3 shadow_ink = vec3(0.03, 0.005, 0.012);
        vec3 crimson    = vec3(0.78, 0.025, 0.055);
        vec3 ash_silver = vec3(0.88, 0.89, 0.92);
        vec3 tsuk = mix(shadow_ink, crimson, smoothstep(0.08, 0.20, lum));
        tsuk = mix(tsuk, ash_silver, smoothstep(0.42, 0.60, lum));
        tsuk = mix(tsuk, vec3(0.98, 0.06, 0.08), red_keep * 0.92);
        tsuk = mix(tsuk, vec3(0.015, 0.0, 0.008), clamp(vfx.a * 0.95, 0.0, 1.0));
        col = mix(col, tsuk, clamp(u_tsukuyomi, 0.0, 1.0));
    }

    // Subtle radial golden-white impact flash on Thanos Snap / Portal Ignition
    if (u_flash_gold > 0.005) {
        vec2 d = (v_uv - 0.5) * vec2(1.5, 1.0);
        float rad_f = exp(-dot(d, d) * 2.2);
        col += vec3(1.0, 0.84, 0.52) * u_flash_gold * (0.45 + 0.55 * rad_f);
    }
    if (u_flash_cyan > 0.005) {
        vec2 d = (v_uv - 0.5) * vec2(1.4, 1.0);
        float rad_f = exp(-dot(d, d) * 1.8);
        col += vec3(0.45, 0.88, 1.0) * u_flash_cyan * (0.55 + 0.45 * rad_f);
    }
    if (u_flash_crimson > 0.005) {
        col += vec3(0.95, 0.08, 0.14) * u_flash_crimson * 0.65;
    }

    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""


class Renderer:
    def __init__(self, width=1280, height=720, msaa=4, motion_samples=6):
        self.width = width
        self.height = height
        self.aspect = width / float(height)
        self.msaa = msaa
        self.motion_samples = max(1, motion_samples)

        try:
            self.ctx = moderngl.create_standalone_context(require=410)
        except Exception as exc:
            print(f"[Renderer] OpenGL 4.1 Core unavailable ({exc}), falling back to default context...")
            self.ctx = moderngl.create_standalone_context()
        self.ctx.gc_mode = "auto"

        # Fullscreen quad + unit billboard quad for 3D spark streaks
        quad = np.array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1], dtype=np.float32)
        self.quad_vbo = self.ctx.buffer(quad.tobytes())

        # Compile all shader programs
        self.base_prog = self.ctx.program(vertex_shader=QUAD_VS, fragment_shader=BASE_FS)
        self.crow_prog = self.ctx.program(vertex_shader=CROW_VS, fragment_shader=CROW_FS)
        self.feather_prog = self.ctx.program(vertex_shader=FEATHER_VS, fragment_shader=FEATHER_FS)
        self.ash_prog = self.ctx.program(vertex_shader=ASH_FLAKE_VS, fragment_shader=ASH_FLAKE_FS)
        self.dust_prog = self.ctx.program(vertex_shader=DUST_MOTE_VS, fragment_shader=DUST_MOTE_FS)
        self.mandala_prog = self.ctx.program(vertex_shader=MANDALA_VS, fragment_shader=MANDALA_FS)
        self.spark_prog = self.ctx.program(vertex_shader=SPARK_VS, fragment_shader=SPARK_FS)
        self.lightning_prog = self.ctx.program(vertex_shader=LIGHTNING_VS, fragment_shader=LIGHTNING_FS)
        self.slash_prog = self.ctx.program(vertex_shader=SLASH_VS, fragment_shader=SLASH_FS)
        self.accum_prog = self.ctx.program(vertex_shader=QUAD_VS, fragment_shader=ACCUM_FS)
        self.final_prog = self.ctx.program(vertex_shader=QUAD_VS, fragment_shader=FINAL_FS)

        self.base_vao = self.ctx.simple_vertex_array(self.base_prog, self.quad_vbo, "in_pos")
        self.accum_vao = self.ctx.simple_vertex_array(self.accum_prog, self.quad_vbo, "in_pos")
        self.final_vao = self.ctx.simple_vertex_array(self.final_prog, self.quad_vbo, "in_pos")

        # Shared 3D perspective projection matrix (48 deg FOV)
        self.proj = perspective_matrix(48.0, self.aspect, 0.1, 40.0)
        proj_bytes = self.proj.T.astype(np.float32).tobytes()
        for pr in (self.crow_prog, self.feather_prog, self.ash_prog, self.dust_prog, self.mandala_prog, self.spark_prog, self.lightning_prog, self.slash_prog):
            pr["u_proj"].write(proj_bytes)

        # Streaming input textures
        self.cam_tex = self.ctx.texture((width, height), 3)
        self.cam_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.plate_tex = self.ctx.texture((width, height), 3)
        self.plate_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.mask_tex = self.ctx.texture((width, height), 1)
        self.mask_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)

        # Static textures
        self.sharingan_3tomoe = self._load_rgba_tex(os.path.join(ASSETS, "sharingan_3tomoe.png"))
        self.sharingan_mangekyo = self._load_rgba_tex(os.path.join(ASSETS, "sharingan_mangekyo.png"))
        self.use_mangekyo = True
        self.feather_tex = self._load_rgba_tex(os.path.join(ASSETS, "feather_tex.png"))
        self.portal_world_tex = self._load_rgb_tex(os.path.join(ASSETS, "portal_world.png"))
        self.shrine_world_tex = self._load_rgb_tex(os.path.join(ASSETS, "shrine_world.png"))

        # --- ITACHI 3D MESHES (Blender 5.3.1) ---
        cm = np.load(os.path.join(ASSETS, "crow_mesh.npz"))
        crow_v = np.hstack([cm["vertices"], cm["normals"], cm["weights"]]).astype(np.float32)
        self.crow_vbo = self.ctx.buffer(crow_v.tobytes())
        self.crow_ibo = self.ctx.buffer(cm["faces"].astype(np.int32).tobytes())
        self.crow_inst_vbo = self.ctx.buffer(reserve=128 * 11 * 4)
        self.crow_vao = self.ctx.vertex_array(
            self.crow_prog,
            [
                (self.crow_vbo, "3f 3f 4f", "in_pos", "in_norm", "in_weight"),
                (self.crow_inst_vbo, "3f 3f 1f 1f 1f 1f 4x /i", "inst_pos", "inst_fwd", "inst_scale", "inst_flap", "inst_bank", "inst_alpha"),
            ],
            index_buffer=self.crow_ibo,
        )

        fm = np.load(os.path.join(ASSETS, "feather_mesh.npz"))
        feath_v = np.hstack([fm["vertices"], fm["normals"], fm["uvs"]]).astype(np.float32)
        self.feath_vbo = self.ctx.buffer(feath_v.tobytes())
        self.feath_ibo = self.ctx.buffer(fm["faces"].astype(np.int32).tobytes())
        self.feath_inst_vbo = self.ctx.buffer(reserve=512 * 8 * 4)
        self.feath_vao = self.ctx.vertex_array(
            self.feather_prog,
            [
                (self.feath_vbo, "3f 3f 2f", "in_pos", "in_norm", "in_uv"),
                (self.feath_inst_vbo, "3f 3f 1f 1f /i", "inst_pos", "inst_rot", "inst_scale", "inst_alpha"),
            ],
            index_buffer=self.feath_ibo,
        )

        # --- THANOS 3D ASH FLAKE MESH (Blender 5.3.1) + GPU DUST VBOs ---
        am = np.load(os.path.join(ASSETS, "ash_flake_mesh.npz"))
        ash_v = np.hstack([am["vertices"], am["normals"], am["radial"].reshape(-1, 1)]).astype(np.float32)
        self.ash_vbo = self.ctx.buffer(ash_v.tobytes())
        self.ash_ibo = self.ctx.buffer(am["faces"].astype(np.int32).tobytes())
        self.ash_inst_vbo = self.ctx.buffer(reserve=8000 * 12 * 4)
        self.ash_vao = self.ctx.vertex_array(
            self.ash_prog,
            [
                (self.ash_vbo, "3f 3f 1f", "in_pos", "in_norm", "in_rad"),
                (self.ash_inst_vbo, "3f 3f 1f 1f 3f 1f /i", "inst_pos0", "inst_rgb", "inst_detach", "inst_size", "inst_seed", "inst_spin"),
            ],
            index_buffer=self.ash_ibo,
        )

        self.dust_inst_vbo = self.ctx.buffer(reserve=16000 * 12 * 4)
        self.dust_vao = self.ctx.vertex_array(
            self.dust_prog,
            [(self.dust_inst_vbo, "3f 3f 1f 1f 3f 4x", "inst_pos0", "inst_rgb", "inst_detach", "inst_size", "inst_seed")],
        )
        self._thanos_uploaded_ver = -1
        self._thanos_flake_cnt = 0
        self._thanos_dust_cnt = 0

        # --- DOCTOR STRANGE 3D ELDRITCH MANDALA (Blender 5.3.1) + 3D SPARK STREAKS ---
        mm = np.load(os.path.join(ASSETS, "mandala_mesh.npz"))
        mand_v = np.hstack([mm["vertices"], mm["normals"], mm["radial"].reshape(-1, 1)]).astype(np.float32)
        self.mandala_vbo = self.ctx.buffer(mand_v.tobytes())
        self.mandala_ibo = self.ctx.buffer(mm["faces"].astype(np.int32).tobytes())
        self.mandala_vao = self.ctx.vertex_array(
            self.mandala_prog,
            [(self.mandala_vbo, "3f 3f 1f", "in_pos", "in_norm", "in_rad")],
            index_buffer=self.mandala_ibo,
        )

        self.spark_inst_vbo = self.ctx.buffer(reserve=4096 * 9 * 4)
        self.spark_vao = self.ctx.vertex_array(
            self.spark_prog,
            [
                (self.quad_vbo, "2f", "in_quad"),
                (self.spark_inst_vbo, "3f 3f 1f 1f 1f /i", "inst_pos", "inst_vel", "inst_size", "inst_age", "inst_heat"),
            ],
        )

        # --- THOR 3D BIFROST RUNE (Blender 5.3.1) + 3D FRACTAL LIGHTNING RIBBONS ---
        bm = np.load(os.path.join(ASSETS, "bifrost_rune_mesh.npz"))
        bif_v = np.hstack([bm["vertices"], bm["normals"], bm["radial"].reshape(-1, 1)]).astype(np.float32)
        self.bifrost_vbo = self.ctx.buffer(bif_v.tobytes())
        self.bifrost_ibo = self.ctx.buffer(bm["faces"].astype(np.int32).tobytes())
        self.bifrost_vao = self.ctx.vertex_array(
            self.mandala_prog,
            [(self.bifrost_vbo, "3f 3f 1f", "in_pos", "in_norm", "in_rad")],
            index_buffer=self.bifrost_ibo,
        )

        self.light_inst_vbo = self.ctx.buffer(reserve=4096 * 9 * 4)
        self.light_vao = self.ctx.vertex_array(
            self.lightning_prog,
            [
                (self.quad_vbo, "2f", "in_quad"),
                (self.light_inst_vbo, "3f 3f 1f 1f 1f /i", "inst_p0", "inst_p1", "inst_thick", "inst_int", "inst_hue"),
            ],
        )

        # --- SUKUNA 3D CRESCENT SLASH ARC (Blender 5.3.1) ---
        sm = np.load(os.path.join(ASSETS, "slash_arc_mesh.npz"))
        sl_v = np.hstack([sm["vertices"], sm["normals"], sm["uvs"]]).astype(np.float32)
        self.slash_vbo = self.ctx.buffer(sl_v.tobytes())
        self.slash_ibo = self.ctx.buffer(sm["faces"].astype(np.int32).tobytes())
        self.slash_inst_vbo = self.ctx.buffer(reserve=256 * 10 * 4)
        self.slash_vao = self.ctx.vertex_array(
            self.slash_prog,
            [
                (self.slash_vbo, "3f 12x 2f", "in_pos", "in_uv"),
                (self.slash_inst_vbo, "3f 1f 1f 1f 1f 1f 1f 1f /i",
                 "inst_pos", "inst_ang", "inst_tilt", "inst_len", "inst_w", "inst_prog", "inst_int", "inst_style"),
            ],
            index_buffer=self.slash_ibo,
        )

        # Framebuffers
        self.base_tex = self.ctx.texture((width, height), 4)
        self.base_fbo = self.ctx.framebuffer(color_attachments=[self.base_tex])

        self.vfx_msaa_color = self.ctx.renderbuffer((width, height), 4, samples=msaa)
        self.vfx_msaa_depth = self.ctx.depth_renderbuffer((width, height), samples=msaa)
        self.vfx_msaa_fbo = self.ctx.framebuffer(color_attachments=[self.vfx_msaa_color], depth_attachment=self.vfx_msaa_depth)

        self.vfx_resolve_tex = self.ctx.texture((width, height), 4)
        self.vfx_resolve_fbo = self.ctx.framebuffer(color_attachments=[self.vfx_resolve_tex])

        self.accum_tex = self.ctx.texture((width, height), 4, dtype="f2")
        self.accum_fbo = self.ctx.framebuffer(color_attachments=[self.accum_tex])

        self.final_tex = self.ctx.texture((width, height), 3)
        self.final_fbo = self.ctx.framebuffer(color_attachments=[self.final_tex])

        # Static sampler slots
        _set_u(self.base_prog, "u_cam", 0)
        _set_u(self.base_prog, "u_plate", 1)
        _set_u(self.base_prog, "u_mask", 2)
        _set_u(self.base_prog, "u_sharingan", 3)
        _set_u(self.base_prog, "u_portal_world", 8)
        _set_u(self.base_prog, "u_shrine_world", 9)
        _set_u(self.base_prog, "u_aspect", self.aspect)
        _set_u(self.feather_prog, "u_feather_tex", 4)
        _set_u(self.mandala_prog, "u_mask", 2)
        _set_u(self.mandala_prog, "u_res", (float(width), float(height)))
        _set_u(self.spark_prog, "u_mask", 2)
        _set_u(self.spark_prog, "u_res", (float(width), float(height)))
        _set_u(self.accum_prog, "u_src", 5)
        _set_u(self.final_prog, "u_base", 6)
        _set_u(self.final_prog, "u_vfx", 7)

    def _load_rgba_tex(self, path: str):
        img = Image.open(path).convert("RGBA")
        tex = self.ctx.texture(img.size, 4, img.tobytes())
        tex.build_mipmaps()
        tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        return tex

    def _load_rgb_tex(self, path: str):
        img = Image.open(path).convert("RGB")
        tex = self.ctx.texture(img.size, 3, img.tobytes())
        tex.build_mipmaps()
        tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        return tex

    def upload_plate(self, rgb_u8: np.ndarray):
        assert rgb_u8.shape == (self.height, self.width, 3)
        self.plate_tex.write(np.ascontiguousarray(rgb_u8).tobytes())

    def _sync_thanos_vbos(self, thanos_sys):
        if thanos_sys is None or thanos_sys.version == self._thanos_uploaded_ver:
            return
        self._thanos_uploaded_ver = thanos_sys.version
        if len(thanos_sys.flakes) > 0:
            b = np.ascontiguousarray(thanos_sys.flakes).tobytes()
            self.ash_inst_vbo.orphan(len(b))
            self.ash_inst_vbo.write(b)
            self._thanos_flake_cnt = len(thanos_sys.flakes)
        else:
            self._thanos_flake_cnt = 0
        if len(thanos_sys.dust) > 0:
            b2 = np.ascontiguousarray(thanos_sys.dust).tobytes()
            self.dust_inst_vbo.orphan(len(b2))
            self.dust_inst_vbo.write(b2)
            self._thanos_dust_cnt = len(thanos_sys.dust)
        else:
            self._thanos_dust_cnt = 0

    def render_frame(
        self,
        cam_rgb: np.ndarray,
        mask_f32: np.ndarray,
        now: float,
        dissolve: float = 0.0,
        genjutsu: float = 0.0,
        eye_alpha: float = 0.0,
        eye_spin: float = 0.0,
        eye_l: tuple = (0.0, 0.0, 0.0, 0.0),
        eye_r: tuple = (0.0, 0.0, 0.0, 0.0),
        face_frame: tuple = (0.5, 0.55, 0.12, 0.0),
        tsukuyomi: float = 0.0,
        swarm=None,
        plate_gain: tuple = (1.0, 1.0, 1.0),
        effect_mode: str = "itachi",
        thanos_sys=None,
        thanos_prog: float = 0.0,
        thanos_bounds: tuple = (0.22, 0.78, 0.05, 0.92),
        strange_sim=None,
        thor_sim=None,
        thor_bolts=None,
        sukuna_sim=None,
        parallax: tuple = (0.0, 0.0),
        flash_gold: float = 0.0,
        flash_cyan: float = 0.0,
        flash_crimson: float = 0.0,
    ) -> np.ndarray:
        """Render complete 5-mode multi-effect cinema frame on M4 Pro GPU -> (H, W, 3) uint8 RGB."""
        mode_map = {"itachi": 0, "thanos": 1, "strange": 2, "thor": 3, "sukuna": 4}
        mode_id = mode_map.get(effect_mode, 0)

        self.cam_tex.write(np.ascontiguousarray(cam_rgb).tobytes())
        mask_u8 = np.clip(mask_f32 * 255.0, 0, 255).astype(np.uint8)
        self.mask_tex.write(np.ascontiguousarray(mask_u8).tobytes())

        # --- PASS 1: Unified Base Composite ---
        self.base_fbo.use()
        self.ctx.disable(moderngl.DEPTH_TEST | moderngl.BLEND)
        self.cam_tex.use(0)
        self.plate_tex.use(1)
        self.mask_tex.use(2)
        (self.sharingan_mangekyo if self.use_mangekyo else self.sharingan_3tomoe).use(3)
        self.portal_world_tex.use(8)
        self.shrine_world_tex.use(9)

        _set_u(self.base_prog, "u_effect_mode", mode_id)
        _set_u(self.base_prog, "u_time", float(now % 1000.0))
        _set_u(self.base_prog, "u_dissolve", float(dissolve))
        _set_u(self.base_prog, "u_genjutsu", float(genjutsu))
        _set_u(self.base_prog, "u_eye_alpha", float(eye_alpha))
        _set_u(self.base_prog, "u_eye_spin", float(eye_spin))
        _set_u(self.base_prog, "u_eye_l", tuple(float(x) for x in eye_l))
        _set_u(self.base_prog, "u_eye_r", tuple(float(x) for x in eye_r))
        _set_u(self.base_prog, "u_face_frame", tuple(float(x) for x in face_frame))
        _set_u(self.base_prog, "u_plate_gain", tuple(float(x) for x in plate_gain))
        _set_u(self.base_prog, "u_thanos_bounds", tuple(float(x) for x in thanos_bounds))
        _set_u(self.base_prog, "u_portal_par", (float(parallax[0]), float(parallax[1])))

        if strange_sim is not None and mode_id == 2:
            _set_u(self.base_prog, "u_portal_geom", (float(strange_sim.cx), float(strange_sim.cy), float(strange_sim.radius), float(strange_sim.portal_alpha)))
            _set_u(self.base_prog, "u_portal_fx", (float(strange_sim.intensity), float(strange_sim.spin_angle % 628.3), 1.0 if strange_sim.is_front else 0.0, float(strange_sim.draw_arc)))
        else:
            _set_u(self.base_prog, "u_portal_geom", (0.5, 0.5, 0.0, 0.0))
            _set_u(self.base_prog, "u_portal_fx", (0.0, 0.0, 0.0, 1.0))

        if thor_sim is not None and mode_id == 3:
            _set_u(self.base_prog, "u_thor_fx", (float(thor_sim.storm_alpha), float(eye_alpha), float(thor_sim.bifrost_alpha), float(thor_sim.bifrost_x)))
        else:
            _set_u(self.base_prog, "u_thor_fx", (0.0, 0.0, 0.0, 0.5))

        if sukuna_sim is not None and mode_id == 4:
            eff_slice = max(float(sukuna_sim.slice_amount), float(sukuna_sim.flick_slice) * 0.45)
            _set_u(self.base_prog, "u_sukuna_fx", (float(sukuna_sim.shrine_alpha), float(eye_alpha), eff_slice, float(sukuna_sim.slice_angle)))
        else:
            _set_u(self.base_prog, "u_sukuna_fx", (0.0, 0.0, 0.0, 0.0))

        self.base_vao.render(moderngl.TRIANGLES)

        # --- PASS 2: 3D GPU VFX Layer into Float16 HDR Accumulator ---
        self.accum_fbo.use()
        self.ctx.clear(0.0, 0.0, 0.0, 0.0)

        if mode_id == 0 and swarm is not None and swarm.is_active(now):
            # ITACHI: 3D Articulated Crows + Feathers with Multi-Sample Shutter Motion Blur
            n_samp = self.motion_samples
            shutter = 0.018
            if n_samp > 1:
                fracs = [i / float(n_samp - 1) for i in range(n_samp)]
                raw_w = [0.24 + 0.76 * (f ** 1.4) for f in fracs]
                w_sum = sum(raw_w)
                weights = [w / w_sum for w in raw_w]
            else:
                fracs, weights = [1.0], [1.0]
            self.feather_tex.use(4)

            for s_i in range(n_samp):
                ts = now - shutter * (1.0 - fracs[s_i])
                crows_arr = swarm.eval_crows(ts)
                feath_arr = swarm.eval_feathers(ts)
                if len(crows_arr) == 0 and len(feath_arr) == 0:
                    continue

                self.vfx_msaa_fbo.use()
                self.ctx.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
                self.ctx.enable(moderngl.DEPTH_TEST | moderngl.BLEND)
                self.ctx.disable(moderngl.CULL_FACE)
                self.ctx.blend_func = (moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)

                if len(crows_arr) > 0:
                    self.crow_inst_vbo.orphan(max(128, len(crows_arr)) * 11 * 4)
                    self.crow_inst_vbo.write(np.ascontiguousarray(crows_arr).tobytes())
                    self.crow_vao.render(moderngl.TRIANGLES, instances=len(crows_arr))

                if len(feath_arr) > 0:
                    self.feath_inst_vbo.orphan(max(512, len(feath_arr)) * 8 * 4)
                    self.feath_inst_vbo.write(np.ascontiguousarray(feath_arr).tobytes())
                    self.feath_vao.render(moderngl.TRIANGLES, instances=len(feath_arr))

                self.ctx.copy_framebuffer(self.vfx_resolve_fbo, self.vfx_msaa_fbo)
                self.accum_fbo.use()
                self.ctx.disable(moderngl.DEPTH_TEST)
                self.ctx.enable(moderngl.BLEND)
                self.ctx.blend_func = (moderngl.ONE, moderngl.ONE)
                self.vfx_resolve_tex.use(5)
                _set_u(self.accum_prog, "u_weight", weights[s_i])
                self.accum_vao.render(moderngl.TRIANGLES)

        elif mode_id == 1 and thanos_sys is not None and thanos_prog > 0.002:
            # THANOS: 5,800+ Real-Color 3D Blender Ash Flakes + 12,000 Volumetric Wind Dust Motes!
            self._sync_thanos_vbos(thanos_sys)
            if self._thanos_flake_cnt > 0 or self._thanos_dust_cnt > 0:
                # 2-sample subtle shutter blur on fast wind-blown ash flakes!
                n_s = 2 if self.motion_samples >= 4 else 1
                sub_offs = [-0.012, 0.0] if n_s == 2 else [0.0]
                sub_ws = [0.38, 0.62] if n_s == 2 else [1.0]

                for s_off, s_w in zip(sub_offs, sub_ws):
                    dp = max(0.0, thanos_prog + s_off)
                    self.vfx_msaa_fbo.use()
                    self.ctx.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
                    self.ctx.disable(moderngl.CULL_FACE)
                    self.ctx.enable(moderngl.BLEND)
                    self.ctx.blend_func = (moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA)

                    # 2a. Fine smoky volumetric dust cloud first (depth write off so soft puffs blend seamlessly!)
                    if self._thanos_dust_cnt > 0:
                        self.ctx.disable(moderngl.DEPTH_TEST)
                        self.ctx.enable(moderngl.PROGRAM_POINT_SIZE)
                        _set_u(self.dust_prog, "u_dust_prog", float(dp))
                        _set_u(self.dust_prog, "u_wind_dir", float(thanos_sys.wind_dir))
                        self.dust_vao.render(moderngl.POINTS, vertices=self._thanos_dust_cnt)

                    # 2b. Crisp tumbling 3D sculpted Blender ash flakes with depth test!
                    if self._thanos_flake_cnt > 0:
                        self.ctx.enable(moderngl.DEPTH_TEST)
                        _set_u(self.ash_prog, "u_dust_prog", float(dp))
                        _set_u(self.ash_prog, "u_wind_dir", float(thanos_sys.wind_dir))
                        self.ash_vao.render(moderngl.TRIANGLES, instances=self._thanos_flake_cnt)

                    self.ctx.copy_framebuffer(self.vfx_resolve_fbo, self.vfx_msaa_fbo)
                    self.accum_fbo.use()
                    self.ctx.disable(moderngl.DEPTH_TEST)
                    self.ctx.enable(moderngl.BLEND)
                    self.ctx.blend_func = (moderngl.ONE, moderngl.ONE)
                    self.vfx_resolve_tex.use(5)
                    _set_u(self.accum_prog, "u_weight", s_w)
                    self.accum_vao.render(moderngl.TRIANGLES)

        elif mode_id == 2 and strange_sim is not None:
            # DOCTOR STRANGE: 3D Blender Eldritch Mandala + 3,600 Ballistic Stretched Molten Sparks!
            sparks_arr = strange_sim.build_spark_instances()
            draw_mandala = (strange_sim.mandala_alpha > 0.015 and strange_sim.radius > 0.03)
            if len(sparks_arr) > 0 or draw_mandala:
                self.accum_fbo.use()
                self.ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
                self.ctx.enable(moderngl.BLEND)
                # Pure HDR additive fiery energy blending!
                self.ctx.blend_func = (moderngl.ONE, moderngl.ONE)

                self.mask_tex.use(2)
                behind_val = 0.0 if (strange_sim.is_front or dissolve > 0.15) else 1.0

                if draw_mandala:
                    wx, wy, wz = strange_sim.uv_to_world(strange_sim.cx, strange_sim.cy, -2.0)
                    r_w = strange_sim.radius * 2.0 * (-wz) * strange_sim.half_h * 1.08
                    _set_u(self.mandala_prog, "u_center", (float(wx), float(wy), float(wz)))
                    _set_u(self.mandala_prog, "u_scale", float(r_w))
                    _set_u(self.mandala_prog, "u_spin", float(strange_sim.spin_angle * 0.42))
                    _set_u(self.mandala_prog, "u_tilt_x", float(parallax[1] * 0.25))
                    _set_u(self.mandala_prog, "u_tilt_y", float(-parallax[0] * 0.30))
                    _set_u(self.mandala_prog, "u_behind_person", behind_val)
                    _set_u(self.mandala_prog, "u_rune_mode", 0.0)
                    _set_u(self.mandala_prog, "u_alpha", float(strange_sim.mandala_alpha))
                    _set_u(self.mandala_prog, "u_time", float(now % 1000.0))
                    self.mandala_vao.render(moderngl.TRIANGLES)

                if len(sparks_arr) > 0:
                    _set_u(self.spark_prog, "u_behind_person", behind_val)
                    sb = np.ascontiguousarray(sparks_arr).tobytes()
                    self.spark_inst_vbo.orphan(max(4096 * 9 * 4, len(sb)))
                    self.spark_inst_vbo.write(sb)
                    self.spark_vao.render(moderngl.TRIANGLES, instances=len(sparks_arr))

        elif mode_id == 3 and thor_sim is not None:
            # THOR GOD OF THUNDER: 3D Bifrost Norse Rune + 3D Fractal Branching Lightning Bolts + Rain!
            has_bolts = (thor_bolts is not None and len(thor_bolts) > 0)
            has_rune = (thor_sim.rune_alpha > 0.015)
            if has_bolts or has_rune:
                self.accum_fbo.use()
                self.ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
                self.ctx.enable(moderngl.BLEND)
                self.ctx.blend_func = (moderngl.ONE, moderngl.ONE)
                self.mask_tex.use(2)

                if has_rune:
                    wx, wy, wz = thor_sim.uv_to_world(thor_sim.bifrost_x, 0.22, -2.05)
                    _set_u(self.mandala_prog, "u_center", (float(wx), float(wy), float(wz)))
                    _set_u(self.mandala_prog, "u_scale", 0.72)
                    _set_u(self.mandala_prog, "u_spin", float(now * 0.45))
                    _set_u(self.mandala_prog, "u_tilt_x", 1.12)
                    _set_u(self.mandala_prog, "u_tilt_y", 0.0)
                    _set_u(self.mandala_prog, "u_behind_person", 0.0)
                    _set_u(self.mandala_prog, "u_rune_mode", 1.0)
                    _set_u(self.mandala_prog, "u_alpha", float(thor_sim.rune_alpha))
                    _set_u(self.mandala_prog, "u_time", float(now % 1000.0))
                    self.bifrost_vao.render(moderngl.TRIANGLES)

                if has_bolts:
                    lb = np.ascontiguousarray(thor_bolts).tobytes()
                    self.light_inst_vbo.orphan(max(4096 * 9 * 4, len(lb)))
                    self.light_inst_vbo.write(lb)
                    self.light_vao.render(moderngl.TRIANGLES, instances=len(thor_bolts))

        elif mode_id == 4 and sukuna_sim is not None:
            # SUKUNA: 3D Blender Crescent Dismantle/Cleave Blade Slashes + Rising Shrine Crimson Embers!
            slashes_arr = sukuna_sim.build_slash_instances(now)
            embers_arr = sukuna_sim.build_ember_segments()
            if len(slashes_arr) > 0 or len(embers_arr) > 0:
                self.accum_fbo.use()
                self.ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
                self.ctx.enable(moderngl.BLEND)
                self.ctx.blend_func = (moderngl.ONE, moderngl.ONE)
                self.mask_tex.use(2)

                if len(embers_arr) > 0:
                    _set_u(self.spark_prog, "u_behind_person", 1.0 if dissolve < 0.2 else 0.0)
                    eb = np.ascontiguousarray(embers_arr).tobytes()
                    self.spark_inst_vbo.orphan(max(4096 * 9 * 4, len(eb)))
                    self.spark_inst_vbo.write(eb)
                    self.spark_vao.render(moderngl.TRIANGLES, instances=len(embers_arr))

                if len(slashes_arr) > 0:
                    slb = np.ascontiguousarray(slashes_arr).tobytes()
                    self.slash_inst_vbo.orphan(max(256 * 10 * 4, len(slb)))
                    self.slash_inst_vbo.write(slb)
                    self.slash_vao.render(moderngl.TRIANGLES, instances=len(slashes_arr))

        # --- PASS 3: Final Cinema Composite + Filmic Highlight Rolloff + Flash ---
        self.final_fbo.use()
        self.ctx.disable(moderngl.DEPTH_TEST | moderngl.BLEND)
        self.base_tex.use(6)
        self.accum_tex.use(7)
        _set_u(self.final_prog, "u_tsukuyomi", float(tsukuyomi))
        _set_u(self.final_prog, "u_flash_gold", float(flash_gold))
        _set_u(self.final_prog, "u_flash_cyan", float(flash_cyan))
        _set_u(self.final_prog, "u_flash_crimson", float(flash_crimson))
        self.final_vao.render(moderngl.TRIANGLES)

        raw = self.final_fbo.read(components=3, alignment=1)
        img = np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width, 3))
        return np.ascontiguousarray(img[::-1])

    def release(self):
        self.ctx.release()
