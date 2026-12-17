#!/usr/bin/env python3
"""
VanishCam v2.1 — Itachi Karasu Bunshin no Jutsu (Real-Time Virtual Webcam VFX for macOS)
Zero-lag Apple Silicon M4 Pro architecture:
  - Async MediaPipe VIDEO-mode VisionWorker (background thread -> GPU & VirtualCam NEVER stall!)
  - High-accuracy `selfie_multiclass_256x256` segmentation + live Auto-Exposure/AWB clean-plate matching
  - Glasses-proof 640x360 iris + real eyelid blink tracker (Sharingan shuts cleanly when blinking!)
  - Scale-invariant Itachi hand seal (2-hand vertical seal OR 1-hand Ram half-seal, plus V / Space)
  - Real Blender 5.3.1 3D Raven + Feather meshes on ModernGL Metal GPU with multi-sample Motion Blur
  - Zero-hitch OBS Virtual Camera output ([O] to reconnect anytime, never stalls main loop!)

Hotkeys:
  [V / Space] Vanish / Appear   [R] Recapture Room (4s)   [S] Test Sharingan Always-On
  [E] Mangekyo / 3-Tomoe        [Q] Quality (HIGH/MED/LOW) [C] Switch Camera
  [O] Reconnect OBS VCam        [M] Mute/Unmute SFX        [ESC] Quit
"""
import argparse
import ctypes
import ctypes.util
import json
import math
import os
import queue
import struct
import shutil
import subprocess
import sys
import threading
import time
import cv2
import numpy as np

from renderer import Renderer
from swarm_sim import SwarmSimulator
from thanos_sim import ThanosDustSystem
from strange_sim import StrangePortalSim
from thor_sim import ThorLightningSim
from sukuna_sim import SukunaSlashSim
from vision import Segmenter, HandSeal, EyeTracker, VisionWorker

def _resource_base() -> str:
    if getattr(sys, "frozen", False):
        return getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))

BASE = _resource_base()
SFX_DIR = os.path.join(BASE, "sfx")

QUALITY = {
    "low":    {"msaa": 2, "motion_samples": 4, "crows": 34, "feathers": 130, "ash": 3200, "dust": 6500,  "sparks": 55},
    "medium": {"msaa": 4, "motion_samples": 6, "crows": 46, "feathers": 190, "ash": 4800, "dust": 9500,  "sparks": 78},
    "high":   {"msaa": 4, "motion_samples": 8, "crows": 58, "feathers": 240, "ash": 6200, "dust": 13000, "sparks": 105},
}

EFFECT_MODES = ["itachi", "thanos", "strange", "thor", "sukuna"]
EFFECT_LABELS = {
    "itachi":  "Вороны Итачи",
    "thanos":  "Щелчок Таноса",
    "strange": "Портал Стрэнджа",
    "thor":    "Бог Грома",
    "sukuna":  "Сукуна (Рассечение)",
}


def play_sfx(filename: str, enabled: bool = True):
    if not enabled:
        return
    path = os.path.join(SFX_DIR, filename)
    if not os.path.exists(path):
        return
    try:
        if sys.platform == "darwin":
            subprocess.Popen(["/usr/bin/afplay", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif sys.platform == "win32":
            import winsound
            winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)
        else:
            player = shutil.which("paplay") or shutil.which("aplay")
            if player:
                subprocess.Popen([player, path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass


def synthetic_scene(w=1280, h=720):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / float(w)
    v = yy / float(h)
    room = np.zeros((h, w, 3), dtype=np.float32)
    room[:, :, 0] = 62 + 45 * (1.0 - v) + 28 * np.exp(-((u - 0.18) ** 2 + (v - 0.30) ** 2) / 0.08)
    room[:, :, 1] = 56 + 38 * (1.0 - v) + 18 * np.exp(-((u - 0.18) ** 2 + (v - 0.30) ** 2) / 0.08)
    room[:, :, 2] = 68 + 34 * (1.0 - v) + 36 * np.exp(-((u - 0.82) ** 2 + (v - 0.35) ** 2) / 0.10)
    room[110:340, 880:1150] = np.clip(room[110:340, 880:1150] * 0.55 + np.array([22, 24, 30]), 0, 255)
    room[120:330, 890:1140] = np.clip(room[120:330, 890:1140] * 1.15 + np.array([15, 10, 12]), 0, 255)
    room[520:, :] *= 0.45
    room_u8 = np.clip(room, 0, 255).astype(np.uint8)

    head = ((u - 0.50) / 0.082) ** 2 + ((v - 0.34) / 0.165) ** 2 <= 1.0
    neck = (np.abs(u - 0.50) < 0.036) & (v >= 0.44) & (v <= 0.58)
    torso = ((u - 0.50) / 0.22) ** 2 + ((v - 0.88) / 0.38) ** 2 <= 1.0
    mask = (head | neck | torso).astype(np.float32)
    mask = cv2.GaussianBlur(mask, (11, 11), 0)

    person = room.copy()
    person[torso] = np.array([24, 24, 30], dtype=np.float32)
    person[neck] = np.array([185, 142, 124], dtype=np.float32)
    person[head] = np.array([196, 154, 134], dtype=np.float32)
    hair = head & (v < 0.27 + 0.05 * np.sin((u - 0.42) * 14.0))
    person[hair] = np.array([22, 20, 25], dtype=np.float32)
    for ex in (0.468, 0.532):
        ey_oval = ((u - ex) / 0.019) ** 2 + ((v - 0.335) / 0.016) ** 2 <= 1.0
        person[ey_oval] = np.array([235, 232, 230], dtype=np.float32)
    person_u8 = np.clip(person, 0, 255).astype(np.uint8)
    eye_l = (0.468, 1.0 - 0.335, 0.016, 0.72)
    eye_r = (0.532, 1.0 - 0.335, 0.016, 0.72)
    return person_u8, room_u8, mask, (eye_l, eye_r)


def run_self_test(out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    q = QUALITY["high"]
    w, h = 1280, 720
    renderer = Renderer(w, h, msaa=q["msaa"], motion_samples=q["motion_samples"])
    print(f"[SelfTest] GPU: {renderer.ctx.info.get('GL_RENDERER')} | GL: {renderer.ctx.info.get('GL_VERSION')}")

    seg = Segmenter(w, h)
    hs = HandSeal()
    et = EyeTracker(w / float(h))
    print(f"[SelfTest] MediaPipe VIDEO trackers loaded OK (multiclass={seg.is_multiclass})!")
    seg.close(); hs.close(); et.close()

    person, room, mask, (eye_l, eye_r) = synthetic_scene(w, h)
    renderer.upload_plate(room)
    swarm = SwarmSimulator(aspect=w / float(h), fov_deg=48.0)

    f1 = renderer.render_frame(person, mask, 0.4, dissolve=0.0, genjutsu=0.85, eye_alpha=1.0, eye_spin=0.4, eye_l=eye_l, eye_r=eye_r, tsukuyomi=0.0, swarm=swarm)
    cv2.imwrite(os.path.join(out_dir, "01_sharingan.png"), cv2.cvtColor(f1, cv2.COLOR_RGB2BGR))

    swarm.trigger_vanish(1.0, mask, n_crows=q["crows"], n_feathers=q["feathers"])
    f2 = renderer.render_frame(person, mask, 1.28, dissolve=0.48, genjutsu=0.90, eye_alpha=0.85, eye_spin=1.1, eye_l=eye_l, eye_r=eye_r, tsukuyomi=0.0, swarm=swarm)
    cv2.imwrite(os.path.join(out_dir, "02_dissolve_burst.png"), cv2.cvtColor(f2, cv2.COLOR_RGB2BGR))

    t0 = time.perf_counter()
    for i in range(25):
        f3 = renderer.render_frame(person, mask, 1.55 + i * 0.008, dissolve=0.95, genjutsu=0.65, eye_alpha=0.0, eye_spin=0.0, eye_l=eye_l, eye_r=eye_r, tsukuyomi=0.0, swarm=swarm)
    dt_ms = (time.perf_counter() - t0) * 1000.0 / 25.0
    print(f"[SelfTest] GPU High-Quality (MSAA {q['msaa']}x, {q['motion_samples']}x Motion Blur, {q['crows']} Blender 3D Crows + {q['feathers']} Feathers): {dt_ms:.1f} ms/frame ({1000.0/dt_ms:.1f} FPS!)")
    cv2.imwrite(os.path.join(out_dir, "03_crow_swarm_blur.png"), cv2.cvtColor(f3, cv2.COLOR_RGB2BGR))

    f4 = renderer.render_frame(person, mask, 2.95, dissolve=1.0, genjutsu=0.0, eye_alpha=0.0, eye_spin=0.0, eye_l=eye_l, eye_r=eye_r, tsukuyomi=0.0, swarm=swarm)
    cv2.imwrite(os.path.join(out_dir, "04_invisible_feathers.png"), cv2.cvtColor(f4, cv2.COLOR_RGB2BGR))

    swarm.trigger_appear(5.0, mask, n_crows=52, n_feathers=200)
    f5 = renderer.render_frame(person, mask, 5.95, dissolve=0.12, genjutsu=0.80, eye_alpha=1.0, eye_spin=2.1, eye_l=eye_l, eye_r=eye_r, tsukuyomi=0.92, swarm=swarm)
    cv2.imwrite(os.path.join(out_dir, "05_tsukuyomi_flash.png"), cv2.cvtColor(f5, cv2.COLOR_RGB2BGR))

    # --- Test Mode 1: Thanos 3D Ash-Dust Disintegration ---
    thanos_sys = ThanosDustSystem(aspect=w / float(h), fov_deg=48.0)
    thanos_sys.trigger_vanish(0.0, person, mask, n_flakes=q["ash"], n_dust=q["dust"])
    t0 = time.perf_counter()
    for i in range(20):
        tf = renderer.render_frame(
            person, mask, 0.8 + i * 0.02, dissolve=0.46, genjutsu=0.55,
            effect_mode="thanos", thanos_sys=thanos_sys, thanos_prog=0.56,
            thanos_bounds=(0.28, 0.72, 0.05, 0.90),
        )
    dt_th = (time.perf_counter() - t0) * 1000.0 / 20.0
    print(f"[SelfTest] Thanos 3D Blender Ash ({q['ash']} flakes + {q['dust']} dust): {dt_th:.1f} ms/frame ({1000.0/dt_th:.1f} FPS!)")
    cv2.imwrite(os.path.join(out_dir, "06_thanos_mid_dust.png"), cv2.cvtColor(tf, cv2.COLOR_RGB2BGR))

    tf2 = renderer.render_frame(
        person, mask, 1.5, dissolve=0.84, genjutsu=0.40,
        effect_mode="thanos", thanos_sys=thanos_sys, thanos_prog=0.88,
        thanos_bounds=(0.28, 0.72, 0.05, 0.90),
    )
    cv2.imwrite(os.path.join(out_dir, "07_thanos_late_wind.png"), cv2.cvtColor(tf2, cv2.COLOR_RGB2BGR))

    # --- Test Mode 2: Doctor Strange Hand-Drawn 3D Fire Portal ---
    strange_sim = StrangePortalSim(aspect=w / float(h), fov_deg=48.0)
    strange_sim.cx, strange_sim.cy = 0.50, 0.52
    strange_sim.radius = 0.36
    strange_sim.portal_alpha = 1.0
    strange_sim.intensity = 1.18
    strange_sim.mandala_alpha = 0.78
    strange_sim.draw_arc = 1.0
    strange_sim.is_front = False
    for k in range(36):
        strange_sim.step(k * (1.0 / 30.0), active_ring_emit=q["sparks"])
    t0 = time.perf_counter()
    for i in range(20):
        strange_sim.step(1.2 + i * (1.0 / 30.0), active_ring_emit=q["sparks"])
        sf = renderer.render_frame(
            person, mask, 1.2 + i * (1.0 / 30.0), dissolve=0.0,
            effect_mode="strange", strange_sim=strange_sim, parallax=(0.15, -0.05),
        )
    dt_st = (time.perf_counter() - t0) * 1000.0 / 20.0
    print(f"[SelfTest] Doctor Strange Portal (IMAX Kamar-Taj + 3D Mandala + 3D Sparks): {dt_st:.1f} ms/frame ({1000.0/dt_st:.1f} FPS!)")
    cv2.imwrite(os.path.join(out_dir, "08_strange_portal_behind.png"), cv2.cvtColor(sf, cv2.COLOR_RGB2BGR))

    # Test Strange Portal mid-swallow transition
    strange_sim.is_front = True
    strange_sim.emit_shock_burst(320)
    strange_sim.step(2.0, active_ring_emit=120)
    sf2 = renderer.render_frame(
        person, mask, 2.0, dissolve=0.52,
        effect_mode="strange", strange_sim=strange_sim, parallax=(0.0, 0.0), flash_gold=0.22,
    )
    cv2.imwrite(os.path.join(out_dir, "09_strange_portal_vanish.png"), cv2.cvtColor(sf2, cv2.COLOR_RGB2BGR))

    renderer.release()
    print(f"[SelfTest] Saved 9 keyframes across ALL 3 VFX modes -> {out_dir}")


def activate_macos_foreground():
    """Make Python OpenCV window a genuine macOS foreground app so it ALWAYS receives keyboard focus!"""
    if sys.platform != "darwin":
        return
    try:
        objc = ctypes.CDLL(ctypes.util.find_library("objc"))
        ctypes.CDLL("/System/Library/Frameworks/AppKit.framework/AppKit")
        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p
        msg_ptr = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        msg_bool_i64 = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long)(("objc_msgSend", objc))
        msg_void_bool = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_bool)(("objc_msgSend", objc))
        NSAppCls = objc.objc_getClass(b"NSApplication")
        app = msg_ptr(NSAppCls, objc.sel_registerName(b"sharedApplication"))
        msg_bool_i64(app, objc.sel_registerName(b"setActivationPolicy:"), 0)
        msg_void_bool(app, objc.sel_registerName(b"activateIgnoringOtherApps:"), True)
    except Exception:
        pass


def map_keycode_to_action(raw_key: int):
    """Maps EN letters, RU Cyrillic layout letters, numbers 1-8, Space, and ESC -> action string."""
    if raw_key < 0:
        return None
    low = raw_key & 0xFF
    if raw_key == 27 or low == 27:
        return "quit"
    if raw_key == 32 or low == 32:
        return "vanish"
    # Check full Unicode codepoint first (works natively on Russian & English macOS layouts!)
    ch = chr(raw_key).lower() if 0 < raw_key < 0x110000 else ""
    table = {
        "v": "vanish", "м": "vanish", "1": "vanish",
        "r": "room",   "к": "room",   "b": "room", "и": "room", "2": "room",
        "s": "eyes",   "ы": "eyes",   "3": "eyes",
        "e": "style",  "у": "style",  "4": "style",
        "q": "quality","й": "quality","5": "quality",
        "c": "cam",    "с": "cam",    "6": "cam",
        "o": "vcam",   "щ": "vcam",   "7": "vcam",
        "m": "sfx",    "ь": "sfx",    "8": "sfx",
    }
    if ch in table:
        return table[ch]
    # Fallback for OpenCV builds that strip high byte of UTF-16 Cyrillic (0x04XX -> 0xXX):
    # Note: 'у'(0x43) collides with ASCII 'C'(0x43) only if uppercase C pressed, so check >255 first above!
    if raw_key <= 255:
        stripped_ru = {
            0x3C: "vanish",  # м (0x043C)
            0x1C: "vanish",  # М
            0x3A: "room",    # к (0x043A)
            0x1A: "room",    # К
            0x4B: "eyes",    # ы (0x044B)
            0x39: "quality", # й (0x0439)
            0x49: "vcam",    # щ (0x0449)
            0x4C: "sfx",     # ь (0x044C)
        }
        return stripped_ru.get(low)
    return None


def compute_hud_buttons(w: int, h: int, state: str, test_eyes: bool, mangekyo: bool, quality_key: str, vcam_on: bool, sfx_on: bool):
    """Returns list of (action, label, (x1, y1, x2, y2), bg_bgr, border_bgr) clickable pills along bottom bar."""
    y1, y2 = h - 46, h - 10
    specs = [
        ("vanish",  "V: APPEAR" if state == "INVISIBLE" else "V: VANISH", 148, (40, 38, 175) if state != "INVISIBLE" else (140, 50, 140), (75, 85, 255)),
        ("room",    "R: ROOM 4s", 136, (34, 34, 42), (95, 100, 115)),
        ("eyes",    "S: EYES ON" if test_eyes else "S: EYES", 128, (35, 32, 145) if test_eyes else (34, 34, 42), (70, 80, 255) if test_eyes else (95, 100, 115)),
        ("style",   "E: MANGEKYO" if mangekyo else "E: 3-TOMOE", 148, (34, 34, 42), (95, 100, 115)),
        ("quality", f"Q: {quality_key.upper()}", 118, (34, 34, 42), (95, 100, 115)),
        ("cam",     "C: CAM", 96, (34, 34, 42), (95, 100, 115)),
        ("vcam",    "O: VCAM ON" if vcam_on else "O: VCAM", 132, (35, 110, 52) if vcam_on else (34, 34, 42), (90, 220, 115) if vcam_on else (95, 100, 115)),
        ("sfx",     "M: SFX ON" if sfx_on else "M: MUTE", 118, (34, 34, 42), (95, 100, 115)),
    ]
    gap = 10
    total_w = sum(s[2] for s in specs) + gap * (len(specs) - 1)
    x = (w - total_w) // 2
    btns = []
    for act, lbl, bw, bg, brd in specs:
        btns.append((act, lbl, (x, y1, x + bw, y2), bg, brd))
        x += bw + gap
    return btns


def draw_hud(frame_bgr: np.ndarray, state: str, calib_left: float, seal_prog: float, seal_det: bool, eye_vis: float, fps: float, vcam_name: str, quality_key: str, sfx_on: bool, mangekyo: bool, test_eyes: bool, toast_msg: str, toast_alpha: float):
    """Sleek preview-only HUD with clickable tactile buttons (NOT sent to Virtual Camera!)."""
    h, w = frame_bgr.shape[:2]
    # Top slim status strip
    top_ov = frame_bgr.copy()
    cv2.rectangle(top_ov, (0, 0), (w, 38), (10, 10, 14), -1)
    cv2.rectangle(top_ov, (0, h - 56), (w, h), (10, 10, 14), -1)
    cv2.addWeighted(top_ov, 0.76, frame_bgr, 0.24, 0, frame_bgr)

    if state == "CALIBRATING":
        status = f"STEP OUT OF FRAME ({calib_left:.1f}s) - capturing clean room..."
        col = (60, 210, 255)
        cx, cy = w // 2, h // 2
        cv2.circle(frame_bgr, (cx, cy), 68, (18, 18, 24), -1)
        cv2.circle(frame_bgr, (cx, cy), 68, (40, 180, 255), 3, cv2.LINE_AA)
        num = str(max(1, int(math.ceil(calib_left))))
        cv2.putText(frame_bgr, num, (cx - 24, cy + 24), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 4, cv2.LINE_AA)
        cv2.putText(frame_bgr, "STEP OUT OF FRAME (4s clean background)", (cx - 270, cy + 115), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (255, 255, 255), 2, cv2.LINE_AA)
    elif state == "READY":
        status = "READY: Itachi seal, keys (EN/RU/1-8), or click buttons below"
        col = (120, 245, 140)
    elif state in ("ACTIVATING", "DISAPPEARING"):
        status = "KARASU BUNSHIN! Dissolving into 3D crows..."
        col = (65, 75, 255)
    elif state == "INVISIBLE":
        status = "INVISIBLE: Itachi seal, V / Space, or click APPEAR"
        col = (195, 160, 255)
    else:
        status = "TSUKUYOMI! Rematerializing..."
        col = (65, 65, 255)

    # Top bar: Hand/Eye lock dots + Status + FPS/VCam
    hand_col = (50, 75, 255) if seal_det else (75, 80, 92)
    eye_col = (70, 230, 130) if eye_vis > 0.3 else (75, 80, 92)
    cv2.circle(frame_bgr, (18, 19), 5, hand_col, -1, cv2.LINE_AA)
    cv2.circle(frame_bgr, (34, 19), 5, eye_col, -1, cv2.LINE_AA)
    cv2.putText(frame_bgr, status, (50, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 1, cv2.LINE_AA)

    right_info = f"FPS:{fps:4.1f} | VCam:{vcam_name} | [ESC] Quit"
    (tw, _), _ = cv2.getTextSize(right_info, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
    cv2.putText(frame_bgr, right_info, (w - tw - 16, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (195, 200, 215), 1, cv2.LINE_AA)

    # Bottom bar: 8 Clickable tactile buttons!
    btns = compute_hud_buttons(w, h, state, test_eyes, mangekyo, quality_key, vcam_name != "OFF (press O)", sfx_on)
    for _, lbl, (x1, y1, x2, y2), bg, brd in btns:
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), bg, -1)
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), brd, 1, cv2.LINE_AA)
        (lw, lh), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        tx = x1 + (x2 - x1 - lw) // 2
        ty = y1 + (y2 - y1 + lh) // 2 - 1
        cv2.putText(frame_bgr, lbl, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (242, 244, 248), 1, cv2.LINE_AA)

    # Hand-seal charge bar right above bottom HUD
    if seal_prog > 0.02:
        bw = int(w * seal_prog)
        cv2.rectangle(frame_bgr, (0, h - 60), (bw, h - 56), (40, 55, 255), -1)

    # Instant action toast feedback (top-center)
    if toast_msg and toast_alpha > 0.02:
        (mw, mh), _ = cv2.getTextSize(toast_msg, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
        px0 = (w - mw) // 2 - 22
        px1 = (w + mw) // 2 + 22
        py0, py1 = 52, 92
        tov = frame_bgr.copy()
        cv2.rectangle(tov, (px0, py0), (px1, py1), (18, 18, 24), -1)
        cv2.rectangle(tov, (px0, py0), (px1, py1), (60, 75, 255), 2, cv2.LINE_AA)
        cv2.addWeighted(tov, 0.82 * toast_alpha, frame_bgr, 1.0 - 0.82 * toast_alpha, 0, frame_bgr)
        cv2.putText(frame_bgr, toast_msg, ((w - mw) // 2, 79), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (250, 250, 255), 2, cv2.LINE_AA)

    return btns


def open_camera(cam_idx: int, w: int, h: int):
    if sys.platform == "darwin":
        backends = [cv2.CAP_AVFOUNDATION, cv2.CAP_ANY]
    elif sys.platform == "win32":
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    else:
        backends = [cv2.CAP_V4L2, cv2.CAP_ANY]
    cap = None
    for be in backends:
        try:
            c = cv2.VideoCapture(cam_idx, be)
            if c.isOpened():
                cap = c
                break
            c.release()
        except Exception:
            pass
    if cap is None:
        cap = cv2.VideoCapture(cam_idx)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def try_open_vcam(w: int, h: int):
    try:
        import pyvirtualcam
        vcam = pyvirtualcam.Camera(width=w, height=h, fps=30, fmt=pyvirtualcam.PixelFormat.RGB)
        return vcam, vcam.device
    except Exception as exc:
        print(f"[VanishCam] Virtual camera unavailable ({type(exc).__name__}: {exc})")
        return None, "OFF (press O)"


def compute_plate_gain(cam_rgb: np.ndarray, plate_small: np.ndarray, mask_f32: np.ndarray, cur_gain: np.ndarray) -> np.ndarray:
    """Live per-channel Auto-Exposure/AWB match on clean background pixels so room NEVER jumps in brightness!"""
    if plate_small is None:
        return cur_gain
    cam_s = cv2.resize(cam_rgb, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
    mask_s = cv2.resize(mask_f32, (160, 90), interpolation=cv2.INTER_AREA)
    bg = mask_s < 0.06
    if int(bg.sum()) < 400:
        return cur_gain
    cam_mean = cam_s[bg].mean(axis=0) + 2.0
    plate_mean = plate_small[bg].mean(axis=0) + 2.0
    ratio = np.clip(cam_mean / plate_mean, 0.70, 1.42)
    return 0.90 * cur_gain + 0.10 * ratio


def run_live(cam_idx: int, quality_key: str, no_vcam: bool, skip_calib: bool):
    w, h = 1280, 720
    q = QUALITY[quality_key]

    print(f"[Itachi] Opening webcam {cam_idx} at {w}x{h}...")
    cap = open_camera(cam_idx, w, h)
    if not cap.isOpened():
        for alt in [0, 1, 2, 3]:
            if alt == cam_idx:
                continue
            cap = open_camera(alt, w, h)
            if cap.isOpened():
                cam_idx = alt
                print(f"[Itachi] Switched to available camera index {cam_idx}.")
                break
    if not cap.isOpened():
        print("[Itachi] ERROR: Could not open webcam! Check macOS Camera permission in System Settings.")
        sys.exit(1)

    renderer = Renderer(w, h, msaa=q["msaa"], motion_samples=q["motion_samples"])
    print(f"[Itachi] GPU: {renderer.ctx.info.get('GL_RENDERER')} ({renderer.ctx.info.get('GL_VERSION')})")

    # Async background MediaPipe VIDEO worker -> ZERO main-loop lag!
    vision = VisionWorker(w, h, hold_sec=0.35, cooldown_sec=1.35)
    swarm = SwarmSimulator(aspect=w / float(h), fov_deg=48.0)

    # Check OBS Virtual Camera ONCE at startup (NEVER stall main loop every 4s! Press [O] anytime to reconnect!)
    vcam = None
    vcam_label = "OFF (press O)"
    if not no_vcam:
        vcam, vcam_label = try_open_vcam(w, h)
        if vcam is not None:
            print(f"[Itachi] Virtual Camera ACTIVE: {vcam.device} ({vcam.backend})")
        else:
            print("[Itachi] Virtual Camera OFF (enable OBS Virtual Camera in System Settings, then press O).")

    state = "READY" if skip_calib else "CALIBRATING"
    calib_start = time.perf_counter()
    calib_dur = 4.0
    plate_accum = None
    plate_count = 0
    plate_ready = False
    plate_small = None
    plate_gain = np.array([1.0, 1.0, 1.0], dtype=np.float32)

    state_t0 = time.perf_counter()
    sfx_on = True
    test_eyes = False
    last_fps_t = time.perf_counter()
    fps_cnt = 0
    fps_val = 30.0
    frame_idx = 0

    win_name = "VanishCam v2.2 — Itachi Karasu Bunshin (OBS Virtual Cam)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 1024, 576)
    # Transform Python process to a genuine macOS foreground app so keyboard focus ALWAYS works!
    activate_macos_foreground()

    clicked_actions = []
    hud_btns_ref = [[]]

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            for act, _, (x1, y1, x2, y2), _, _ in hud_btns_ref[0]:
                if x1 <= x <= x2 and y1 <= y <= y2:
                    clicked_actions.append(act)
                    break

    cv2.setMouseCallback(win_name, on_mouse)
    toast_msg = ""
    toast_until = 0.0

    def show_toast(msg: str):
        nonlocal toast_msg, toast_until
        toast_msg = msg
        toast_until = time.perf_counter() + 1.4

    print("[Itachi] Step out of frame for 4 seconds to capture clean background plate (or press R / click ROOM 4s).")

    try:
        while True:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                time.sleep(0.005)
                continue

            if bgr.shape[1] != w or bgr.shape[0] != h:
                bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_LINEAR)
            bgr = cv2.flip(bgr, 1)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            now = time.perf_counter()
            frame_idx += 1

            # --- Calibration: average clean room plate over final 2.0s of 4.0s countdown ---
            calib_left = 0.0
            if state == "CALIBRATING":
                el = now - calib_start
                calib_left = max(0.0, calib_dur - el)
                if el >= 1.8:
                    if plate_accum is None:
                        plate_accum = rgb.astype(np.float64)
                    else:
                        plate_accum += rgb.astype(np.float64)
                    plate_count += 1
                if el >= calib_dur:
                    plate = np.clip(plate_accum / max(1, plate_count), 0, 255).astype(np.uint8) if plate_count > 0 else rgb.copy()
                    renderer.upload_plate(plate)
                    plate_small = cv2.resize(plate, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
                    plate_gain = np.array([1.0, 1.0, 1.0], dtype=np.float32)
                    plate_ready = True
                    state = "READY"
                    state_t0 = now
                    print("[Itachi] Clean room plate ready! Step back in & hold Itachi hand seal (or press V) to vanish.")
            elif not plate_ready:
                renderer.upload_plate(rgb)
                plate_small = cv2.resize(rgb, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
                plate_ready = True

            # --- Submit newest frame to background VisionWorker (NON-BLOCKING!) ---
            need_seg = (state != "CALIBRATING")
            need_hand = state in ("READY", "INVISIBLE")
            need_eyes = (state in ("READY", "ACTIVATING", "DISAPPEARING", "APPEARING"))
            vision.submit(rgb, need_seg=need_seg, need_hand=need_hand, need_eyes=need_eyes)
            mask, eye_l, eye_r, eye_vis, triggered, seal_prog, seal_det, _, _ = vision.poll()

            # Live Auto-Exposure/AWB match on clean background pixels when visible (or gently lock during vanish!)
            if state == "READY" and plate_small is not None and frame_idx % 2 == 0:
                plate_gain = compute_plate_gain(rgb, plate_small, mask, plate_gain)

            # --- Keyboard (EN + RU + 1-8 + Space + ESC) AND Mouse-Click HUD Controls ---
            raw_key = cv2.waitKeyEx(1)
            action = map_keycode_to_action(raw_key)
            if action is None and clicked_actions:
                action = clicked_actions.pop(0)

            if action == "quit":
                break
            elif action == "vanish":
                if state in ("READY", "INVISIBLE"):
                    triggered = True
                    show_toast("KARASU BUNSHIN!" if state == "READY" else "TSUKUYOMI — APPEARING!")
                elif state == "CALIBRATING":
                    # Allow skipping calibration immediately if user clicks Vanish
                    show_toast("WAIT FOR ROOM CAPTURE (4s)")
            elif action == "room":
                state = "CALIBRATING"
                calib_start = now
                plate_accum = None
                plate_count = 0
                show_toast("STEP OUT OF FRAME (4s ROOM CAPTURE)")
                print("[Itachi] Recapturing 4s clean room plate — step out of frame!")
            elif action == "eyes":
                test_eyes = not test_eyes
                show_toast(f"SHARINGAN TEST: {'ON' if test_eyes else 'OFF'}")
                print(f"[Itachi] Always-On Sharingan test -> {'ON' if test_eyes else 'OFF'}")
            elif action == "style":
                renderer.use_mangekyo = not renderer.use_mangekyo
                st_lbl = "MANGEKYO (ITACHI)" if renderer.use_mangekyo else "3-TOMOE SHARINGAN"
                show_toast(f"EYES: {st_lbl}")
                print(f"[Itachi] Sharingan style -> {st_lbl}")
            elif action == "sfx":
                sfx_on = not sfx_on
                show_toast(f"SFX: {'ON' if sfx_on else 'MUTED'}")
                print(f"[Itachi] SFX -> {'ON' if sfx_on else 'OFF'}")
            elif action == "vcam":
                if vcam is None and not no_vcam:
                    vcam, vcam_label = try_open_vcam(w, h)
                    show_toast(f"VIRTUAL CAM: {vcam_label}")
                    print(f"[Itachi] Virtual Camera reconnect -> {vcam_label}")
                else:
                    show_toast(f"VIRTUAL CAM ACTIVE: {vcam_label}")
            elif action == "quality":
                order = ["low", "medium", "high"]
                quality_key = order[(order.index(quality_key) + 1) % len(order)]
                q = QUALITY[quality_key]
                renderer.motion_samples = q["motion_samples"]
                show_toast(f"QUALITY: {quality_key.upper()} ({q['crows']} CROWS)")
                print(f"[Itachi] Quality -> {quality_key.upper()} (motion_samples={q['motion_samples']})")
            elif action == "cam":
                switched = False
                for step in range(1, 4):
                    nxt = (cam_idx + step) % 4
                    test_cap = open_camera(nxt, w, h)
                    if test_cap.isOpened():
                        cap.release()
                        cap = test_cap
                        cam_idx = nxt
                        state = "CALIBRATING"
                        calib_start = now
                        plate_accum = None
                        plate_count = 0
                        switched = True
                        show_toast(f"SWITCHED TO CAMERA {cam_idx}")
                        print(f"[Itachi] Switched to camera index {cam_idx} — recapturing clean room plate!")
                        break
                    else:
                        test_cap.release()
                if not switched:
                    show_toast(f"ONLY CAMERA {cam_idx} AVAILABLE")

            # --- State Transitions (Snappy, Cinematic 1-to-1 Reel Choreography!) ---
            if triggered and state == "READY":
                state = "ACTIVATING"
                state_t0 = now
                play_sfx("sharingan.wav", sfx_on)
                print("[Itachi] Sharingan! Karasu Bunshin activating...")
            elif triggered and state == "INVISIBLE":
                state = "APPEARING"
                state_t0 = now
                swarm.trigger_appear(now, mask, n_crows=q["crows"], n_feathers=q["feathers"])
                play_sfx("crows_appear.wav", sfx_on)
                print("[Itachi] Crows converging — rematerializing!")

            dissolve = 0.0
            genjutsu = 0.0
            eye_alpha = 0.0
            eye_spin = 0.0
            tsukuyomi = 0.0

            el = now - state_t0
            if state == "READY":
                if test_eyes:
                    eye_alpha = 0.95
                    eye_spin = now * 1.8
                elif seal_prog > 0.08:
                    p = (seal_prog - 0.08) / 0.92
                    eye_alpha = p * 0.88
                    genjutsu = p * 0.40
                    eye_spin = p * 1.5
            elif state == "ACTIVATING":
                u = min(1.0, el / 0.44)
                eye_alpha = min(1.0, 0.60 + u * 0.45)
                genjutsu = 0.38 + 0.52 * u
                eye_spin = 1.5 + el * 4.8
                if el >= 0.44:
                    state = "DISAPPEARING"
                    state_t0 = now
                    swarm.trigger_vanish(now, mask, n_crows=q["crows"], n_feathers=q["feathers"])
                    play_sfx("crows_vanish.wav", sfx_on)
                    print("[Itachi] Karasu Bunshin! Exploding into 3D crows!")
            elif state == "DISAPPEARING":
                # Clean fast 0.44s dissolve right behind erupting 3D crows!
                dissolve = min(1.0, el / 0.44)
                dissolve = dissolve * dissolve * (3.0 - 2.0 * dissolve)
                eye_alpha = max(0.0, 1.0 - el / 0.28)
                eye_spin = 3.6 + el * 5.0
                genjutsu = 0.88 * max(0.0, 1.0 - max(0.0, el - 0.40) / 0.60)
                if el >= 1.00:
                    state = "INVISIBLE"
                    state_t0 = now
                    print("[Itachi] INVISIBLE! Hold hand seal (or press V) to reappear.")
            elif state == "INVISIBLE":
                dissolve = 1.0
                if seal_prog > 0.08:
                    genjutsu = ((seal_prog - 0.08) / 0.92) * 0.42
            elif state == "APPEARING":
                if el < 0.36:
                    dissolve = 1.0
                    genjutsu = min(0.85, (el / 0.36) * 0.85)
                elif el < 0.88:
                    u = (el - 0.36) / 0.52
                    ue = u * u * (3.0 - 2.0 * u)
                    dissolve = 1.0 - ue
                    genjutsu = 0.85
                    eye_alpha = min(1.0, u * 1.4)
                    eye_spin = el * 4.8
                elif el < 1.01:
                    # Iconic ~125ms Tsukuyomi negative-crimson flash punch!
                    dissolve = 0.0
                    eye_alpha = 1.0
                    eye_spin = el * 5.4
                    flash_u = (el - 0.88) / 0.13
                    tsukuyomi = math.sin(flash_u * math.pi) ** 0.45
                    genjutsu = 0.85 * (1.0 - flash_u)
                else:
                    dissolve = 0.0
                    fade = max(0.0, 1.0 - (el - 1.01) / 0.45)
                    eye_alpha = fade
                    eye_spin = el * 3.0
                    genjutsu = fade * 0.25
                    if el >= 1.48:
                        state = "READY"
                        state_t0 = now
                        print("[Itachi] Back on camera! Ready.")

            # Multiply eye_alpha by live tracked face visibility so Sharingan NEVER floats frozen in mid-air!
            eff_eye_alpha = eye_alpha * eye_vis

            if state == "CALIBRATING":
                out_rgb = rgb
            else:
                out_rgb = renderer.render_frame(
                    rgb, mask, now,
                    dissolve=dissolve,
                    genjutsu=genjutsu,
                    eye_alpha=eff_eye_alpha,
                    eye_spin=eye_spin,
                    eye_l=eye_l,
                    eye_r=eye_r,
                    tsukuyomi=tsukuyomi,
                    swarm=swarm,
                    plate_gain=tuple(float(x) for x in plate_gain),
                )

            if vcam is not None:
                vcam.send(out_rgb)

            fps_cnt += 1
            if now - last_fps_t >= 0.5:
                fps_val = fps_cnt / (now - last_fps_t)
                fps_cnt = 0
                last_fps_t = now

            preview_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
            t_alpha = min(1.0, max(0.0, (toast_until - now) / 0.35)) if toast_until > now else 0.0
            hud_btns_ref[0] = draw_hud(preview_bgr, state, calib_left, seal_prog, seal_det, eye_vis, fps_val, vcam_label, quality_key, sfx_on, renderer.use_mangekyo, test_eyes, toast_msg, t_alpha)
            cv2.imshow(win_name, preview_bgr)
            if frame_idx == 2:
                # Re-assert macOS foreground focus right after HighGUI creates NSWindow!
                activate_macos_foreground()
            if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                break

    finally:
        cap.release()
        if vcam is not None:
            vcam.close()
        vision.close()
        renderer.release()
        cv2.destroyAllWindows()
        print("[Itachi] Cleanly exited.")


def open_working_camera(preferred_idx: int, w: int, h: int):
    """Opens the first camera index that ACTUALLY delivers a live video frame (automatically skips idle OBS Virtual Camera!)."""
    order = [preferred_idx] + [i for i in (0, 1, 2, 3) if i != preferred_idx]
    for idx in order:
        cap = open_camera(idx, w, h)
        if not cap.isOpened():
            cap.release()
            continue
        t_end = time.perf_counter() + 1.8
        got = False
        while time.perf_counter() < t_end:
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                got = True
                break
            time.sleep(0.03)
        if got:
            print(f"[Itachi] Verified LIVE frames from camera index {idx}!")
            return cap, idx
        print(f"[Itachi] Skipping camera index {idx} (no live frames — likely idle virtual cam).")
        cap.release()
    return None, preferred_idx


def run_bridge(cam_idx: int, quality_key: str, no_vcam: bool, skip_calib: bool):
    """
    Headless native-UI bridge mode for VanishCam.app v3.0 (Swift Cocoa UI):
      - Redirects all Python logs to stderr (-> vanishcam.log)
      - Streams clean 1280x720 RGB frames to OBS Virtual Camera at full 30 FPS even when minimized/hidden
      - Streams length-prefixed JSON metadata + 960x540 JPEG preview frames on raw binary stdout fd
      - Receives 1-line commands from Swift UI on stdin (`vanish`, `room`, `eyes`, `style`, `quality`, `cam`, `vcam`, `sfx`, `vis 0/1`, `quit`)
    """
    raw_out_fd = os.dup(1)
    if sys.platform == "win32":
        import msvcrt
        msvcrt.setmode(raw_out_fd, os.O_BINARY)
    os.dup2(2, 1)
    sys.stdout = sys.stderr

    def write_all(fd: int, data: bytes):
        mv = memoryview(data)
        total = 0
        n = len(mv)
        while total < n:
            written = os.write(fd, mv[total:])
            if written <= 0:
                raise BrokenPipeError("Pipe closed")
            total += written

    cmd_q: "queue.Queue[str]" = queue.Queue()
    stop_flag = [False]

    def stdin_reader():
        try:
            for line in sys.stdin:
                cmd = line.strip()
                if cmd:
                    cmd_q.put(cmd)
                    if cmd == "quit":
                        break
        except Exception:
            pass
        stop_flag[0] = True

    threading.Thread(target=stdin_reader, daemon=True).start()

    w, h = 1280, 720
    q = QUALITY[quality_key]

    print(f"[Itachi] Bridge starting — probing live webcam (preferred={cam_idx}) at {w}x{h}...")
    cap, cam_idx = open_working_camera(cam_idx, w, h)
    if cap is None:
        print("[Itachi] ERROR: Could not open any live webcam!")
        sys.exit(1)

    renderer = Renderer(w, h, msaa=q["msaa"], motion_samples=q["motion_samples"])
    print(f"[Itachi] GPU: {renderer.ctx.info.get('GL_RENDERER')} ({renderer.ctx.info.get('GL_VERSION')})")

    vision = VisionWorker(w, h, hold_sec=0.35, cooldown_sec=1.35)
    swarm = SwarmSimulator(aspect=w / float(h), fov_deg=48.0)
    thanos_sys = ThanosDustSystem(aspect=w / float(h), fov_deg=48.0)
    strange_sim = StrangePortalSim(aspect=w / float(h), fov_deg=48.0)
    thor_sim = ThorLightningSim(aspect=w / float(h), fov_deg=48.0)
    sukuna_sim = SukunaSlashSim(aspect=w / float(h), fov_deg=48.0)

    vcam = None
    vcam_label = "OFF"
    if not no_vcam:
        vcam, vcam_label = try_open_vcam(w, h)
        if vcam is not None:
            print(f"[Itachi] Virtual Camera ACTIVE: {vcam.device} ({vcam.backend})")
        else:
            vcam_label = "OFF"
            print("[Itachi] Virtual Camera OFF (click VCam button after enabling OBS Virtual Camera).")

    effect_mode = "itachi"  # 'itachi' | 'thanos' | 'strange' | 'thor' | 'sukuna'
    state = "READY" if skip_calib else "CALIBRATING"
    calib_start = time.perf_counter()
    calib_dur = 4.0
    plate_accum = None
    plate_count = 0
    plate_ready = False
    plate_small = None
    plate_gain = np.array([1.0, 1.0, 1.0], dtype=np.float32)

    state_t0 = time.perf_counter()
    sfx_on = True
    test_eyes = False
    ui_visible = True
    last_fps_t = time.perf_counter()
    fps_cnt = 0
    fps_val = 30.0
    frame_idx = 0
    toast_msg = ""
    toast_until = 0.0

    # Per-mode helper state
    thanos_bounds = (0.24, 0.76, 0.05, 0.92)
    thanos_dust_started = False
    last_spark_sfx_t = -10.0
    last_arc_sfx_t = -10.0
    last_storm_bolt_t = -10.0
    strange_close_sfx_played = False
    strange_manual_draw = False
    parallax_smooth = [0.0, 0.0]

    def show_toast(msg: str):
        nonlocal toast_msg, toast_until
        toast_msg = msg
        toast_until = time.perf_counter() + 1.8

    def reset_effect_state(now_t: float):
        nonlocal state, state_t0, thanos_dust_started, strange_close_sfx_played, strange_manual_draw
        if state != "CALIBRATING":
            state = "READY"
            state_t0 = now_t
        thanos_sys.active = False
        thanos_dust_started = False
        strange_close_sfx_played = False
        strange_manual_draw = False
        strange_sim.radius = 0.0
        strange_sim.portal_alpha = 0.0
        strange_sim.intensity = 0.0
        strange_sim.mandala_alpha = 0.0
        strange_sim.is_front = False
        thor_sim.storm_alpha = 0.0
        thor_sim.eye_alpha = 0.0
        thor_sim.bifrost_alpha = 0.0
        thor_sim.rune_alpha = 0.0
        thor_sim.burst_bolts.clear()
        sukuna_sim.shrine_alpha = 0.0
        sukuna_sim.marks_alpha = 0.0
        sukuna_sim.slice_amount = 0.0
        sukuna_sim.flick_slice = 0.0
        sukuna_sim.slashes.clear()

    first_sent = False
    try:
        while not stop_flag[0]:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                try:
                    c_early = cmd_q.get_nowait()
                    if c_early == "quit":
                        stop_flag[0] = True
                        break
                    elif c_early.startswith("vis "):
                        ui_visible = (c_early.split(" ", 1)[1].strip() == "1")
                    else:
                        cmd_q.put(c_early)
                except queue.Empty:
                    pass
                time.sleep(0.01)
                continue

            if bgr.shape[1] != w or bgr.shape[0] != h:
                bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_LINEAR)
            bgr = cv2.flip(bgr, 1)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            now = time.perf_counter()
            frame_idx += 1

            # --- Calibration (4s clean room plate) ---
            calib_left = 0.0
            if state == "CALIBRATING":
                el = now - calib_start
                calib_left = max(0.0, calib_dur - el)
                if el >= 1.8:
                    if plate_accum is None:
                        plate_accum = rgb.astype(np.float64)
                    else:
                        plate_accum += rgb.astype(np.float64)
                    plate_count += 1
                if el >= calib_dur:
                    plate = np.clip(plate_accum / max(1, plate_count), 0, 255).astype(np.uint8) if plate_count > 0 else rgb.copy()
                    renderer.upload_plate(plate)
                    plate_small = cv2.resize(plate, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
                    plate_gain = np.array([1.0, 1.0, 1.0], dtype=np.float32)
                    plate_ready = True
                    state = "READY"
                    state_t0 = now
                    show_toast("Комната сохранена! Можно возвращаться")
                    print("[Itachi] Clean room plate ready!")
            elif not plate_ready:
                renderer.upload_plate(rgb)
                plate_small = cv2.resize(rgb, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
                plate_ready = True

            # --- Non-blocking background VisionWorker ---
            need_seg = (state != "CALIBRATING")
            need_hand = (state in ("READY", "INVISIBLE", "PORTAL_OPEN", "STORM_ACTIVE", "SHRINE_OPEN")) or (effect_mode in ("strange", "thor", "sukuna") and state != "CALIBRATING")
            need_eyes = (
                (effect_mode == "itachi" and state in ("READY", "ACTIVATING", "DISAPPEARING", "APPEARING"))
                or (effect_mode == "strange" and state == "PORTAL_OPEN")
                or (effect_mode == "thor" and state in ("READY", "STORM_ACTIVE", "DISAPPEARING", "APPEARING"))
                or (effect_mode == "sukuna" and state in ("READY", "SHRINE_OPEN", "DISAPPEARING", "APPEARING"))
            )
            vision.submit(rgb, need_seg=need_seg, need_hand=need_hand, need_eyes=need_eyes, mode=effect_mode)
            mask, eye_l, eye_r, eye_vis, triggered, seal_prog, seal_det, hand_info, face_frame = vision.poll()

            if state in ("READY", "PORTAL_OPEN", "STORM_ACTIVE", "SHRINE_OPEN") and plate_small is not None and frame_idx % 2 == 0:
                plate_gain = compute_plate_gain(rgb, plate_small, mask, plate_gain)

            # Track live person bounds for pixel-locked Thanos directional erosion
            if effect_mode == "thanos" and state == "READY" and frame_idx % 4 == 0:
                ys_m, xs_m = np.where(mask[::4, ::4] > 0.35)
                if len(xs_m) > 40:
                    u0 = float(np.percentile(xs_m, 3)) / (w / 4.0)
                    u1 = float(np.percentile(xs_m, 97)) / (w / 4.0)
                    v_top = float(np.percentile(ys_m, 3)) / (h / 4.0)
                    v_bot = float(np.percentile(ys_m, 97)) / (h / 4.0)
                    thanos_bounds = (u0, u1, 1.0 - v_bot, 1.0 - v_top)

            # Smooth live head parallax for Doctor Strange Kamar-Taj & Sukuna Malevolent Shrine!
            if effect_mode in ("strange", "sukuna") and eye_vis > 0.25:
                head_x = 0.5 * (eye_l[0] + eye_r[0]) - 0.5
                head_y = 0.5 * (eye_l[1] + eye_r[1]) - 0.5
                parallax_smooth[0] = 0.86 * parallax_smooth[0] + 0.14 * (-head_x * 2.2)
                parallax_smooth[1] = 0.86 * parallax_smooth[1] + 0.14 * (head_y * 1.8)

            # --- Drain UI commands from Swift native window ---
            manual_trigger = False
            while True:
                try:
                    cmd = cmd_q.get_nowait()
                except queue.Empty:
                    break
                if cmd == "quit":
                    stop_flag[0] = True
                    break
                elif cmd.startswith("vis "):
                    ui_visible = (cmd.split(" ", 1)[1].strip() == "1")
                elif cmd == "mode_next":
                    nxt_m = EFFECT_MODES[(EFFECT_MODES.index(effect_mode) + 1) % len(EFFECT_MODES)]
                    effect_mode = nxt_m
                    reset_effect_state(now)
                    show_toast(f"Эффект: {EFFECT_LABELS[effect_mode]}")
                    print(f"[VanishCam] Switched effect mode -> {effect_mode}")
                elif cmd.startswith("mode "):
                    req_m = cmd.split(" ", 1)[1].strip()
                    if req_m in EFFECT_MODES and req_m != effect_mode:
                        effect_mode = req_m
                        reset_effect_state(now)
                        show_toast(f"Эффект: {EFFECT_LABELS[effect_mode]}")
                        print(f"[VanishCam] Switched effect mode -> {effect_mode}")
                elif cmd == "vanish":
                    print(f"[VanishCam] UI cmd -> vanish (mode={effect_mode}, state={state})")
                    if state in ("READY", "INVISIBLE", "PORTAL_OPEN", "STORM_ACTIVE", "SHRINE_OPEN"):
                        triggered = True
                        manual_trigger = True
                    elif state == "CALIBRATING":
                        show_toast("Идёт скан комнаты (4с)...")
                elif cmd == "room":
                    state = "CALIBRATING"
                    calib_start = now
                    plate_accum = None
                    plate_count = 0
                    thanos_sys.active = False
                    strange_sim.radius = 0.0
                    strange_sim.portal_alpha = 0.0
                    strange_sim.intensity = 0.0
                    show_toast("Выйди из кадра на 4 сек — скан комнаты")
                    print("[Itachi] Recapturing 4s clean room plate...")
                elif cmd == "eyes":
                    test_eyes = not test_eyes
                    show_toast(f"Тест Шарингана: {'ВКЛ' if test_eyes else 'ВЫКЛ'}")
                elif cmd == "style":
                    renderer.use_mangekyo = not renderer.use_mangekyo
                    show_toast("Глаза: Мангекё Итачи" if renderer.use_mangekyo else "Глаза: 3-Томоэ")
                elif cmd == "sfx":
                    sfx_on = not sfx_on
                    show_toast(f"Звук SFX: {'ВКЛ' if sfx_on else 'ВЫКЛ'}")
                elif cmd == "vcam":
                    if vcam is None and not no_vcam:
                        vcam, vcam_label = try_open_vcam(w, h)
                        if vcam is None:
                            vcam_label = "OFF"
                        show_toast(f"OBS VCam: {vcam_label}")
                    else:
                        show_toast(f"OBS VCam активна: {vcam_label}")
                elif cmd == "quality":
                    order = ["low", "medium", "high"]
                    quality_key = order[(order.index(quality_key) + 1) % len(order)]
                    q = QUALITY[quality_key]
                    renderer.motion_samples = q["motion_samples"]
                    show_toast(f"Качество: {quality_key.upper()}")
                elif cmd == "cam":
                    switched = False
                    for step in range(1, 4):
                        nxt = (cam_idx + step) % 4
                        test_cap = open_camera(nxt, w, h)
                        if not test_cap.isOpened():
                            test_cap.release()
                            continue
                        got_f = False
                        t_chk = time.perf_counter() + 1.0
                        while time.perf_counter() < t_chk:
                            ok_c, fr_c = test_cap.read()
                            if ok_c and fr_c is not None and fr_c.size > 0:
                                got_f = True
                                break
                            time.sleep(0.03)
                        if got_f:
                            cap.release()
                            cap = test_cap
                            cam_idx = nxt
                            state = "CALIBRATING"
                            calib_start = now
                            plate_accum = None
                            plate_count = 0
                            switched = True
                            show_toast(f"Камера #{cam_idx} — скан комнаты 4с")
                            break
                        test_cap.release()
                    if not switched:
                        show_toast(f"Доступна только камера #{cam_idx}")

            if stop_flag[0]:
                break

            # =================================================================
            # PER-EFFECT CHOREOGRAPHY & STATE MACHINES
            # =================================================================
            dissolve = 0.0
            genjutsu = 0.0
            eye_alpha = 0.0
            eye_spin = 0.0
            tsukuyomi = 0.0
            flash_gold = 0.0
            flash_cyan = 0.0
            flash_crimson = 0.0
            thanos_prog = 0.0
            thor_bolts = None

            if effect_mode == "itachi":
                if triggered and state == "READY":
                    state = "ACTIVATING"
                    state_t0 = now
                    play_sfx("sharingan.wav", sfx_on)
                    show_toast("КАРАСУ БУНШИН!")
                    print("[Itachi] Sharingan! Karasu Bunshin activating...")
                elif triggered and state == "INVISIBLE":
                    state = "APPEARING"
                    state_t0 = now
                    swarm.trigger_appear(now, mask, n_crows=q["crows"], n_feathers=q["feathers"])
                    play_sfx("crows_appear.wav", sfx_on)
                    show_toast("ЦУКУЁМИ — ВОЗВРАЩЕНИЕ!")
                    print("[Itachi] Crows converging — rematerializing!")

                el = now - state_t0
                if state == "READY":
                    if test_eyes:
                        eye_alpha = 0.95
                        eye_spin = now * 1.8
                    elif seal_prog > 0.08:
                        p = (seal_prog - 0.08) / 0.92
                        eye_alpha = p * 0.88
                        genjutsu = p * 0.40
                        eye_spin = p * 1.5
                elif state == "ACTIVATING":
                    u = min(1.0, el / 0.44)
                    eye_alpha = min(1.0, 0.60 + u * 0.45)
                    genjutsu = 0.38 + 0.52 * u
                    eye_spin = 1.5 + el * 4.8
                    if el >= 0.44:
                        state = "DISAPPEARING"
                        state_t0 = now
                        swarm.trigger_vanish(now, mask, n_crows=q["crows"], n_feathers=q["feathers"])
                        play_sfx("crows_vanish.wav", sfx_on)
                        print("[Itachi] Karasu Bunshin! Exploding into 3D crows!")
                elif state == "DISAPPEARING":
                    dissolve = min(1.0, el / 0.44)
                    dissolve = dissolve * dissolve * (3.0 - 2.0 * dissolve)
                    eye_alpha = max(0.0, 1.0 - el / 0.28)
                    eye_spin = 3.6 + el * 5.0
                    genjutsu = 0.88 * max(0.0, 1.0 - max(0.0, el - 0.40) / 0.60)
                    if el >= 1.00:
                        state = "INVISIBLE"
                        state_t0 = now
                        print("[Itachi] INVISIBLE!")
                elif state == "INVISIBLE":
                    dissolve = 1.0
                    if seal_prog > 0.08:
                        genjutsu = ((seal_prog - 0.08) / 0.92) * 0.42
                elif state == "APPEARING":
                    if el < 0.36:
                        dissolve = 1.0
                        genjutsu = min(0.85, (el / 0.36) * 0.85)
                    elif el < 0.88:
                        u = (el - 0.36) / 0.52
                        ue = u * u * (3.0 - 2.0 * u)
                        dissolve = 1.0 - ue
                        genjutsu = 0.85
                        eye_alpha = min(1.0, u * 1.4)
                        eye_spin = el * 4.8
                    elif el < 1.01:
                        dissolve = 0.0
                        eye_alpha = 1.0
                        eye_spin = el * 5.4
                        flash_u = (el - 0.88) / 0.13
                        tsukuyomi = math.sin(flash_u * math.pi) ** 0.45
                        genjutsu = 0.85 * (1.0 - flash_u)
                    else:
                        dissolve = 0.0
                        fade = max(0.0, 1.0 - (el - 1.01) / 0.45)
                        eye_alpha = fade
                        eye_spin = el * 3.0
                        genjutsu = fade * 0.25
                        if el >= 1.48:
                            state = "READY"
                            state_t0 = now
                            print("[Itachi] Back on camera!")

            elif effect_mode == "thanos":
                if triggered and state == "READY":
                    state = "ACTIVATING"
                    state_t0 = now
                    thanos_dust_started = False
                    play_sfx("thanos_snap.wav", sfx_on)
                    show_toast("ЩЕЛЧОК ТАНОСА — РАСПАД В ПЕПЕЛ!")
                    print("[Thanos] SNAP! Triggering 3D real-color ash disintegration...")
                elif triggered and state == "INVISIBLE":
                    state = "APPEARING"
                    state_t0 = now
                    thanos_sys.trigger_appear(now, rgb, mask, n_flakes=q["ash"], n_dust=q["dust"])
                    play_sfx("thanos_reassemble.wav", sfx_on)
                    show_toast("ОБРАТНЫЙ ЩЕЛЧОК — СБОРКА ИЗ ПЕПЛА!")
                    print("[Thanos] Reverse Blip — reassembling from 3D ash!")

                el = now - state_t0
                if state == "READY":
                    if seal_prog > 0.10:
                        genjutsu = seal_prog * 0.25
                elif state == "ACTIVATING":
                    # Crisp 0.20s golden snap flash before wave cracks across body!
                    flash_gold = math.sin(min(1.0, el / 0.20) * math.pi) * 0.65
                    genjutsu = min(0.65, el / 0.20 * 0.65)
                    if el >= 0.16 and not thanos_dust_started:
                        thanos_dust_started = True
                        thanos_sys.trigger_vanish(now, rgb, mask, n_flakes=q["ash"], n_dust=q["dust"])
                        play_sfx("thanos_dust.wav", sfx_on)
                        state = "DISAPPEARING"
                        state_t0 = now
                        print("[Thanos] Disintegrating into 3D Blender ash flakes!")
                elif state == "DISAPPEARING":
                    act, thanos_prog, dissolve = thanos_sys.eval_progress(now)
                    genjutsu = 0.60 * max(0.0, 1.0 - max(0.0, el - 1.4) / 1.1)
                    if not act:
                        state = "INVISIBLE"
                        state_t0 = now
                        dissolve = 1.0
                        print("[Thanos] Completely dusted (INVISIBLE)!")
                elif state == "INVISIBLE":
                    dissolve = 1.0
                elif state == "APPEARING":
                    act, thanos_prog, dissolve = thanos_sys.eval_progress(now)
                    genjutsu = 0.45 * (1.0 - min(1.0, el / 1.5))
                    if el > 1.15 and el < 1.38:
                        flash_gold = math.sin(((el - 1.15) / 0.23) * math.pi) * 0.45
                    if not act:
                        state = "READY"
                        state_t0 = now
                        dissolve = 0.0
                        print("[Thanos] Fully reassembled!")

            elif effect_mode == "strange":
                # Live Sling-Ring fingertip spark stream whenever User moves his hand in air!
                if hand_info is not None and hand_info["tip_uv"] is not None and hand_info["drawing"] and state != "CALIBRATING":
                    tu, tv = hand_info["tip_uv"]
                    vx, vy = hand_info["vel_uv"]
                    strange_sim.emit_fingertip(tu, tv, vx, vy, count=22, boost=1.15)
                    if (now - last_spark_sfx_t) > 0.42 and (hand_info["circle_prog"] > 0.12):
                        last_spark_sfx_t = now
                        play_sfx("strange_spark.wav", sfx_on)

                # Live circle-draw preview in READY while User traces a circle in the air!
                if state == "READY" and not triggered:
                    c_prog = hand_info["circle_prog"] if hand_info is not None else 0.0
                    if c_prog > 0.08:
                        ccx, ccy = hand_info["circle_center"]
                        crad = hand_info["circle_radius"]
                        strange_sim.cx = 0.80 * strange_sim.cx + 0.20 * ccx
                        strange_sim.cy = 0.80 * strange_sim.cy + 0.20 * ccy
                        strange_sim.radius = max(0.06, crad * (0.28 + 0.72 * c_prog))
                        strange_sim.draw_arc = min(1.0, 0.25 + c_prog * 0.85)
                        strange_sim.intensity = 0.45 + 0.75 * c_prog
                        strange_sim.portal_alpha = max(0.0, (c_prog - 0.55) / 0.45) * 0.55
                        strange_sim.mandala_alpha = c_prog * 0.45
                        strange_sim.is_front = False
                        strange_sim.step(now, active_ring_emit=int(24 + 55 * c_prog))
                    else:
                        # Decay any preview ring smoothly when hand lowers
                        strange_sim.radius *= 0.84
                        strange_sim.intensity *= 0.82
                        strange_sim.portal_alpha *= 0.80
                        strange_sim.mandala_alpha *= 0.80
                        strange_sim.step(now, active_ring_emit=0)

                if triggered and state == "READY":
                    if manual_trigger:
                        # Clicked V / Space -> fast cinematic 0.55s auto-drawn spinning portal behind you!
                        state = "PORTAL_DRAWING"
                        state_t0 = now
                        strange_sim.cx, strange_sim.cy = 0.50, 0.52
                        strange_sim.target_radius = 0.36
                        strange_sim.is_front = False
                        play_sfx("strange_open.wav", sfx_on)
                        show_toast("ПОРТАЛ КАМАР-ТАДЖ ОТКРЫВАЕТСЯ!")
                    else:
                        # Completed hand-drawn circle in air -> INSTANT BLAZING IGNITION at hand position!
                        if hand_info is not None:
                            strange_sim.cx, strange_sim.cy = hand_info["circle_center"]
                            strange_sim.target_radius = hand_info["circle_radius"]
                        else:
                            strange_sim.cx, strange_sim.cy = 0.50, 0.52
                            strange_sim.target_radius = 0.36
                        state = "PORTAL_OPEN"
                        state_t0 = now
                        strange_sim.radius = strange_sim.target_radius
                        strange_sim.draw_arc = 1.0
                        strange_sim.portal_alpha = 1.0
                        strange_sim.intensity = 1.25
                        strange_sim.mandala_alpha = 0.78
                        strange_sim.is_front = False
                        strange_sim.emit_shock_burst(360)
                        play_sfx("strange_open.wav", sfx_on)
                        flash_gold = 0.45
                        show_toast("ПОРТАЛ ОТКРЫТ! Жми V или круг — шагнуть внутрь")
                    print("[Strange] Opening Sling-Ring Fire Portal!")
                elif triggered and state == "PORTAL_OPEN":
                    state = "DISAPPEARING"
                    state_t0 = now
                    strange_close_sfx_played = False
                    play_sfx("strange_close.wav", sfx_on)
                    strange_sim.emit_shock_burst(320, z_plane=-1.80)
                    show_toast("ТЕЛЕПОРТ В ПОРТАЛ!")
                    print("[Strange] Stepping through portal -> vanishing!")
                elif triggered and state == "INVISIBLE":
                    state = "APPEARING"
                    state_t0 = now
                    strange_close_sfx_played = False
                    strange_sim.cx, strange_sim.cy = 0.50, 0.52
                    strange_sim.target_radius = 0.36
                    play_sfx("strange_open.wav", sfx_on)
                    show_toast("ВОЗВРАЩЕНИЕ ИЗ КАМАР-ТАДЖА!")
                    print("[Strange] Ripping open portal to return!")

                el = now - state_t0
                if state == "PORTAL_DRAWING":
                    u = min(1.0, el / 0.55)
                    ue = u * u * (3.0 - 2.0 * u)
                    strange_sim.radius = strange_sim.target_radius * (0.18 + 0.82 * ue)
                    strange_sim.draw_arc = min(1.0, 0.25 + u * 0.90)
                    strange_sim.intensity = 0.65 + 0.65 * ue
                    strange_sim.portal_alpha = max(0.0, (u - 0.35) / 0.65)
                    strange_sim.mandala_alpha = ue * 0.78
                    strange_sim.is_front = False
                    # Emit bright drawing tip running around circle perimeter!
                    a_tip = strange_sim.spin_angle
                    tx = strange_sim.cx + math.cos(a_tip) * (strange_sim.radius / renderer.aspect)
                    ty = strange_sim.cy + math.sin(a_tip) * strange_sim.radius
                    strange_sim.emit_fingertip(tx, ty, -math.sin(a_tip) * 0.8, math.cos(a_tip) * 0.8, count=24, boost=1.35)
                    strange_sim.step(now, active_ring_emit=q["sparks"])
                    if el >= 0.55:
                        state = "PORTAL_OPEN"
                        state_t0 = now
                        strange_sim.draw_arc = 1.0
                        strange_sim.emit_shock_burst(340)
                        flash_gold = 0.42
                elif state == "PORTAL_OPEN":
                    # Alive roaring burning portal behind User with steady spark showers!
                    pulse = 1.0 + 0.025 * math.sin(now * 6.0)
                    strange_sim.radius = strange_sim.target_radius * pulse
                    strange_sim.draw_arc = 1.0
                    strange_sim.portal_alpha = 1.0
                    strange_sim.intensity = 1.15 + 0.14 * math.sin(now * 14.0)
                    strange_sim.mandala_alpha = 0.76
                    strange_sim.is_front = False
                    strange_sim.step(now, active_ring_emit=q["sparks"])
                elif state == "DISAPPEARING":
                    # 0.00..0.55s: portal flares forward and absorbs body -> 0.55..1.05s: portal collapses to pinpoint!
                    strange_sim.is_front = True
                    strange_sim.draw_arc = 1.0
                    if el < 0.55:
                        u = el / 0.55
                        dissolve = u * u * (3.0 - 2.0 * u)
                        strange_sim.radius = strange_sim.target_radius * (1.0 + 0.12 * math.sin(u * math.pi))
                        strange_sim.portal_alpha = 1.0
                        strange_sim.intensity = 1.45
                        strange_sim.mandala_alpha = 0.90 * (1.0 - u * 0.4)
                        strange_sim.step(now, active_ring_emit=int(q["sparks"] * 1.4), ring_z=-1.85)
                    else:
                        dissolve = 1.0
                        u = min(1.0, (el - 0.55) / 0.48)
                        inv = max(0.0, 1.0 - u * u)
                        strange_sim.radius = strange_sim.target_radius * inv
                        strange_sim.portal_alpha = inv
                        strange_sim.intensity = 1.4 * inv
                        strange_sim.mandala_alpha = 0.55 * inv
                        if u > 0.72 and u < 0.85:
                            flash_gold = 0.48
                            strange_sim.emit_shock_burst(180, z_plane=-1.85)
                        strange_sim.step(now, active_ring_emit=int(q["sparks"] * inv))
                        if el >= 1.05:
                            state = "INVISIBLE"
                            state_t0 = now
                            strange_sim.radius = 0.0
                            strange_sim.portal_alpha = 0.0
                            strange_sim.intensity = 0.0
                            strange_sim.mandala_alpha = 0.0
                            print("[Strange] Vanished through portal (INVISIBLE)!")
                elif state == "INVISIBLE":
                    dissolve = 1.0
                    strange_sim.radius = 0.0
                    strange_sim.portal_alpha = 0.0
                    strange_sim.intensity = 0.0
                    strange_sim.mandala_alpha = 0.0
                    strange_sim.step(now, active_ring_emit=0)
                elif state == "APPEARING":
                    # 0.00..0.42s: rip open portal -> 0.42..0.98s: emerge out of portal -> 0.98..1.45s: snap shut behind you!
                    strange_sim.draw_arc = 1.0
                    if el < 0.42:
                        u = el / 0.42
                        ue = u * u * (3.0 - 2.0 * u)
                        dissolve = 1.0
                        strange_sim.is_front = True
                        strange_sim.radius = strange_sim.target_radius * ue
                        strange_sim.portal_alpha = ue
                        strange_sim.intensity = 1.30 * ue
                        strange_sim.mandala_alpha = 0.80 * ue
                        strange_sim.step(now, active_ring_emit=int(q["sparks"] * 1.3))
                    elif el < 0.98:
                        u = (el - 0.42) / 0.56
                        ue = u * u * (3.0 - 2.0 * u)
                        dissolve = 1.0 - ue
                        strange_sim.is_front = (u < 0.45)
                        strange_sim.radius = strange_sim.target_radius
                        strange_sim.portal_alpha = 1.0
                        strange_sim.intensity = 1.25
                        strange_sim.mandala_alpha = 0.78
                        if u > 0.75 and u < 0.95:
                            flash_gold = math.sin(((u - 0.75) / 0.20) * math.pi) * 0.35
                        strange_sim.step(now, active_ring_emit=q["sparks"])
                    else:
                        if not strange_close_sfx_played:
                            strange_close_sfx_played = True
                            play_sfx("strange_close.wav", sfx_on)
                        dissolve = 0.0
                        strange_sim.is_front = False
                        u = min(1.0, (el - 0.98) / 0.47)
                        inv = max(0.0, 1.0 - u * u)
                        strange_sim.radius = strange_sim.target_radius * inv
                        strange_sim.portal_alpha = inv
                        strange_sim.intensity = 1.2 * inv
                        strange_sim.mandala_alpha = 0.65 * inv
                        strange_sim.step(now, active_ring_emit=int(q["sparks"] * inv))
                        if el >= 1.46:
                            state = "READY"
                            state_t0 = now
                            strange_sim.radius = 0.0
                            strange_sim.portal_alpha = 0.0
                            strange_sim.intensity = 0.0
                            strange_sim.mandala_alpha = 0.0
                            print("[Strange] Returned from Kamar-Taj!")

            elif effect_mode == "thor":
                palms = hand_info["palms_uv"] if isinstance(hand_info, dict) and "palms_uv" in hand_info else []
                # Play subtle Tesla plasma crackle when holding lightning between both hands!
                if len(palms) >= 2 and state in ("READY", "STORM_ACTIVE") and (now - last_arc_sfx_t) > 0.44:
                    last_arc_sfx_t = now
                    play_sfx("thor_arc.wav", sfx_on)

                if triggered and state == "READY":
                    state = "STORM_ACTIVE"
                    state_t0 = now
                    thor_sim.spawn_sky_bolt(now, 0.50, 0.46, hue=0.0, dur=0.32)
                    play_sfx("thor_thunder.wav", sfx_on)
                    flash_cyan = 0.72
                    show_toast("БОГ ГРОМА! Хлопни руками или жми V — Биврёст!")
                    print("[Thor] Awakening! Storm & Electric God Eyes ACTIVE!")
                elif triggered and state == "STORM_ACTIVE":
                    state = "DISAPPEARING"
                    state_t0 = now
                    thor_sim.bifrost_x = 0.50
                    play_sfx("thor_bifrost.wav", sfx_on)
                    flash_cyan = 0.65
                    show_toast("БИВРЁСТ — ТЕЛЕПОРТ В АСГАРД!")
                    print("[Thor] Bifrost beam engaged -> vanishing!")
                elif triggered and state == "INVISIBLE":
                    state = "APPEARING"
                    state_t0 = now
                    thor_sim.bifrost_x = 0.50
                    play_sfx("thor_bifrost.wav", sfx_on)
                    play_sfx("thor_thunder.wav", sfx_on)
                    show_toast("ВОЗВРАЩЕНИЕ ЧЕРЕЗ БИВРЁСТ!")
                    print("[Thor] Bifrost slam landing -> returning!")

                el = now - state_t0
                if state == "READY":
                    thor_sim.storm_alpha *= 0.85
                    thor_sim.bifrost_alpha = 0.0
                    thor_sim.rune_alpha *= 0.90
                    eye_alpha = 0.85 if test_eyes else (0.55 if len(palms) >= 2 else 0.0)
                    thor_bolts = thor_sim.step_and_build(now, palms, body_arcs=False, bifrost_bolts=False, rain_active=False)
                elif state == "STORM_ACTIVE":
                    thor_sim.storm_alpha = min(1.0, el / 0.25)
                    thor_sim.bifrost_alpha = 0.0
                    thor_sim.rune_alpha *= 0.88
                    eye_alpha = 1.0
                    # Periodic dramatic distant thunderbolt flashes in storm mode!
                    if (now - last_storm_bolt_t) > 2.8:
                        last_storm_bolt_t = now
                        thor_sim.spawn_sky_bolt(now, float(0.20 if (frame_idx % 2 == 0) else 0.80), 0.35, hue=0.0, dur=0.18)
                        flash_cyan = 0.26
                    thor_bolts = thor_sim.step_and_build(now, palms, body_arcs=True, bifrost_bolts=False, rain_active=True)
                elif state == "DISAPPEARING":
                    # 0.0..0.75s: Blazing prismatic Bifrost column sweeps User skyward -> 0.75..1.15s: beam shuts off, rune glows!
                    if el < 0.75:
                        u = el / 0.75
                        dissolve = u * u * (3.0 - 2.0 * u)
                        thor_sim.storm_alpha = 1.0
                        thor_sim.bifrost_alpha = min(1.0, el / 0.14)
                        thor_sim.rune_alpha = min(1.0, el / 0.35)
                        eye_alpha = max(0.0, 1.0 - u * 1.4)
                        thor_bolts = thor_sim.step_and_build(now, [], body_arcs=False, bifrost_bolts=True, rain_active=True)
                    else:
                        u = min(1.0, (el - 0.75) / 0.40)
                        dissolve = 1.0
                        thor_sim.bifrost_alpha = max(0.0, 1.0 - u * u)
                        thor_sim.storm_alpha = max(0.0, 1.0 - u)
                        thor_sim.rune_alpha = 0.92 * (1.0 - 0.25 * u)
                        thor_bolts = thor_sim.step_and_build(now, [], body_arcs=False, bifrost_bolts=(u < 0.35), rain_active=False)
                        if el >= 1.16:
                            state = "INVISIBLE"
                            state_t0 = now
                            thor_sim.bifrost_alpha = 0.0
                            thor_sim.storm_alpha = 0.0
                            print("[Thor] Vanished via Bifrost (INVISIBLE)!")
                elif state == "INVISIBLE":
                    dissolve = 1.0
                    thor_sim.bifrost_alpha = 0.0
                    thor_sim.storm_alpha = 0.0
                    # Seared glowing Norse Bifrost rune slowly cools over 5s on the empty room floor!
                    thor_sim.rune_alpha = max(0.0, 0.72 * (1.0 - el / 5.5))
                    thor_bolts = thor_sim.step_and_build(now, [], body_arcs=False, bifrost_bolts=False, rain_active=False)
                elif state == "APPEARING":
                    if el < 0.45:
                        u = el / 0.45
                        dissolve = 1.0
                        thor_sim.bifrost_alpha = min(1.0, u * 1.6)
                        thor_sim.rune_alpha = min(1.0, u * 1.5)
                        thor_sim.storm_alpha = u * 0.7
                        thor_bolts = thor_sim.step_and_build(now, [], body_arcs=False, bifrost_bolts=True, rain_active=True)
                    elif el < 0.95:
                        u = (el - 0.45) / 0.50
                        dissolve = 1.0 - (u * u * (3.0 - 2.0 * u))
                        thor_sim.bifrost_alpha = 1.0 - u * 0.35
                        thor_sim.rune_alpha = 0.85
                        thor_sim.storm_alpha = 0.75 * (1.0 - u * 0.5)
                        eye_alpha = min(1.0, u * 1.5)
                        if u > 0.70 and u < 0.88:
                            flash_cyan = 0.45
                        thor_bolts = thor_sim.step_and_build(now, [], body_arcs=True, bifrost_bolts=True, rain_active=True)
                    else:
                        u = min(1.0, (el - 0.95) / 0.35)
                        dissolve = 0.0
                        thor_sim.bifrost_alpha = max(0.0, 0.65 * (1.0 - u))
                        thor_sim.rune_alpha = max(0.0, 0.85 * (1.0 - u))
                        thor_sim.storm_alpha = max(0.0, 0.38 * (1.0 - u))
                        eye_alpha = max(0.0, 1.0 - u)
                        thor_bolts = thor_sim.step_and_build(now, palms, body_arcs=False, bifrost_bolts=False, rain_active=False)
                        if el >= 1.32:
                            state = "READY"
                            state_t0 = now
                            thor_sim.bifrost_alpha = 0.0
                            thor_sim.rune_alpha = 0.0
                            thor_sim.storm_alpha = 0.0
                            print("[Thor] Returned via Bifrost!")

            elif effect_mode == "sukuna":
                # Live Dismantle hand-swipe slash works ANYTIME in READY or SHRINE_OPEN!
                if isinstance(hand_info, dict) and hand_info.get("flick") is not None and state in ("READY", "SHRINE_OPEN"):
                    fu, fv, fvx, fvy = hand_info["flick"]
                    sukuna_sim.spawn_hand_flick_slash(now, fu, fv, fvx, fvy)
                    play_sfx("sukuna_flick.wav", sfx_on)
                    flash_crimson = 0.28

                if triggered and state == "READY":
                    state = "SHRINE_OPEN"
                    state_t0 = now
                    play_sfx("sukuna_domain.wav", sfx_on)
                    sukuna_sim.spawn_slash(now, 0.50, 0.52, 0.18, length=1.65, dur=0.34, style=0.0)
                    flash_crimson = 0.68
                    show_toast("ЗЛОБНОЕ СВЯТИЛИЩЕ! Взмахни рукой — Рассечение | V — разрезать себя")
                    print("[Sukuna] Domain Expansion: Malevolent Shrine ACTIVE!")
                elif triggered and state == "SHRINE_OPEN":
                    state = "DISAPPEARING"
                    state_t0 = now
                    sukuna_sim.spawn_cleave_barrage(now, count=20, span_sec=0.62)
                    play_sfx("sukuna_slash.wav", sfx_on)
                    show_toast("РАССЕЧЕНИЕ ПРОСТРАНСТВА — CLEAVE!")
                    print("[Sukuna] Cleave / Dismantle barrage -> slicing out of frame!")
                elif triggered and state == "INVISIBLE":
                    state = "APPEARING"
                    state_t0 = now
                    sukuna_sim.spawn_cleave_barrage(now, count=14, span_sec=0.52)
                    play_sfx("sukuna_slash.wav", sfx_on)
                    show_toast("СУКУНА ВОЗВРАЩАЕТСЯ!")
                    print("[Sukuna] Reverse slash reconstruction!")

                el = now - state_t0
                if state == "READY":
                    sukuna_sim.shrine_alpha *= 0.85
                    sukuna_sim.slice_amount = 0.0
                    eye_alpha = 1.0 if test_eyes else (seal_prog * 0.85)
                elif state == "SHRINE_OPEN":
                    sukuna_sim.shrine_alpha = min(1.0, el / 0.30)
                    sukuna_sim.slice_amount = 0.0
                    eye_alpha = 1.0  # Face-tracked Sukuna marks + crimson eyes ON!
                elif state == "DISAPPEARING":
                    # 0.0..0.78s: Violent 20-slash barrage shearing silhouette into sliding strips -> 0.78..1.18s: shrine fades to empty room!
                    if el < 0.78:
                        u = el / 0.78
                        sukuna_sim.shrine_alpha = 1.0
                        sukuna_sim.slice_amount = math.sin(min(1.0, u * 1.15) * math.pi * 0.5) * 1.15
                        dissolve = min(1.0, max(0.0, (u - 0.16) / 0.82) ** 1.1)
                        eye_alpha = max(0.0, 1.0 - u * 1.2)
                        if u > 0.65 and u < 0.82:
                            flash_crimson = 0.35
                    else:
                        u = min(1.0, (el - 0.78) / 0.40)
                        dissolve = 1.0
                        sukuna_sim.shrine_alpha = max(0.0, 1.0 - u)
                        sukuna_sim.slice_amount = max(0.0, 1.15 * (1.0 - u * 1.4))
                        eye_alpha = 0.0
                        if el >= 1.18:
                            state = "INVISIBLE"
                            state_t0 = now
                            sukuna_sim.shrine_alpha = 0.0
                            sukuna_sim.slice_amount = 0.0
                            print("[Sukuna] Cleaved away (INVISIBLE)!")
                elif state == "INVISIBLE":
                    dissolve = 1.0
                    sukuna_sim.shrine_alpha = 0.0
                    sukuna_sim.slice_amount = 0.0
                    eye_alpha = 0.0
                elif state == "APPEARING":
                    if el < 0.85:
                        u = el / 0.85
                        sukuna_sim.shrine_alpha = math.sin(u * math.pi) * 0.85
                        sukuna_sim.slice_amount = (1.0 - u) * 1.05
                        dissolve = 1.0 - (u * u * (3.0 - 2.0 * u))
                        eye_alpha = min(1.0, u * 1.3)
                        if u > 0.75 and u < 0.92:
                            flash_crimson = 0.48
                    else:
                        u = min(1.0, (el - 0.85) / 0.38)
                        dissolve = 0.0
                        sukuna_sim.shrine_alpha = 0.0
                        sukuna_sim.slice_amount = 0.0
                        eye_alpha = max(0.0, 1.0 - u)
                        if el >= 1.24:
                            state = "READY"
                            state_t0 = now
                            print("[Sukuna] Reconstructed back on camera!")

                sukuna_sim.step(now)

            eff_eye_alpha = eye_alpha * eye_vis

            if state == "CALIBRATING":
                out_rgb = rgb
            else:
                out_rgb = renderer.render_frame(
                    rgb, mask, now,
                    dissolve=dissolve,
                    genjutsu=genjutsu,
                    eye_alpha=eff_eye_alpha,
                    eye_spin=eye_spin,
                    eye_l=eye_l,
                    eye_r=eye_r,
                    face_frame=face_frame,
                    tsukuyomi=tsukuyomi,
                    swarm=swarm,
                    plate_gain=tuple(float(x) for x in plate_gain),
                    effect_mode=effect_mode,
                    thanos_sys=thanos_sys,
                    thanos_prog=thanos_prog,
                    thanos_bounds=thanos_bounds,
                    strange_sim=strange_sim,
                    thor_sim=thor_sim,
                    thor_bolts=thor_bolts,
                    sukuna_sim=sukuna_sim,
                    parallax=(parallax_smooth[0], parallax_smooth[1]),
                    flash_gold=flash_gold,
                    flash_cyan=flash_cyan,
                    flash_crimson=flash_crimson,
                )

            if vcam is not None:
                vcam.send(out_rgb)

            fps_cnt += 1
            if now - last_fps_t >= 0.5:
                fps_val = fps_cnt / (now - last_fps_t)
                fps_cnt = 0
                last_fps_t = now

            if ui_visible or (frame_idx % 12 == 0):
                jpg_b = b""
                if ui_visible:
                    prev_bgr = cv2.cvtColor(cv2.resize(out_rgb, (960, 540), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
                    if state == "CALIBRATING":
                        cx, cy = 480, 270
                        cv2.circle(prev_bgr, (cx, cy), 56, (16, 16, 22), -1)
                        cv2.circle(prev_bgr, (cx, cy), 56, (51, 87, 255), 3, cv2.LINE_AA)
                        num = str(max(1, int(math.ceil(calib_left))))
                        cv2.putText(prev_bgr, num, (cx - 19, cy + 20), cv2.FONT_HERSHEY_SIMPLEX, 1.85, (255, 255, 255), 4, cv2.LINE_AA)
                    ok_enc, enc = cv2.imencode(".jpg", prev_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
                    if ok_enc:
                        jpg_b = enc.tobytes()

                meta = {
                    "mode": effect_mode,
                    "state": state,
                    "calib_left": round(calib_left, 1),
                    "seal_prog": round(seal_prog, 3),
                    "seal_det": bool(seal_det),
                    "eye_vis": round(eye_vis, 2),
                    "fps": round(fps_val, 1),
                    "vcam": vcam_label,
                    "vcam_on": vcam is not None,
                    "quality": quality_key.upper(),
                    "sfx": sfx_on,
                    "mangekyo": renderer.use_mangekyo,
                    "test_eyes": test_eyes,
                    "toast": toast_msg if now < toast_until else "",
                }
                meta_b = json.dumps(meta, ensure_ascii=False).encode("utf-8")
                try:
                    payload = b"VFRM" + struct.pack("<II", len(meta_b), len(jpg_b)) + meta_b + jpg_b
                    write_all(raw_out_fd, payload)
                    if not first_sent:
                        first_sent = True
                        print(f"[Itachi] First live preview frame streamed to Swift UI ({len(jpg_b)} bytes)!")
                except (BrokenPipeError, OSError):
                    break
    finally:
        cap.release()
        if vcam is not None:
            vcam.close()
        vision.close()
        renderer.release()
        try:
            os.close(raw_out_fd)
        except Exception:
            pass
        print("[Itachi] Bridge cleanly exited.")


def main():
    ap = argparse.ArgumentParser(description="VanishCam v3.0 — Itachi Karasu Bunshin Real-Time Virtual Webcam")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--bridge", action="store_true", help="Headless native macOS Swift UI Pipe bridge mode")
    ap.add_argument("--out-dir", default="./vanishcam_test")
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--quality", choices=["low", "medium", "high"], default="high")
    ap.add_argument("--no-vcam", action="store_true")
    ap.add_argument("--skip-calib", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test(args.out_dir)
    elif args.bridge:
        run_bridge(args.cam, args.quality, args.no_vcam, args.skip_calib)
    else:
        run_live(args.cam, args.quality, args.no_vcam, args.skip_calib)


if __name__ == "__main__":
    main()
