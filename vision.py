#!/usr/bin/env python3
"""
MediaPipe Tasks VIDEO-Mode Vision Engine + Async Background Worker for VanishCam v5.0:
  1. Segmenter     — High-accuracy `selfie_multiclass_256x256.tflite` (clean hair+head+body, zero holes!)
  2. MultiGesture  — 5-Mode real-time hand gesture engine:
                       * 'itachi'  : 2-hand vertical seal OR 1-hand Ram vertical half-seal
                       * 'thanos'  : Real finger-snap (thumb+middle pinch & flick release, or 0.65s hold)
                       * 'strange' : Live air-circle drawing tracker + fingertip spark emitter
                       * 'thor'    : Live 2-palm 3D lightning positions + Thunder Clap trigger!
                       * 'sukuna'  : Malevolent Shrine temple seal + live high-speed hand-swipe Dismantle slash!
  3. EyeTracker    — 640x360 VIDEO-mode iris, blink & 2D head-pose face frame (for Sharingan, Thor Eyes & Sukuna Marks!)
  4. VisionWorker  — Dedicated background thread so GPU render & VirtualCam stay locked at 30+ FPS!
"""
from collections import deque
import math
import os
import sys
import threading
import time
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

def _resource_base() -> str:
    if getattr(sys, "frozen", False):
        return getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))

BASE = _resource_base()

def _read_model_bytes(path: str) -> bytes:
    """Read MediaPipe model into memory so non-ASCII/Cyrillic Windows paths never break C++ loader."""
    with open(path, "rb") as fh:
        return fh.read()
MODELS = os.path.join(BASE, "models")


class Segmenter:
    def __init__(self, out_w=1280, out_h=720):
        self.out_w = out_w
        self.out_h = out_h
        multi_path = os.path.join(MODELS, "selfie_multiclass_256x256.tflite")
        self.is_multiclass = os.path.exists(multi_path)
        model_path = multi_path if self.is_multiclass else os.path.join(MODELS, "selfie_segmenter_landscape.tflite")

        opts = mp_vision.ImageSegmenterOptions(
            base_options=mp_python.BaseOptions(model_asset_buffer=_read_model_bytes(model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            output_confidence_masks=True,
            output_category_mask=False,
        )
        self.seg = mp_vision.ImageSegmenter.create_from_options(opts)
        self.prev_mask = None

    def process(self, rgb_u8: np.ndarray, ts_ms: int) -> np.ndarray:
        small = cv2.resize(rgb_u8, (256, 256), interpolation=cv2.INTER_LINEAR)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(small))
        res = self.seg.segment_for_video(mp_img, ts_ms)
        if not res.confidence_masks:
            return np.zeros((self.out_h, self.out_w), dtype=np.float32)

        if self.is_multiclass and len(res.confidence_masks) >= 2:
            bg = res.confidence_masks[0].numpy_view().astype(np.float32)
            if bg.ndim == 3:
                bg = bg[:, :, 0]
            cm = 1.0 - bg
        else:
            cm = res.confidence_masks[-1].numpy_view().astype(np.float32)
            if cm.ndim == 3:
                cm = cm[:, :, 0]

        cm = np.clip((cm - 0.16) / 0.54, 0.0, 1.0)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        cm = cv2.dilate(cm, k, iterations=1)
        cm = cv2.GaussianBlur(cm, (3, 3), 0)

        if self.prev_mask is None or self.prev_mask.shape != cm.shape:
            self.prev_mask = cm.copy()
        else:
            diff = np.abs(cm - self.prev_mask)
            alpha = np.where(diff > 0.25, 0.85, 0.62).astype(np.float32)
            self.prev_mask = alpha * cm + (1.0 - alpha) * self.prev_mask

        full = cv2.resize(self.prev_mask, (self.out_w, self.out_h), interpolation=cv2.INTER_LINEAR)
        return np.clip(full, 0.0, 1.0)

    def close(self):
        self.seg.close()


class HandSeal:
    """5-Mode real-time hand gesture & interaction engine."""

    def __init__(self, aspect=16.0 / 9.0, hold_sec=0.35, cooldown_sec=1.35):
        self.aspect = aspect
        opts = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_buffer=_read_model_bytes(os.path.join(MODELS, "hand_landmarker.task"))
            ),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.42,
            min_hand_presence_confidence=0.42,
            min_tracking_confidence=0.42,
        )
        self.detector = mp_vision.HandLandmarker.create_from_options(opts)
        self.hold_sec = hold_sec
        self.cooldown_sec = cooldown_sec

        self.seal_start = None
        self.last_seen_seal = -10.0
        self.last_trigger = -10.0

        # Thanos snap state
        self.pinch_start = None
        self.pinch_last_seen = -10.0

        # Strange air-circle drawing trail
        self.trail = deque(maxlen=48)
        self.prev_tip = None
        self.prev_tip_t = 0.0

        # Thor clap state
        self.thor_spread_t = -10.0
        self.thor_clap_hold = None

        # Sukuna flick-slash state
        self.suk_prev_pos = None
        self.suk_prev_t = 0.0
        self.suk_last_flick = -10.0

    def reset_gestures(self):
        self.seal_start = None
        self.pinch_start = None
        self.trail.clear()
        self.prev_tip = None
        self.thor_spread_t = -10.0
        self.thor_clap_hold = None
        self.suk_prev_pos = None

    @staticmethod
    def _hand_size(lm) -> float:
        return math.hypot(lm[9].x - lm[0].x, lm[9].y - lm[0].y) + 1e-5

    @classmethod
    def _is_vertical_ram_seal(cls, lm) -> bool:
        hs = cls._hand_size(lm)
        idx_up = (lm[8].y < lm[6].y - hs * 0.12) and (lm[8].y < lm[5].y - hs * 0.28)
        mid_up = (lm[12].y < lm[10].y - hs * 0.12) and (lm[12].y < lm[9].y - hs * 0.28)
        fingers_close = math.hypot(lm[8].x - lm[12].x, lm[8].y - lm[12].y) < hs * 0.62
        ring_folded = lm[16].y > lm[14].y - hs * 0.08
        pinky_folded = lm[20].y > lm[18].y - hs * 0.08
        upright = (lm[0].y - lm[12].y) > hs * 0.75
        return idx_up and mid_up and fingers_close and ring_folded and pinky_folded and upright

    @classmethod
    def _is_two_hands_joined_seal(cls, lm1, lm2) -> bool:
        hs = 0.5 * (cls._hand_size(lm1) + cls._hand_size(lm2))
        d_palm = math.hypot(lm1[9].x - lm2[9].x, lm1[9].y - lm2[9].y)
        d_wrist = math.hypot(lm1[0].x - lm2[0].x, lm1[0].y - lm2[0].y)
        d_idx = math.hypot(lm1[8].x - lm2[8].x, lm1[8].y - lm2[8].y)
        up1 = (lm1[8].y < lm1[5].y - hs * 0.15) and (lm1[12].y < lm1[9].y - hs * 0.15)
        up2 = (lm2[8].y < lm2[5].y - hs * 0.15) and (lm2[12].y < lm2[9].y - hs * 0.15)
        close = (d_palm < hs * 1.35) or (d_wrist < hs * 1.45 and d_idx < hs * 1.25)
        return close and up1 and up2

    @classmethod
    def _is_sukuna_shrine_seal(cls, lm1, lm2) -> bool:
        """Malevolent Shrine temple sign: two hands pressed/tented together in front of chest/face!"""
        hs = 0.5 * (cls._hand_size(lm1) + cls._hand_size(lm2))
        d_palm = math.hypot(lm1[9].x - lm2[9].x, lm1[9].y - lm2[9].y)
        d_tips = math.hypot(lm1[12].x - lm2[12].x, lm1[12].y - lm2[12].y)
        d_wrist = math.hypot(lm1[0].x - lm2[0].x, lm1[0].y - lm2[0].y)
        return (d_tips < hs * 1.35 and d_palm < hs * 1.75) or (d_palm < hs * 1.35 and d_wrist < hs * 1.65)

    @classmethod
    def _pinch_ratio(cls, lm) -> float:
        hs = cls._hand_size(lm)
        return math.hypot(lm[4].x - lm[12].x, lm[4].y - lm[12].y) / hs

    @classmethod
    def _is_snap_ready_hand(cls, lm) -> tuple:
        ratio = cls._pinch_ratio(lm)
        is_pinch = ratio < 0.44
        hs = cls._hand_size(lm)
        mid_to_base = math.hypot(lm[12].x - lm[2].x, lm[12].y - lm[2].y) / hs
        is_snap_open = (ratio > 0.62) or (mid_to_base < 0.52 and ratio > 0.48)
        return is_pinch, is_snap_open, ratio

    def _process_itachi(self, hands, now: float):
        detected = False
        if len(hands) >= 2 and self._is_two_hands_joined_seal(hands[0], hands[1]):
            detected = True
        else:
            for h in hands:
                if self._is_vertical_ram_seal(h):
                    detected = True
                    break

        if (now - self.last_trigger) < self.cooldown_sec:
            self.seal_start = None
            return False, 0.0, detected

        if detected:
            self.last_seen_seal = now
            if self.seal_start is None:
                self.seal_start = now
            prog = min(1.0, (now - self.seal_start) / self.hold_sec)
            if prog >= 1.0:
                self.last_trigger = now
                self.seal_start = None
                return True, 1.0, True
            return False, prog, True
        else:
            if self.seal_start is not None and (now - self.last_seen_seal) < 0.12:
                return False, min(0.95, (now - self.seal_start) / self.hold_sec), False
            self.seal_start = None
            return False, 0.0, False

    def _process_thanos(self, hands, now: float):
        any_pinch = False
        any_snap_release = False
        for h in hands:
            p, rel, _ = self._is_snap_ready_hand(h)
            if p:
                any_pinch = True
            if rel:
                any_snap_release = True

        if (now - self.last_trigger) < self.cooldown_sec:
            self.pinch_start = None
            return False, 0.0, any_pinch

        if any_pinch:
            self.pinch_last_seen = now
            if self.pinch_start is None:
                self.pinch_start = now
            held = now - self.pinch_start
            prog = min(1.0, held / 0.68)
            if held >= 0.68:
                self.last_trigger = now
                self.pinch_start = None
                return True, 1.0, True
            return False, prog, True
        else:
            if self.pinch_start is not None:
                held = self.pinch_last_seen - self.pinch_start
                dt_since = now - self.pinch_last_seen
                if held >= 0.07 and dt_since < 0.28 and (any_snap_release or len(hands) > 0):
                    self.last_trigger = now
                    self.pinch_start = None
                    return True, 1.0, True
                if dt_since < 0.14:
                    return False, min(0.85, held / 0.68), False
                self.pinch_start = None
            return False, 0.0, False

    def _process_strange(self, hands, now: float):
        info = {
            "tip_uv": None,
            "vel_uv": (0.0, 0.0),
            "drawing": False,
            "circle_center": (0.50, 0.52),
            "circle_radius": 0.34,
            "circle_prog": 0.0,
        }
        if not hands:
            while self.trail and (now - self.trail[0][0]) > 0.65:
                self.trail.popleft()
            self.prev_tip = None
            return False, 0.0, False, info

        best_h = min(hands, key=lambda lm: lm[8].y)
        hs = self._hand_size(best_h)
        idx_up = best_h[8].y < best_h[5].y - hs * 0.10
        mid_up = best_h[12].y < best_h[9].y - hs * 0.10
        if idx_up and mid_up:
            u = 0.5 * (best_h[8].x + best_h[12].x)
            v_gl = 1.0 - 0.5 * (best_h[8].y + best_h[12].y)
        else:
            u = best_h[8].x
            v_gl = 1.0 - best_h[8].y

        if self.prev_tip is not None and (now - self.prev_tip_t) < 0.25:
            dt = max(0.008, now - self.prev_tip_t)
            su = 0.72 * u + 0.28 * self.prev_tip[0]
            sv = 0.72 * v_gl + 0.28 * self.prev_tip[1]
            vx = (su - self.prev_tip[0]) / dt
            vy = (sv - self.prev_tip[1]) / dt
        else:
            su, sv = u, v_gl
            vx, vy = 0.0, 0.0

        self.prev_tip = (su, sv)
        self.prev_tip_t = now
        speed = math.hypot(vx * self.aspect, vy)

        info["tip_uv"] = (su, sv)
        info["vel_uv"] = (vx, vy)
        info["drawing"] = (speed > 0.16) or (idx_up and speed > 0.06)

        self.trail.append((now, su, sv))
        while self.trail and (now - self.trail[0][0]) > 1.45:
            self.trail.popleft()

        if (now - self.last_trigger) < self.cooldown_sec:
            return False, 0.0, True, info

        if len(self.trail) >= 8:
            pts = list(self.trail)
            xs = [p[1] for p in pts]
            ys = [p[2] for p in pts]
            cx = 0.5 * (min(xs) + max(xs))
            cy = 0.5 * (min(ys) + max(ys))
            radii = [math.hypot((p[1] - cx) * self.aspect, p[2] - cy) for p in pts]
            mean_r = sum(radii) / float(len(radii))

            if mean_r >= 0.065:
                sweep = 0.0
                for i in range(1, len(pts)):
                    if radii[i - 1] < mean_r * 0.28 or radii[i] < mean_r * 0.28:
                        continue
                    v0x = (pts[i - 1][1] - cx) * self.aspect
                    v0y = pts[i - 1][2] - cy
                    v1x = (pts[i][1] - cx) * self.aspect
                    v1y = pts[i][2] - cy
                    da = math.atan2(v0x * v1y - v0y * v1x, v0x * v1x + v0y * v1y)
                    if abs(da) < 1.25:
                        sweep += da

                prog = max(0.0, min(1.0, (abs(sweep) - 0.85) / 3.40))
                info["circle_center"] = (max(0.26, min(0.74, cx)), max(0.34, min(0.68, cy)))
                info["circle_radius"] = max(0.25, min(0.38, mean_r * 1.45))
                info["circle_prog"] = prog

                if prog >= 1.0:
                    self.last_trigger = now
                    self.trail.clear()
                    return True, 1.0, True, info
                return False, prog, True, info

        return False, 0.0, True, info

    def _process_thor(self, hands, now: float):
        """
        Thor God of Thunder gesture engine:
          - Extracts exact palm centers (OpenGL bottom-up UV) -> live 3D lightning between palms!
          - Thunder Clap trigger: hold palms apart (dist > 0.24) and clap together (dist < 0.16),
            OR press palms together for 0.42s!
        """
        palms = []
        for lm in hands:
            # Center of palm = midpoint of wrist(0) and middle MCP(9) slightly biased toward palm(9)
            px = 0.30 * lm[0].x + 0.70 * lm[9].x
            py = 1.0 - (0.30 * lm[0].y + 0.70 * lm[9].y)
            palms.append((px, py))

        dist_a = 1.0
        if len(palms) >= 2:
            dist_a = math.hypot((palms[0][0] - palms[1][0]) * self.aspect, palms[0][1] - palms[1][1])

        info = {"palms_uv": palms, "spread_dist": dist_a}

        if (now - self.last_trigger) < self.cooldown_sec:
            self.thor_clap_hold = None
            return False, 0.0, len(palms) > 0, info

        if len(palms) >= 2:
            if dist_a >= 0.23:
                self.thor_spread_t = now
                self.thor_clap_hold = None
                # Charge bar visually reflects lightning tension between spread palms!
                tension = min(0.75, (dist_a - 0.16) / 0.55)
                return False, tension, True, info
            elif dist_a <= 0.17:
                # Rapid Thunder Clap right after holding lightning between hands!
                if (now - self.thor_spread_t) < 0.55:
                    self.last_trigger = now
                    self.thor_spread_t = -10.0
                    self.thor_clap_hold = None
                    return True, 1.0, True, info
                if self.thor_clap_hold is None:
                    self.thor_clap_hold = now
                prog = min(1.0, (now - self.thor_clap_hold) / 0.42)
                if prog >= 1.0:
                    self.last_trigger = now
                    self.thor_clap_hold = None
                    return True, 1.0, True, info
                return False, prog, True, info

        self.thor_clap_hold = None
        return False, 0.22 if len(palms) == 1 else 0.0, len(palms) > 0, info

    def _process_sukuna(self, hands, now: float):
        """
        Sukuna Cleave / Dismantle gesture engine:
          - 2-hand Malevolent Shrine temple seal (held 0.35s) -> opens Domain / triggers Cleave vanish!
          - Fast 1-hand karate flick/swipe (speed > 1.55 UV/s) -> INSTANT live Dismantle slash across screen!
        """
        info = {"flick": None}

        # Check live hand-swipe Dismantle flick!
        if hands:
            best_h = min(hands, key=lambda lm: lm[8].y)
            u = best_h[8].x
            v_gl = 1.0 - best_h[8].y
            if self.suk_prev_pos is not None and (now - self.suk_prev_t) < 0.18:
                dt = max(0.012, now - self.suk_prev_t)
                vx = (u - self.suk_prev_pos[0]) / dt
                vy = (v_gl - self.suk_prev_pos[1]) / dt
                spd = math.hypot(vx * self.aspect, vy)
                # Fast slashing swipe while not doing 2-hand seal!
                two_close = len(hands) >= 2 and self._is_sukuna_shrine_seal(hands[0], hands[1])
                if spd > 1.65 and not two_close and (now - self.suk_last_flick) > 0.30:
                    self.suk_last_flick = now
                    info["flick"] = (u, v_gl, vx, vy)
            self.suk_prev_pos = (u, v_gl)
            self.suk_prev_t = now
        else:
            self.suk_prev_pos = None

        # Check 2-hand Malevolent Shrine domain seal!
        detected = (len(hands) >= 2) and self._is_sukuna_shrine_seal(hands[0], hands[1])

        if (now - self.last_trigger) < self.cooldown_sec:
            self.seal_start = None
            return False, 0.0, detected or (len(hands) > 0), info

        if detected:
            self.last_seen_seal = now
            if self.seal_start is None:
                self.seal_start = now
            prog = min(1.0, (now - self.seal_start) / self.hold_sec)
            if prog >= 1.0:
                self.last_trigger = now
                self.seal_start = None
                return True, 1.0, True, info
            return False, prog, True, info
        else:
            if self.seal_start is not None and (now - self.last_seen_seal) < 0.12:
                return False, min(0.95, (now - self.seal_start) / self.hold_sec), False, info
            self.seal_start = None
            return False, 0.0, len(hands) > 0, info

    def process(self, rgb_u8: np.ndarray, now: float, ts_ms: int, mode: str = "itachi"):
        small = cv2.resize(rgb_u8, (640, 360), interpolation=cv2.INTER_LINEAR)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(small))
        res = self.detector.detect_for_video(mp_img, ts_ms)
        hands = res.hand_landmarks or []

        if mode == "thanos":
            trig, prog, det = self._process_thanos(hands, now)
            return trig, prog, det, None
        elif mode == "strange":
            return self._process_strange(hands, now)
        elif mode == "thor":
            return self._process_thor(hands, now)
        elif mode == "sukuna":
            return self._process_sukuna(hands, now)
        else:
            trig, prog, det = self._process_itachi(hands, now)
            return trig, prog, det, None

    def close(self):
        self.detector.close()


class EyeTracker:
    """
    640x360 VIDEO-mode FaceLandmarker iris, blink & 2D head-pose tracker (works reliably through glasses!).
    Returns (eye_l, eye_r, eye_vis, face_frame):
      face_frame = (cx, cy, inter_eye_scale_y, head_roll_rad) in OpenGL bottom-up UV!
    """

    def __init__(self, aspect=16.0 / 9.0):
        self.aspect = aspect
        opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_buffer=_read_model_bytes(os.path.join(MODELS, "face_landmarker.task"))
            ),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.28,
            min_face_presence_confidence=0.28,
            min_tracking_confidence=0.30,
        )
        self.detector = mp_vision.FaceLandmarker.create_from_options(opts)
        self.prev_l = (0.0, 0.0, 0.0, 0.0)
        self.prev_r = (0.0, 0.0, 0.0, 0.0)
        self.prev_face = (0.5, 0.55, 0.12, 0.0)
        self.vis = 0.0
        self.has_eyes = False

    def _extract_eye(self, lm, iris_idxs, top_idx, bot_idx, in_idx, out_idx):
        c_lm = lm[iris_idxs[0]]
        cx = c_lm.x
        cy = 1.0 - c_lm.y

        r_sum = 0.0
        for i in iris_idxs[1:]:
            dx = (lm[i].x - c_lm.x) * self.aspect
            dy = lm[i].y - c_lm.y
            r_sum += math.hypot(dx, dy)
        iris_r = max(0.006, (r_sum / 4.0) * 1.08)

        lid_h = abs(lm[top_idx].y - lm[bot_idx].y)
        lid_w = abs(lm[out_idx].x - lm[in_idx].x) * self.aspect + 1e-5
        ear = lid_h / lid_w
        blink_gate = min(1.0, max(0.0, (ear - 0.11) / 0.11))
        lid_ratio = min(1.35, (lid_h / (iris_r + 1e-5)) * 0.56) * blink_gate
        return (cx, cy, iris_r, lid_ratio)

    def process(self, rgb_u8: np.ndarray, ts_ms: int):
        small = cv2.resize(rgb_u8, (640, 360), interpolation=cv2.INTER_LINEAR)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(small))
        res = self.detector.detect_for_video(mp_img, ts_ms)

        if not res.face_landmarks or len(res.face_landmarks[0]) < 478:
            self.vis = max(0.0, self.vis - 0.28)
            if self.vis <= 0.01:
                self.has_eyes = False
            return self.prev_l, self.prev_r, self.vis, self.prev_face

        lm = res.face_landmarks[0]
        el = self._extract_eye(lm, [468, 469, 470, 471, 472], 159, 145, 133, 33)
        er = self._extract_eye(lm, [473, 474, 475, 476, 477], 386, 374, 362, 263)

        # Compute exact inter-eye center, scale, and roll angle (in aspect-corrected space)
        fcx = 0.5 * (el[0] + er[0])
        fcy = 0.5 * (el[1] + er[1])
        dx_a = (er[0] - el[0]) * self.aspect
        dy_a = (er[1] - el[1])
        # Handle mirrored left/right ordering cleanly so roll stays near 0 when upright!
        if dx_a < 0.0:
            dx_a = -dx_a
            dy_a = -dy_a
        f_scale = max(0.04, math.hypot(dx_a, dy_a))
        f_roll = math.atan2(dy_a, max(1e-4, dx_a))
        ff = (fcx, fcy, f_scale, f_roll)

        if not self.has_eyes:
            self.prev_l, self.prev_r, self.prev_face = el, er, ff
            self.has_eyes = True
        else:
            a = 0.78
            self.prev_l = tuple(a * n + (1.0 - a) * o for n, o in zip(el, self.prev_l))
            self.prev_r = tuple(a * n + (1.0 - a) * o for n, o in zip(er, self.prev_r))
            self.prev_face = tuple(a * n + (1.0 - a) * o for n, o in zip(ff, self.prev_face))

        self.vis = min(1.0, self.vis + 0.35)
        return self.prev_l, self.prev_r, self.vis, self.prev_face

    def close(self):
        self.detector.close()


class VisionWorker:
    """Asynchronous background MediaPipe worker so GPU render & VirtualCam loop stay at 30+ FPS."""

    def __init__(self, out_w=1280, out_h=720, hold_sec=0.35, cooldown_sec=1.35):
        self.out_w = out_w
        self.out_h = out_h
        self.segmenter = Segmenter(out_w, out_h)
        self.hand_seal = HandSeal(aspect=out_w / float(out_h), hold_sec=hold_sec, cooldown_sec=cooldown_sec)
        self.eye_tracker = EyeTracker(aspect=out_w / float(out_h))

        self._lock = threading.Lock()
        self._event = threading.Event()
        self._stop = False
        self._pending_rgb = None
        self._pending_flags = (True, True, True, "itachi")
        self._active_mode = "itachi"

        self.mask = np.zeros((out_h, out_w), dtype=np.float32)
        self.eye_l = (0.0, 0.0, 0.0, 0.0)
        self.eye_r = (0.0, 0.0, 0.0, 0.0)
        self.eye_vis = 0.0
        self.face_frame = (0.5, 0.55, 0.12, 0.0)
        self.seal_prog = 0.0
        self.seal_detected = False
        self.hand_info = None
        self._pending_trigger = False
        self._pending_flick = None

        self._t0 = time.perf_counter()
        self._last_ts_ms = 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, rgb_u8: np.ndarray, need_seg: bool, need_hand: bool, need_eyes: bool, mode: str = "itachi"):
        with self._lock:
            self._pending_rgb = rgb_u8.copy()
            self._pending_flags = (need_seg, need_hand, need_eyes, mode)
        self._event.set()

    def poll(self):
        with self._lock:
            trig = self._pending_trigger
            self._pending_trigger = False
            h_info = dict(self.hand_info) if isinstance(self.hand_info, dict) else self.hand_info
            if self._pending_flick is not None:
                if not isinstance(h_info, dict):
                    h_info = {}
                h_info["flick"] = self._pending_flick
                self._pending_flick = None
            return (
                self.mask,
                self.eye_l,
                self.eye_r,
                self.eye_vis,
                trig,
                self.seal_prog,
                self.seal_detected,
                h_info,
                self.face_frame,
            )

    def _run(self):
        while not self._stop:
            self._event.wait(timeout=0.05)
            self._event.clear()
            if self._stop:
                break
            with self._lock:
                rgb = self._pending_rgb
                need_seg, need_hand, need_eyes, mode = self._pending_flags
                self._pending_rgb = None
            if rgb is None:
                continue

            if mode != self._active_mode:
                self._active_mode = mode
                self.hand_seal.reset_gestures()

            now = time.perf_counter()
            ts_ms = max(self._last_ts_ms + 1, int((now - self._t0) * 1000.0))
            self._last_ts_ms = ts_ms

            new_mask = self.segmenter.process(rgb, ts_ms) if need_seg else None
            if need_hand:
                trig, prog, det, h_info = self.hand_seal.process(rgb, now, ts_ms, mode=mode)
            else:
                trig, prog, det, h_info = False, 0.0, False, None
            if need_eyes:
                el, er, ev, ff = self.eye_tracker.process(rgb, ts_ms)
            else:
                el, er, ev, ff = None, None, None, None

            with self._lock:
                if new_mask is not None:
                    self.mask = new_mask
                if need_hand:
                    self.seal_prog = prog
                    self.seal_detected = det
                    if isinstance(h_info, dict) and h_info.get("flick") is not None:
                        self._pending_flick = h_info["flick"]
                    self.hand_info = h_info
                    if trig:
                        self._pending_trigger = True
                if el is not None:
                    self.eye_l = el
                    self.eye_r = er
                    self.eye_vis = ev
                    self.face_frame = ff

    def close(self):
        self._stop = True
        self._event.set()
        self._thread.join(timeout=1.5)
        self.segmenter.close()
        self.hand_seal.close()
        self.eye_tracker.close()
