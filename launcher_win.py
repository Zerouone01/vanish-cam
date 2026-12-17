#!/usr/bin/env python3
"""
Cross-platform dark UI launcher for VanishCam (Windows / Linux / macOS).
Talks to `vanish_cam.py --bridge` over binary stdin/stdout pipe so OBS Virtual Camera
keeps streaming at 30 FPS even when this window is minimized.

When frozen as a PyInstaller executable (`VanishCam.exe`), passing `--engine` runs
the headless `vanish_cam.main()` directly inside the child process (single-exe architecture).
"""
from __future__ import annotations

import os
import sys

# PyInstaller single-executable worker entrypoint (must run BEFORE importing tkinter!)
if "--engine" in sys.argv:
    sys.argv = [a for a in sys.argv if a != "--engine"]
    if "--bridge" not in sys.argv:
        sys.argv.append("--bridge")
    import vanish_cam
    vanish_cam.main()
    sys.exit(0)

import io
import json
import struct
import subprocess
import threading
import time
import tkinter as tk
from pathlib import Path
from PIL import Image, ImageTk

BASE = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent)) if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
APP_DIR = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else BASE
LOG_PATH = APP_DIR / "vanishcam.log"

BG = "#0d0e14"
PANEL = "#151722"
BTN_BG = "#1f2233"
BTN_ACT = "#e11d48"
BTN_ON = "#16a34a"
FG = "#f1f5f9"
MUTED = "#94a3b8"

MODES = [
    ("itachi",  "Вороны"),
    ("thanos",  "Танос"),
    ("strange", "Портал"),
    ("thor",    "Тор"),
    ("sukuna",  "Сукуна"),
]

# Map EN + RU Cyrillic lowercase chars -> bridge command
KEY_MAP = {
    "v": "vanish", "м": "vanish", " ": "vanish",
    "r": "room",   "к": "room",
    "e": "mode_next", "у": "mode_next",
    "t": "eyes",   "е": "eyes",
    "m": "style",  "ь": "style",
    "q": "quality", "й": "quality",
    "o": "vcam",   "щ": "vcam",
    "c": "cam",    "с": "cam",
    "s": "sfx",    "ы": "sfx",
    "1": "mode itachi",
    "2": "mode thanos",
    "3": "mode strange",
    "4": "mode thor",
    "5": "mode sukuna",
}


class VanishCamApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("VanishCam — 3D VFX Virtual Camera")
        self.root.configure(bg=BG)
        self.root.geometry("980x690")
        self.root.minsize(760, 560)

        self.proc: subprocess.Popen | None = None
        self.log_fh = None
        self.stop_event = threading.Event()
        self.photo_ref = None
        self.latest_frame: tuple[dict, bytes] | None = None
        self.frame_lock = threading.Lock()
        self.cur_mode = "itachi"
        self.is_minimized = False

        self._build_ui()
        self._bind_events()
        self._start_engine()
        self.root.after(16, self._ui_tick)

    def _build_ui(self) -> None:
        # Top status bar
        top = tk.Frame(self.root, bg=PANEL, height=38, padx=12, pady=6)
        top.pack(fill=tk.X)

        self.lbl_title = tk.Label(top, text="VANISHCAM", fg=BTN_ACT, bg=PANEL, font=("Segoe UI", 11, "bold"))
        self.lbl_title.pack(side=tk.LEFT)

        self.lbl_status = tk.Label(top, text="  Starting camera & GPU renderer...", fg=FG, bg=PANEL, font=("Segoe UI", 10))
        self.lbl_status.pack(side=tk.LEFT, padx=8)

        self.lbl_fps = tk.Label(top, text="-- FPS", fg=MUTED, bg=PANEL, font=("Consolas", 10, "bold"))
        self.lbl_fps.pack(side=tk.RIGHT)

        self.lbl_vcam = tk.Label(top, text="VCam: OFF", fg=MUTED, bg=PANEL, font=("Segoe UI", 9, "bold"), padx=10)
        self.lbl_vcam.pack(side=tk.RIGHT)

        # Video preview canvas
        self.preview_wrap = tk.Frame(self.root, bg="#050608")
        self.preview_wrap.pack(fill=tk.BOTH, expand=True, padx=8, pady=6)

        self.lbl_video = tk.Label(
            self.preview_wrap,
            bg="#050608",
            fg=MUTED,
            text="Запуск веб-камеры и 3D-движка...\n(Первый запуск загружает MediaPipe и шейдеры — ~3–5 сек)",
            font=("Segoe UI", 12),
            justify=tk.CENTER,
        )
        self.lbl_video.pack(fill=tk.BOTH, expand=True)

        # Toast overlay bar
        self.lbl_toast = tk.Label(self.root, text="", fg="#fde047", bg=BG, font=("Segoe UI", 10, "bold"), height=1)
        self.lbl_toast.pack(fill=tk.X)

        # Bottom controls panel
        ctrl = tk.Frame(self.root, bg=PANEL, padx=10, pady=8)
        ctrl.pack(fill=tk.X)

        # Row 1: Effect mode switcher (1-5)
        row1 = tk.Frame(ctrl, bg=PANEL)
        row1.pack(fill=tk.X, pady=(0, 6))
        tk.Label(row1, text="ЭФФЕКТ:", fg=MUTED, bg=PANEL, font=("Segoe UI", 8, "bold")).pack(side=tk.LEFT, padx=(0, 6))
        self.mode_btns: dict[str, tk.Button] = {}
        for idx, (m_key, m_lbl) in enumerate(MODES, 1):
            b = tk.Button(
                row1,
                text=f"{idx} · {m_lbl}",
                command=lambda k=m_key: self.send(f"mode {k}"),
                bg=BTN_BG,
                fg=FG,
                activebackground=BTN_ACT,
                activeforeground="#ffffff",
                relief=tk.FLAT,
                bd=0,
                padx=10,
                pady=5,
                font=("Segoe UI", 9, "bold"),
                cursor="hand2",
            )
            b.pack(side=tk.LEFT, padx=3)
            self.mode_btns[m_key] = b

        # Row 2: Action buttons
        row2 = tk.Frame(ctrl, bg=PANEL)
        row2.pack(fill=tk.X)

        def mk_btn(parent, text, cmd, bg=BTN_BG, side=tk.LEFT, padx=3):
            b = tk.Button(
                parent, text=text, command=cmd, bg=bg, fg=FG,
                activebackground="#334155", activeforeground="#ffffff",
                relief=tk.FLAT, bd=0, padx=10, pady=6, font=("Segoe UI", 9, "bold"), cursor="hand2",
            )
            b.pack(side=side, padx=padx)
            return b

        self.btn_vanish = mk_btn(row2, "VANISH (V)", lambda: self.send("vanish"), bg=BTN_ACT)
        self.btn_room = mk_btn(row2, "Скан комнаты (R)", lambda: self.send("room"))
        self.btn_eyes = mk_btn(row2, "Глаза (T)", lambda: self.send("eyes"))
        self.btn_style = mk_btn(row2, "Стиль (M)", lambda: self.send("style"))
        self.btn_qual = mk_btn(row2, "Качество: HIGH (Q)", lambda: self.send("quality"))
        self.btn_cam = mk_btn(row2, "Камера (C)", lambda: self.send("cam"))
        self.btn_sfx = mk_btn(row2, "SFX: ON (S)", lambda: self.send("sfx"))
        self.btn_vcam = mk_btn(row2, "OBS VCam (O)", lambda: self.send("vcam"), side=tk.RIGHT)

    def _bind_events(self) -> None:
        self.root.bind("<KeyPress>", self._on_key)
        self.root.bind("<Unmap>", self._on_unmap)
        self.root.bind("<Map>", self._on_map)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _on_key(self, event: tk.Event) -> None:
        if event.keysym == "Escape":
            self._on_close()
            return
        ch = (event.char or "").lower()
        cmd = KEY_MAP.get(ch)
        if cmd:
            self.send(cmd)

    def _on_unmap(self, event: tk.Event) -> None:
        if event.widget is self.root and self.root.state() == "iconic" and not self.is_minimized:
            self.is_minimized = True
            self.send("vis 0")

    def _on_map(self, event: tk.Event) -> None:
        if event.widget is self.root and self.is_minimized:
            self.is_minimized = False
            self.send("vis 1")

    def send(self, cmd: str) -> None:
        if self.proc and self.proc.stdin and self.proc.poll() is None:
            try:
                self.proc.stdin.write((cmd + "\n").encode("utf-8"))
                self.proc.stdin.flush()
            except Exception:
                pass

    def _start_engine(self) -> None:
        self.log_fh = open(LOG_PATH, "wb")
        if getattr(sys, "frozen", False):
            cmd = [sys.executable, "--engine", "--bridge", "--cam", "0"]
        else:
            cmd = [sys.executable, "-u", str(BASE / "vanish_cam.py"), "--bridge", "--cam", "0"]

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        kwargs: dict = dict(
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log_fh,
            cwd=str(BASE),
            env=env,
            bufsize=0,
        )
        if sys.platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

        try:
            self.proc = subprocess.Popen(cmd, **kwargs)
        except Exception as exc:
            self.lbl_video.config(text=f"Не удалось запустить движок:\n{exc}", fg="#f87171")
            return

        threading.Thread(target=self._reader_loop, daemon=True).start()

    @staticmethod
    def _read_exact(stream, n: int) -> bytes | None:
        buf = bytearray()
        while len(buf) < n:
            chunk = stream.read(n - len(buf))
            if not chunk:
                return None
            buf.extend(chunk)
        return bytes(buf)

    def _reader_loop(self) -> None:
        assert self.proc and self.proc.stdout
        stream = self.proc.stdout
        while not self.stop_event.is_set():
            hdr = self._read_exact(stream, 12)
            if not hdr:
                break
            if hdr[:4] != b"VFRM":
                # Resync on next VFRM magic if stray bytes occurred
                continue
            meta_len, jpg_len = struct.unpack("<II", hdr[4:12])
            meta_b = self._read_exact(stream, meta_len)
            jpg_b = self._read_exact(stream, jpg_len) if jpg_len > 0 else b""
            if meta_b is None or jpg_b is None:
                break
            try:
                meta = json.loads(meta_b.decode("utf-8", errors="replace"))
            except Exception:
                continue
            with self.frame_lock:
                self.latest_frame = (meta, jpg_b)

        if not self.stop_event.is_set():
            self.root.after(0, self._show_engine_error)

    def _show_engine_error(self) -> None:
        tail = ""
        try:
            if LOG_PATH.exists():
                lines = LOG_PATH.read_text(encoding="utf-8", errors="replace").splitlines()
                tail = "\n".join(lines[-12:])
        except Exception:
            pass
        self.lbl_status.config(text="  Engine stopped", fg="#f87171")
        self.lbl_video.config(
            image="",
            fg="#fca5a5",
            font=("Consolas", 9),
            justify=tk.LEFT,
            text=(
                "Движок VanishCam остановился.\n"
                "Проверь, что веб-камера подключена и не занята другим приложением (или закрой Discord/OBS перед тестом).\n"
                f"Лог: {LOG_PATH}\n\n{tail}"
            ),
        )

    def _ui_tick(self) -> None:
        if self.stop_event.is_set():
            return
        item = None
        with self.frame_lock:
            if self.latest_frame is not None:
                item = self.latest_frame
                self.latest_frame = None

        if item is not None:
            meta, jpg_b = item
            mode = meta.get("mode", "itachi")
            state = meta.get("state", "READY")
            fps = meta.get("fps", 0.0)
            vcam_on = meta.get("vcam_on", False)
            vcam_lbl = meta.get("vcam", "OFF")
            qual = meta.get("quality", "HIGH")
            sfx = meta.get("sfx", True)
            toast = meta.get("toast", "")

            if state == "CALIBRATING":
                self.lbl_status.config(text=f"  Скан комнаты: {meta.get('calib_left', 0):.1f}с — выйди из кадра!", fg="#fde047")
            else:
                self.lbl_status.config(text=f"  {state}", fg="#4ade80" if state == "READY" else "#38bdf8")

            self.lbl_fps.config(text=f"{fps:4.1f} FPS")
            self.lbl_vcam.config(text=f"VCam: {vcam_lbl}", fg="#4ade80" if vcam_on else MUTED)
            self.btn_qual.config(text=f"Качество: {qual} (Q)")
            self.btn_sfx.config(text=f"SFX: {'ON' if sfx else 'OFF'} (S)")
            self.btn_vcam.config(bg=BTN_ON if vcam_on else BTN_BG)
            self.lbl_toast.config(text=toast)

            if mode != self.cur_mode or self.photo_ref is None:
                self.cur_mode = mode
                for k, b in self.mode_btns.items():
                    b.config(bg=BTN_ACT if k == mode else BTN_BG)

            if jpg_b:
                try:
                    img = Image.open(io.BytesIO(jpg_b))
                    # Fit preview smoothly inside widget while keeping 16:9
                    pw = max(320, self.preview_wrap.winfo_width() - 4)
                    ph = max(180, self.preview_wrap.winfo_height() - 4)
                    scale = min(pw / img.width, ph / img.height)
                    if scale < 0.99 or scale > 1.05:
                        nw, nh = max(160, int(img.width * scale)), max(90, int(img.height * scale))
                        img = img.resize((nw, nh), Image.Resampling.BILINEAR)
                    self.photo_ref = ImageTk.PhotoImage(img)
                    self.lbl_video.config(image=self.photo_ref, text="")
                except Exception:
                    pass

        self.root.after(16, self._ui_tick)

    def _on_close(self) -> None:
        self.stop_event.set()
        self.send("quit")
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.wait(timeout=2.0)
            except Exception:
                self.proc.terminate()
        if self.log_fh:
            try:
                self.log_fh.close()
            except Exception:
                pass
        self.root.destroy()


def main() -> None:
    # Crisp DPI scaling on Windows 10/11
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    root = tk.Tk()
    VanishCamApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
