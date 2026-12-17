# VanishCam — Real-Time 3D VFX Virtual Camera (Windows & macOS)

> **Turn your webcam into a real-time 3D VFX stage for Discord, Zoom, and OBS — built with Python, MediaPipe, OpenCV, ModernGL (OpenGL 4.1), Blender-authored 3D meshes, synthesized SFX, a native macOS Swift launcher, and a 1-click Windows UI launcher.**

![Procedural 3D Crow Asset Preview](docs/crow_preview.png)

### 5 Real-Time VFX Modes
| Key | Mode | Effect |
|---|---|---|
| `1` | **Itachi Crows** (`swarm_sim.py`) | Body segmentation dissolves you into a 3D boid swarm of animated crows & feathers + Sharingan eye tracking |
| `2` | **Thanos Snap** (`thanos_sim.py`) | Disintegrates your silhouette into real-color wind-swept 3D ash flakes & dust motes (with Reverse Blip!) |
| `3` | **Doctor Strange Portal** (`strange_sim.py`) | Hand-drawn sparking Sling-Ring mandala portal with 3D parallax window & foreground occlusion |
| `4` | **Thor / Bifrost** (`thor_sim.py`) | Live fractal 3D lightning arcs between palms & Bifrost rune ring |
| `5` | **Sukuna** (`sukuna_sim.py`) | Spatial Cleave / Dismantle slash arcs & Malevolent Shrine backdrop |

### Controls (works on both EN & RU keyboard layouts)
- **`V` / `Space`** — Trigger effect / vanish / reappear
- **`R`** — Recapture 4-second clean room background (step out of frame!)
- **`E`** or **`1–5`** — Switch VFX mode
- **`T` / `M`** — Toggle Sharingan preview / switch 3-Tomoe ↔ Mangekyo
- **`Q`** — Cycle quality (`LOW` / `MEDIUM` / `HIGH`)
- **`C`** — Switch physical webcam
- **`O`** — Connect / reconnect OBS Virtual Camera
- **`S`** — Toggle SFX sound effects
- **`Esc`** — Quit

*(Minimizing the window pauses only the local preview — OBS Virtual Camera keeps streaming at full 30 FPS to Discord/Zoom!)*

---

### Windows Quick Start (No Blender Needed!)
All pre-built 3D meshes & backdrop textures are included right inside `assets/` (`~4.4 MB`), and MediaPipe models are loaded in-memory so **Cyrillic/Unicode Windows paths work without errors**.

#### Prerequisites
1. **Python 3.11 or 3.12** from [python.org/downloads](https://www.python.org/downloads/) *(check **"Add Python to PATH"** during install)*.
2. **OBS Studio** from [obsproject.com](https://obsproject.com/) *(only needed for its built-in **OBS Virtual Camera** driver — you do not need to keep OBS open while using VanishCam)*.
3. Any GPU with **OpenGL 4.1** support (NVIDIA / AMD / Intel from the last ~10 years).

#### 1-Click Install & Run
1. Download the repo (**Code → Download ZIP**) and extract anywhere.
2. Double-click **`setup_windows.bat`** — creates `.venv`, installs dependencies, downloads all 4 official Google MediaPipe models (~27 MB), and synthesizes all 15 `.wav` sound effects automatically.
3. Double-click **`run_windows.bat`** — launches the dark VanishCam desktop app!
4. In **Discord / Zoom**, select **`OBS Virtual Camera`** as your video device.

*(Want a standalone `.exe` to send to friends without Python? Run **`build_windows_exe.bat`** on Windows after setup — it packages `dist\VanishCam\VanishCam.exe` with all assets, models, and SFX bundled. A ready-to-use GitHub Actions workflow is also included at `ci/build-windows.yml`.)*

---

### macOS Quick Start
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python download_models.py
python -c "import build_assets; build_assets.build_sfx()"
python build_vfx_sfx.py
python build_vfx_sfx_v5.py

# Option A: Open cross-platform Tkinter UI (or pass --cam 0 directly to vanish_cam.py)
python launcher_win.py

# Option B: Compile native Swift AppKit launcher
swiftc launcher.swift -o VanishCamLauncher -framework Cocoa -framework AVFoundation
VANISHCAM_DIR="$PWD" VANISHCAM_PYTHON="$PWD/.venv/bin/python" ./VanishCamLauncher
```

### Troubleshooting (Windows)
- **Check `vanishcam.log`** created next to `run_windows.bat` / `VanishCam.exe` whenever the engine stops or a camera fails to open.
- **Virtual camera says `OFF`:** Install OBS Studio, click *Start Virtual Camera* once inside OBS (to register the DirectShow filter), click *Stop Virtual Camera*, then press **`O`** inside VanishCam.
- **Wrong camera selected:** Press **`C`** to cycle through physical webcams.

### License
MIT
