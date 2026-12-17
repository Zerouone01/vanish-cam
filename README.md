# VanishCam — Real-Time 3D VFX Virtual Camera for macOS

> **Turn your webcam into a real-time 3D VFX stage for Discord, Zoom, and OBS — built with Python, MediaPipe, OpenCV, ModernGL, Blender-authored 3D meshes, synthesized SFX, and a native macOS Swift launcher.**

![Procedural 3D Crow Asset Preview](docs/crow_preview.png)

### Included Real-Time VFX Modes
- **Itachi Crow Vanish (`swarm_sim.py`):** Live body segmentation dissolves you into a 3D boid-flocking swarm of animated crows + feathers with Sharingan eye tracking
- **Thanos Snap (`thanos_sim.py`):** Hand-gesture/key triggered disintegration into wind-swept 3D ash flakes
- **Doctor Strange Portal (`strange_sim.py`):** Hand-drawn sparking mandala portal with rotating geometry & ring sparks
- **Thor / Bifrost (`thor_sim.py`):** Live procedural lightning arcs between palms & Bifrost rune ring
- **Sukuna Cleave / Dismantle (`sukuna_sim.py`):** Hand-flick spatial slash arcs & domain shrine backdrop
- **Native macOS Launcher (`launcher.swift`):** Lightweight AppKit menu-bar + preview HUD wrapper forwarding camera frames and hotkeys (`V` vanish, `R` scan room, `E` switch effect, quality toggle) to the headless Python bridge

### Repository Layout
```text
├── vanish_cam.py          # Main capture, state machine & virtual-camera loop
├── renderer.py            # Real-time 3D/2D compositing & particle renderer
├── vision.py              # MediaPipe face, hand & multiclass selfie segmentation
├── swarm_sim.py           # 3D crow & feather boid simulation
├── thanos_sim.py          # 3D ash disintegration & reassembly
├── strange_sim.py         # Sling-ring portal physics & spark emitter
├── thor_sim.py            # Lightning arcs & Bifrost rune FX
├── sukuna_sim.py          # Spatial slash arcs & domain expansion FX
├── launcher.swift         # Native macOS Swift UI / menubar wrapper
├── build_assets.py        # Procedural texture & mesh generator
├── build_vfx_sfx.py       # Procedural WAV sound effects synthesizer
├── build_vfx_sfx_v5.py    # Extra VFX SFX synthesizer (Thor / Sukuna)
└── blender/               # Headless Blender Python scripts for 3D meshes
```

### Quick Start
1. **Install dependencies** (Python 3.11+ & OBS Virtual Camera on macOS):
   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. **Download MediaPipe models** into `models/`:
   - `face_landmarker.task`
   - `hand_landmarker.task`
   - `selfie_multiclass_256x256.tflite`
   - `selfie_segmenter_landscape.tflite`
3. **Generate procedural assets & SFX locally:**
   ```bash
   python build_assets.py
   python build_vfx_sfx.py
   python build_vfx_sfx_v5.py
   ```
4. **Run headless / OpenCV window** (or build `launcher.swift` with `swiftc`):
   ```bash
   python vanish_cam.py --cam 0
   ```
   To run the native macOS Swift wrapper:
   ```bash
   swiftc launcher.swift -o VanishCamLauncher -framework Cocoa -framework AVFoundation
   VANISHCAM_DIR="$PWD" VANISHCAM_PYTHON="$PWD/.venv/bin/python" ./VanishCamLauncher
   ```

### License
MIT
