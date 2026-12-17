import Cocoa
import AVFoundation

class PillButton: NSButton {
    var normalBg: NSColor = NSColor(calibratedRed: 0.14, green: 0.14, blue: 0.17, alpha: 1.0)
    var borderCol: NSColor = NSColor(calibratedRed: 0.30, green: 0.31, blue: 0.36, alpha: 1.0)
    private var lastTitle: String = ""
    private var lastStyleTag: String = ""
    private let fontSize: CGFloat

    init(title: String, target: AnyObject?, action: Selector?, height: CGFloat = 34, fontSize: CGFloat = 12.0) {
        self.fontSize = fontSize
        super.init(frame: .zero)
        self.target = target
        self.action = action
        self.isBordered = false
        self.bezelStyle = .regularSquare
        self.setButtonType(.momentaryChange)
        self.wantsLayer = true
        self.translatesAutoresizingMaskIntoConstraints = false
        self.heightAnchor.constraint(equalToConstant: height).isActive = true
        self.setStyle(title: title, bg: normalBg, border: borderCol, tag: "init")
    }

    required init?(coder: NSCoder) { fatalError() }

    func setStyle(title: String, bg: NSColor, border: NSColor, tag: String) {
        if title == lastTitle && tag == lastStyleTag { return }
        lastTitle = title
        lastStyleTag = tag
        let pStyle = NSMutableParagraphStyle()
        pStyle.alignment = .center
        let attr = NSAttributedString(
            string: title,
            attributes: [
                .foregroundColor: NSColor(calibratedWhite: 0.97, alpha: 1.0),
                .font: NSFont.systemFont(ofSize: fontSize, weight: .semibold),
                .paragraphStyle: pStyle,
            ]
        )
        self.attributedTitle = attr
        self.normalBg = bg
        self.borderCol = border
        layer?.backgroundColor = normalBg.cgColor
        layer?.cornerRadius = 7
        layer?.borderWidth = 1.1
        layer?.borderColor = borderCol.cgColor
    }
}

class AppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate {
    var child: Process?
    var stdinPipe: Pipe?
    var stdoutPipe: Pipe?
    let logPath = (ProcessInfo.processInfo.environment["VANISHCAM_DIR"] ?? FileManager.default.currentDirectoryPath) + "/vanishcam.log"

    var window: NSWindow!
    var statusItem: NSStatusItem!
    var imageView: NSImageView!
    var statusLabel: NSTextField!
    var fpsLabel: NSTextField!
    var handDot: NSView!
    var eyeDot: NSView!
    var toastBox: NSView!
    var toastLabel: NSTextField!
    var chargeTrack: NSView!
    var chargeFill: NSView!
    var chargeWidthConstraint: NSLayoutConstraint!

    // Row 1: 5-Mode Cinema VFX Switcher
    var btnModeItachi: PillButton!
    var btnModeThanos: PillButton!
    var btnModeStrange: PillButton!
    var btnModeThor: PillButton!
    var btnModeSukuna: PillButton!

    // Row 2: 8 Core Action Controls
    var btnVanish: PillButton!
    var btnRoom: PillButton!
    var btnEyes: PillButton!
    var btnStyle: PillButton!
    var btnQuality: PillButton!
    var btnCam: PillButton!
    var btnVCam: PillButton!
    var btnSfx: PillButton!

    var keyMonitor: Any?
    var isQuitting = false

    let frameLock = NSLock()
    var latestImg: NSImage?
    var latestMeta: [String: Any]?
    var frameDispatchPending = false
    var renderedFirstFrame = false

    func log(_ msg: String) {
        let line = "[\(ISO8601DateFormatter().string(from: Date()))] \(msg)\n"
        if let data = line.data(using: .utf8) {
            if FileManager.default.fileExists(atPath: logPath),
               let fh = FileHandle(forWritingAtPath: logPath) {
                fh.seekToEndOfFile()
                fh.write(data)
                try? fh.close()
            } else {
                try? data.write(to: URL(fileURLWithPath: logPath))
            }
        }
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        try? "".write(toFile: logPath, atomically: true, encoding: .utf8)
        log("VanishCam v5.0 5-Mode Cinema VFX Studio starting...")

        setupMainMenu()
        setupStatusBarItem()
        setupWindow()
        setupKeyboardMonitor()

        let status = AVCaptureDevice.authorizationStatus(for: .video)
        log("Camera authorization status: \(status.rawValue)")

        switch status {
        case .authorized:
            launchBridge()
        case .notDetermined:
            NSApp.activate(ignoringOtherApps: true)
            AVCaptureDevice.requestAccess(for: .video) { granted in
                DispatchQueue.main.async {
                    self.log("Camera requestAccess result: \(granted)")
                    if granted {
                        self.launchBridge()
                    } else {
                        self.showCameraDeniedAlert()
                        self.quitApp()
                    }
                }
            }
        default:
            showCameraDeniedAlert()
            quitApp()
        }
    }

    func makeMenuItem(_ title: String, action: Selector, key: String = "") -> NSMenuItem {
        let item = NSMenuItem(title: title, action: action, keyEquivalent: key)
        item.target = self
        return item
    }

    func setupMainMenu() {
        let mainMenu = NSMenu()
        let appMenuItem = NSMenuItem()
        mainMenu.addItem(appMenuItem)
        let appMenu = NSMenu()
        appMenu.addItem(makeMenuItem("Показать VanishCam", action: #selector(showWindowAction)))
        appMenu.addItem(makeMenuItem("Свернуть в меню-бар", action: #selector(hideWindowAction), key: "w"))
        appMenu.addItem(NSMenuItem.separator())
        appMenu.addItem(makeMenuItem("Выйти из VanishCam", action: #selector(quitApp), key: "q"))
        appMenuItem.submenu = appMenu
        NSApp.mainMenu = mainMenu
    }

    func setupStatusBarItem() {
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        if let btn = statusItem.button {
            btn.title = "◉ VanishCam"
            btn.font = NSFont.systemFont(ofSize: 12, weight: .semibold)
        }
        let menu = NSMenu()
        menu.addItem(makeMenuItem("Показать окно VanishCam", action: #selector(showWindowAction)))
        menu.addItem(NSMenuItem.separator())
        menu.addItem(makeMenuItem("Режим: 🦅 Вороны Итачи", action: #selector(cmdModeItachi)))
        menu.addItem(makeMenuItem("Режим: ✨ Щелчок Таноса", action: #selector(cmdModeThanos)))
        menu.addItem(makeMenuItem("Режим: 🔥 Портал Стрэнджа", action: #selector(cmdModeStrange)))
        menu.addItem(makeMenuItem("Режим: ⚡ Бог Грома (Тор)", action: #selector(cmdModeThor)))
        menu.addItem(makeMenuItem("Режим: ⚔️ Сукуна (Рассечение)", action: #selector(cmdModeSukuna)))
        menu.addItem(NSMenuItem.separator())
        menu.addItem(makeMenuItem("Запустить эффект (V)", action: #selector(cmdVanish)))
        menu.addItem(makeMenuItem("Скан комнаты 4с (R)", action: #selector(cmdRoom)))
        menu.addItem(makeMenuItem("Подключить OBS VCam (O)", action: #selector(cmdVCam)))
        menu.addItem(NSMenuItem.separator())
        menu.addItem(makeMenuItem("Выйти полностью (Cmd+Q)", action: #selector(quitApp)))
        statusItem.menu = menu
    }

    func setupWindow() {
        let rect = NSRect(x: 0, y: 0, width: 1080, height: 720)
        window = NSWindow(
            contentRect: rect,
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.title = "VanishCam v5.0 — Итачи · Танос · Стрэндж · Бог Грома · Сукуна (OBS Virtual Cam)"
        window.appearance = NSAppearance(named: .darkAqua)
        window.backgroundColor = NSColor(calibratedRed: 0.055, green: 0.055, blue: 0.070, alpha: 1.0)
        window.minSize = NSSize(width: 920, height: 600)
        window.isReleasedWhenClosed = false
        window.delegate = self
        window.center()

        let root = NSView()
        root.wantsLayer = true
        root.layer?.backgroundColor = NSColor(calibratedRed: 0.055, green: 0.055, blue: 0.070, alpha: 1.0).cgColor
        window.contentView = root

        // --- TOP STATUS BAR (fixed 38px) ---
        let topBar = NSView()
        topBar.wantsLayer = true
        topBar.layer?.backgroundColor = NSColor(calibratedRed: 0.08, green: 0.08, blue: 0.10, alpha: 1.0).cgColor
        topBar.translatesAutoresizingMaskIntoConstraints = false
        root.addSubview(topBar)

        handDot = makeDot(color: .darkGray)
        eyeDot = makeDot(color: .darkGray)
        topBar.addSubview(handDot)
        topBar.addSubview(eyeDot)

        statusLabel = NSTextField(labelWithString: "Запуск VanishCam v5.0 — подключаем камеру, Blender 3D и Metal GPU...")
        statusLabel.font = NSFont.systemFont(ofSize: 13, weight: .medium)
        statusLabel.textColor = NSColor(calibratedRed: 0.86, green: 0.88, blue: 0.92, alpha: 1.0)
        statusLabel.lineBreakMode = .byTruncatingTail
        statusLabel.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        statusLabel.translatesAutoresizingMaskIntoConstraints = false
        topBar.addSubview(statusLabel)

        fpsLabel = NSTextField(labelWithString: "FPS: -- | VCam: ...")
        fpsLabel.font = NSFont.monospacedSystemFont(ofSize: 12, weight: .medium)
        fpsLabel.textColor = NSColor(calibratedRed: 0.68, green: 0.72, blue: 0.78, alpha: 1.0)
        fpsLabel.alignment = .right
        fpsLabel.setContentCompressionResistancePriority(.required, for: .horizontal)
        fpsLabel.translatesAutoresizingMaskIntoConstraints = false
        topBar.addSubview(fpsLabel)

        // --- VIDEO VIEWPORT ---
        let videoContainer = NSView()
        videoContainer.wantsLayer = true
        videoContainer.layer?.backgroundColor = NSColor(calibratedRed: 0.03, green: 0.03, blue: 0.04, alpha: 1.0).cgColor
        videoContainer.translatesAutoresizingMaskIntoConstraints = false
        root.addSubview(videoContainer)

        imageView = NSImageView()
        imageView.imageScaling = .scaleProportionallyUpOrDown
        imageView.imageAlignment = .alignCenter
        imageView.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        imageView.setContentCompressionResistancePriority(.defaultLow, for: .vertical)
        imageView.setContentHuggingPriority(.defaultLow, for: .horizontal)
        imageView.setContentHuggingPriority(.defaultLow, for: .vertical)
        imageView.translatesAutoresizingMaskIntoConstraints = false
        videoContainer.addSubview(imageView)

        toastBox = NSView()
        toastBox.wantsLayer = true
        toastBox.layer?.backgroundColor = NSColor(calibratedRed: 0.08, green: 0.08, blue: 0.11, alpha: 0.92).cgColor
        toastBox.layer?.cornerRadius = 8
        toastBox.layer?.borderWidth = 1.5
        toastBox.layer?.borderColor = NSColor(calibratedRed: 0.95, green: 0.42, blue: 0.15, alpha: 0.95).cgColor
        toastBox.isHidden = true
        toastBox.translatesAutoresizingMaskIntoConstraints = false
        videoContainer.addSubview(toastBox)

        toastLabel = NSTextField(labelWithString: "")
        toastLabel.font = NSFont.systemFont(ofSize: 13.5, weight: .bold)
        toastLabel.textColor = .white
        toastLabel.translatesAutoresizingMaskIntoConstraints = false
        toastBox.addSubview(toastLabel)

        // --- GESTURE CHARGE BAR (4px) ---
        chargeTrack = NSView()
        chargeTrack.wantsLayer = true
        chargeTrack.layer?.backgroundColor = NSColor(calibratedRed: 0.11, green: 0.11, blue: 0.14, alpha: 1.0).cgColor
        chargeTrack.translatesAutoresizingMaskIntoConstraints = false
        root.addSubview(chargeTrack)

        chargeFill = NSView()
        chargeFill.wantsLayer = true
        chargeFill.layer?.backgroundColor = NSColor(calibratedRed: 0.95, green: 0.18, blue: 0.22, alpha: 1.0).cgColor
        chargeFill.translatesAutoresizingMaskIntoConstraints = false
        chargeTrack.addSubview(chargeFill)
        chargeWidthConstraint = chargeFill.widthAnchor.constraint(equalToConstant: 0)

        // --- BOTTOM STUDIO CONTROL DOCK (fixed 102px, 2 rows, NEVER disappears!) ---
        let bottomBar = NSView()
        bottomBar.wantsLayer = true
        bottomBar.layer?.backgroundColor = NSColor(calibratedRed: 0.075, green: 0.075, blue: 0.095, alpha: 1.0).cgColor
        bottomBar.translatesAutoresizingMaskIntoConstraints = false
        root.addSubview(bottomBar)

        // Row 1: 5-Mode Cinema VFX Switcher!
        btnModeItachi  = PillButton(title: "🦅 Итачи", target: self, action: #selector(cmdModeItachi), height: 34, fontSize: 12.2)
        btnModeThanos  = PillButton(title: "✨ Танос (Пепел)", target: self, action: #selector(cmdModeThanos), height: 34, fontSize: 12.2)
        btnModeStrange = PillButton(title: "🔥 Портал Стрэнджа", target: self, action: #selector(cmdModeStrange), height: 34, fontSize: 12.2)
        btnModeThor    = PillButton(title: "⚡ Бог Грома", target: self, action: #selector(cmdModeThor), height: 34, fontSize: 12.2)
        btnModeSukuna  = PillButton(title: "⚔️ Сукуна", target: self, action: #selector(cmdModeSukuna), height: 34, fontSize: 12.2)

        let modeStack = NSStackView(views: [btnModeItachi, btnModeThanos, btnModeStrange, btnModeThor, btnModeSukuna])
        modeStack.orientation = .horizontal
        modeStack.distribution = .fillEqually
        modeStack.spacing = 8
        modeStack.translatesAutoresizingMaskIntoConstraints = false
        bottomBar.addSubview(modeStack)

        // Row 2: 8 Core Action Buttons
        btnVanish  = PillButton(title: "V · Исчезнуть", target: self, action: #selector(cmdVanish), height: 34, fontSize: 11.8)
        btnRoom    = PillButton(title: "R · Комната 4с", target: self, action: #selector(cmdRoom), height: 34, fontSize: 11.8)
        btnEyes    = PillButton(title: "S · Глаза", target: self, action: #selector(cmdEyes), height: 34, fontSize: 11.8)
        btnStyle   = PillButton(title: "E · Мангекё", target: self, action: #selector(cmdStyle), height: 34, fontSize: 11.8)
        btnQuality = PillButton(title: "Q · HIGH", target: self, action: #selector(cmdQuality), height: 34, fontSize: 11.8)
        btnCam     = PillButton(title: "C · Камера", target: self, action: #selector(cmdCam), height: 34, fontSize: 11.8)
        btnVCam    = PillButton(title: "O · VCam", target: self, action: #selector(cmdVCam), height: 34, fontSize: 11.8)
        btnSfx     = PillButton(title: "M · Звук", target: self, action: #selector(cmdSfx), height: 34, fontSize: 11.8)

        let ctrlStack = NSStackView(views: [btnVanish, btnRoom, btnEyes, btnStyle, btnQuality, btnCam, btnVCam, btnSfx])
        ctrlStack.orientation = .horizontal
        ctrlStack.distribution = .fillEqually
        ctrlStack.spacing = 8
        ctrlStack.translatesAutoresizingMaskIntoConstraints = false
        bottomBar.addSubview(ctrlStack)

        NSLayoutConstraint.activate([
            topBar.topAnchor.constraint(equalTo: root.topAnchor),
            topBar.leadingAnchor.constraint(equalTo: root.leadingAnchor),
            topBar.trailingAnchor.constraint(equalTo: root.trailingAnchor),
            topBar.heightAnchor.constraint(equalToConstant: 38),

            handDot.leadingAnchor.constraint(equalTo: topBar.leadingAnchor, constant: 14),
            handDot.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),
            handDot.widthAnchor.constraint(equalToConstant: 10),
            handDot.heightAnchor.constraint(equalToConstant: 10),

            eyeDot.leadingAnchor.constraint(equalTo: handDot.trailingAnchor, constant: 8),
            eyeDot.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),
            eyeDot.widthAnchor.constraint(equalToConstant: 10),
            eyeDot.heightAnchor.constraint(equalToConstant: 10),

            statusLabel.leadingAnchor.constraint(equalTo: eyeDot.trailingAnchor, constant: 12),
            statusLabel.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),

            fpsLabel.trailingAnchor.constraint(equalTo: topBar.trailingAnchor, constant: -14),
            fpsLabel.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),
            fpsLabel.leadingAnchor.constraint(greaterThanOrEqualTo: statusLabel.trailingAnchor, constant: 12),

            videoContainer.topAnchor.constraint(equalTo: topBar.bottomAnchor),
            videoContainer.leadingAnchor.constraint(equalTo: root.leadingAnchor),
            videoContainer.trailingAnchor.constraint(equalTo: root.trailingAnchor),
            videoContainer.bottomAnchor.constraint(equalTo: chargeTrack.topAnchor),

            imageView.topAnchor.constraint(equalTo: videoContainer.topAnchor),
            imageView.bottomAnchor.constraint(equalTo: videoContainer.bottomAnchor),
            imageView.leadingAnchor.constraint(equalTo: videoContainer.leadingAnchor),
            imageView.trailingAnchor.constraint(equalTo: videoContainer.trailingAnchor),

            toastBox.topAnchor.constraint(equalTo: videoContainer.topAnchor, constant: 14),
            toastBox.centerXAnchor.constraint(equalTo: videoContainer.centerXAnchor),
            toastLabel.topAnchor.constraint(equalTo: toastBox.topAnchor, constant: 7),
            toastLabel.bottomAnchor.constraint(equalTo: toastBox.bottomAnchor, constant: -7),
            toastLabel.leadingAnchor.constraint(equalTo: toastBox.leadingAnchor, constant: 16),
            toastLabel.trailingAnchor.constraint(equalTo: toastBox.trailingAnchor, constant: -16),

            chargeTrack.leadingAnchor.constraint(equalTo: root.leadingAnchor),
            chargeTrack.trailingAnchor.constraint(equalTo: root.trailingAnchor),
            chargeTrack.bottomAnchor.constraint(equalTo: bottomBar.topAnchor),
            chargeTrack.heightAnchor.constraint(equalToConstant: 4),

            chargeFill.leadingAnchor.constraint(equalTo: chargeTrack.leadingAnchor),
            chargeFill.topAnchor.constraint(equalTo: chargeTrack.topAnchor),
            chargeFill.bottomAnchor.constraint(equalTo: chargeTrack.bottomAnchor),
            chargeWidthConstraint,

            bottomBar.leadingAnchor.constraint(equalTo: root.leadingAnchor),
            bottomBar.trailingAnchor.constraint(equalTo: root.trailingAnchor),
            bottomBar.bottomAnchor.constraint(equalTo: root.bottomAnchor),
            bottomBar.heightAnchor.constraint(equalToConstant: 102),

            modeStack.topAnchor.constraint(equalTo: bottomBar.topAnchor, constant: 10),
            modeStack.leadingAnchor.constraint(equalTo: bottomBar.leadingAnchor, constant: 12),
            modeStack.trailingAnchor.constraint(equalTo: bottomBar.trailingAnchor, constant: -12),

            ctrlStack.topAnchor.constraint(equalTo: modeStack.bottomAnchor, constant: 8),
            ctrlStack.leadingAnchor.constraint(equalTo: bottomBar.leadingAnchor, constant: 12),
            ctrlStack.trailingAnchor.constraint(equalTo: bottomBar.trailingAnchor, constant: -12),
        ])

        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    func makeDot(color: NSColor) -> NSView {
        let v = NSView()
        v.wantsLayer = true
        v.layer?.cornerRadius = 5
        v.layer?.backgroundColor = color.cgColor
        v.translatesAutoresizingMaskIntoConstraints = false
        return v
    }

    func setupKeyboardMonitor() {
        // Hardware ANSI keyCodes work identically on Russian AND English macOS layouts!
        keyMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] ev in
            guard let self = self else { return ev }
            if ev.modifierFlags.contains(.command) { return ev }
            switch ev.keyCode {
            case 48, 3:      self.sendCommand("mode_next"); return nil // Tab / F -> cycle 5 effects!
            case 9, 49, 18:  self.sendCommand("vanish"); return nil    // V / Space / 1
            case 15, 19:     self.sendCommand("room"); return nil      // R / 2
            case 1, 20:      self.sendCommand("eyes"); return nil      // S / 3
            case 14, 21:     self.sendCommand("style"); return nil     // E / 4
            case 12, 23:     self.sendCommand("quality"); return nil   // Q / 5
            case 8, 22:      self.sendCommand("cam"); return nil       // C / 6
            case 31, 26:     self.sendCommand("vcam"); return nil      // O / 7
            case 46, 28:     self.sendCommand("sfx"); return nil       // M / 8
            default:         return ev
            }
        }
    }

    func windowDidMiniaturize(_ notification: Notification) {
        log("Window minimized -> continuing OBS Virtual Camera stream in background!")
        sendCommand("vis 0")
    }

    func windowDidDeminiaturize(_ notification: Notification) {
        log("Window restored from Dock -> resuming live preview!")
        sendCommand("vis 1")
    }

    func windowShouldClose(_ sender: NSWindow) -> Bool {
        if isQuitting { return true }
        log("Window hidden to Menu Bar -> OBS Virtual Camera stays LIVE!")
        window.orderOut(nil)
        sendCommand("vis 0")
        return false
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        showWindowAction()
        return true
    }

    func applicationDidHide(_ notification: Notification) { sendCommand("vis 0") }
    func applicationDidUnhide(_ notification: Notification) { sendCommand("vis 1") }

    @objc func showWindowAction() {
        sendCommand("vis 1")
        if window.isMiniaturized { window.deminiaturize(nil) }
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    @objc func hideWindowAction() {
        window.orderOut(nil)
        sendCommand("vis 0")
    }

    @objc func cmdModeItachi()  { sendCommand("mode itachi") }
    @objc func cmdModeThanos()  { sendCommand("mode thanos") }
    @objc func cmdModeStrange() { sendCommand("mode strange") }
    @objc func cmdModeThor()    { sendCommand("mode thor") }
    @objc func cmdModeSukuna()  { sendCommand("mode sukuna") }

    @objc func cmdVanish()  { sendCommand("vanish") }
    @objc func cmdRoom()    { sendCommand("room") }
    @objc func cmdEyes()    { sendCommand("eyes") }
    @objc func cmdStyle()   { sendCommand("style") }
    @objc func cmdQuality() { sendCommand("quality") }
    @objc func cmdCam()     { sendCommand("cam") }
    @objc func cmdVCam()    { sendCommand("vcam") }
    @objc func cmdSfx()     { sendCommand("sfx") }

    @objc func quitApp() {
        isQuitting = true
        sendCommand("quit")
        if let c = child, c.isRunning {
            DispatchQueue.global().asyncAfter(deadline: .now() + 0.35) {
                if c.isRunning { c.terminate() }
            }
        }
        NSApp.terminate(nil)
    }

    func sendCommand(_ cmd: String) {
        guard let fh = stdinPipe?.fileHandleForWriting else { return }
        if let data = (cmd + "\n").data(using: .utf8) {
            try? fh.write(contentsOf: data)
        }
    }

    func showCameraDeniedAlert() {
        NSApp.activate(ignoringOtherApps: true)
        let alert = NSAlert()
        alert.messageText = "VanishCam нужен доступ к камере"
        alert.informativeText = "Включи VanishCam в Системные настройки → Конфиденциальность и безопасность → Камера, затем запусти приложение снова."
        alert.addButton(withTitle: "Открыть настройки")
        alert.addButton(withTitle: "Закрыть")
        if alert.runModal() == .alertFirstButtonReturn {
            if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera") {
                NSWorkspace.shared.open(url)
            }
        }
    }

    func launchBridge() {
        log("Launching VanishCam v5.0 headless bridge (auto-probing live physical webcam)...")

        let proc = Process()
        let pyPath = ProcessInfo.processInfo.environment["VANISHCAM_PYTHON"] ?? ((ProcessInfo.processInfo.environment["VANISHCAM_DIR"] ?? FileManager.default.currentDirectoryPath) + "/.venv/bin/python")
        proc.executableURL = URL(fileURLWithPath: pyPath)
        proc.arguments = [
            "-u",
            (ProcessInfo.processInfo.environment["VANISHCAM_DIR"] ?? FileManager.default.currentDirectoryPath) + "/vanish_cam.py",
            "--bridge",
            "--cam", "0"
        ]
        var env = ProcessInfo.processInfo.environment
        env["PYTHONUNBUFFERED"] = "1"
        env["OPENCV_AVFOUNDATION_SKIP_AUTH"] = "1"
        proc.environment = env

        let inP = Pipe()
        let outP = Pipe()
        proc.standardInput = inP
        proc.standardOutput = outP
        if let fh = FileHandle(forWritingAtPath: logPath) {
            fh.seekToEndOfFile()
            proc.standardError = fh
        }
        self.stdinPipe = inP
        self.stdoutPipe = outP

        proc.terminationHandler = { p in
            self.log("Python bridge exited with code \(p.terminationStatus)")
            if !self.isQuitting {
                DispatchQueue.main.async {
                    self.statusLabel.stringValue = "Движок остановлен (код \(p.terminationStatus)). Перезапусти VanishCam."
                }
            }
        }

        do {
            try proc.run()
            self.child = proc
            startFrameReader(outP.fileHandleForReading)
        } catch {
            log("Failed to launch Python bridge: \(error)")
            statusLabel.stringValue = "Ошибка запуска движка: \(error.localizedDescription)"
        }
    }

    func readExact(_ fh: FileHandle, count: Int) -> Data? {
        var buf = Data()
        buf.reserveCapacity(count)
        while buf.count < count {
            let chunk = fh.readData(ofLength: count - buf.count)
            if chunk.isEmpty { return nil }
            buf.append(chunk)
        }
        return buf
    }

    func startFrameReader(_ fh: FileHandle) {
        DispatchQueue.global(qos: .userInteractive).async { [weak self] in
            while let self = self, !self.isQuitting {
                guard let hdr = self.readExact(fh, count: 12) else { break }
                if hdr[0] != 86 || hdr[1] != 70 || hdr[2] != 82 || hdr[3] != 77 { continue }
                let metaLen = Int(hdr.withUnsafeBytes { $0.load(fromByteOffset: 4, as: UInt32.self).littleEndian })
                let jpgLen  = Int(hdr.withUnsafeBytes { $0.load(fromByteOffset: 8, as: UInt32.self).littleEndian })
                guard metaLen > 0, metaLen < 65536, jpgLen >= 0, jpgLen < 8_000_000 else { continue }
                guard let metaData = self.readExact(fh, count: metaLen) else { break }
                let jpgData = jpgLen > 0 ? self.readExact(fh, count: jpgLen) : nil
                if jpgLen > 0 && jpgData == nil { break }

                let meta = (try? JSONSerialization.jsonObject(with: metaData) as? [String: Any]) ?? [:]
                let img = jpgData.flatMap { NSImage(data: $0) }

                self.frameLock.lock()
                if img != nil { self.latestImg = img }
                self.latestMeta = meta
                let shouldSchedule = !self.frameDispatchPending
                if shouldSchedule { self.frameDispatchPending = true }
                self.frameLock.unlock()

                if shouldSchedule {
                    DispatchQueue.main.async {
                        self.frameLock.lock()
                        let im = self.latestImg
                        let mt = self.latestMeta ?? [:]
                        self.latestImg = nil
                        self.frameDispatchPending = false
                        self.frameLock.unlock()
                        self.applyFrame(img: im, meta: mt)
                    }
                }
            }
        }
    }

    func applyFrame(img: NSImage?, meta: [String: Any]) {
        if let im = img {
            imageView.image = im
            if !renderedFirstFrame {
                renderedFirstFrame = true
                log("Swift UI rendered first live video frame OK!")
            }
        }

        let mode = meta["mode"] as? String ?? "itachi"
        let state = meta["state"] as? String ?? "READY"
        let calibLeft = meta["calib_left"] as? Double ?? 0.0
        let sealProg = meta["seal_prog"] as? Double ?? 0.0
        let sealDet = meta["seal_det"] as? Bool ?? false
        let eyeVis = meta["eye_vis"] as? Double ?? 0.0
        let fps = meta["fps"] as? Double ?? 0.0
        let vcam = meta["vcam"] as? String ?? "OFF"
        let vcamOn = meta["vcam_on"] as? Bool ?? false
        let quality = meta["quality"] as? String ?? "HIGH"
        let sfx = meta["sfx"] as? Bool ?? true
        let mangekyo = meta["mangekyo"] as? Bool ?? true
        let testEyes = meta["test_eyes"] as? Bool ?? false
        let toast = meta["toast"] as? String ?? ""

        // Accent color per effect mode!
        let modeAccent: NSColor
        switch mode {
        case "thanos":  modeAccent = NSColor(calibratedRed: 0.96, green: 0.72, blue: 0.22, alpha: 1.0)
        case "strange": modeAccent = NSColor(calibratedRed: 1.0,  green: 0.48, blue: 0.10, alpha: 1.0)
        case "thor":    modeAccent = NSColor(calibratedRed: 0.22, green: 0.78, blue: 1.0,  alpha: 1.0)
        case "sukuna":  modeAccent = NSColor(calibratedRed: 0.96, green: 0.12, blue: 0.22, alpha: 1.0)
        default:        modeAccent = NSColor(calibratedRed: 0.95, green: 0.18, blue: 0.22, alpha: 1.0)
        }
        handDot.layer?.backgroundColor = (sealDet ? modeAccent : NSColor(calibratedWhite: 0.30, alpha: 1)).cgColor
        eyeDot.layer?.backgroundColor = (eyeVis > 0.3 ? NSColor.systemGreen : NSColor(calibratedWhite: 0.30, alpha: 1)).cgColor
        chargeFill.layer?.backgroundColor = modeAccent.cgColor
        toastBox.layer?.borderColor = modeAccent.cgColor

        if state == "CALIBRATING" {
            statusLabel.stringValue = String(format: "Выйди из кадра (%.1fс) — запоминаю пустую комнату...", calibLeft)
            statusLabel.textColor = NSColor(calibratedRed: 1.0, green: 0.78, blue: 0.30, alpha: 1.0)
        } else if mode == "thanos" {
            switch state {
            case "READY":
                statusLabel.stringValue = "ТАНОС: Щёлкни пальцами (или V / Пробел) — распад в 3D-пепел по ветру"
                statusLabel.textColor = NSColor(calibratedRed: 1.0, green: 0.84, blue: 0.42, alpha: 1.0)
            case "ACTIVATING", "DISAPPEARING":
                statusLabel.stringValue = "ЩЕЛЧОК ТАНОСА — распадаешься на тысячи 3D-частиц пепла!"
                statusLabel.textColor = NSColor(calibratedRed: 1.0, green: 0.65, blue: 0.22, alpha: 1.0)
            case "INVISIBLE":
                statusLabel.stringValue = "РАССЫПАН В ПЕПЕЛ — щёлкни пальцами или жми V, чтобы собраться обратно"
                statusLabel.textColor = NSColor(calibratedRed: 0.82, green: 0.74, blue: 1.0, alpha: 1.0)
            default:
                statusLabel.stringValue = "ОБРАТНЫЙ ЩЕЛЧОК — пепел собирается обратно..."
                statusLabel.textColor = NSColor(calibratedRed: 0.55, green: 0.95, blue: 0.65, alpha: 1.0)
            }
        } else if mode == "strange" {
            switch state {
            case "READY":
                statusLabel.stringValue = "СТРЭНДЖ: Нарисуй круг пальцем в воздухе (или V) — открыть портал Камар-Тадж"
                statusLabel.textColor = NSColor(calibratedRed: 1.0, green: 0.68, blue: 0.30, alpha: 1.0)
            case "PORTAL_DRAWING":
                statusLabel.stringValue = "ЗАЖИГАЕМ ПОРТАЛ КАМАР-ТАДЖ..."
                statusLabel.textColor = NSColor(calibratedRed: 1.0, green: 0.55, blue: 0.14, alpha: 1.0)
            case "PORTAL_OPEN":
                statusLabel.stringValue = "ПОРТАЛ ОТКРЫТ! Сиди в кадре или жми V / нарисуй круг — шагнуть внутрь"
                statusLabel.textColor = NSColor(calibratedRed: 0.50, green: 0.96, blue: 0.60, alpha: 1.0)
            case "DISAPPEARING":
                statusLabel.stringValue = "ПОРТАЛ ПОГЛОЩАЕТ — телепорт в Камар-Тадж!"
                statusLabel.textColor = NSColor(calibratedRed: 1.0, green: 0.46, blue: 0.12, alpha: 1.0)
            case "INVISIBLE":
                statusLabel.stringValue = "УШЁЛ В ПОРТАЛ — нарисуй круг в воздухе или жми V, чтобы вернуться"
                statusLabel.textColor = NSColor(calibratedRed: 0.82, green: 0.68, blue: 1.0, alpha: 1.0)
            default:
                statusLabel.stringValue = "ПОРТАЛ ОТКРЫВАЕТСЯ — возвращение в комнату..."
                statusLabel.textColor = NSColor(calibratedRed: 1.0, green: 0.62, blue: 0.22, alpha: 1.0)
            }
        } else if mode == "thor" {
            switch state {
            case "READY":
                statusLabel.stringValue = "БОГ ГРОМА: Подними обе ладони для 3D-молнии! Хлопни руками (или V) — Гроза"
                statusLabel.textColor = NSColor(calibratedRed: 0.48, green: 0.86, blue: 1.0, alpha: 1.0)
            case "STORM_ACTIVE":
                statusLabel.stringValue = "РЕЖИМ БОГА ГРОМА! Держи молнию между ладоней | Хлопок / V — Биврёст!"
                statusLabel.textColor = NSColor(calibratedRed: 0.35, green: 0.92, blue: 1.0, alpha: 1.0)
            case "DISAPPEARING":
                statusLabel.stringValue = "БИВРЁСТ — радужный луч забирает тебя в Асгард!"
                statusLabel.textColor = NSColor(calibratedRed: 0.65, green: 0.88, blue: 1.0, alpha: 1.0)
            case "INVISIBLE":
                statusLabel.stringValue = "УЛЕТЕЛ ЧЕРЕЗ БИВРЁСТ — хлопни руками или жми V, чтобы ударить обратно"
                statusLabel.textColor = NSColor(calibratedRed: 0.78, green: 0.68, blue: 1.0, alpha: 1.0)
            default:
                statusLabel.stringValue = "БИВРЁСТ — приземление в комнату!"
                statusLabel.textColor = NSColor(calibratedRed: 0.45, green: 0.92, blue: 1.0, alpha: 1.0)
            }
        } else if mode == "sukuna" {
            switch state {
            case "READY":
                statusLabel.stringValue = "СУКУНА: Резкий взмах рукой — Рассечение! Сложи ладони (или V) — Злобное Святилище"
                statusLabel.textColor = NSColor(calibratedRed: 1.0, green: 0.44, blue: 0.48, alpha: 1.0)
            case "SHRINE_OPEN":
                statusLabel.stringValue = "ЗЛОБНОЕ СВЯТИЛИЩЕ! Взмах рукой — живой разрез | Ладони / V — рассечь и исчезнуть"
                statusLabel.textColor = NSColor(calibratedRed: 1.0, green: 0.32, blue: 0.38, alpha: 1.0)
            case "DISAPPEARING":
                statusLabel.stringValue = "CLEAVE / DISMANTLE — пространство рассекается на полосы!"
                statusLabel.textColor = NSColor(calibratedRed: 1.0, green: 0.24, blue: 0.28, alpha: 1.0)
            case "INVISIBLE":
                statusLabel.stringValue = "РАССЕЧЁН — сложи ладони или жми V, чтобы собраться обратно"
                statusLabel.textColor = NSColor(calibratedRed: 0.88, green: 0.56, blue: 0.86, alpha: 1.0)
            default:
                statusLabel.stringValue = "СУКУНА — обратная сборка из разрезов..."
                statusLabel.textColor = NSColor(calibratedRed: 1.0, green: 0.36, blue: 0.40, alpha: 1.0)
            }
        } else {
            switch state {
            case "READY":
                statusLabel.stringValue = "ИТАЧИ: Сложи печать руками (или V / Пробел) — разлететься в 3D-воронов"
                statusLabel.textColor = NSColor(calibratedRed: 0.50, green: 0.96, blue: 0.58, alpha: 1.0)
            case "ACTIVATING", "DISAPPEARING":
                statusLabel.stringValue = "КАРАСУ БУНШИН — разлетаемся в 3D-стаю воронов!"
                statusLabel.textColor = NSColor(calibratedRed: 1.0, green: 0.35, blue: 0.30, alpha: 1.0)
            case "INVISIBLE":
                statusLabel.stringValue = "НЕВИДИМ — сложи печать Итачи или жми V, чтобы вернуться"
                statusLabel.textColor = NSColor(calibratedRed: 0.78, green: 0.62, blue: 1.0, alpha: 1.0)
            default:
                statusLabel.stringValue = "ЦУКУЁМИ — возвращение в кадр..."
                statusLabel.textColor = NSColor(calibratedRed: 1.0, green: 0.35, blue: 0.35, alpha: 1.0)
            }
        }

        fpsLabel.stringValue = String(format: "FPS: %.1f  |  %@", fps, vcamOn ? "● \(vcam)" : "VCam OFF")
        fpsLabel.textColor = vcamOn
            ? NSColor(calibratedRed: 0.45, green: 0.94, blue: 0.56, alpha: 1.0)
            : NSColor(calibratedRed: 0.70, green: 0.72, blue: 0.78, alpha: 1.0)

        if let sb = statusItem.button {
            let icon: String
            switch mode {
            case "thanos":  icon = "✨"
            case "strange": icon = "🔥"
            case "thor":    icon = "⚡"
            case "sukuna":  icon = "⚔️"
            default:        icon = "🦅"
            }
            sb.title = vcamOn ? (state == "INVISIBLE" ? "\(icon) Vanish · Скрыт" : "\(icon) Vanish · LIVE") : "○ Vanish"
        }

        chargeWidthConstraint.constant = chargeTrack.bounds.width * CGFloat(max(0.0, min(1.0, sealProg)))

        if !toast.isEmpty {
            toastLabel.stringValue = toast
            toastBox.isHidden = false
        } else {
            toastBox.isHidden = true
        }

        let darkBg = NSColor(calibratedRed: 0.13, green: 0.13, blue: 0.16, alpha: 1.0)
        let darkBr = NSColor(calibratedRed: 0.28, green: 0.29, blue: 0.34, alpha: 1.0)

        // Row 1: 5-Mode Cinema Effect Switcher Pills!
        btnModeItachi.setStyle(
            title: "🦅 Итачи",
            bg: mode == "itachi" ? NSColor(calibratedRed: 0.52, green: 0.10, blue: 0.14, alpha: 1.0) : darkBg,
            border: mode == "itachi" ? NSColor(calibratedRed: 1.0, green: 0.32, blue: 0.32, alpha: 1.0) : darkBr,
            tag: mode == "itachi" ? "on" : "off"
        )
        btnModeThanos.setStyle(
            title: "✨ Танос (Пепел)",
            bg: mode == "thanos" ? NSColor(calibratedRed: 0.54, green: 0.36, blue: 0.08, alpha: 1.0) : darkBg,
            border: mode == "thanos" ? NSColor(calibratedRed: 1.0, green: 0.78, blue: 0.28, alpha: 1.0) : darkBr,
            tag: mode == "thanos" ? "on" : "off"
        )
        btnModeStrange.setStyle(
            title: "🔥 Портал Стрэнджа",
            bg: mode == "strange" ? NSColor(calibratedRed: 0.64, green: 0.24, blue: 0.05, alpha: 1.0) : darkBg,
            border: mode == "strange" ? NSColor(calibratedRed: 1.0, green: 0.56, blue: 0.16, alpha: 1.0) : darkBr,
            tag: mode == "strange" ? "on" : "off"
        )
        btnModeThor.setStyle(
            title: "⚡ Бог Грома",
            bg: mode == "thor" ? NSColor(calibratedRed: 0.08, green: 0.36, blue: 0.58, alpha: 1.0) : darkBg,
            border: mode == "thor" ? NSColor(calibratedRed: 0.34, green: 0.86, blue: 1.0, alpha: 1.0) : darkBr,
            tag: mode == "thor" ? "on" : "off"
        )
        btnModeSukuna.setStyle(
            title: "⚔️ Сукуна",
            bg: mode == "sukuna" ? NSColor(calibratedRed: 0.54, green: 0.06, blue: 0.16, alpha: 1.0) : darkBg,
            border: mode == "sukuna" ? NSColor(calibratedRed: 1.0, green: 0.22, blue: 0.34, alpha: 1.0) : darkBr,
            tag: mode == "sukuna" ? "on" : "off"
        )

        // Row 2: Dynamic Action Button + Utility Controls!
        let vTitle: String
        let vBg: NSColor
        let vBr: NSColor
        let vTag: String
        if state == "INVISIBLE" {
            vTitle = "V · Вернуться"
            vBg = NSColor(calibratedRed: 0.46, green: 0.20, blue: 0.68, alpha: 1.0)
            vBr = NSColor(calibratedRed: 0.78, green: 0.50, blue: 1.0, alpha: 1.0)
            vTag = "ret"
        } else if mode == "strange" && state == "PORTAL_OPEN" {
            vTitle = "V · В портал!"
            vBg = NSColor(calibratedRed: 0.78, green: 0.30, blue: 0.06, alpha: 1.0)
            vBr = NSColor(calibratedRed: 1.0, green: 0.64, blue: 0.20, alpha: 1.0)
            vTag = "step_in"
        } else if mode == "strange" {
            vTitle = "V · Портал"
            vBg = NSColor(calibratedRed: 0.72, green: 0.28, blue: 0.06, alpha: 1.0)
            vBr = NSColor(calibratedRed: 1.0, green: 0.58, blue: 0.18, alpha: 1.0)
            vTag = "open_p"
        } else if mode == "thor" && state == "STORM_ACTIVE" {
            vTitle = "V · Биврёст!"
            vBg = NSColor(calibratedRed: 0.14, green: 0.46, blue: 0.76, alpha: 1.0)
            vBr = NSColor(calibratedRed: 0.46, green: 0.90, blue: 1.0, alpha: 1.0)
            vTag = "bifrost"
        } else if mode == "thor" {
            vTitle = "V · Гроза!"
            vBg = NSColor(calibratedRed: 0.10, green: 0.40, blue: 0.66, alpha: 1.0)
            vBr = NSColor(calibratedRed: 0.36, green: 0.86, blue: 1.0, alpha: 1.0)
            vTag = "storm"
        } else if mode == "sukuna" && state == "SHRINE_OPEN" {
            vTitle = "V · Рассечь!"
            vBg = NSColor(calibratedRed: 0.70, green: 0.08, blue: 0.18, alpha: 1.0)
            vBr = NSColor(calibratedRed: 1.0, green: 0.28, blue: 0.36, alpha: 1.0)
            vTag = "cleave"
        } else if mode == "sukuna" {
            vTitle = "V · Святилище"
            vBg = NSColor(calibratedRed: 0.58, green: 0.08, blue: 0.18, alpha: 1.0)
            vBr = NSColor(calibratedRed: 1.0, green: 0.26, blue: 0.36, alpha: 1.0)
            vTag = "shrine"
        } else if mode == "thanos" {
            vTitle = "V · Щелчок!"
            vBg = NSColor(calibratedRed: 0.64, green: 0.42, blue: 0.08, alpha: 1.0)
            vBr = NSColor(calibratedRed: 1.0, green: 0.80, blue: 0.30, alpha: 1.0)
            vTag = "snap"
        } else {
            vTitle = "V · Исчезнуть"
            vBg = NSColor(calibratedRed: 0.72, green: 0.14, blue: 0.16, alpha: 1.0)
            vBr = NSColor(calibratedRed: 1.0, green: 0.35, blue: 0.32, alpha: 1.0)
            vTag = "itachi"
        }
        btnVanish.setStyle(title: vTitle, bg: vBg, border: vBr, tag: vTag)

        if state == "CALIBRATING" {
            btnRoom.setStyle(title: String(format: "Скан %.0fс...", ceil(calibLeft)), bg: NSColor(calibratedRed: 0.62, green: 0.40, blue: 0.08, alpha: 1.0), border: NSColor(calibratedRed: 1.0, green: 0.76, blue: 0.25, alpha: 1.0), tag: "cal")
        } else {
            btnRoom.setStyle(title: "R · Комната 4с", bg: darkBg, border: darkBr, tag: "idle")
        }

        btnEyes.setStyle(
            title: testEyes ? "S · Глаза ВКЛ" : "S · Глаза",
            bg: testEyes ? NSColor(calibratedRed: 0.65, green: 0.14, blue: 0.18, alpha: 1.0) : darkBg,
            border: testEyes ? NSColor(calibratedRed: 1.0, green: 0.34, blue: 0.34, alpha: 1.0) : darkBr,
            tag: testEyes ? "on" : "off"
        )
        btnStyle.setStyle(title: mangekyo ? "E · Мангекё" : "E · 3-Томоэ", bg: darkBg, border: darkBr, tag: mangekyo ? "mk" : "3t")
        btnQuality.setStyle(title: "Q · \(quality)", bg: darkBg, border: darkBr, tag: quality)
        btnCam.setStyle(title: "C · Камера", bg: darkBg, border: darkBr, tag: "cam")
        btnVCam.setStyle(
            title: vcamOn ? "O · VCam LIVE" : "O · VCam OFF",
            bg: vcamOn ? NSColor(calibratedRed: 0.12, green: 0.46, blue: 0.22, alpha: 1.0) : darkBg,
            border: vcamOn ? NSColor(calibratedRed: 0.34, green: 0.90, blue: 0.48, alpha: 1.0) : darkBr,
            tag: vcamOn ? "live" : "off"
        )
        btnSfx.setStyle(title: sfx ? "M · Звук ВКЛ" : "M · Без звука", bg: darkBg, border: darkBr, tag: sfx ? "on" : "off")
    }

    func applicationWillTerminate(_ notification: Notification) {
        if let km = keyMonitor { NSEvent.removeMonitor(km) }
        if let c = child, c.isRunning { c.terminate() }
    }
}

let app = NSApplication.shared
app.setActivationPolicy(.regular)
let delegate = AppDelegate()
app.delegate = delegate
app.run()
