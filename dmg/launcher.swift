// YTS launcher — a tiny AppKit app that owns the lifecycle of the bundled
// "yts-server" (a PyInstaller-frozen Flask app).
//
// Behaviour:
//   * On launch: clear any stale instance on our port, start the server, wait
//     for it to answer, then open the web UI in the default browser.
//   * A small status window shows progress and offers Open / Quit.
//   * Quitting (Cmd+Q, Quit menu, or closing the window) sends SIGTERM to the
//     server PID. The server's own handler + MANAGER.shutdown() stop its
//     llama-server / Whisper children, so all ports are freed.
import AppKit

let APP_NAME = "YTS"
let SERVER_NAME = "yts-server"

func appContents() -> String {
    return Bundle.main.bundlePath + "/Contents"
}

func dataDir() -> String {
    let urls = FileManager.default.urls(for: .applicationSupportDirectory,
                                        in: .userDomainMask)
    let base = urls.first?.path ?? NSHomeDirectory()
    return base + "/Yts"
}

func serverPath() -> String {
    let c = appContents()
    let macos = c + "/MacOS/" + SERVER_NAME
    if FileManager.default.fileExists(atPath: macos) { return macos }
    return c + "/bin/" + SERVER_NAME
}

class AppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate {
    var window: NSWindow?
    var statusLabel: NSTextField?
    var serverProc: Process?
    var serverPid: Int32 = 0
    var serverPort: Int = 8444
    var openedBrowser = false

    var serverURL: String { return "http://127.0.0.1:\(serverPort)" }

    func buildEnv() -> [String: String] {
        var env = ProcessInfo.processInfo.environment
        let binDir = appContents() + "/bin"
        env["YTS_DATA_DIR"] = dataDir()
        // Bundled binaries first on PATH so which()/subprocess find them.
        env["PATH"] = binDir + ":" + (env["PATH"] ?? "/usr/bin:/bin")

        // --- Shipped baseline (the 16 GB / Qwen-3B reliability tier). ---
        env["FLASK_HOST"] = "127.0.0.1"
        env["FLASK_DEBUG"] = "false"
        env["TRUST_PROXY"] = "false"
        // Respect an override (used for testing); otherwise ship on 8444.
        env["FLASK_PORT"] = env["FLASK_PORT"] ?? "8444"
        env["MAX_VIDEO_MINUTES"] = "180"
        env["MAX_CONCURRENT_JOBS"] = "1"
        env["MAX_JOBS_PER_CLIENT"] = "2"
        env["JOB_WAIT_TIMEOUT"] = "1800"
        env["MODEL_PRESET"] = "auto"

        // Local, self-contained: no remote services.
        env["LOCAL_WHISPER"] = "true"
        env["LOCAL_LLM"] = "true"
        env["AUTO_DOWNLOAD_MODELS"] = "true"

        env["LLM_BACKEND"] = "llama.cpp"
        env["LLM_BIN"] = "llama-server"
        env["LLM_HOST"] = "127.0.0.1"
        env["LLM_PORT"] = "8080"
        env["LLM_MODEL"] = "qwen2.5-3b-instruct-q3_k_m.gguf"
        env["LLM_MODEL_PATH"] = "./models/qwen2.5-3b-instruct-q3_k_m.gguf"
        env["LLM_MODEL_URL"] = "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q3_k_m.gguf"
        env["LLM_CTX_SIZE"] = "16384"
        env["LLM_THREADS"] = "4"
        env["LLM_GPU_LAYERS"] = "99"
        env["LLM_TEMPERATURE"] = "0.2"
        env["LLM_CHAT_TEMPERATURE"] = "0.4"
        env["LLM_MAX_OUTPUT_TOKENS"] = "1024"     // compact "Summary" — intentionally small
        env["LLM_DEEP_MAX_TOKENS"] = "8192"       // the *detailed* summary is the big one
        env["LLM_REPETITION_PENALTY"] = "1.1"     // anti-repetition stack for small models
        env["LLM_FREQUENCY_PENALTY"] = "0.2"
        env["LLM_PRESENCE_PENALTY"] = "0.0"

        env["SUMMARIZE_MAX_TRANSCRIPT_CHARS"] = "12000"
        env["SUMMARIZE_CHUNK_CHARS"] = "8000"
        env["SUMMARIZE_CHUNK_OVERLAP"] = "600"
        env["SUMMARIZE_CHUNK_MAX_TOKENS"] = "512"
        env["SUMMARIZE_DEEP_CHUNK_MAX_TOKENS"] = "1024"

        env["WHISPER_BIN"] = "whisper-cli"
        env["WHISPER_MODE"] = "cli"
        env["WHISPER_THREADS"] = "4"
        env["WHISPER_MODEL_PATH"] = "./models/ggml-base.bin"
        env["WHISPER_MODEL_URL"] = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin"

        env["SEARCH_ENABLED"] = "true"

        serverPort = Int(env["FLASK_PORT"] ?? "8444") ?? 8444
        return env
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        makeWindow()
        cleanupStale()
        DispatchQueue.global().async {
            self.startServer()
            self.waitForPort()
            DispatchQueue.main.async { self.statusLabel?.stringValue = "Running → \(self.serverURL)" }
        }
    }

    func makeWindow() {
        let frame = NSMakeRect(0, 0, 440, 180)
        let win = NSWindow(contentRect: frame,
                           styleMask: [.titled, .closable],
                           backing: .buffered, defer: false)
        win.title = APP_NAME
        win.isReleasedWhenClosed = false
        win.delegate = self   // to quit on close

        let content = NSView(frame: frame)
        let title = NSTextField(labelWithString: APP_NAME)
        title.font = NSFont.systemFont(ofSize: 20, weight: .semibold)
        title.frame = NSMakeRect(20, 128, 400, 28)
        content.addSubview(title)

        let status = NSTextField(labelWithString: "Starting local server…")
        status.frame = NSMakeRect(20, 90, 400, 22)
        content.addSubview(status)
        statusLabel = status

        let openBtn = NSButton(title: "Open in browser", target: self,
                               action: #selector(openBrowser))
        openBtn.frame = NSMakeRect(20, 30, 170, 36)
        content.addSubview(openBtn)

        let quitBtn = NSButton(title: "Quit", target: self, action: #selector(quitApp))
        quitBtn.frame = NSMakeRect(210, 30, 100, 36)
        content.addSubview(quitBtn)

        win.contentView = content
        win.center()
        win.makeKeyAndOrderFront(nil)
        window = win

        let menu = NSMenu()
        menu.addItem(NSMenuItem(title: "Quit \(APP_NAME)",
                                action: #selector(quitApp), keyEquivalent: "q"))
        NSApp.mainMenu = menu
    }

    func startServer() {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: serverPath())
        proc.arguments = []
        proc.environment = buildEnv()
        let log = dataDir() + "/server.log"
        try? FileManager.default.createDirectory(atPath: dataDir(),
                                                withIntermediateDirectories: true)
        FileManager.default.createFile(atPath: log, contents: nil)
        proc.standardOutput = FileHandle(forWritingAtPath: log)
        proc.standardError = proc.standardOutput
        proc.terminationHandler = { _ in
            DispatchQueue.main.async { self.statusLabel?.stringValue = "Server stopped." }
        }
        proc.launch()                       // raises an NSException on failure
        serverProc = proc
        serverPid = proc.processIdentifier
    }

    func waitForPort() {
        for _ in 0..<240 {                      // up to ~4 min of waiting
            if portOpen() { break }
            usleep(500_000)
        }
        DispatchQueue.main.async {
            if !self.openedBrowser { self.openBrowser() }
        }
    }

    func portOpen() -> Bool {
        let url = URL(string: serverURL)!
        let sem = DispatchSemaphore(value: 0)
        var ok = false
        let task = URLSession.shared.dataTask(with: URLRequest(url: url, timeoutInterval: 2)) {
            _, resp, err in
            ok = (resp as? HTTPURLResponse)?.statusCode == 200 && err == nil
            sem.signal()
        }
        task.resume()
        _ = sem.wait(timeout: .now() + 3)
        task.cancel()
        return ok
    }

    @objc func openBrowser() {
        openedBrowser = true
        NSWorkspace.shared.open(URL(string: serverURL)!,
                                configuration: NSWorkspace.OpenConfiguration(),
                                completionHandler: nil)
    }

    @objc func quitApp() {
        if serverPid != 0 { kill(serverPid, SIGTERM) }
        DispatchQueue.global().async {
            usleep(2_000_000)
            if self.serverPid != 0 { kill(self.serverPid, SIGKILL) }
        }
        NSApp.terminate(nil)
    }

    // Closing the window == quitting == stopping the server.
    func windowWillClose(_ notification: Notification) {
        quitApp()
    }

    func cleanupStale() {
        let task = Process()
        task.executableURL = URL(fileURLWithPath: "/bin/sh")
        task.arguments = ["-c", "lsof -tiTCP:\(serverPort) | xargs kill -TERM 2>/dev/null || true"]
        try? task.launch()
        task.waitUntilExit()
    }
}

@main class YTSApp: NSObject {
    static let delegate = AppDelegate()
    static func main() {
        // Instantiate NSApplication.shared FIRST; reading the NSApp macro before
        // it exists implicitly unwraps nil and traps.
        let app = NSApplication.shared
        app.delegate = delegate
        app.run()
    }
}
