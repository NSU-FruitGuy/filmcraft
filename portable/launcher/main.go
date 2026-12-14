// FilmCraft AI Portable launcher.
//
// FilmCraft.exe (this program, built as a GUI program) starts FilmCraft from app\, and gives it
// the address of a small local server (127.0.0.1, random port, per-launch key) through
// FILMCRAFT_AI_URL / FILMCRAFT_AI_TOKEN. That server
//
//   - serves the AI Setup page (opened in an Edge or Chrome app window),
//   - installs the AI engine on request (uv → Python 3.12 → the locked packages, all inside the
//     portable folder),
//   - starts the engine (runtime\venv) the first time FilmCraft asks for an AI tool, and passes
//     /api/* requests through to it,
//   - stops the engine and exits when the last FilmCraft window closes.
//
// Nothing here needs a command line: double-click FilmCraft.exe (or FilmCraft.bat).
package main

import (
	"bytes"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"embed"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"
)

const version = "1.0.0"

//go:embed web/setup.html
var webFS embed.FS

type launcher struct {
	root, token string
	port        int
	log         *logger

	mu       sync.Mutex
	children map[int]*exec.Cmd
	engine   *engine
	inst     *installer
	lastOpen time.Time
	done     chan struct{}
}

// ------------------------------------------------------------------------------------- paths

func findRoot() (string, error) {
	exe, err := os.Executable()
	if err != nil {
		return "", err
	}
	if p, err := filepath.EvalSymlinks(exe); err == nil {
		exe = p
	}
	dir := filepath.Dir(exe)
	if env := os.Getenv("FILMCRAFT_PORTABLE_ROOT"); env != "" {
		dir = env
	}
	for _, c := range []string{dir, filepath.Join(dir, "..", "..")} {
		c = filepath.Clean(c)
		if fileExists(filepath.Join(c, "app", appExe())) {
			return c, nil
		}
	}
	return "", fmt.Errorf("FilmCraft is missing: %s was not found next to this launcher. Keep the folder together as it was unzipped", filepath.Join("app", appExe()))
}

func appExe() string {
	if runtime.GOOS == "windows" {
		return "filmcraft.exe"
	}
	return "filmcraft"
}

func (l *launcher) path(parts ...string) string {
	return filepath.Join(append([]string{l.root}, parts...)...)
}

func fileExists(p string) bool { st, err := os.Stat(p); return err == nil && !st.IsDir() }

func randomHex(n int) string {
	b := make([]byte, n)
	if _, err := rand.Read(b); err != nil {
		panic(err)
	}
	return hex.EncodeToString(b)
}

// ------------------------------------------------------------------------------------ logging

type logger struct {
	mu sync.Mutex
	f  *os.File
}

func newLogger(path string) *logger {
	_ = os.MkdirAll(filepath.Dir(path), 0o755)
	if st, err := os.Stat(path); err == nil && st.Size() > 4<<20 {
		_ = os.Rename(path, path+".old")
	}
	f, _ := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	return &logger{f: f}
}

func (lg *logger) printf(format string, a ...any) {
	line := time.Now().Format("2006-01-02 15:04:05 ") + fmt.Sprintf(format, a...) + "\n"
	lg.mu.Lock()
	defer lg.mu.Unlock()
	if lg.f != nil {
		_, _ = lg.f.WriteString(line)
	}
	if consoleBuild {
		fmt.Print(line)
	}
}

// ------------------------------------------------------------------------------------- state

type instanceFile struct {
	Port  int    `json:"port"`
	Token string `json:"token"`
	PID   int    `json:"pid"`
}

type settings struct {
	SetupPrompted bool `json:"setupPrompted"`
}

func (l *launcher) loadSettings() settings {
	var s settings
	b, err := os.ReadFile(l.path("system", "state", "settings.json"))
	if err == nil {
		_ = json.Unmarshal(b, &s)
	}
	return s
}

func (l *launcher) saveSettings(s settings) {
	b, _ := json.MarshalIndent(s, "", " ")
	_ = writeAtomic(l.path("system", "state", "settings.json"), b)
}

func writeAtomic(path string, b []byte) error {
	_ = os.MkdirAll(filepath.Dir(path), 0o755)
	tmp := path + ".part"
	if err := os.WriteFile(tmp, b, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// --------------------------------------------------------------------------------------- main

func main() {
	root, err := findRoot()
	if err != nil {
		fatal("FilmCraft AI Portable", err.Error())
		return
	}
	l := &launcher{root: root, children: map[int]*exec.Cmd{}, done: make(chan struct{})}
	l.log = newLogger(l.path("system", "logs", "launcher.log"))
	l.log.printf("FilmCraft AI Portable launcher %s in %s", version, root)

	// a second double-click opens another FilmCraft window through the running launcher
	if l.forwardToRunning(os.Args[1:]) {
		return
	}
	l.token = randomHex(24)
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		fatal("FilmCraft AI Portable", "Cannot open a local port for the AI tools: "+err.Error())
		return
	}
	l.port = ln.Addr().(*net.TCPAddr).Port
	l.engine = &engine{l: l}
	l.inst = &installer{l: l}
	inst, _ := json.Marshal(instanceFile{Port: l.port, Token: l.token, PID: os.Getpid()})
	_ = writeAtomic(l.path("system", "state", "launcher.json"), inst)
	srv := &http.Server{Handler: l, ReadHeaderTimeout: 10 * time.Second}
	go func() { _ = srv.Serve(ln) }()
	l.log.printf("listening on 127.0.0.1:%d", l.port)

	if err := l.spawn(os.Args[1:]); err != nil {
		fatal("FilmCraft AI Portable", "FilmCraft could not start: "+err.Error())
		return
	}
	if !l.inst.installed() && !l.loadSettings().SetupPrompted {
		go func() {
			time.Sleep(2 * time.Second)
			l.openSetup("welcome")
		}()
	}
	<-l.done
	l.engine.stop()
	_ = os.Remove(l.path("system", "state", "launcher.json"))
	l.log.printf("all FilmCraft windows closed; launcher exits")
}

func (l *launcher) forwardToRunning(args []string) bool {
	b, err := os.ReadFile(l.path("system", "state", "launcher.json"))
	if err != nil {
		return false
	}
	var f instanceFile
	if json.Unmarshal(b, &f) != nil || f.Port == 0 {
		return false
	}
	body, _ := json.Marshal(map[string]any{"args": args})
	req, _ := http.NewRequest("POST", fmt.Sprintf("http://127.0.0.1:%d/launcher/spawn", f.Port), bytes.NewReader(body))
	req.Header.Set("X-FCAI-Token", f.Token)
	c := &http.Client{Timeout: 5 * time.Second}
	resp, err := c.Do(req)
	if err != nil {
		return false
	}
	defer resp.Body.Close()
	if resp.StatusCode == 200 {
		l.log.printf("another launcher (pid %d) is running; asked it to open a FilmCraft window", f.PID)
		return true
	}
	return false
}

// spawn starts one FilmCraft window.
func (l *launcher) spawn(args []string) error {
	cmd := exec.Command(l.path("app", appExe()), args...)
	cmd.Dir = l.path("app")
	cmd.Env = append(os.Environ(),
		fmt.Sprintf("FILMCRAFT_AI_URL=http://127.0.0.1:%d", l.port),
		"FILMCRAFT_AI_TOKEN="+l.token,
	)
	if err := cmd.Start(); err != nil {
		return err
	}
	l.mu.Lock()
	l.children[cmd.Process.Pid] = cmd
	l.mu.Unlock()
	l.log.printf("FilmCraft started (pid %d)", cmd.Process.Pid)
	go func() {
		err := cmd.Wait()
		l.log.printf("FilmCraft (pid %d) exited: %v", cmd.Process.Pid, err)
		l.mu.Lock()
		delete(l.children, cmd.Process.Pid)
		left := len(l.children)
		l.mu.Unlock()
		if left == 0 {
			// an install in progress finishes first (it is cheap to resume, but a half-written
			// environment is not worth leaving behind)
			for l.inst.running() {
				time.Sleep(time.Second)
			}
			select {
			case <-l.done:
			default:
				close(l.done)
			}
		}
	}()
	return nil
}

// openSetup shows the AI Setup page in an app window (at most once every few seconds).
func (l *launcher) openSetup(reason string) {
	l.mu.Lock()
	if time.Since(l.lastOpen) < 5*time.Second {
		l.mu.Unlock()
		return
	}
	l.lastOpen = time.Now()
	l.mu.Unlock()
	u := fmt.Sprintf("http://127.0.0.1:%d/setup?k=%s&why=%s", l.port, l.token, url.QueryEscape(reason))
	if err := openAppWindow(u, l.path("system", "browser-profile")); err != nil {
		l.log.printf("could not open the setup window: %v", err)
	}
}

// ---------------------------------------------------------------------------------- server

func (l *launcher) authorised(r *http.Request) bool {
	k := r.Header.Get("X-FCAI-Token")
	if k == "" {
		k = r.URL.Query().Get("k")
	}
	return subtle.ConstantTimeCompare([]byte(k), []byte(l.token)) == 1
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	b, _ := json.Marshal(v)
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(code)
	_, _ = w.Write(b)
}

func (l *launcher) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	// only this computer, by this address (a web page that renames its host to 127.0.0.1 is refused)
	host := r.Host
	if host != fmt.Sprintf("127.0.0.1:%d", l.port) && host != fmt.Sprintf("localhost:%d", l.port) {
		http.Error(w, "forbidden", http.StatusForbidden)
		return
	}
	w.Header().Set("X-Frame-Options", "DENY")
	p := r.URL.Path
	if p == "/setup" {
		if !l.authorised(r) {
			http.Error(w, "This page opens from FilmCraft: AI ▸ AI Models & Setup…", http.StatusForbidden)
			return
		}
		b, _ := webFS.ReadFile("web/setup.html")
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.Header().Set("Cache-Control", "no-store")
		w.Header().Set("Content-Security-Policy", "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'")
		_, _ = w.Write(b)
		return
	}
	if !l.authorised(r) {
		writeJSON(w, 401, map[string]any{"error": "missing or wrong key"})
		return
	}
	switch {
	case p == "/launcher/ping":
		writeJSON(w, 200, map[string]any{"ok": true, "version": version})
	case p == "/launcher/status":
		writeJSON(w, 200, l.status())
	case p == "/launcher/install" && r.Method == "POST":
		l.inst.start()
		writeJSON(w, 200, l.inst.snapshot())
	case p == "/launcher/open-setup" && r.Method == "POST":
		go l.openSetup("menu")
		writeJSON(w, 200, map[string]any{"ok": true})
	case p == "/launcher/later" && r.Method == "POST":
		s := l.loadSettings()
		s.SetupPrompted = true
		l.saveSettings(s)
		writeJSON(w, 200, map[string]any{"ok": true})
	case p == "/launcher/spawn" && r.Method == "POST":
		var body struct {
			Args []string `json:"args"`
		}
		_ = json.NewDecoder(io.LimitReader(r.Body, 1<<20)).Decode(&body)
		if err := l.spawn(body.Args); err != nil {
			writeJSON(w, 500, map[string]any{"error": err.Error()})
			return
		}
		writeJSON(w, 200, map[string]any{"ok": true})
	case p == "/launcher/open-folder" && r.Method == "POST":
		what := r.URL.Query().Get("what")
		dir := map[string]string{"models": l.path("models"), "logs": l.path("system", "logs"), "media": l.path("app", "data", "ai-media")}[what]
		if dir == "" {
			writeJSON(w, 400, map[string]any{"error": "unknown folder"})
			return
		}
		_ = os.MkdirAll(dir, 0o755)
		_ = openFolder(dir)
		writeJSON(w, 200, map[string]any{"ok": true})
	case strings.HasPrefix(p, "/api/"):
		l.proxy(w, r)
	default:
		writeJSON(w, 404, map[string]any{"error": "not found"})
	}
}

func (l *launcher) status() map[string]any {
	st := map[string]any{
		"version":   version,
		"root":      l.root,
		"installed": l.inst.installed(),
		"install":   l.inst.snapshot(),
		"engine":    l.engine.state(),
		"platform":  runtime.GOOS + "/" + runtime.GOARCH,
	}
	if b, err := os.ReadFile(l.path("runtime", "installed.json")); err == nil {
		var v any
		if json.Unmarshal(b, &v) == nil {
			st["runtime"] = v
		}
	}
	st["updateNeeded"] = l.inst.installed() && !l.inst.current()
	return st
}

// proxy passes /api/* to the engine, starting it first when needed.
func (l *launcher) proxy(w http.ResponseWriter, r *http.Request) {
	if !l.inst.installed() {
		go l.openSetup("tool")
		writeJSON(w, 503, map[string]any{
			"error": "The AI tools are not installed yet. The AI Setup window is opening: choose Install (about 5 GB, once), then run the tool again.",
			"code":  "not_installed",
		})
		return
	}
	port, err := l.engine.ensure()
	if err != nil {
		writeJSON(w, 503, map[string]any{"error": "The AI engine did not start: " + err.Error() + " (see system\\logs\\engine.log)", "code": "engine_failed"})
		return
	}
	target, _ := url.Parse(fmt.Sprintf("http://127.0.0.1:%d", port))
	rp := httputil.NewSingleHostReverseProxy(target)
	rp.ErrorHandler = func(w http.ResponseWriter, _ *http.Request, err error) {
		writeJSON(w, 502, map[string]any{"error": "The AI engine stopped answering: " + err.Error(), "code": "engine_failed"})
	}
	r.Header.Set("X-FCAI-Token", l.token)
	r.Host = target.Host
	rp.ServeHTTP(w, r)
}

// ---------------------------------------------------------------------------------- engine

type engine struct {
	l    *launcher
	mu   sync.Mutex
	cmd  *exec.Cmd
	port int
	err  string
}

func (e *engine) state() map[string]any {
	e.mu.Lock()
	defer e.mu.Unlock()
	return map[string]any{"running": e.cmd != nil && e.port != 0, "port": e.port, "error": e.err}
}

func (e *engine) python() string {
	if runtime.GOOS == "windows" {
		return e.l.path("runtime", "venv", "Scripts", "python.exe")
	}
	return e.l.path("runtime", "venv", "bin", "python")
}

func (e *engine) ensure() (int, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.cmd != nil && e.port != 0 {
		return e.port, nil
	}
	ready := e.l.path("system", "state", "engine-ready.json")
	_ = os.Remove(ready)
	logf, _ := os.OpenFile(e.l.path("system", "logs", "engine.log"), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	cmd := exec.Command(e.python(), "-m", "fcai", "serve", "--port", "0", "--parent-pid", fmt.Sprint(os.Getpid()), "--ready-file", ready)
	cmd.Dir = e.l.path("ai")
	cmd.Env = append(cleanEnv(),
		"FCAI_TOKEN="+e.l.token,
		"FCAI_ROOT="+e.l.root,
		"PYTHONPATH="+e.l.path("ai"),
		"PYTHONNOUSERSITE=1",
		"PYTHONUTF8=1",
		"PYTHONUNBUFFERED=1",
	)
	cmd.Stdout, cmd.Stderr = logf, logf
	hideWindow(cmd)
	if err := cmd.Start(); err != nil {
		e.err = err.Error()
		return 0, err
	}
	e.l.log.printf("AI engine starting (pid %d)", cmd.Process.Pid)
	exited := make(chan error, 1)
	go func() {
		err := cmd.Wait()
		exited <- err
		e.mu.Lock()
		if e.cmd == cmd {
			e.cmd, e.port = nil, 0
		}
		e.mu.Unlock()
		e.l.log.printf("AI engine exited: %v", err)
		if logf != nil {
			_ = logf.Close()
		}
	}()
	deadline := time.Now().Add(180 * time.Second)
	for time.Now().Before(deadline) {
		select {
		case err := <-exited:
			e.err = fmt.Sprintf("it exited during start-up (%v)", err)
			return 0, errors.New(e.err)
		case <-time.After(250 * time.Millisecond):
		}
		b, err := os.ReadFile(ready)
		if err != nil {
			continue
		}
		var v struct {
			Port int `json:"port"`
		}
		if json.Unmarshal(b, &v) == nil && v.Port != 0 {
			e.cmd, e.port, e.err = cmd, v.Port, ""
			e.l.log.printf("AI engine ready on 127.0.0.1:%d", v.Port)
			return v.Port, nil
		}
	}
	_ = cmd.Process.Kill()
	e.err = "it did not get ready within 3 minutes"
	return 0, errors.New(e.err)
}

func (e *engine) stop() {
	e.mu.Lock()
	cmd, port := e.cmd, e.port
	e.mu.Unlock()
	if cmd == nil {
		return
	}
	req, _ := http.NewRequest("POST", fmt.Sprintf("http://127.0.0.1:%d/api/shutdown", port), strings.NewReader("{}"))
	req.Header.Set("X-FCAI-Token", e.l.token)
	c := &http.Client{Timeout: 3 * time.Second}
	if resp, err := c.Do(req); err == nil {
		resp.Body.Close()
	}
	for i := 0; i < 40; i++ {
		e.mu.Lock()
		gone := e.cmd == nil
		e.mu.Unlock()
		if gone {
			return
		}
		time.Sleep(100 * time.Millisecond)
	}
	_ = cmd.Process.Kill()
}

// cleanEnv is the environment without Python settings from the user's own installs, which
// would otherwise leak into the portable engine.
func cleanEnv() []string {
	var out []string
	for _, kv := range os.Environ() {
		k := strings.ToUpper(strings.SplitN(kv, "=", 2)[0])
		if k == "PYTHONHOME" || k == "PYTHONPATH" || k == "PYTHONSTARTUP" || k == "VIRTUAL_ENV" || k == "CONDA_PREFIX" || strings.HasPrefix(k, "UV_") {
			continue
		}
		out = append(out, kv)
	}
	return out
}

func fileSHA256(p string) string {
	b, err := os.ReadFile(p)
	if err != nil {
		return ""
	}
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:])
}
