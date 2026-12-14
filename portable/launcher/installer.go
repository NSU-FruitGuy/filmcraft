package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"
)

// The AI engine's Python environment, built by uv inside the portable folder:
//
//	runtime\python    Python 3.12 (uv-managed, from python-build-standalone)
//	runtime\venv      the engine's packages, exactly as locked in ai\requirements-windows-cu128.txt
//	runtime\uv-cache  downloads (safe to delete afterwards)
//
// The lock file is the one CI compiled and tested; installed.json records its SHA-256 so a
// newer portable build with a new lock re-syncs the environment.

const (
	pythonVersion = "3.12"
	torchIndex    = "https://download.pytorch.org/whl/cu128"
	expectedBytes = 9_000_000_000 // downloads plus unpacked packages, for the progress bar
)

type installer struct {
	l       *launcher
	mu      sync.Mutex
	state   string // idle | running | done | error
	step    string
	percent float64
	lines   []string
	err     string
	started time.Time
}

func (in *installer) lockFile() string {
	return in.l.path("ai", "requirements-windows-cu128.txt")
}

func (in *installer) uv() string {
	if runtime.GOOS == "windows" {
		return in.l.path("system", "bin", "uv.exe")
	}
	return in.l.path("system", "bin", "uv")
}

func (in *installer) installed() bool {
	return fileExists(in.l.path("runtime", "installed.json")) && fileExists(in.l.engine.python())
}

// current: the environment was built from the lock file this folder carries.
func (in *installer) current() bool {
	b, err := os.ReadFile(in.l.path("runtime", "installed.json"))
	if err != nil {
		return false
	}
	var v struct {
		Lock string `json:"lockSha256"`
	}
	_ = json.Unmarshal(b, &v)
	return v.Lock != "" && v.Lock == fileSHA256(in.lockFile())
}

func (in *installer) running() bool {
	in.mu.Lock()
	defer in.mu.Unlock()
	return in.state == "running"
}

func (in *installer) snapshot() map[string]any {
	in.mu.Lock()
	defer in.mu.Unlock()
	st := in.state
	if st == "" {
		st = "idle"
	}
	return map[string]any{"state": st, "step": in.step, "percent": in.percent, "lines": append([]string(nil), in.lines...), "error": in.err}
}

func (in *installer) set(step string, pct float64) {
	in.mu.Lock()
	in.step, in.percent = step, pct
	in.mu.Unlock()
	in.l.log.printf("install: %s (%.0f%%)", step, pct)
}

func (in *installer) line(s string) {
	s = strings.TrimSpace(s)
	if s == "" {
		return
	}
	in.mu.Lock()
	in.lines = append(in.lines, s)
	if len(in.lines) > 14 {
		in.lines = in.lines[len(in.lines)-14:]
	}
	in.mu.Unlock()
}

func (in *installer) start() {
	in.mu.Lock()
	if in.state == "running" {
		in.mu.Unlock()
		return
	}
	in.state, in.err, in.lines, in.percent, in.started = "running", "", nil, 0, time.Now()
	in.mu.Unlock()
	go func() {
		err := in.run()
		in.mu.Lock()
		if err != nil {
			in.state, in.err = "error", err.Error()
		} else {
			in.state, in.percent, in.step = "done", 100, "The AI tools are ready"
		}
		in.mu.Unlock()
		if err != nil {
			in.l.log.printf("install failed: %v", err)
		}
	}()
}

func (in *installer) env() []string {
	return append(cleanEnv(),
		"UV_CACHE_DIR="+in.l.path("runtime", "uv-cache"),
		"UV_PYTHON_INSTALL_DIR="+in.l.path("runtime", "python"),
		"UV_PYTHON_PREFERENCE=only-managed",
		"UV_NO_CONFIG=1",
		"UV_NATIVE_TLS=1", // the Windows certificate store, as the browser uses
		"UV_HTTP_TIMEOUT=300",
		"UV_CONCURRENT_DOWNLOADS=4",
		"NO_COLOR=1",
	)
}

// exec runs one step, streaming its output into the page; `grow` reports progress from the
// size of the download cache between lo and hi percent.
func (in *installer) exec(lo, hi float64, grow bool, name string, args ...string) error {
	cmd := exec.Command(name, args...)
	cmd.Dir = in.l.root
	cmd.Env = in.env()
	hideWindow(cmd)
	logf, _ := os.OpenFile(in.l.path("system", "logs", "install.log"), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if logf != nil {
		defer logf.Close()
		fmt.Fprintf(logf, "\n== %s %s\n", time.Now().Format(time.RFC3339), strings.Join(append([]string{filepath.Base(name)}, args...), " "))
	}
	pr, pw := io.Pipe()
	cmd.Stdout, cmd.Stderr = pw, pw
	if err := cmd.Start(); err != nil {
		return err
	}
	stop := make(chan struct{})
	if grow {
		base := dirBytes(in.l.path("runtime"))
		go func() {
			cache := in.l.path("runtime")
			for {
				select {
				case <-stop:
					return
				case <-time.After(time.Second):
				}
				n := dirBytes(cache) - base
				f := float64(n) / expectedBytes
				if f > 0.98 {
					f = 0.98
				}
				in.mu.Lock()
				in.percent = lo + (hi-lo)*f
				in.mu.Unlock()
			}
		}()
	}
	go func() {
		sc := bufio.NewScanner(pr)
		sc.Buffer(make([]byte, 64*1024), 1024*1024)
		for sc.Scan() {
			t := sc.Text()
			in.line(t)
			if logf != nil {
				fmt.Fprintln(logf, t)
			}
		}
	}()
	err := cmd.Wait()
	_ = pw.Close()
	close(stop)
	in.mu.Lock()
	in.percent = hi
	in.mu.Unlock()
	if err != nil {
		return fmt.Errorf("%s failed (%v); see system\\logs\\install.log", filepath.Base(name), err)
	}
	return nil
}

func (in *installer) run() error {
	if !fileExists(in.uv()) {
		return fmt.Errorf("system\\bin\\uv.exe is missing from the portable folder")
	}
	if !fileExists(in.lockFile()) {
		return fmt.Errorf("ai\\requirements-windows-cu128.txt is missing from the portable folder")
	}
	_ = os.MkdirAll(in.l.path("runtime"), 0o755)
	_ = os.Remove(in.l.path("runtime", "installed.json"))
	in.l.engine.stop() // an update replaces packages the engine may have loaded

	in.set("Getting Python "+pythonVersion, 2)
	if err := in.exec(2, 8, false, in.uv(), "python", "install", pythonVersion); err != nil {
		return err
	}
	venv := in.l.path("runtime", "venv")
	if !fileExists(in.l.engine.python()) {
		in.set("Creating the AI environment", 8)
		if err := in.exec(8, 10, false, in.uv(), "venv", venv, "--python", pythonVersion); err != nil {
			return err
		}
	}
	in.set("Downloading PyTorch (CUDA 12.8) and the AI libraries, about 5 GB", 10)
	if err := in.exec(10, 92, true, in.uv(), "pip", "sync",
		"--python", in.l.engine.python(),
		"--require-hashes",
		"--index-strategy", "unsafe-best-match",
		"--extra-index-url", torchIndex,
		in.lockFile()); err != nil {
		return err
	}
	in.set("Checking the graphics card", 93)
	out, err := in.selftest()
	if err != nil {
		return err
	}
	rec := map[string]any{"lockSha256": fileSHA256(in.lockFile()), "at": time.Now().Format(time.RFC3339), "selftest": out}
	b, _ := json.MarshalIndent(rec, "", " ")
	if err := writeAtomic(in.l.path("runtime", "installed.json"), b); err != nil {
		return err
	}
	s := in.l.loadSettings()
	s.SetupPrompted = true
	in.l.saveSettings(s)
	// the download cache is only needed to install; dropping it frees several GB
	in.set("Cleaning up downloads", 99)
	_ = os.RemoveAll(in.l.path("runtime", "uv-cache"))
	return nil
}

func (in *installer) selftest() (any, error) {
	cmd := exec.Command(in.l.engine.python(), "-m", "fcai", "selftest")
	cmd.Dir = in.l.path("ai")
	cmd.Env = append(cleanEnv(), "PYTHONPATH="+in.l.path("ai"), "FCAI_ROOT="+in.l.root, "PYTHONNOUSERSITE=1", "PYTHONUTF8=1")
	hideWindow(cmd)
	b, err := cmd.Output()
	var v any
	if jerr := json.Unmarshal(b, &v); jerr != nil {
		if err != nil {
			return nil, fmt.Errorf("the AI engine's self-test failed (%v): %s", err, strings.TrimSpace(string(b)))
		}
		return nil, fmt.Errorf("the AI engine's self-test gave no result")
	}
	in.line(strings.ReplaceAll(strings.TrimSpace(string(b)), "\n", " "))
	if err != nil {
		return v, fmt.Errorf("the AI engine's self-test reported missing parts: %s", strings.TrimSpace(string(b)))
	}
	return v, nil
}

func dirBytes(root string) int64 {
	var n int64
	_ = filepath.Walk(root, func(_ string, info os.FileInfo, err error) error {
		if err == nil && !info.IsDir() {
			n += info.Size()
		}
		return nil
	})
	return n
}
