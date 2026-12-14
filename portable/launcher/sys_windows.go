//go:build windows

package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"syscall"
	"unsafe"
)

const createNoWindow = 0x08000000

// hideWindow keeps helper processes (the engine, uv) from opening console windows.
func hideWindow(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{HideWindow: true, CreationFlags: createNoWindow}
}

func fatal(title, msg string) {
	if consoleBuild {
		println(title + ": " + msg)
	}
	user32 := syscall.NewLazyDLL("user32.dll")
	box := user32.NewProc("MessageBoxW")
	t, _ := syscall.UTF16PtrFromString(title)
	m, _ := syscall.UTF16PtrFromString(msg)
	_, _, _ = box.Call(0, uintptr(unsafe.Pointer(m)), uintptr(unsafe.Pointer(t)), 0x10) // MB_ICONERROR
}

func browsers() []string {
	var out []string
	for _, env := range []string{"ProgramFiles(x86)", "ProgramFiles", "LocalAppData"} {
		base := os.Getenv(env)
		if base == "" {
			continue
		}
		out = append(out,
			filepath.Join(base, "Microsoft", "Edge", "Application", "msedge.exe"),
			filepath.Join(base, "Google", "Chrome", "Application", "chrome.exe"),
		)
	}
	return out
}

// openAppWindow opens the page in its own Edge (or Chrome) app window with a profile kept in
// the portable folder; with neither, in the default browser.
func openAppWindow(u, profile string) error {
	for _, b := range browsers() {
		if fileExists(b) {
			cmd := exec.Command(b, "--app="+u, "--user-data-dir="+profile, "--no-first-run", "--no-default-browser-check", "--window-size=820,860")
			return cmd.Start()
		}
	}
	return exec.Command("rundll32", "url.dll,FileProtocolHandler", u).Start()
}

func openFolder(dir string) error {
	return exec.Command("explorer", dir).Start()
}
