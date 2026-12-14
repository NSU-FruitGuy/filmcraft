//go:build !windows

package main

import (
	"fmt"
	"os"
	"os/exec"
)

// Non-Windows builds exist for testing the launcher; the portable app ships for Windows.

func hideWindow(*exec.Cmd) {}

func fatal(title, msg string) { fmt.Fprintln(os.Stderr, title+": "+msg) }

func openAppWindow(u, _ string) error {
	if b := os.Getenv("FILMCRAFT_TEST_BROWSER"); b != "" {
		return exec.Command(b, u).Start()
	}
	return exec.Command("xdg-open", u).Start()
}

func openFolder(dir string) error { return exec.Command("xdg-open", dir).Start() }
