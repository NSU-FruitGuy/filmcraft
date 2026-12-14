//go:build !console

package main

// consoleBuild is true in the console build (system\bin\FilmCraft-console.exe, used by
// FilmCraft.bat), which also prints its log to the console window.
const consoleBuild = false
