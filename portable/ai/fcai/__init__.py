"""FilmCraft AI engine: local open-source AI tools for FilmCraft Portable.

The editor (FilmCraft) talks to this engine over HTTP on 127.0.0.1 through the portable
launcher. Work is handed over as files: the editor writes the frames and audio a tool needs
into a job folder and the engine writes its results (PNG sequences, WAV files, JSON) back.
"""

__version__ = "1.0.0"
