"""Record docs/demo.gif: a real shell session running the demo agent.

The script types commands into a real ``bash`` running in a pseudo-terminal,
captures everything the terminal prints with its timing, replays that through a
terminal emulator and renders the screen to an animated GIF. Only the typing is
scripted; every byte of output comes from the commands themselves.

Requirements (not part of anycore's dev dependencies; macOS or Linux):
    pip install "anycore[server]" pyte pillow

Run from the repository root, with port 8080 free:
    python docs/demo/record.py
"""

from __future__ import annotations

import fcntl
import os
import pty
import select
import signal
import struct
import sys
import termios
import time
from pathlib import Path

import pyte
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).parent
OUTPUT = HERE.parent / "demo.gif"

COLUMNS, ROWS = 86, 36
FRAME_SECONDS = 0.08
KEY_SECONDS = 0.035

CURL = 'curl -N localhost:8080/invocations -d \'{"prompt": "What should I wear in Seoul?"}\''
# (text to type, seconds to wait after pressing Return)
SCRIPT = [
    ("cat agent.py", 6.0),
    ("clear", 0.6),
    ("anycore serve agent:app &", 2.5),
    ("", 0.8),  # Return, for a fresh prompt below the server's startup log
    (CURL, 7.0),
]

FONT_SIZE, LINE_HEIGHT, PADDING, TITLE_BAR = 14, 19, 18, 34
BACKGROUND, WINDOW, FOREGROUND = "#010409", "#0d1117", "#e6edf3"
COLORS = {
    "default": FOREGROUND,
    "black": "#484f58",
    "red": "#ff7b72",
    "green": "#3fb950",
    "brown": "#d29922",
    "blue": "#58a6ff",
    "magenta": "#bc8cff",
    "cyan": "#39c5cf",
    "white": "#b1bac4",
}
FONT_PATHS = [
    ("/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/Menlo.ttc"),
    (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    ),
]


def record() -> list[tuple[float, bytes]]:
    """Run the script in a real shell and return the timed terminal output."""
    env = {
        **os.environ,
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
        "PS1": "$ ",
        "TERM": "xterm",
        "BASH_SILENCE_DEPRECATION_WARNING": "1",
        "PYTHONUNBUFFERED": "1",
    }
    pid, fd = pty.fork()
    if pid == 0:
        os.chdir(HERE)
        os.execvpe("bash", ["bash", "--norc", "--noprofile", "-i"], env)
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", ROWS, COLUMNS, 0, 0))

    events: list[tuple[float, bytes]] = []
    start = time.monotonic()

    def pump(seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while (remaining := deadline - time.monotonic()) > 0:
            if select.select([fd], [], [], remaining)[0]:
                events.append((time.monotonic() - start, os.read(fd, 65536)))

    try:
        pump(0.8)
        for command, wait in SCRIPT:
            for key in command:
                os.write(fd, key.encode())
                pump(KEY_SECONDS)
            pump(0.4)
            os.write(fd, b"\r")
            pump(wait)
    finally:
        os.killpg(os.getpgid(pid), signal.SIGHUP)  # also stops the background server
        os.close(fd)
        os.waitpid(pid, 0)
    return events


def load_fonts() -> tuple[ImageFont.FreeTypeFont, ImageFont.FreeTypeFont]:
    for regular, bold in FONT_PATHS:
        if Path(regular).exists():
            bold_index = 1 if regular == bold else 0
            return (
                ImageFont.truetype(regular, FONT_SIZE),
                ImageFont.truetype(bold, FONT_SIZE, index=bold_index),
            )
    raise SystemExit("No monospace font found; add one to FONT_PATHS.")


def render(screen: pyte.Screen, fonts: tuple[ImageFont.FreeTypeFont, ...]) -> Image.Image:
    """Draw the emulated screen inside a simple window frame."""
    regular, bold = fonts
    cell = regular.getlength("M")
    width = round(COLUMNS * cell) + 2 * PADDING
    height = ROWS * LINE_HEIGHT + 2 * PADDING + TITLE_BAR
    image = Image.new("RGB", (width + 16, height + 16), BACKGROUND)
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((8, 8, width + 8, height + 8), radius=10, fill=WINDOW, outline="#30363d")
    for index, color in enumerate(("#ff5f57", "#febc2e", "#28c840")):
        x = 8 + 16 + index * 20
        draw.ellipse((x, 8 + 11, x + 12, 8 + 23), fill=color)

    left, top = 8 + PADDING, 8 + TITLE_BAR + PADDING
    for row in range(ROWS):
        for column in range(COLUMNS):
            char = screen.buffer[row][column]
            if char.data.strip():
                draw.text(
                    (left + column * cell, top + row * LINE_HEIGHT),
                    char.data,
                    font=bold if char.bold else regular,
                    fill=COLORS.get(char.fg, FOREGROUND),
                )
    cursor_x = left + screen.cursor.x * cell
    cursor_y = top + screen.cursor.y * LINE_HEIGHT
    draw.rectangle((cursor_x, cursor_y, cursor_x + cell - 1, cursor_y + LINE_HEIGHT - 3), "#8b949e")
    return image


def main() -> None:
    events = record()
    fonts = load_fonts()
    screen = pyte.Screen(COLUMNS, ROWS)
    stream = pyte.ByteStream(screen)

    frames: list[Image.Image] = []
    durations: list[int] = []
    previous: list[str] | None = None
    clock, pending = 0.0, list(events)
    end = events[-1][0] + 4.0
    while clock <= end:
        while pending and pending[0][0] <= clock:
            stream.feed(pending.pop(0)[1])
        state = [*screen.display, f"{screen.cursor.x},{screen.cursor.y}"]
        if state == previous:
            durations[-1] += round(FRAME_SECONDS * 1000)
        else:
            frames.append(render(screen, fonts))
            durations.append(round(FRAME_SECONDS * 1000))
            previous = state
        clock += FRAME_SECONDS

    # One shared palette keeps the file small and the colors stable between frames.
    palette = frames[-1].quantize(colors=128, dither=Image.Dither.NONE)
    indexed = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    indexed[0].save(
        OUTPUT,
        save_all=True,
        append_images=indexed[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    seconds, size = sum(durations) / 1000, OUTPUT.stat().st_size // 1024
    print(f"Wrote {OUTPUT} ({len(frames)} frames, {seconds:.0f} s, {size} KB)")


if __name__ == "__main__":
    main()
