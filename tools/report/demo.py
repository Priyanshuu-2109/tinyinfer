"""Record `tinyinfer chat` as docs/figures/demo.gif, at the speed it really ran.

Every chunk of output is stored with its arrival time, and the frames are then drawn from that
recording. The tok/s line is the one the program prints.
"""

import os
import subprocess
import time

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from common import ROOT, SAFETENSORS_DIR, TINYINFER  # noqa: E402

MODEL = ROOT / "models/q4.tinf"
QUESTIONS = [
    "Explain in three sentences why the sky is blue.",
    "Now say it to a five-year-old.",
]
COLUMNS, ROWS, SIZE = 84, 22, 20
BACKGROUND, TEXT, DIM, PROMPT = "#14161a", "#e6e6e6", "#8a919c", "#5aa9ff"
TYPING_S, FRAME_S, HOLD_S = 0.035, 0.05, 1.5


def record():
    """Returns [(question, [(seconds, text), ...]), ...]."""
    if not MODEL.exists():
        subprocess.run(
            [TINYINFER, "quantize", "--model", SAFETENSORS_DIR, "--format", "q4", "--output", MODEL],
            check=True,
        )
    process = subprocess.Popen(
        [TINYINFER, "chat", "--model", MODEL, "--temperature", "0"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )  # fmt: skip

    def read_until_prompt():
        start, chunks, seen = time.perf_counter(), [], b""
        while not seen.endswith(b"\n> "):
            data = os.read(process.stdout.fileno(), 4096)
            if not data:
                raise RuntimeError("chat ended early: " + seen.decode(errors="replace"))
            seen += data
            chunks.append((time.perf_counter() - start, data))
        return chunks

    read_until_prompt()
    turns = []
    for question in QUESTIONS:
        process.stdin.write(question.encode() + b"\n")
        process.stdin.flush()
        turns.append((question, read_until_prompt()))
    process.stdin.close()
    process.wait()
    return turns


def wrap(text):
    lines = []
    for paragraph in text.split("\n"):
        line = ""
        for word in paragraph.split(" "):
            if line and len(line) + 1 + len(word) > COLUMNS:
                lines.append(line)
                line = word
            else:
                line = f"{line} {word}" if line else word
        lines.append(line)
    return lines


def draw(text, font):
    width, height = font.getlength("M"), int(SIZE * 1.45)
    image = Image.new("RGB", (int(width * COLUMNS) + 40, height * ROWS + 32), BACKGROUND)
    canvas = ImageDraw.Draw(image)
    for row, line in enumerate(wrap(text)[-ROWS:]):
        color = PROMPT if line.startswith(("> ", "$ ")) else DIM if line.startswith("[") else TEXT
        canvas.text((20, 16 + row * height), line, font=font, fill=color)
    return image


def main():
    turns = record()
    font = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", SIZE)
    screen, frames = "$ tinyinfer chat --model models/q4.tinf\n> ", []

    def show(text, seconds):
        frames.append((draw(text, font), int(seconds * 1000)))

    show(screen, 0.6)
    for question, chunks in turns:
        for end in range(2, len(question) + 1, 2):
            show(screen + question[:end] + "_", 2 * TYPING_S)
        screen += question + "\n"
        output, now = b"", 0.0
        while now < chunks[-1][0]:
            now += FRAME_S
            output = b"".join(data for when, data in chunks if when <= now)
            show(screen + output.decode(errors="ignore"), FRAME_S)
        screen += b"".join(data for _, data in chunks).decode()
        show(screen, HOLD_S)

    # A fixed small palette keeps the text sharp and the file small.
    images = [frame.quantize(16) for frame, _ in frames]
    target = ROOT / "docs/figures/demo.gif"
    images[0].save(target, save_all=True, append_images=images[1:], loop=0, duration=[ms for _, ms in frames])
    print(f"wrote {target.relative_to(ROOT)} ({target.stat().st_size / 1024:.0f} KB)")
    print(screen)


if __name__ == "__main__":
    main()
