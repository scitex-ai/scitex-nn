"""Draw the film's data panels and stream wave frames straight to FFmpeg."""

import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

CHANNELS = ("Po7", "Po3", "Poz", "Po4", "Po8", "O1", "Oz", "O2")
WIDTH, HEIGHT, FPS = 1884, 824, 25
DARK, CLOSED, OPEN = (20, 47, 73), (217, 115, 13), (93, 107, 130)


def resolve_font(path):
    if not shutil.which("ffmpeg"):
        raise SystemExit("Install FFmpeg with libx264 to generate waves.mp4.")
    if path is not None:
        if not path.is_file():
            raise SystemExit(f"Font file not found: {path}")
        return path
    if shutil.which("fc-match"):
        match = subprocess.check_output(
            ["fc-match", "-f", "%{family}\n%{file}", "Noto Sans CJK JP:style=Bold"],
            text=True,
        )
        family, _, filename = match.partition("\n")
        if "Noto Sans CJK JP" in family and Path(filename).is_file():
            return Path(filename)
    raise SystemExit("Install Noto Sans CJK JP Bold or pass its path with --font.")


@lru_cache(maxsize=16)
def font_at(font, size):
    return ImageFont.truetype(str(font), size)


def draw_text(canvas, position, label, size, color, font, anchor="la"):
    face = font_at(font, size)
    left, top, right, bottom = face.getbbox(label, anchor=anchor)
    x, y = position
    x0, y0 = max(0, x + left - 2), max(0, y + top - 2)
    x1, y1 = min(WIDTH, x + right + 3), min(HEIGHT, y + bottom + 3)
    region = canvas[y0:y1, x0:x1]
    image = Image.fromarray(region)
    ImageDraw.Draw(image).text(
        (x - x0, y - y0), label, font=face, fill=color, anchor=anchor
    )
    region[:] = np.asarray(image)


def frequency_x(hz):
    return int(60 + (WIDTH - 120) * hz / 55)


def wave_frame(second, signal, centers, bandpass, font):
    offset = 1600 + int(second * 40)
    count = 640
    pad = 320
    progress = np.clip((second - 2) / 7, 0, 1)
    center = float(centers[int(progress * (len(centers) - 1))])
    mix = float(np.clip((second - 1.4) / 0.6, 0, 1))
    with torch.no_grad():
        bandpass.pha_mids.fill_(center)
        context = signal[:, :, offset - pad : offset + count + pad]
        filtered = bandpass(context)[:, :, 0, pad : pad + count].numpy()
    raw = signal[:, :, offset : offset + count].numpy()
    visible = (1 - mix) * raw + mix * filtered

    canvas = np.full((HEIGHT, WIDTH, 3), 255, np.uint8)
    plot_top, plot_bottom, axis = 108, 688, 743
    step = (plot_bottom - plot_top) / len(CHANNELS)
    for state, (column, color) in enumerate(((24, OPEN), (WIDTH // 2 + 10, CLOSED))):
        x = np.linspace(column, column + WIDTH // 2 - 34, count)
        for channel, trace in enumerate(visible[state]):
            center_y = plot_top + step * (channel + 0.5)
            y = center_y - np.clip(trace * step / 130, -step * 0.46, step * 0.46)
            points = np.round(np.column_stack((x, y)) * 8).astype(np.int32)
            cv2.polylines(canvas, [points], False, color, 3, cv2.LINE_AA, shift=3)

    divider = WIDTH // 2 - 12
    cv2.line(canvas, (divider, plot_top), (divider, plot_bottom), (210, 220, 228), 2)
    cv2.line(
        canvas, (frequency_x(0), axis), (frequency_x(50), axis), (190, 202, 212), 3
    )
    for tick in range(0, 51, 10):
        x = frequency_x(tick)
        cv2.line(canvas, (x, axis - 6), (x, axis + 6), (150, 165, 178), 2)
        draw_text(canvas, (x, 708), str(tick), 24, OPEN, font, "ma")
    if mix:
        cv2.rectangle(
            canvas,
            (frequency_x(center * 0.75), axis + 6),
            (frequency_x(center * 1.25), axis + 20),
            DARK,
            -1,
        )
    draw_text(canvas, (frequency_x(50) + 40, 708), "Hz", 24, OPEN, font)
    draw_text(canvas, (24, 8), "目を開けている", 42, OPEN, font)
    draw_text(canvas, (WIDTH // 2 + 10, 8), "目を閉じている", 42, CLOSED, font)
    if mix:
        draw_text(
            canvas,
            (WIDTH - 24, 8),
            f"通す周波数の中心 {center:.0f} Hz",
            42,
            DARK,
            font,
            "ra",
        )
    else:
        draw_text(
            canvas,
            (WIDTH - 24, 16),
            "元の脳波（後頭部の電極8個）",
            28,
            OPEN,
            font,
            "ra",
        )
    draw_text(canvas, (24, 780), "S011 · PhysioNet eegmmidb", 24, OPEN, font)
    return canvas


def render_waves(output, signal, centers, bandpass, font):
    cv2.setNumThreads(1)
    with TemporaryDirectory(dir=output.parent) as folder:
        staged = Path(folder) / output.name
        command = [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{WIDTH}x{HEIGHT}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "2",
            str(staged),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for number in range(13 * FPS):
                encoder.stdin.write(
                    wave_frame(number / FPS, signal, centers, bandpass, font).tobytes()
                )
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("FFmpeg could not encode the wave animation")
        staged.replace(output)


def render_score(output, people, correct, total):
    accuracy = correct / total
    page = f"""<!doctype html>
<html lang="ja"><meta charset="utf-8"><title>脳波による判定の結果</title>
<style>
* {{box-sizing:border-box}}
body {{margin:0;padding:1.4em 2em;background:white;color:#102742;font:clamp(16px,2.1vw,42px) "Noto Sans CJK JP",sans-serif}}
h1 {{font-size:1.5em}}
figure {{margin:2em 0}}
.comparison {{display:grid;grid-template-columns:1fr 1fr;gap:1.5em}}
strong {{font-size:2.8em}}
.bar {{height:2.4em;background:#d5e2ee;border-radius:.18em;overflow:hidden}}
.bar span {{display:block;height:100%;background:#102742}}
.learned strong {{color:#167f69}}
.learned .bar span {{background:#167f69}}
footer {{font-size:.6em}}
</style>
<h1>学習に使わなかった{people}人で、目の開閉を判定</h1>
<figure>
<figcaption>一回の判定に使った脳波は1秒</figcaption>
<div class="comparison">
  <section class="learned">
    <div>学習したモデル</div><strong>{accuracy:.1%}</strong>
    <div class="bar" aria-hidden="true"><span style="width:{accuracy:.4%}"></span></div>
    <div>{correct:,} / {total:,} 区間が正解</div>
  </section>
  <section>
    <div>当てずっぽうなら</div><strong>50%</strong>
    <div class="bar" aria-hidden="true"><span style="width:50%"></span></div>
    <div>開けた目と閉じた目が各{total // 2:,}区間</div>
  </section>
</div>
</figure>
<footer><a href="https://doi.org/10.13026/C28G6P">PhysioNet EEG Motor Movement/Imagery Dataset 1.0.0</a> · ODC-BY 1.0 · 40 Hz開始の1試行</footer>
</html>
"""
    output.write_text(page, encoding="utf-8")
