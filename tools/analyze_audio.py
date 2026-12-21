"""Decode the voice clips, measure speech start/end, emit timing.json + 48 kHz WAVs."""
import json
import os
import subprocess
import wave

import numpy as np
import imageio_ffmpeg

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FF = imageio_ffmpeg.get_ffmpeg_exe()
SR = 48000

CLIPS = [
    ("01-hook",   "hook"),
    ("02-scene1", "scene1"),
    ("03-scene2", "scene2"),
    ("04-scene3", "scene3"),
    ("05-noor",   "noor"),
    ("06-scene5", "scene5"),
    ("07-scene6", "scene6"),
    ("08-close",  "close"),
]


def decode(src, dst):
    subprocess.run([FF, "-hide_banner", "-loglevel", "error", "-y", "-i", src,
                    "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", dst], check=True)
    with wave.open(dst) as w:
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return data.astype(np.float32) / 32768.0


def trim_bounds(x, thresh_db=-38.0, pad=0.10):
    win = int(SR * 0.02)
    n = len(x) // win
    frames = x[: n * win].reshape(n, win)
    rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-12)
    db = 20 * np.log10(rms + 1e-9)
    speech = db > thresh_db
    idx = np.where(speech)[0]
    if len(idx) == 0:
        return 0.0, len(x) / SR
    start = max(0.0, idx[0] * 0.02 - pad)
    end = min(len(x) / SR, (idx[-1] + 1) * 0.02 + pad)
    return start, end


def main():
    out = {}
    for stem, key in CLIPS:
        mp3 = os.path.join(ROOT, "audio", stem + ".mp3")
        wav = os.path.join(ROOT, "audio", stem + ".wav")
        x = decode(mp3, wav)
        s, e = trim_bounds(x)
        out[key] = {"file": stem + ".wav", "dur": round(len(x) / SR, 3),
                    "speech": [round(s, 3), round(e, 3)],
                    "speech_len": round(e - s, 3)}
        print(f"{key:8s} dur={len(x)/SR:5.2f}  speech={s:5.2f}->{e:5.2f}  ({e-s:5.2f}s)")
    with open(os.path.join(ROOT, "audio", "timing.json"), "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
