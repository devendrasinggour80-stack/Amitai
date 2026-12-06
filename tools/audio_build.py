"""Build the reel's audio bed: tightened voice-over + an original synthesized score."""
import json
import os
import subprocess
import wave

import numpy as np
import imageio_ffmpeg

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FF = imageio_ffmpeg.get_ffmpeg_exe()
SR = 48000
TEMPO = 1.15
TEMPO_MAP = {"noor": 1.03, "close": 1.08, "scene6": 1.12}
GAP = 0.10
TAIL = 0.85

ORDER = ["hook", "scene1", "scene2", "scene3", "noor", "scene5", "scene6", "close"]


# ---------------------------------------------------------------- utilities
def read_wav(path):
    with wave.open(path) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float64) / 32768.0


def write_wav(path, x, sr=SR):
    x = np.clip(x, -1.0, 1.0)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((x * 32767).astype(np.int16).tobytes())


def tempo_stretch(src, dst, factor):
    subprocess.run([FF, "-hide_banner", "-loglevel", "error", "-y", "-i", src,
                    "-af", f"atempo={factor}", "-ac", "1", "-ar", str(SR),
                    "-c:a", "pcm_s16le", dst], check=True)
    return read_wav(dst)


def envelope_follow(x, win=0.03):
    n = max(1, int(SR * win))
    k = len(x) // n
    env = np.sqrt((x[: k * n].reshape(k, n) ** 2).mean(axis=1) + 1e-12)
    return np.interp(np.arange(len(x)) / n, np.arange(k), env)


def limiter(x, ceiling=0.94, lookahead=0.004):
    la = int(SR * lookahead)
    env = np.abs(x)
    if la > 1:
        kern = np.ones(la) / la
        env = np.convolve(env, kern, mode="same")
    env = np.maximum(env, 1e-6)
    gain = np.minimum(1.0, ceiling / env)
    # smooth the gain to avoid distortion
    w = int(SR * 0.02)
    kern = np.hanning(w)
    kern /= kern.sum()
    gain = np.convolve(gain, kern, mode="same")
    gain = np.clip(gain, 0.05, 1.0)
    return x * gain


# ---------------------------------------------------------------- synth
def sine(freq, n, phase=0.0):
    t = np.arange(n) / SR
    return np.sin(2 * np.pi * freq * t + phase)


def adsr(n, a=0.01, d=0.1, s=0.7, r=0.3):
    a, d, r = int(a * SR), int(d * SR), int(r * SR)
    s = max(0, n - a - d - r)
    env = np.concatenate([
        np.linspace(0, 1, max(a, 1)),
        np.linspace(1, 0.7, max(d, 1)),
        np.full(s, 0.7),
        np.linspace(0.7, 0, max(r, 1)),
    ])
    return np.pad(env, (0, max(0, n - len(env))))[:n]


def soft_pluck(freq, dur, amp=1.0, bright=1.0, detune=0.0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    env = np.exp(-t * 3.2) * np.minimum(1.0, t / 0.004)
    sig = np.zeros(n)
    for h, w in [(1, 1.0), (2, 0.42), (3, 0.2), (4, 0.1), (5, 0.05)]:
        sig += w * np.sin(2 * np.pi * freq * h * (1 + detune) * t + h * 0.4)
    sig *= env * amp
    sig *= 1.0 + bright * 0.4 * np.exp(-t * 12)
    return sig


def pad_chord(freqs, dur, amp=1.0, attack=1.2, release=1.6):
    n = int(dur * SR)
    t = np.arange(n) / SR
    env = np.ones(n)
    a = int(attack * SR)
    env[:a] = np.linspace(0, 1, a) ** 1.5
    r = int(release * SR)
    if r < n:
        env[-r:] = np.linspace(1, 0, r) ** 1.5
    sig = np.zeros(n)
    for f in freqs:
        for d in (-0.12, 0.0, 0.12):
            sig += np.sin(2 * np.pi * (f + d) * t) / len(freqs * 3)
        sig += 0.12 * np.sin(2 * np.pi * f * 2 * t) / len(freqs * 3)
    lfo = 0.75 + 0.25 * np.sin(2 * np.pi * 0.07 * t)
    return sig * env * amp * lfo


def noise_burst(dur, amp, lo=400, hi=3000, seed=1):
    n = int(dur * SR)
    rng = np.random.default_rng(seed)
    nz = rng.normal(0, 1, n)
    # simple band-pass via FFT
    F = np.fft.rfft(nz)
    freqs = np.fft.rfftfreq(n, 1 / SR)
    mask = np.exp(-0.5 * ((np.log(np.maximum(freqs, 20)) - np.log(np.sqrt(lo * hi))) /
                          (np.log(hi / lo) / 2.2)) ** 2)
    nz = np.fft.irfft(F * mask, n)
    env = np.linspace(0, 1, n) ** 2.2
    return nz / (np.abs(nz).max() + 1e-9) * env * amp


def sub_thump(dur=0.7, amp=0.5, f0=62, f1=38):
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = f0 + (f1 - f0) * (t / t[-1])
    ph = 2 * np.pi * np.cumsum(f) / SR
    env = np.exp(-t * 5.5) * np.minimum(1, t / 0.005)
    return np.sin(ph) * env * amp


def air_riser(dur, amp=0.3, f_from=120, f_to=2400):
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = f_from * (f_to / f_from) ** (t / t[-1])
    ph = 2 * np.pi * np.cumsum(f) / SR
    env = (t / t[-1]) ** 1.6
    shimmer = 0.5 * np.sin(ph) + 0.5 * np.sin(ph * 1.5 + 1.0)
    return shimmer * env * amp


def place(buf, sig, at, gain=1.0):
    i = int(at * SR)
    j = min(len(buf), i + len(sig))
    if i < len(buf):
        buf[i:j] += sig[: j - i] * gain


def reverb(x, decay=1.1, mix=0.22, seed=3):
    n_ir = int(decay * SR)
    rng = np.random.default_rng(seed)
    ir = rng.normal(0, 1, n_ir) * np.exp(-np.arange(n_ir) / (0.22 * SR))
    ir[: int(0.01 * SR)] *= np.linspace(0, 1, int(0.01 * SR))
    ir /= np.abs(ir).sum() ** 0.5
    n = 1 << int(np.ceil(np.log2(len(x) + n_ir)))
    wet = np.fft.irfft(np.fft.rfft(x, n) * np.fft.rfft(ir, n), n)[: len(x)]
    wet /= (np.abs(wet).max() + 1e-9)
    wet *= np.abs(x).max() + 1e-9
    return x * (1 - mix) + wet * mix


# ---------------------------------------------------------------- build voice track
def build():
    timing = json.load(open(os.path.join(ROOT, "audio", "timing.json")))
    segs = {}
    t = 0.45  # small cold open before the first line
    for key in ORDER:
        info = timing[key]
        src = os.path.join(ROOT, "audio", info["file"])
        tmp = os.path.join(ROOT, "audio", "_tmp.wav")
        x = read_wav(src)
        s, e = info["speech"]
        x = x[int(s * SR):int(e * SR)]
        write_wav(tmp, x)
        stretched = os.path.join(ROOT, "audio", "_tmp2.wav")
        x = tempo_stretch(tmp, stretched, TEMPO_MAP.get(key, TEMPO))
        dur = len(x) / SR
        segs[key] = {"start": round(t, 3), "dur": round(dur, 3), "data": x}
        t += dur + GAP
    total = t - GAP + TAIL
    n = int(total * SR)
    vo = np.zeros(n)
    for key, s in segs.items():
        place(vo, s["data"], s["start"])
    for f in ("_tmp.wav", "_tmp2.wav"):
        p = os.path.join(ROOT, "audio", f)
        if os.path.exists(p):
            os.remove(p)

    # --- voice polish: gentle high-pass, de-esser-ish tilt, compression
    vo = vo - np.concatenate([[0], vo[:-1]]) * 0.02  # tilt up (subtle pre-emphasis)
    env = envelope_follow(vo, 0.05)
    env = np.maximum(env, 1e-4)
    thr = np.percentile(env[env > 1e-3], 55)
    gain = np.where(env > thr, (thr / env) ** 0.45, 1.0)
    w = int(SR * 0.06)
    kern = np.hanning(w)
    kern /= kern.sum()
    gain = np.convolve(gain, kern, mode="same")
    vo = vo * gain
    vo = limiter(vo, 0.9)
    vo /= np.abs(vo).max() + 1e-9

    S = {k: (v["start"], v["dur"]) for k, v in segs.items()}
    print("timeline:", json.dumps(S, indent=1))
    print("total", round(n / SR, 2), "s")

    # ------------------------------------------------------------ score
    mus = np.zeros(n)
    end_of = {k: S[k][0] + S[k][1] for k in S}

    # A minor drone bed for the intro
    intro_end = S["scene2"][0]
    pad = pad_chord([55, 55.6, 110, 82.5], intro_end + 0.5, amp=0.30, attack=1.6)
    place(mus, pad, 0.0)

    # lonely piano motif (hook + scene1)
    motif = [(164.81, 0.30), (196.00, 0.30), (220.00, 0.30), (196.00, 0.30), (164.81, 0.30)]
    at = 0.35
    for f, d in motif:
        place(mus, soft_pluck(f, 1.9, amp=0.22), at)
        at += d
    place(mus, soft_pluck(130.81, 2.6, amp=0.20), S["scene1"][0] + 0.2)
    place(mus, soft_pluck(146.83, 2.2, amp=0.16), S["scene1"][0] + 1.9)
    place(mus, soft_pluck(196.00, 2.8, amp=0.15), S["scene1"][0] + 3.6)

    # tension: scene2 riser + pulsing low string
    place(mus, air_riser(S["scene2"][1] + 0.3, amp=0.16), S["scene2"][0])
    t2 = S["scene2"][0]
    while t2 < end_of["scene2"]:
        place(mus, pad_chord([55, 58.27, 82.41], 1.6, amp=0.16, attack=0.15, release=0.5), t2)
        t2 += 0.8

    # clock / heartbeat in scene3
    t3 = S["scene3"][0]
    while t3 < end_of["scene3"] + 0.2:
        place(mus, sub_thump(0.55, amp=0.34), t3)
        place(mus, sub_thump(0.4, amp=0.18), t3 + 0.22)
        t3 += 1.00

    # the twist: everything drops out, single sustained high string
    noor_a, noor_d = S["noor"]
    pad_tw = pad_chord([220, 329.63, 440], noor_d + 1.2, amp=0.12, attack=0.6, release=1.4)
    place(mus, pad_tw, noor_a)

    # aftermath: warm chord bed through scene5, rise into the letter
    place(mus, pad_chord([110, 164.81, 220, 261.63], S["scene5"][1] + 0.6, amp=0.26,
                         attack=0.9, release=1.0), end_of["noor"] - 0.2)
    t5 = S["scene5"][0]
    notes = [261.63, 293.66, 329.63, 392.00, 329.63, 293.66]
    i = 0
    while t5 < S["scene6"][0]:
        place(mus, soft_pluck(notes[i % len(notes)], 1.6, amp=0.12), t5)
        t5 += 0.62
        i += 1

    # emotional peak on the letter, then a hard stop for the last line
    place(mus, pad_chord([87.31, 130.81, 174.61, 220, 261.63], S["scene6"][1] + 0.4,
                         amp=0.34, attack=0.5, release=0.8), S["scene6"][0])
    place(mus, soft_pluck(349.23, 2.4, amp=0.16), S["scene6"][0] + 1.1)
    place(mus, soft_pluck(440.00, 2.6, amp=0.14), S["scene6"][0] + 2.6)

    # hard cut right before the closing line
    cut = S["close"][0] - 0.05
    ci = int(cut * SR)
    fade = int(0.06 * SR)
    mus[max(0, ci - fade):ci] *= np.linspace(1, 0, fade)
    mus[ci:] = 0.0
    # ghost pad under the closing line, very low
    place(mus, pad_chord([110, 164.81], S["close"][1] + TAIL, amp=0.10, attack=0.8, release=1.0),
          S["close"][0] + 0.15)

    mus = reverb(mus, decay=1.4, mix=0.30)
    mus = mus[:n] / (np.abs(mus).max() + 1e-9)
    mus *= 0.30

    mix = vo * 0.92 + mus * 0.55
    mix = limiter(mix, 0.96)
    mix /= np.abs(mix).max() + 1e-9
    mix *= 0.97
    write_wav(os.path.join(ROOT, "build", "mix.wav") if os.path.isdir(os.path.join(ROOT, "build"))
              else os.path.join(ROOT, "audio", "mix.wav"), mix)

    # duplicate mono->stereo handled at mux time
    meta = {"total": round(n / SR, 3), "segments": S, "fps": 30}
    with open(os.path.join(ROOT, "audio", "timeline.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return meta


if __name__ == "__main__":
    os.makedirs(os.path.join(ROOT, "audio"), exist_ok=True)
    build()
