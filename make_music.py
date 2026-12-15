"""Compose an original, upbeat backing track and add it to the video.

Everything is synthesized here from scratch (no samples, no downloads), so the
track has no third-party copyright. 120 BPM, C major, I-V-vi-IV progression.

    python make_music.py                 # writes video/music.wav and muxes it into video/jev_em.mp4
    python make_music.py --wav-only      # just the audio
"""
import argparse
import json
import subprocess
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SR = 44100
BPM = 120
BEAT = 60 / BPM
BAR = 4 * BEAT
rng = np.random.default_rng(7)


def hz(midi):
    return 440.0 * 2 ** ((midi - 69) / 12)


def t_axis(dur):
    return np.arange(int(dur * SR)) / SR


def add(buf, sig, start, pan=0.0, gain=1.0):
    """Mix a mono signal into the stereo buffer at `start` seconds."""
    i = int(start * SR)
    if i >= buf.shape[0]:
        return
    sig = sig[: buf.shape[0] - i] * gain
    left, right = np.cos((pan + 1) * np.pi / 4), np.sin((pan + 1) * np.pi / 4)
    buf[i:i + len(sig), 0] += sig * left * 1.414
    buf[i:i + len(sig), 1] += sig * right * 1.414


# ------------------------------------------------------------------ instruments
def kick():
    t = t_axis(0.32)
    f = 48 + 95 * np.exp(-t * 28)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 9) * 0.95


def clap():
    t = t_axis(0.22)
    n = np.diff(rng.standard_normal(len(t) + 1))
    body = np.sin(2 * np.pi * 185 * t) * np.exp(-t * 32) * 0.35
    env = np.exp(-t * 22) * (1 + 0.6 * (t < 0.012))
    return (n * 0.22 * env + body) * 0.8


def hat(open_=False):
    t = t_axis(0.16 if open_ else 0.05)
    n = np.diff(np.diff(rng.standard_normal(len(t) + 2)))
    return n * np.exp(-t * (18 if open_ else 70)) * 0.03


def pluck(f, dur=0.32):
    t = t_axis(dur)
    s = sum(np.sin(2 * np.pi * k * f * t) / k * np.exp(-t * (6 + 5 * k)) for k in range(1, 7))
    return s * np.minimum(1, t * 400) * 0.33


def bass(f, dur):
    t = t_axis(dur)
    s = np.sin(2 * np.pi * f * t) + 0.45 * np.sin(2 * np.pi * 2 * f * t) + 0.18 * np.sin(2 * np.pi * 3 * f * t)
    env = np.minimum(1, t * 300) * np.exp(-t * 3.2) * np.minimum(1, (dur - t) * 60)
    return s * env * 0.32


def pad(freqs, dur):
    t = t_axis(dur)
    s = np.zeros_like(t)
    for f in freqs:
        for det in (-0.12, 0.12):
            ff = f * 2 ** (det / 12)
            s += np.sin(2 * np.pi * ff * t) + 0.25 * np.sin(2 * np.pi * 2 * ff * t)
    env = np.minimum(1, t / 0.25) * np.minimum(1, (dur - t) / 0.3)
    return s * env * 0.045


def bell(f, dur=0.55):
    t = t_axis(dur)
    s = np.sin(2 * np.pi * f * t + 1.2 * np.sin(2 * np.pi * 2 * f * t) * np.exp(-t * 6))
    return s * np.exp(-t * 5) * np.minimum(1, t * 500) * 0.2


# ------------------------------------------------------------------ song
CHORDS = [  # (triad midi, bass midi): C, G, Am, F
    ((60, 64, 67), 36), ((59, 62, 67), 43), ((60, 64, 69), 45), ((60, 65, 69), 41)]
ARP = [0, 1, 2, 1, 2, 0, 1, 2, 0, 2, 1, 2, 0, 1, 2, 1]          # 16ths over one bar
# Lead motif: (step in 8ths, scale degree offset from chord root via chord tones+12)
LEAD = [(0, 2), (2, 1), (3, 2), (4, 0), (6, 1),
        (8, 2), (10, 2), (11, 1), (12, 0), (14, 1)]               # two bars


def compose(length):
    n_bars = int(np.ceil(length / BAR)) + 1
    buf = np.zeros((int((n_bars + 1) * BAR * SR), 2))
    pump = np.ones(buf.shape[0])
    s16 = BEAT / 4
    for b in range(n_bars):
        t0 = b * BAR
        triad, root = CHORDS[b % 4]
        intro = b < 2
        breakdown = 18 <= b < 20
        lead_on = 10 <= b < 18 or 22 <= b < n_bars - 2
        add(buf, pad([hz(m) for m in triad], BAR + 0.1), t0, gain=1.0 if not breakdown else 1.4)
        for i, k in enumerate(ARP):
            note = triad[k] + 12
            add(buf, pluck(hz(note)), t0 + i * s16, pan=0.35 if i % 2 else -0.35, gain=0.8 if intro else 1.0)
        if not intro and not breakdown:
            for e in range(8):
                f = hz(root + (12 if e in (3, 7) else 0))
                add(buf, bass(f, BEAT / 2 - 0.01), t0 + e * BEAT / 2)
            for q in range(4):
                add(buf, kick(), t0 + q * BEAT)
                i = int((t0 + q * BEAT) * SR)
                tt = np.arange(min(int(0.3 * SR), len(pump) - i)) / SR
                pump[i:i + len(tt)] = np.minimum(pump[i:i + len(tt)], 1 - 0.4 * np.exp(-tt * 9))
            for q in (1, 3):
                add(buf, clap(), t0 + q * BEAT, gain=0.9)
            for e in range(8):
                add(buf, hat(open_=(e % 2 == 1 and e == 7)), t0 + e * BEAT / 2 + (0.01 if e % 2 else 0),
                    pan=0.25)
        if lead_on and b % 2 == 0:
            for step, deg in LEAD:
                tri, _ = CHORDS[(b + step // 8) % 4]
                add(buf, bell(hz(tri[deg] + 24)), t0 + step * BEAT / 2, pan=-0.1, gain=0.85)
    # Sidechain-style pump on everything except drums would need stems; a gentle global pump reads fine.
    buf *= (0.75 + 0.25 * pump)[:, None]
    buf = buf[: int(length * SR)]
    # Fade in quickly, fade out over the last 3 s, then soft-limit.
    t = np.arange(buf.shape[0]) / SR
    env = np.minimum(1, t / 0.4) * np.clip((length - t) / 3.0, 0, 1)
    buf *= env[:, None]
    buf = np.tanh(buf * 1.1) / np.tanh(1.1)
    return buf / max(1e-9, np.abs(buf).max()) * 0.8


def write_wav(path, audio):
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def duration(video):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(video)],
                         capture_output=True, text=True, check=True).stdout
    return float(json.loads(out)["format"]["duration"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", default=str(HERE / "video" / "jev_em.mp4"))
    ap.add_argument("--wav-only", action="store_true")
    args = ap.parse_args()
    video = Path(args.video)
    length = duration(video)
    wav = video.parent / "music.wav"
    write_wav(wav, compose(length))
    print(f"wrote {wav} · {length:.1f}s")
    if args.wav_only:
        return
    tmp = video.with_suffix(".tmp.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-i", str(wav),
                    "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-af", "loudnorm=I=-16:TP=-2:LRA=9,alimiter=limit=0.79:level=false", "-ar", "44100", "-c:a", "aac", "-b:a", "160k",
                    "-shortest", "-movflags", "+faststart", str(tmp)], check=True)
    tmp.replace(video)
    print(f"added music to {video}")


if __name__ == "__main__":
    main()
