#!/usr/bin/env python3
"""Verify the deterministic Verified-Ledger Music Gate on CPU.

Scores either a user-supplied 16-bit PCM WAV file or a freshly synthesized
D-minor 84 BPM reference signal and prints the JSON gate report to stdout.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tempfile
import wave

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from platos_phonograph.verified_ledger_music import (  # noqa: E402
    score_wav_verified_ledger,
)

SAMPLE_ABC = (
    "X:1\nT:D Minor Reference\nM:4/4\nL:1/8\nK:Dm\n"
    "D2 F2 A2 d2 | A2 F2 D4 |\n"
)


def _write_d_minor_test_wav(
    path: pathlib.Path,
    sr: int = 24000,
    dur_s: float = 6.0,
) -> None:
    """Synthesize a clean 16-bit mono D-minor test WAV modulated at 84 BPM.

    Args:
        path: Output filesystem path for the WAV file.
        sr: Sample rate in Hz.
        dur_s: Duration in seconds.
    """
    t = np.arange(int(sr * dur_s), dtype=np.float64) / sr
    # D3, F3, A3, D4, F4, A4 modulated at 84 BPM.
    pulse = np.maximum(0.0, np.sin(2.0 * np.pi * (84.0 / 60.0) * t)) ** 4
    beat_env = 0.55 + 0.45 * pulse
    partials = [
        (0.24, 146.83),
        (0.20, 174.61),
        (0.22, 220.0),
        (0.18, 293.66),
        (0.16, 349.23),
        (0.14, 440.0),
    ]
    sig = sum(a * np.sin(2.0 * np.pi * f * t) for a, f in partials) * beat_env
    sig = sig / max(float(np.max(np.abs(sig))), 1e-6) * 0.65
    pcm = np.round(sig * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def main() -> int:
    """Run the Verified-Ledger Music Gate CLI and print JSON results.

    Returns:
        Process exit code (``0`` on success).
    """
    ap = argparse.ArgumentParser(
        description="Run deterministic Verified-Ledger Music Gate scoring."
    )
    ap.add_argument(
        "--wav", default="", help="Optional path to a 16-bit PCM WAV file"
    )
    ap.add_argument("--key", default="Dm", help="Target musical key label")
    ap.add_argument(
        "--bpm", type=float, default=84.0, help="Target tempo in BPM"
    )
    args = ap.parse_args()

    if args.wav:
        res = score_wav_verified_ledger(
            args.wav,
            abc_text=SAMPLE_ABC,
            target_key=args.key,
            target_bpm=args.bpm,
        )
    else:
        with tempfile.TemporaryDirectory() as td:
            wp = pathlib.Path(td) / "d_minor_84bpm_ref.wav"
            _write_d_minor_test_wav(wp)
            res = score_wav_verified_ledger(
                wp,
                abc_text=SAMPLE_ABC,
                target_key="Dm",
                target_bpm=84.0,
            )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
