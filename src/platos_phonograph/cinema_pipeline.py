"""Decoupled two-phase H3 Ref2VA cinema orchestration helpers (Apache-2.0, pure NumPy).

Architectural finding documented in Plato's Phonograph:
  Sampling 22 lip-synced Ref2VA video shots retains ~3.6 GB host RSS; loading the Video VAE
  inside the same Python process exceeds 7 GB cgroup ceilings and triggers OOM after sampling.
  Splitting execution into:
    Phase A (--phase sample-only): saves every shot latent to _latents/shot_XX.pt
    Phase B (--phase decode-only): fresh process decodes latents at 1.675 GB flat RSS and muxes 48 kHz audio
  eliminates memory-spike failures and makes multi-minute 1080p renders deterministically resumable.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


def plan_shot_schedule(
    total_duration_s: float,
    shot_duration_s: float = 11.2,
    fps: int = 24,
) -> List[Dict[str, float]]:
    """Partition a mastered song duration into exact frame-aligned Ref2VA shot windows."""
    if total_duration_s <= 0 or shot_duration_s <= 0:
        raise ValueError("Durations must be positive")
    shots: List[Dict[str, float]] = []
    t = 0.0
    idx = 0
    while t < total_duration_s - 0.5:
        end = min(total_duration_s, t + shot_duration_s)
        dur = end - t
        if dur < 2.0 and shots:
            shots[-1]["end_s"] = round(total_duration_s, 3)
            shots[-1]["duration_s"] = round(total_duration_s - shots[-1]["start_s"], 3)
            shots[-1]["n_frames"] = int(round(shots[-1]["duration_s"] * fps))
            break
        shots.append({
            "shot_index": idx,
            "start_s": round(t, 3),
            "end_s": round(end, 3),
            "duration_s": round(dur, 3),
            "n_frames": int(round(dur * fps)),
        })
        t = end
        idx += 1
    return shots


def composite_non_overlapping_thumbnail(
    left_scene_rgb: np.ndarray,
    right_portrait_rgb: np.ndarray,
    left_shift_px: int = -170,
    right_shift_px: int = 155,
    feather_range: Tuple[float, float] = (0.45, 0.61),
) -> np.ndarray:
    """Blend a left wide scene with a right singer portrait using a smoothstep seam so props never cross the face."""
    if left_scene_rgb.shape != right_portrait_rgb.shape or left_scene_rgb.ndim != 3:
        raise ValueError("Expected matching HxWx3 RGB arrays")
    H, W, _ = left_scene_rgb.shape
    left_shifted = np.roll(left_scene_rgb, shift=left_shift_px, axis=1).astype(np.float32)
    right_shifted = np.roll(right_portrait_rgb, shift=right_shift_px, axis=1).astype(np.float32)

    xs = np.linspace(0.0, 1.0, W, dtype=np.float32)
    lo, hi = feather_range
    t = np.clip((xs - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    alpha = (t * t * (3.0 - 2.0 * t))[None, :, None]
    out = left_shifted * (1.0 - alpha) + right_shifted * alpha
    return np.clip(np.round(out), 0, 255).astype(np.uint8)
