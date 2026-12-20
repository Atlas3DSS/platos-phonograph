"""Offline CPU unit tests for Plato's Phonograph core operators."""
from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest
import wave

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from platos_phonograph.cinema_pipeline import (  # noqa: E402
    composite_non_overlapping_thumbnail,
    plan_shot_schedule,
)
from platos_phonograph.script_manifold import (  # noqa: E402
    LINEAR_A_CORPUS,
    LINEAR_B_CORPUS,
    run_blind_etruscan_morphology,
    run_blind_syllabary_probe,
    run_cross_corpus_tyrsenian_test,
    run_syncope_shift_test,
)
from platos_phonograph.spherical_manifold import (  # noqa: E402
    dual_weight_swiglu_pullback,
    geodesic_angle_deg,
    leave_one_out_sister_calibration,
    orthogonal_procrustes,
    simultaneous_gpa,
    spherical_barycenter,
    unit_vec,
)
from platos_phonograph.verified_ledger_music import (  # noqa: E402
    score_wav_verified_ledger,
    validate_abc_notation,
)


class TestSphericalManifold(unittest.TestCase):
    """Tests for spherical geometry, Procrustes, GPA, and SwiGLU pullback."""

    def test_procrustes_exact_orthogonality(self) -> None:
        """Verify orthogonal Procrustes recovers a known rotation cleanly."""
        rng = np.random.default_rng(7)
        X = rng.normal(size=(40, 16))
        Q_true, _ = np.linalg.qr(rng.normal(size=(16, 16)))
        Y = X @ Q_true
        Q_fit, meta = orthogonal_procrustes(X, Y)
        self.assertLess(meta["max_orthogonality_error"], 1e-12)
        self.assertLess(float(np.max(np.abs(Q_fit - Q_true))), 1e-11)

    def test_simultaneous_gpa_three_views(self) -> None:
        """Verify Simultaneous-GPA aligns three rotated views to consensus."""
        rng = np.random.default_rng(11)
        base = rng.normal(size=(30, 8))
        views = [
            base @ np.linalg.qr(rng.normal(size=(8, 8)))[0] for _ in range(3)
        ]
        consensus, Qs, meta = simultaneous_gpa(views)
        self.assertEqual(len(Qs), 3)
        self.assertLess(meta["max_orthogonality_error"], 1e-12)
        self.assertLess(meta["mean_squared_discrepancy"], 1e-10)
        self.assertEqual(consensus.shape, (30, 8))

    def test_spherical_barycenter_and_loo(self) -> None:
        """Verify Karcher mean unit norm and LOO sister calibration lift."""
        e0 = np.array([1.0, 0.0, 0.0, 0.0])
        c = {
            "s1": unit_vec(e0 + np.array([0.0, 0.15, 0.0, 0.0])),
            "s2": unit_vec(e0 + np.array([0.0, -0.15, 0.05, 0.0])),
            "s3": unit_vec(e0 + np.array([0.0, 0.0, -0.15, 0.05])),
            "out1": unit_vec(np.array([0.0, 0.0, 0.0, 1.0])),
        }
        mu, meta = spherical_barycenter([c["s1"], c["s2"], c["s3"]])
        self.assertAlmostEqual(float(np.linalg.norm(mu)), 1.0, places=9)
        self.assertLess(geodesic_angle_deg(mu, e0), 3.0)
        self.assertEqual(meta["n_points"], 3)
        cal = leave_one_out_sister_calibration(
            c, ["s1", "s2", "s3"], ["out1"]
        )
        self.assertEqual(cal["n_improved"], 3)
        self.assertGreater(cal["mean_improvement_deg"], 60.0)

    def test_swiglu_pullback_exact_identity(self) -> None:
        """Verify dual-weight pullback matches direct donor evaluation."""
        rng = np.random.default_rng(19)
        H = rng.normal(size=(12, 8))
        M = rng.normal(size=(6, 8))
        w_g = rng.normal(size=(6,))
        w_u = rng.normal(size=(6,))
        pulled = dual_weight_swiglu_pullback(H, M, w_g, w_u)
        H_donor = H @ M.T
        g = H_donor @ w_g
        direct = (g / (1.0 + np.exp(-g))) * (H_donor @ w_u)
        self.assertLess(float(np.max(np.abs(pulled - direct))), 1e-12)


class TestBlindScripts(unittest.TestCase):
    """Tests for blind syllabary and Etruscan/Lemnian sublexical probes."""

    def test_linear_b_recovers_kober_and_linear_a_alternates(self) -> None:
        """Verify Linear B Kober recovery and Linear A stem alternation."""
        lb = run_blind_syllabary_probe(
            LINEAR_B_CORPUS, evaluate_positive_control=True, n_perm=300
        )
        grid = lb["positive_control_grid"]
        self.assertGreater(grid["kober_same_consonant_rate"], 0.60)
        self.assertLess(grid["kober_same_consonant_p_value"], 0.01)
        la = run_blind_syllabary_probe(
            LINEAR_A_CORPUS, evaluate_positive_control=False, n_perm=300
        )
        self.assertGreaterEqual(la["observed_alternating_stems"], 4)
        self.assertLess(la["alternating_stems_p_value"], 0.02)

    def test_etruscan_blind_morphology_syncope_and_tyrsenian(self) -> None:
        """Verify Etruscan morphology, syncope shift, and Lemnian affinity."""
        m = run_blind_etruscan_morphology(n_perm=300)
        self.assertGreater(m["z_score"], 5.0)
        self.assertLess(m["p_value"], 0.01)
        sy = run_syncope_shift_test(n_perm=300)
        self.assertGreater(sy["vowel_ratio_drop_archaic_to_late"], 0.05)
        self.assertLess(sy["vowel_ratio_drop_p_value"], 0.02)
        ty = run_cross_corpus_tyrsenian_test(n_perm=300)
        self.assertTrue(ty["char_23"]["top1_neighbor"].startswith("etruscan"))
        self.assertLess(ty["char_23"]["p_value"], 0.02)


class TestVerifiedLedgerMusicAndCinema(unittest.TestCase):
    """Tests for deterministic music gating and cinema scheduling helpers."""

    def test_music_gate_scores_clean_d_minor_chord(self) -> None:
        """Verify Verified-Ledger music gate detects D minor and zero clips."""
        abc_ok = "X:1\nT:Test\nM:4/4\nK:Dm\nD2 F2 A2 d2 |\n"
        self.assertTrue(validate_abc_notation(abc_ok))
        self.assertFalse(validate_abc_notation("invalid"))
        with tempfile.TemporaryDirectory() as td:
            wp = pathlib.Path(td) / "dm.wav"
            sr = 24000
            t = np.arange(sr * 5, dtype=np.float64) / sr
            sig = (
                0.3 * np.sin(2 * np.pi * 293.66 * t)
                + 0.25 * np.sin(2 * np.pi * 349.23 * t)
                + 0.25 * np.sin(2 * np.pi * 440.0 * t)
            )
            pcm = np.round(sig * 0.7 * 32767.0).astype("<i2")
            with wave.open(str(wp), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm.tobytes())
            res = score_wav_verified_ledger(
                wp, abc_text=abc_ok, target_key="Dm", target_bpm=84.0
            )
            self.assertEqual(res["clipped_samples"], 0)
            self.assertEqual(res["top1_key"], "D_minor")
            self.assertGreater(res["ledger_score"], 75.0)

    def test_cinema_schedule_and_thumbnail_feather(self) -> None:
        """Verify shot schedule framing and smoothstep thumbnail blending."""
        shots = plan_shot_schedule(244.88, shot_duration_s=11.2, fps=24)
        self.assertEqual(len(shots), 22)
        self.assertAlmostEqual(shots[-1]["end_s"], 244.88, places=2)
        a = np.full((64, 128, 3), 20, dtype=np.uint8)
        b = np.full((64, 128, 3), 220, dtype=np.uint8)
        comp = composite_non_overlapping_thumbnail(a, b)
        self.assertEqual(comp.shape, (64, 128, 3))
        self.assertLess(int(comp[0, 10, 0]), 30)
        self.assertGreater(int(comp[0, 118, 0]), 210)


if __name__ == "__main__":
    unittest.main()
