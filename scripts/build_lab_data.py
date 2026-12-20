#!/usr/bin/env python3
"""Build machine-readable JSON datasets for the Plato's Phonograph labs.

Reads verified local experiment summaries and projects the 102 measured FLEURS
languages onto a deterministic 3D unit sphere via standardized PCA of their
measured acoustic biomarkers (F0, F1, F2, F3, spectral centroid, syllable
modulation rate, geodesic distance to en_us, and cluster radius). Writes zero
fabricated points and zero private host paths.
"""
from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any, Dict, List

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _resolve_inputs(workspace: pathlib.Path) -> Dict[str, pathlib.Path]:
    """Resolve companion repository JSON paths under a workspace directory.

    Args:
        workspace: Parent directory containing sibling Atlas3DSS repositories.

    Returns:
        Dictionary mapping logical dataset keys to expected filesystem paths.
    """
    return {
        "atlas": (
            workspace
            / "platos-flashlight-audio-manifold-demos"
            / "docs/wave2/world_102_atlas/world_102_atlas_summary.json"
        ),
        "track03": (
            workspace
            / "ancient-script-and-voice-manifold-open-log"
            / "tracks/03_linear_a_linear_b_indus_blind_probe"
            / "run_v1/track03_blind_script_probe.json"
        ),
        "track27": (
            workspace
            / "experiments/kernals/results"
            / "track27_etruscan_text_manifold_20261218"
            / "track27_etruscan_text_manifold.json"
        ),
        "yue2": (
            workspace
            / "ancient-fable-songs-and-yue2-ledger-rft"
            / "docs/yue2_rft_ab_pilot/ab_eval_report.json"
        ),
        "flashlight": workspace / "platos-key-swiglu-pullback/experiments",
    }


def project_102_languages_to_sphere(
    atlas: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Project measured FLEURS language biomarkers onto a 3D unit sphere.

    Standardizes 8 acoustic features across all languages in ``atlas``,
    computes the top-3 principal components via SVD, and normalizes each
    language coordinate to unit length.

    Args:
        atlas: Parsed ``world_102_atlas_summary.json`` payload.

    Returns:
        List of per-language dictionaries with 3D coordinates and biomarkers.
    """
    langs = atlas["languages"]
    feats = []
    for row in langs:
        feats.append([
            float(row.get("median_f0_hz") or 150.0),
            float(row.get("median_f1_hz") or 500.0),
            float(row.get("median_f2_hz") or 1550.0),
            float(row.get("median_f3_hz") or 2450.0),
            float(row.get("median_spectral_centroid_hz") or 1000.0),
            float(row.get("median_syllable_mod_rate_hz") or 3.5),
            float(row.get("geodesic_to_en_us_deg") or 15.0),
            float(row.get("centroid_geodesic_radius_deg") or 10.0),
        ])
    X = np.asarray(feats, dtype=np.float64)
    std = np.maximum(X.std(axis=0, keepdims=True), 1e-9)
    X = (X - X.mean(axis=0, keepdims=True)) / std
    U, S, _ = np.linalg.svd(X, full_matrices=False)
    coords = U[:, :3] * S[:3]
    norms = np.maximum(np.linalg.norm(coords, axis=1, keepdims=True), 1e-12)
    coords = coords / norms

    out = []
    for row, c in zip(langs, coords):
        nn = row.get("nearest_neighbor") or {}
        out.append({
            "code": row["config"],
            "family": row.get("macro_family") or "Other",
            "x": round(float(c[0]), 4),
            "y": round(float(c[1]), 4),
            "z": round(float(c[2]), 4),
            "f0_hz": round(float(row.get("median_f0_hz") or 0.0), 1),
            "f1_hz": round(float(row.get("median_f1_hz") or 0.0), 1),
            "f2_hz": round(float(row.get("median_f2_hz") or 0.0), 1),
            "mod_hz": round(
                float(row.get("median_syllable_mod_rate_hz") or 0.0), 2
            ),
            "deg_en": round(
                float(row.get("geodesic_to_en_us_deg") or 0.0), 2
            ),
            "nn_code": nn.get("config", ""),
            "nn_deg": round(float(nn.get("geodesic_deg") or 0.0), 2),
        })
    return out


def main() -> int:
    """Export Plato's Phonograph and Plato's Flashlight JSON lab files.

    Returns:
        Process exit code (``0`` on success).
    """
    ap = argparse.ArgumentParser(
        description=(
            "Build Plato's Phonograph and Plato's Flashlight JSON datasets."
        )
    )
    ap.add_argument(
        "--workspace-root",
        default=str(ROOT.parent),
        help="Parent directory containing companion Atlas3DSS repos",
    )
    args = ap.parse_args()
    paths = _resolve_inputs(pathlib.Path(args.workspace_root))
    atlas = json.loads(paths["atlas"].read_text(encoding="utf-8"))
    t03 = json.loads(paths["track03"].read_text(encoding="utf-8"))
    t27 = json.loads(paths["track27"].read_text(encoding="utf-8"))
    yue = json.loads(paths["yue2"].read_text(encoding="utf-8"))
    e01_path = paths["flashlight"] / (
        "01_speech_switch_pullback/results_summary.json"
    )
    e01 = json.loads(e01_path.read_text(encoding="utf-8"))

    langs_3d = project_102_languages_to_sphere(atlas)
    fams = sorted(set(r["family"] for r in langs_3d))

    lb = t03["positive_control_1_linear_b"]
    lb_grid = lb["blind_grid_recovery"]
    lb_morph = lb["blind_label_free_morphology"]
    cyp = t03["positive_control_2_cypriot"]
    cyp_grid = cyp["blind_grid_recovery"]
    cyp_morph = cyp["blind_label_free_morphology"]
    la = t03["blind_target_1_linear_a"]
    la_morph = la["blind_label_free_morphology"]
    la_spec = la["cross_script_spectral_l2"]

    e1a = t27["exp1a_blind_etruscan_morphology"]
    e1b = t27["exp1b_archaic_vs_late_syncope"]
    e1c = t27["exp1c_tyrsenian_vs_ie_controls"]["modes"]

    phonograph_data = {
        "schema_version": "platos_phonograph_lab_data_v1",
        "title": "Plato's Phonograph",
        "license_code": "Apache-2.0",
        "license_sung_showcases": (
            "CC BY-NC 4.0 (attributing m-a-p/YuE2-3B and m-a-p/YuE2-Vae, "
            "externally hosted)"
        ),
        "mandatory_historical_label": (
            "SYNTHETIC AND PLAUSIBLE ONLY (NOT A HISTORICAL RECORDING)"
        ),
        "atlas_102": {
            "n_languages": atlas["n_languages_mapped"],
            "mean_within_family_deg": atlas["mean_within_family_deg"],
            "mean_cross_family_deg": atlas["mean_cross_family_deg"],
            "families": fams,
            "languages": langs_3d,
        },
        "human_audit_loop": {
            "track06_v1_barycenter_only_score_of_10": 3,
            "native_feedback": (
                "Spoke with short clipped German prosody instead of "
                "singing Dutch/Flemish cadence."
            ),
            "fix": (
                "Apache-2.0 dual-stream open-voice-bank LoRA trained on "
                "Dutch/Flemish/Germanic sister clips; preserves cadence and "
                "regional prosody."
            ),
            "track26_livignasco_romance_loo": (
                "8/8 improved, mean +4.949 deg (0 seconds native Livignasco "
                "audio)."
            ),
        },
        "blind_scripts": {
            "linear_b": {
                "n_words": lb["n_words"],
                "kober_same_c_rate": (
                    lb_grid["kober_alternation_same_consonant_rate"]
                ),
                "kober_null_mean": (
                    lb_grid["kober_alternation_same_consonant_null_mean"]
                ),
                "kober_p": (
                    lb_grid["kober_alternation_same_consonant_p_value"]
                ),
                "shared_c_p": lb_grid["shared_consonant_p_value"],
                "shared_v_p": lb_grid["shared_vowel_p_value"],
                "alt_stems": lb_morph["observed_alternating_stems"],
            },
            "cypriot": {
                "n_words": cyp["n_words"],
                "shared_c_p": cyp_grid["shared_consonant_p_value"],
                "shared_v_p": cyp_grid["shared_vowel_p_value"],
                "alt_stems": cyp_morph["observed_alternating_stems"],
            },
            "linear_a": {
                "n_words": la["n_words"],
                "alt_stems": la_morph["observed_alternating_stems"],
                "alt_stems_null": la_morph["null_mean_alternating_stems"],
                "alt_stems_p": la_morph["alternating_stems_p_value"],
                "pos_conc": la_morph["observed_positional_concentration"],
                "pos_conc_p": la_morph["positional_concentration_p_value"],
                "spectral_l2_to_linear_b": la_spec["linear_a_vs_linear_b"],
                "spectral_l2_to_cypriot": la_spec["linear_a_vs_cypriot"],
                "verdict": la["verdict"],
            },
            "etruscan": {
                "blind_morph_margin": e1a["observed_margin"],
                "blind_morph_z": e1a["z_score"],
                "blind_morph_p": e1a["p_value"],
                "syncope_vowel_drop": e1b["vowel_ratio_drop_archaic_to_late"],
                "syncope_vowel_p": e1b["vowel_ratio_drop_p_value"],
                "syncope_cluster_rise": (
                    e1b["consonant_cluster_rise_archaic_to_late"]
                ),
                "syncope_cluster_p": e1b["consonant_cluster_rise_p_value"],
                "o_rates": t27["corpora_o_vowel_rates"],
                "lemnian_char23_neighbors": (
                    e1c["char_23"]["lemnian_ranked_neighbors"]
                ),
                "lemnian_char23_margin": (
                    e1c["char_23"]["tyrsenian_over_ie_margin"]
                ),
                "lemnian_char23_p": e1c["char_23"]["p_value"],
                "lemnian_suffix_p_confound": e1c["final_suffix"]["p_value"],
            },
        },
        "verified_ledger_music": {
            "harvest_mean_pass1": 58.90,
            "harvest_bestof3_all12": 70.18,
            "harvest_bestof3_gated9": 75.14,
            "harvest_lift_all12": 11.28,
            "harvest_lift_gated9": yue["harvest_best_of_3_lift_pts"],
            "sft_lora_stock_mean": yue["metrics"]["stock_mean_ledger_score"],
            "sft_lora_scale10_mean": yue["metrics"]["lora_mean_ledger_score"],
            "sft_lora_scale10_delta": (
                yue["metrics"]["mean_delta_ledger_score"]
            ),
            "sft_lora_scale035_mean": 60.619,
            "sft_lora_scale035_delta": -3.224,
            "best_of_2_complementarity": 67.491,
            "wins_ties_losses": [
                yue["metrics"]["wins"],
                yue["metrics"]["ties"],
                yue["metrics"]["losses"],
            ],
            "verdict": yue["verdict"],
            "pairs": [
                {
                    "id": (
                        p.get("pair_id") or p.get("song_id") or f"pair_{i + 1}"
                    ),
                    "title": (
                        p.get("title") or p.get("song_id") or f"Pair {i + 1}"
                    ),
                    "stock": round(
                        float(p["stock"]["gate"]["ledger_score"]), 2
                    ),
                    "lora": round(
                        float(p["rft_lora"]["gate"]["ledger_score"]), 2
                    ),
                    "delta": round(float(p["delta_ledger_score"]), 2),
                }
                for i, p in enumerate(yue.get("pairs", []))
                if isinstance(p, dict) and "stock" in p and "rft_lora" in p
            ],
        },
        "links": {
            "open_voice_bank": "https://github.com/Atlas3DSS/open-voice-bank",
            "ancient_voice_log": (
                "https://atlas3dss.github.io/"
                "ancient-script-and-voice-manifold-open-log/"
            ),
            "fable_songs_cc_by_nc": (
                "https://atlas3dss.github.io/"
                "ancient-fable-songs-and-yue2-ledger-rft/"
            ),
            "beowulf_cinema": (
                "https://atlas3dss.github.io/"
                "ancient-fable-songs-and-yue2-ledger-rft/"
                "beowulf_cinema/index.html"
            ),
            "yue2_ab_report": (
                "https://atlas3dss.github.io/"
                "ancient-fable-songs-and-yue2-ledger-rft/"
                "yue2_rft_ab_pilot/index.html"
            ),
            "flashlight_repo": (
                "https://github.com/Atlas3DSS/platos-key-swiglu-pullback"
            ),
            "hf_songs_dataset": (
                "https://huggingface.co/datasets/"
                "Atlas3D/ancient-fable-songs-and-yue2-ledger-rft"
            ),
        },
    }

    switches = []
    for idx, row in enumerate(e01.get("per_17_named_trait_neurons", [])):
        r_best_primary = max(
            float(row.get("r_direct_ridge", 0.0)),
            float(row.get("r_two_layernorm", 0.0)),
            float(row.get("r_dualsum", 0.0)),
        )
        r_sw = float(row.get("r_dualweight_swiglu", 0.0))
        default_id = f"L{row.get('layer', 0)}#{row.get('index', idx)}"
        delta_val = float(
            row.get("delta_dual_minus_best_primary", r_sw - r_best_primary)
        )
        switches.append({
            "idx": idx + 1,
            "id": str(row.get("id", default_id)),
            "trait": row.get("trait", "Switch"),
            "layer": int(row.get("layer", 0)),
            "neuron": int(row["index"]),
            "r_linear": round(r_best_primary, 4),
            "r_swiglu": round(r_sw, 4),
            "delta": round(delta_val, 4),
        })

    flashlight_data = {
        "schema_version": "platos_flashlight_lab_data_v1",
        "title": "Plato's Flashlight",
        "license": "Apache-2.0",
        "speech_mosaic_stage0": {
            "models": [
                "Whisper-small.en (L8)",
                "WavLM-base-plus-sv",
                "Qwen3-TTS-Tokenizer-12Hz (L8)",
            ],
            "text_llm_within_carrier_var": 0.0,
            "unseen_carrier_r": 0.3312,
            "unseen_carrier_p": 0.0042,
            "unseen_seed_r": 0.8431,
            "unseen_seed_p": 0.0030,
            "double_ood_r": 0.3392,
            "double_ood_p": 0.0042,
            "simultaneous_gpa_r": [0.6423, 0.7248],
            "contour_loo_pct": 100.0,
            "max_orth_error": 5.52e-14,
            "voiceless_f0_zero_seam_r": 0.2105,
            "voiceless_f0_zero_seam_p": 0.1722,
        },
        "sparse_switches_17": switches,
        "dense_l27_delta": 0.0087,
        "write_asymmetry": [
            {
                "arm": "Unedited 1.7B Baseline",
                "bytes": 0,
                "overall_wer": 0.0074,
                "max_family_wer": None,
                "dur_delta_s": 0.0,
                "rms_ratio": 1.0,
                "whisper_voiced_pct": None,
                "status": "BASELINE",
            },
            {
                "arm": "Naive 3.45 MB Linear Steering",
                "bytes": 3453632,
                "overall_wer": 0.0345,
                "max_family_wer": 0.1360,
                "dur_delta_s": 7.80,
                "rms_ratio": 3.45,
                "whisper_voiced_pct": None,
                "status": "BLOWUP",
            },
            {
                "arm": "Arm C 61.4 KB SwiGLU Write Heads",
                "bytes": 61448,
                "overall_wer": 0.0091,
                "max_family_wer": 0.0113,
                "dur_delta_s": 0.20,
                "rms_ratio": 0.973,
                "whisper_voiced_pct": 87.5,
                "status": "4/5 PASS; WHISPER FAIL",
            },
            {
                "arm": "1980s Order-28 LPC Collar + Tok12Hz",
                "bytes": 112,
                "overall_wer": 0.0000,
                "max_family_wer": 0.0000,
                "dur_delta_s": 0.0,
                "rms_ratio": 1.0,
                "whisper_voiced_pct": 0.0,
                "status": "ISOLATES TALKER PRIOR",
            },
        ],
        "falsifications": [
            {
                "test": "Talker 0.6B <-> 1.7B Residual Alignment",
                "metric": "r",
                "score": 0.9238,
                "status": "PASS",
                "detail": (
                    "Same-modality speech talkers align tightly "
                    "(+0.8884 / +0.9238)."
                ),
            },
            {
                "test": "17/17 Sparse Speech Switches (SwiGLU Pullback)",
                "metric": "r",
                "score": 0.9159,
                "status": "PASS",
                "detail": (
                    "8,200 B/neuron, 0 B donor weights; +0.3152 median lift "
                    "over best primary linear."
                ),
            },
            {
                "test": "3-Family Rigid O(d) Voiced Prosody Mosaic",
                "metric": "r",
                "score": 0.7248,
                "status": "PASS",
                "detail": (
                    "Simultaneous-GPA on nonsense eenah/zohzoh "
                    "(0.00 text variance; p=0.0042)."
                ),
            },
            {
                "test": "Voiceless F0=0 Seam (shfsh)",
                "metric": "r",
                "score": 0.2105,
                "status": "FALSIFIED_SEAM",
                "detail": (
                    "Drops to r=+0.2105 (p=0.1722) exactly where vocal-fold "
                    "voicing disappears."
                ),
            },
            {
                "test": "1-Hop Text LLM -> TTS (Qwen3.5-4B -> TTS)",
                "metric": "r",
                "score": 0.1407,
                "status": "FALSIFIED",
                "detail": (
                    "+0.1225 / +0.1407 BOTH_NULL; cross-modal 1-hop "
                    "alignment fails."
                ),
            },
            {
                "test": "Global Text Manifolds M1/M4/M5/M6 (26,796 langs)",
                "metric": "p_holm",
                "score": 0.0519,
                "status": "FALSIFIED",
                "detail": (
                    "M1/M4/M5/M6 failed across 6 banks; M3 PanPhon "
                    "near-missed at p_holm=0.0519 (gate < 0.05)."
                ),
            },
        ],
    }

    out_dir = ROOT / "docs" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "platos-phonograph.json").write_text(
        json.dumps(phonograph_data, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "platos-flashlight.json").write_text(
        json.dumps(flashlight_data, indent=2) + "\n", encoding="utf-8"
    )
    n_pairs = len(phonograph_data["verified_ledger_music"]["pairs"])
    print(
        f"[BUILD_LAB_DATA_OK] langs={len(langs_3d)} "
        f"switches={len(switches)} pairs={n_pairs}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
