#!/usr/bin/env python3
"""Reproduce Track 03 and Track 27 blind script geometry probes on CPU.

Runs opaque-ID syllabary probes on Linear B, Cypriot, and Linear A alongside
blind morphology, 5th-c. BCE vowel syncope, and Tyrsenian affinity tests for
Etruscan and Lemnian, printing the combined JSON report to stdout.
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from platos_phonograph.script_manifold import (  # noqa: E402
    CYPRIOT_CORPUS,
    LINEAR_A_CORPUS,
    LINEAR_B_CORPUS,
    run_blind_etruscan_morphology,
    run_blind_syllabary_probe,
    run_cross_corpus_tyrsenian_test,
    run_syncope_shift_test,
)


def main() -> int:
    """Execute all Track 03 and Track 27 blind script probes and print JSON.

    Returns:
        Process exit code (``0`` on success).
    """
    report = {
        "track03_linear_b_positive_control": run_blind_syllabary_probe(
            LINEAR_B_CORPUS, evaluate_positive_control=True
        ),
        "track03_cypriot_positive_control": run_blind_syllabary_probe(
            CYPRIOT_CORPUS, evaluate_positive_control=True
        ),
        "track03_linear_a_blind_target": {
            **run_blind_syllabary_probe(
                LINEAR_A_CORPUS, evaluate_positive_control=False
            ),
            "honesty_boundary": (
                "NOT_KNOWABLE_FROM_DISTRIBUTIONAL_MANIFOLD_ALONE"
            ),
        },
        "track27_etruscan_blind_morphology": run_blind_etruscan_morphology(),
        "track27_etruscan_archaic_vs_late_syncope": run_syncope_shift_test(),
        "track27_tyrsenian_vs_ie_controls": run_cross_corpus_tyrsenian_test(),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
