"""Spherical acoustic manifold operators and rigid O(d) alignment.

Implements the pure-NumPy geometric primitives shared by Plato's Flashlight
and Plato's Phonograph under Apache-2.0:
  - Unit-sphere normalization and geodesic angle measurement on S^(d-1).
  - Intrinsic spherical barycenter (tangent-space Karcher / Frechet mean).
  - Zero-skew rigid orthogonal Procrustes alignment Q in O(d).
  - Simultaneous Generalized Procrustes Analysis (Simultaneous-GPA).
  - Dual-weight SwiGLU pullback evaluation (8,200 B/neuron read-side switch).
  - Leave-One-Out (LOO) living-sister geodesic calibration against controls.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np


def unit_vec(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalize a 1D vector onto the unit hypersphere S^(d-1).

    Args:
        x: Input numeric array to flatten and normalize.
        eps: Norm floor below which a zero vector is returned.

    Returns:
        Flattened float64 unit vector, or a zero vector if ``||x|| < eps``.
    """
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    n = float(np.linalg.norm(arr))
    if n < eps:
        return np.zeros_like(arr, dtype=np.float64)
    return arr / n


def geodesic_angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    """Measure the great-circle angle in degrees between two vectors.

    Args:
        u: First vector in ambient Euclidean space.
        v: Second vector in ambient Euclidean space.

    Returns:
        Geodesic angle between ``unit_vec(u)`` and ``unit_vec(v)`` in degrees,
        bounded in ``[0.0, 180.0]``.
    """
    a = unit_vec(u)
    b = unit_vec(v)
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    return math.degrees(math.acos(dot))


def spherical_barycenter(
    vectors: Sequence[np.ndarray],
    weights: Sequence[float] | None = None,
    max_iter: int = 32,
    tol: float = 1e-9,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Compute the Riemannian Karcher mean on the unit hypersphere S^(d-1).

    Args:
        vectors: Non-empty sequence of ambient vectors to project and average.
        weights: Optional non-negative weights aligned with ``vectors``.
            Defaults to uniform weights when omitted.
        max_iter: Maximum tangent-space gradient iterations.
        tol: Stopping tolerance on the tangent step norm.

    Returns:
        Tuple ``(mu, meta)`` where ``mu`` is the unit-length Karcher mean and
        ``meta`` reports point count, iteration count, final step norm, and
        mean/max geodesic radius in degrees.

    Raises:
        ValueError: If ``vectors`` is empty.
    """
    pts = [unit_vec(v) for v in vectors]
    if not pts:
        raise ValueError("spherical_barycenter requires at least one vector")
    n = len(pts)
    if weights is None:
        w = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / max(float(np.sum(w)), 1e-12)

    X = np.stack(pts, axis=0)
    mu = unit_vec(w @ X)
    if float(np.linalg.norm(mu)) < 1e-12:
        mu = pts[0].copy()

    iters = 0
    step_norm = 0.0
    for it in range(1, max_iter + 1):
        iters = it
        dots = np.clip(X @ mu, -1.0, 1.0)
        thetas = np.arccos(dots)
        tang = X - dots[:, None] * mu[None, :]
        tang_norms = np.linalg.norm(tang, axis=1, keepdims=True)
        safe_scale = np.where(
            tang_norms > 1e-12,
            thetas[:, None] / np.maximum(tang_norms, 1e-12),
            0.0,
        )
        log_vecs = tang * safe_scale
        delta = w @ log_vecs
        step_norm = float(np.linalg.norm(delta))
        if step_norm < tol:
            break
        mu = unit_vec(
            math.cos(step_norm) * mu
            + math.sin(step_norm) * (delta / step_norm)
        )

    radii_deg = [geodesic_angle_deg(mu, p) for p in pts]
    meta = {
        "n_points": n,
        "iterations": iters,
        "final_step_norm": round(step_norm, 12),
        "mean_radius_deg": round(float(np.mean(radii_deg)), 4),
        "max_radius_deg": round(float(np.max(radii_deg)), 4),
    }
    return mu, meta


def orthogonal_procrustes(
    source_fit: np.ndarray,
    target_fit: np.ndarray,
    center: bool = True,
    force_proper_rotation: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Fit rigid O(d) (or SO(d)) map minimizing ``||(X-mx)Q - (Y-my)||_F^2``.

    Args:
        source_fit: 2D array of shape ``(n_samples, dim)`` in source space.
        target_fit: 2D array of shape ``(n_samples, dim)`` in target space.
        center: Whether to subtract column means before solving SVD.
        force_proper_rotation: If True, enforce ``det(Q) = +1`` (SO(d)).

    Returns:
        Tuple ``(Q, meta)`` where ``Q`` is the orthogonal matrix and ``meta``
        contains dimension, determinant, max orthogonality error, and means.

    Raises:
        ValueError: If inputs are not matching 2D matrices.
    """
    X = np.asarray(source_fit, dtype=np.float64)
    Y = np.asarray(target_fit, dtype=np.float64)
    if X.shape != Y.shape or X.ndim != 2:
        raise ValueError(
            f"Expected matching 2D matrices, got {X.shape} and {Y.shape}"
        )
    mx = X.mean(axis=0, keepdims=True) if center else np.zeros((1, X.shape[1]))
    my = Y.mean(axis=0, keepdims=True) if center else np.zeros((1, Y.shape[1]))
    Xc = X - mx
    Yc = Y - my
    M = Xc.T @ Yc
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    Q = U @ Vt
    if force_proper_rotation and np.linalg.det(Q) < 0:
        U[:, -1] *= -1.0
        Q = U @ Vt
    orth_err = float(np.max(np.abs(Q.T @ Q - np.eye(Q.shape[0]))))
    meta = {
        "dim": int(Q.shape[0]),
        "det": round(float(np.linalg.det(Q)), 6),
        "max_orthogonality_error": orth_err,
        "source_mean": mx.reshape(-1),
        "target_mean": my.reshape(-1),
    }
    return Q, meta


def simultaneous_gpa(
    views: Sequence[np.ndarray],
    max_iter: int = 30,
    tol: float = 1e-10,
) -> Tuple[np.ndarray, List[np.ndarray], Dict[str, Any]]:
    """Align two or more feature views into a shared rigid O(d) consensus.

    Args:
        views: Sequence of at least two 2D feature matrices with identical
            shape ``(n_samples, dim)``.
        max_iter: Maximum alternating Procrustes iterations.
        tol: Convergence threshold on consecutive objective change.

    Returns:
        Tuple ``(consensus, Qs, meta)`` with the consensus matrix, per-view
        orthogonal matrices, and convergence diagnostics.

    Raises:
        ValueError: If fewer than two views are supplied.
    """
    if len(views) < 2:
        raise ValueError("simultaneous_gpa requires at least 2 views")
    Xs = [
        np.asarray(v, dtype=np.float64) - np.mean(v, axis=0, keepdims=True)
        for v in views
    ]
    d = Xs[0].shape[1]
    Qs = [np.eye(d, dtype=np.float64) for _ in Xs]
    consensus = np.mean(Xs, axis=0)
    prev_obj = float("inf")
    iters = 0

    for it in range(1, max_iter + 1):
        iters = it
        aligned = []
        for idx, X in enumerate(Xs):
            Q, _ = orthogonal_procrustes(X, consensus, center=False)
            Qs[idx] = Q
            aligned.append(X @ Q)
        consensus = np.mean(aligned, axis=0)
        obj = float(
            np.mean([np.linalg.norm(A - consensus) ** 2 for A in aligned])
        )
        if abs(prev_obj - obj) < tol:
            break
        prev_obj = obj

    max_orth_err = max(
        float(np.max(np.abs(Q.T @ Q - np.eye(d)))) for Q in Qs
    )
    meta = {
        "n_views": len(views),
        "dim": d,
        "iterations": iters,
        "mean_squared_discrepancy": prev_obj,
        "max_orthogonality_error": max_orth_err,
    }
    return consensus, Qs, meta


def dual_weight_swiglu_pullback(
    host_hidden: np.ndarray,
    pullback_map: np.ndarray,
    donor_gate_row: np.ndarray,
    donor_up_row: np.ndarray,
) -> np.ndarray:
    """Evaluate a frozen donor SwiGLU switch inside host space.

    Given a linear map ``M`` (``d_donor x d_host``) and two donor weight rows
    ``(w_gate, w_up)``, pulls both rows back into host coordinates once:
    ``p_gate = M^T w_gate`` and ``p_up = M^T w_up`` (8,192 B in FP16 for
    ``d_host=2048``), then evaluates ``SiLU(h @ p_gate) * (h @ p_up)`` directly
    on frozen host activations with zero donor model loaded.

    Args:
        host_hidden: Host activations of shape ``(n_frames, d_host)``.
        pullback_map: Linear bridge matrix of shape ``(d_donor, d_host)``.
        donor_gate_row: Donor SwiGLU gate projection vector ``(d_donor,)``.
        donor_up_row: Donor SwiGLU up projection vector ``(d_donor,)``.

    Returns:
        1D float64 array of predicted donor switch activations per frame.
    """
    H = np.asarray(host_hidden, dtype=np.float64)
    M = np.asarray(pullback_map, dtype=np.float64)
    p_gate = M.T @ np.asarray(donor_gate_row, dtype=np.float64)
    p_up = M.T @ np.asarray(donor_up_row, dtype=np.float64)
    g = H @ p_gate
    silu_g = g / (1.0 + np.exp(-np.clip(g, -40.0, 40.0)))
    return silu_g * (H @ p_up)


def leave_one_out_sister_calibration(
    centroids: Mapping[str, np.ndarray],
    sister_group: Sequence[str],
    out_family_controls: Sequence[str],
) -> Dict[str, Any]:
    """Run Leave-One-Out geodesic calibration of a sister language group.

    Tests whether the spherical barycenter of remaining sister languages sits
    closer to each held-out sister than the mean distance to out-of-family
    control centroids.

    Args:
        centroids: Mapping from language identifier to embedding vector.
        sister_group: Sequence of related language identifiers to hold out.
        out_family_controls: Sequence of unrelated control identifiers.

    Returns:
        Summary dictionary reporting ``n_improved``, ``n_total``,
        ``mean_improvement_deg``, and per-language ``leave_one_out_tests``.
    """
    rows = []
    for held in sister_group:
        if held not in centroids:
            continue
        others = [
            centroids[s] for s in sister_group if s != held and s in centroids
        ]
        if not others:
            continue
        pred, _ = spherical_barycenter(others)
        d_sis = geodesic_angle_deg(centroids[held], pred)
        d_out = float(
            np.mean([
                geodesic_angle_deg(centroids[held], centroids[o])
                for o in out_family_controls
                if o in centroids
            ])
        )
        imp = d_out - d_sis
        rows.append({
            "held_out": held,
            "barycenter_geodesic_deg": round(d_sis, 3),
            "out_family_mean_deg": round(d_out, 3),
            "improvement_deg": round(imp, 3),
            "improved": bool(imp > 0),
        })
    mean_imp = (
        round(float(np.mean([r["improvement_deg"] for r in rows])), 3)
        if rows
        else 0.0
    )
    return {
        "n_improved": sum(1 for r in rows if r["improved"]),
        "n_total": len(rows),
        "mean_improvement_deg": mean_imp,
        "leave_one_out_tests": rows,
    }
