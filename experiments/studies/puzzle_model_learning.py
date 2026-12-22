#!/usr/bin/env python3
"""Appendix D.1 (action model learning): Limited-data action model learning sweep on Puzzle 4x6.

Compares:
- Ours (GF(2) algebraic effect dictionary)
- Conditional-SAM (ICAPS 2024): standard safe vs. known-empty preconditions, k=1 vs. conj
- N-SAM linear effect learner (AAAI 2023): known-empty preconditions (+ hypercube convex-hull proof)

Evaluates across m in {1, 2, 4, 8, 16, 25, 32, 64, all} events per skill (20 draws per finite m)
on all strictly held-out guard transitions, plus structural exactness over all 2^24 states.
"""
from __future__ import annotations

import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_k, '1')

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import json
import pickle
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.studies.action_models import (
    learn_conditional_sam,
    learn_gf2,
    learn_nsam_linear,
    load_puzzle4x6_events,
    predict_csam_batch,
    predict_nsam_batch,
    verify_hypercube_convex_hull,
)

OUT_DIR = ROOT / 'results/studies/model_learning'
M_GRID: list[int | None] = [1, 2, 4, 8, 16, 25, 32, 64, None]
NUM_DRAWS = 20
SAVE_DRAW_LIMIT = 5  # Save draws 0..4 for Fast Downward planning evaluation

# Global worker state initialized once per process
_DATA: dict[str, Any] | None = None


def _init_worker():
    global _DATA
    _DATA = load_puzzle4x6_events()


def is_structurally_exact_csam(model: dict[str, Any], true_prototypes: np.ndarray) -> dict[str, Any]:
    """Check whether a Conditional-SAM model matches the true 2^24 XOR domain structurally."""
    n = model['n']
    exact_actions = 0
    missing_rules = 0
    spurious_pre = 0
    spurious_ante = 0
    disj_guards = 0

    for j in range(n):
        act = model['actions'][j]
        spurious_pre += int(act['spurious_pre'])
        spurious_ante += int(act['spurious_ante'])
        n_dg = len(act.get('disj_guards', []))
        disj_guards += n_dg
        supp_set = set(map(int, np.flatnonzero(true_prototypes[j])))
        expected_ells = set(supp_set) | {n + i for i in supp_set}
        actual_ells = {int(ell) for _, ell in act['rules']} if act['applicable'] else set()
        missing_rules += len(expected_ells - actual_ells)

        if not act['applicable'] or np.any(act['pre_mask']) or n_dg > 0:
            continue

        expected_rules = set()
        for i in supp_set:
            expected_rules.add((i, n + i))      # (~on_i) -> on_i
            expected_rules.add((n + i, i))      # (on_i) -> ~on_i

        actual_exact = set()
        action_ok = True
        for ante_mask, ell in act['rules']:
            ante_idx = np.flatnonzero(ante_mask)
            comp = (ell + n) % (2 * n)
            if len(ante_idx) == 1 and int(ante_idx[0]) == comp:
                actual_exact.add((int(ell), comp))
            else:
                action_ok = False
        if action_ok and actual_exact == expected_rules:
            exact_actions += 1

    return dict(
        exact_actions=exact_actions,
        exact_model=bool(exact_actions == n),
        mean_spurious_pre=spurious_pre / n,
        mean_spurious_ante=spurious_ante / n,
        mean_disj_guards=disj_guards / n,
        mean_missing_rules=max(missing_rules, 0) / n,
    )


def eval_gf2_on_guard(model: dict[str, Any], guard_by_skill: list[tuple[np.ndarray, np.ndarray]], true_prototypes: np.ndarray) -> dict[str, Any]:
    n = model['n']
    total = 0
    correct = 0
    exact_actions = 0
    for j, (b_pre, b_post) in enumerate(guard_by_skill):
        total += len(b_pre)
        if not model['learned'][j]:
            continue
        pred = b_pre ^ model['prototypes'][j]
        correct += int(np.sum(np.all(pred == b_post, axis=1)))
        if np.array_equal(model['prototypes'][j], true_prototypes[j]):
            exact_actions += 1
    exact_struct = bool(model['invertible'] and np.array_equal(model['prototypes'], true_prototypes))
    return dict(
        exact_model=float(exact_struct),
        exact_action_frac=exact_actions / n,
        guard_applicability=float(np.mean(model['learned'])),
        guard_transition_acc=correct / total,
        guard_transition_acc_unsafe=correct / total,
        guard_soundness_violations=0.0,
        mean_spurious_pre=0.0,
        mean_spurious_ante=0.0,
        mean_disj_guards=0.0,
        mean_missing_rules=float((n - exact_actions) * 2),
        mean_rank=float(model['rank']),
    )


def eval_csam_on_guard(model: dict[str, Any], guard_by_skill: list[tuple[np.ndarray, np.ndarray]], true_prototypes: np.ndarray) -> dict[str, Any]:
    struct = is_structurally_exact_csam(model, true_prototypes)
    total = 0
    app_count = 0
    correct = 0
    violations = 0
    for j, (b_pre, b_post) in enumerate(guard_by_skill):
        total += len(b_pre)
        app, pred = predict_csam_batch(model, b_pre, j)
        match = np.all(pred == b_post, axis=1)
        app_count += int(np.sum(app))
        correct += int(np.sum(app & match))
        violations += int(np.sum(app & (~match)))
    return dict(
        exact_model=float(struct['exact_model']),
        exact_action_frac=struct['exact_actions'] / model['n'],
        guard_applicability=app_count / total,
        guard_transition_acc=correct / total,
        guard_transition_acc_unsafe=correct / total,
        guard_soundness_violations=float(violations),
        mean_spurious_pre=struct['mean_spurious_pre'],
        mean_spurious_ante=struct['mean_spurious_ante'],
        mean_disj_guards=struct['mean_disj_guards'],
        mean_missing_rules=struct['mean_missing_rules'],
        mean_rank=float('nan'),
    )


def eval_nsam_on_guard(model: dict[str, Any], guard_by_skill: list[tuple[np.ndarray, np.ndarray]], true_prototypes: np.ndarray) -> dict[str, Any]:
    n = model['n']
    total = 0
    app_safe = 0
    correct_safe = 0
    correct_unsafe = 0
    violations = 0
    exact_actions = 0
    for j, (b_pre, b_post) in enumerate(guard_by_skill):
        total += len(b_pre)
        app, pred, _ = predict_nsam_batch(model, b_pre, j, require_safe=True)
        match_safe = np.all(pred == b_post, axis=1)
        app_safe += int(np.sum(app))
        correct_safe += int(np.sum(app & match_safe))
        violations += int(np.sum(app & (~match_safe)))

        _, pred_u, _ = predict_nsam_batch(model, b_pre, j, require_safe=False)
        correct_unsafe += int(np.sum(np.all(pred_u == b_post, axis=1)))

        # Check exact matrix recovery W = [A_j^T; c_j^T] where A_j = -2*diag(e_j), c_j = e_j
        if model['exact_safe'][j]:
            e = true_prototypes[j].astype(np.float64)
            W_expected = np.vstack([-2.0 * np.diag(e), e[None, :]])
            if np.max(np.abs(model['weights'][j] - W_expected)) < 1e-6:
                exact_actions += 1

    return dict(
        exact_model=float(exact_actions == n),
        exact_action_frac=exact_actions / n,
        guard_applicability=app_safe / total,
        guard_transition_acc=correct_safe / total,
        guard_transition_acc_unsafe=correct_unsafe / total,
        guard_soundness_violations=float(violations),
        mean_spurious_pre=0.0,
        mean_spurious_ante=0.0,
        mean_disj_guards=0.0,
        mean_missing_rules=0.0,
        mean_rank=float(np.mean(model['ranks'])),
    )


def run_one_draw(task: tuple[int | None, int]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    m_val, draw_idx = task
    assert _DATA is not None
    n = _DATA['n']
    fit_by_skill = _DATA['fit_by_skill']
    guard_by_skill = _DATA['guard_by_skill']
    true_prototypes = _DATA['prototypes']

    m_label = 'all' if m_val is None else str(m_val)
    if m_val is None:
        sampled = fit_by_skill
    else:
        ss = np.random.SeedSequence([20261121, 101, m_val, draw_idx])
        rng = np.random.default_rng(ss)
        sampled = []
        for b_pre, b_post in fit_by_skill:
            idx = rng.choice(len(b_pre), size=m_val, replace=False)
            sampled.append((b_pre[idx], b_post[idx]))

    rows = []
    saved_models: dict[str, Any] = {}

    gf2 = learn_gf2(sampled, n=n)
    rows.append(dict(method='ours_gf2', m=m_label, m_num=len(sampled[0][0]) if m_val is None else m_val, draw=draw_idx,
                     **eval_gf2_on_guard(gf2, guard_by_skill, true_prototypes)))

    csam_configs = [
        ('csam_official_safe_k1', False, 'k1', True),
        ('csam_official_empty_k1', True, 'k1', True),
        ('csam_std_k1', False, 'k1', False),
        ('csam_std_conj', False, 'conj', False),
        ('csam_empty_k1', True, 'k1', False),
        ('csam_empty_conj', True, 'conj', False),
    ]
    for name, empty_pre, ante_mode, strict_guards in csam_configs:
        cm = learn_conditional_sam(
            sampled,
            n=n,
            known_empty_pre=empty_pre,
            antecedent_mode=ante_mode,
            strict_safety_guards=strict_guards,
        )
        rows.append(dict(method=name, m=m_label, m_num=len(sampled[0][0]) if m_val is None else m_val, draw=draw_idx,
                         **eval_csam_on_guard(cm, guard_by_skill, true_prototypes)))
        if draw_idx < SAVE_DRAW_LIMIT and name in ('csam_official_safe_k1', 'csam_official_empty_k1', 'csam_std_k1', 'csam_empty_k1'):
            saved_models[f'{name}_m{m_label}_d{draw_idx}'] = cm

    nsam = learn_nsam_linear(sampled, n=n)
    rows.append(dict(method='nsam_linear_empty', m=m_label, m_num=len(sampled[0][0]) if m_val is None else m_val, draw=draw_idx,
                     **eval_nsam_on_guard(nsam, guard_by_skill, true_prototypes)))

    return rows, saved_models


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--workers', type=int, default=16)
    args = p.parse_args()

    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    saved_dir = OUT_DIR / 'saved_models'
    saved_dir.mkdir(parents=True, exist_ok=True)

    data = load_puzzle4x6_events()
    # Verify hypercube convex-hull geometry on full fit vs guard pre-states (per skill 0 and pooled)
    fit_all_pre = np.concatenate([x[0] for x in data['fit_by_skill']], axis=0)
    guard_all_pre = np.concatenate([x[0] for x in data['guard_by_skill']], axis=0)
    hull_all = verify_hypercube_convex_hull(fit_all_pre, guard_all_pre[:2000])
    hull_skill0 = verify_hypercube_convex_hull(data['fit_by_skill'][0][0], data['guard_by_skill'][0][0])

    tasks = []
    for m_val in M_GRID:
        draws = 1 if m_val is None else NUM_DRAWS
        for d in range(draws):
            tasks.append((m_val, d))

    all_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, 24)), initializer=_init_worker) as pool:
        for rows, saved_models in pool.map(run_one_draw, tasks):
            all_rows.extend(rows)
            for key, model in saved_models.items():
                with gzip.open(saved_dir / f'{key}.pkl.gz', 'wb', compresslevel=1) as f:
                    pickle.dump(model, f, protocol=5)

    # Save per-draw CSV
    per_draw_path = OUT_DIR / 'per_draw.csv.gz'
    fields = list(all_rows[0].keys())
    with gzip.open(per_draw_path, 'wt', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(all_rows)

    # Aggregate summary by (method, m)
    methods_order = [
        'ours_gf2',
        'csam_official_safe_k1',
        'csam_official_empty_k1',
        'csam_std_k1',
        'csam_std_conj',
        'csam_empty_k1',
        'csam_empty_conj',
        'nsam_linear_empty',
    ]
    m_labels = ['all' if m is None else str(m) for m in M_GRID]
    summary_rows = []
    for method in methods_order:
        for m_label in m_labels:
            sub = [r for r in all_rows if r['method'] == method and r['m'] == m_label]
            assert sub
            rec = dict(method=method, m=m_label, draws=len(sub))
            for col in (
                'exact_model', 'exact_action_frac', 'guard_applicability',
                'guard_transition_acc', 'guard_transition_acc_unsafe', 'guard_soundness_violations',
                'mean_spurious_pre', 'mean_spurious_ante', 'mean_disj_guards', 'mean_missing_rules',
            ):
                vals = np.array([float(r[col]) for r in sub], dtype=np.float64)
                rec[f'{col}_mean'] = float(np.mean(vals))
                rec[f'{col}_sd'] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            summary_rows.append(rec)

    summary_csv = OUT_DIR / 'summary.csv'
    with summary_csv.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    summary_json = dict(
        complete=True,
        fit_counts_min_max=[int(min(data['fit_counts'])), int(max(data['fit_counts']))],
        guard_counts_total=int(sum(data['guard_counts'])),
        hypercube_convex_hull_all_fit=hull_all,
        hypercube_convex_hull_skill0=hull_skill0,
        m_grid=m_labels,
        num_draws=NUM_DRAWS,
        wall_seconds=time.monotonic() - t0,
        rows=summary_rows,
    )
    (OUT_DIR / 'summary.json').write_text(json.dumps(summary_json, indent=2) + '\n')

    # Print crisp table
    print(f'MODEL_LEARNING_COMPLETE in {summary_json["wall_seconds"]:.1f}s | guard_total={summary_json["guard_counts_total"]}')
    print('Hypercube convex hull check (pooled fit vs 2k guard):', hull_all)
    print('Hypercube convex hull check (skill 0 fit vs guard):', hull_skill0)
    print('\nMethod                  | m    | ExactModel | GuardAcc | GuardApp | Viol | SpurPre | DisjGrd | SpurAnte')
    for r in summary_rows:
        print(
            f"{r['method']:23s} | {r['m']:4s} | {100*r['exact_model_mean']:9.1f}% | "
            f"{100*r['guard_transition_acc_mean']:7.2f}% | {100*r['guard_applicability_mean']:7.2f}% | "
            f"{r['guard_soundness_violations_mean']:4.0f} | {r['mean_spurious_pre_mean']:7.2f} | "
            f"{r['mean_disj_guards_mean']:7.2f} | {r['mean_spurious_ante_mean']:8.2f}"
        )


if __name__ == '__main__':
    main()
