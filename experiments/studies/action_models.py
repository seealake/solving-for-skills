"""Action-model learning and event data for the 4x6 Puzzle board.

Implements:
- Puzzle 4x6 fit/guard event loading with bit-exact verification against frozen artifacts.
- GF(2) algebraic effect dictionary learner (Ours).
- Conditional-SAM (Mordoch, Scala, Stern, & Juba, ICAPS 2024) in four variants:
  standard safe vs. known-empty preconditions x k=1 vs. conjunctive antecedents.
- N-SAM linear effect regression (Mordoch, Juba, & Stern, AAAI 2023) plus
  hypercube extreme-point diagnostic for convex-hull preconditions.
- Vectorized transition evaluation and PDDL export.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.puzzle_execution import gf2_inverse


DATA_DIR = ROOT / 'results/puzzle_skill_iql/data/puzzle_4x6'
MANIFEST_PATH = ROOT / 'examples/puzzle_data/puzzle_4x6/data_description.json'


def unpack_bits(masks: np.ndarray, n: int = 24) -> np.ndarray:
    dtype = np.uint64 if n > 32 else np.uint32
    arr = np.asarray(masks, dtype=dtype)
    shifts = np.arange(n, dtype=dtype)
    return ((arr[..., None] >> shifts) & 1).astype(np.uint8)


def pack_bits(bits: np.ndarray) -> np.ndarray:
    arr = np.asarray(bits)
    dtype = np.uint64 if arr.shape[-1] > 32 else np.uint32
    arr = arr.astype(dtype, copy=False)
    shifts = np.arange(arr.shape[-1], dtype=dtype)
    return (arr * (dtype(1) << shifts)).sum(axis=-1, dtype=dtype)


def gf2_rank(matrix: np.ndarray) -> int:
    """Compute rank of binary matrix over GF(2)."""
    m = (np.asarray(matrix, dtype=np.uint8) & 1).copy()
    rows, cols = m.shape
    r = 0
    for c in range(cols):
        pivots = np.flatnonzero(m[r:, c])
        if len(pivots) == 0:
            continue
        p = r + int(pivots[0])
        if p != r:
            m[[r, p]] = m[[p, r]]
        elim = np.flatnonzero(m[:, c])
        for rr in elim:
            if rr != r:
                m[rr] ^= m[r]
        r += 1
        if r == rows:
            break
    return r


def load_puzzle4x6_events() -> dict[str, Any]:
    """Load fit and held-out guard single-event transitions (b_pre, j, b_post)."""
    manifest = json.loads(MANIFEST_PATH.read_text())
    dict_path = DATA_DIR / 'dictionary.npz' if (DATA_DIR / 'dictionary.npz').exists() else ROOT / 'examples/puzzle_data/puzzle_4x6/effect_dictionary.npz'
    with np.load(dict_path) as d:
        prototypes = np.asarray(d['prototypes'], dtype=np.uint8)
        inverse = np.asarray(d['inverse'], dtype=np.uint8)
    n = len(prototypes)
    assert n == 24
    assert np.array_equal((inverse @ prototypes.T) & 1, np.eye(n, dtype=np.uint8))

    semantics = np.load(DATA_DIR / 'semantics.npy', mmap_mode='r')
    with np.load(DATA_DIR / 'events.npz') as ev:
        ends = np.asarray(ev['ends'], dtype=np.int64)
        labels = np.asarray(ev['labels'], dtype=np.int16)
        episodes = np.asarray(ev['episodes'], dtype=np.int32)
        ep_starts = np.asarray(ev['episode_starts'], dtype=np.int64)

    # Verify every event satisfies b[end-1] ^ b[end] == prototypes[label] and stays inside trajectory
    assert np.all(ends > ep_starts[episodes]), 'Event crosses episode boundary'
    pre_packed = np.asarray(semantics[ends - 1], dtype=np.uint32)
    post_packed = np.asarray(semantics[ends], dtype=np.uint32)
    proto_packed = pack_bits(prototypes)
    assert np.array_equal(pre_packed ^ post_packed, proto_packed[labels])

    fit_ids = np.array([row['trajectory_id'] for row in manifest['role_trajectories']['fit']], dtype=np.int32)
    guard_ids = np.array([row['trajectory_id'] for row in manifest['role_trajectories']['guard']], dtype=np.int32)
    fit_mask = np.isin(episodes, fit_ids)
    guard_mask = np.isin(episodes, guard_ids)
    assert not np.any(fit_mask & guard_mask)

    def by_skill(mask: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
        idx = np.flatnonzero(mask)
        b_pre = unpack_bits(pre_packed[idx], n)
        b_post = unpack_bits(post_packed[idx], n)
        lbl = labels[idx]
        out = []
        for j in range(n):
            m = lbl == j
            out.append((b_pre[m], b_post[m]))
        return out

    fit_by_skill = by_skill(fit_mask)
    guard_by_skill = by_skill(guard_mask)
    return dict(
        n=n,
        prototypes=prototypes,
        inverse=inverse,
        fit_by_skill=fit_by_skill,
        guard_by_skill=guard_by_skill,
        fit_counts=[len(x[0]) for x in fit_by_skill],
        guard_counts=[len(x[0]) for x in guard_by_skill],
    )


def build_oracle_puzzle_model(prototypes: np.ndarray) -> dict[str, Any]:
    """Construct exact Conditional-SAM representation of the true Puzzle XOR domain."""
    prototypes = np.asarray(prototypes, dtype=np.uint8)
    n = len(prototypes)
    actions = []
    for j in range(n):
        rules = []
        for i in np.flatnonzero(prototypes[j]):
            # Toggle i: (when (~p_i) p_i) and (when (p_i) ~p_i)
            ante_pos = np.zeros(2 * n, dtype=bool)
            ante_pos[n + i] = True  # not on_i
            rules.append((ante_pos, int(i)))
            ante_neg = np.zeros(2 * n, dtype=bool)
            ante_neg[i] = True  # on_i
            rules.append((ante_neg, int(n + i)))
        actions.append(dict(
            applicable=True,
            pre_mask=np.zeros(2 * n, dtype=bool),
            rules=rules,
            disj_guards=[],
            spurious_pre=0,
            spurious_ante=0,
        ))
    model = dict(kind='oracle_pddl', n=n, actions=actions, known_empty_pre=True, antecedent_mode='k1')
    model['model_hash'] = compute_model_hash(model)
    return model


def learn_gf2(transitions_by_skill: list[tuple[np.ndarray, np.ndarray]], n: int = 24) -> dict[str, Any]:
    """Learn GF(2) effect dictionary E and inverse D from local transitions."""
    prototypes = np.zeros((n, n), dtype=np.uint8)
    learned = np.zeros(n, dtype=bool)
    consistent = np.zeros(n, dtype=bool)
    for j, (b_pre, b_post) in enumerate(transitions_by_skill):
        if len(b_pre) == 0:
            continue
        deltas = (b_pre ^ b_post) & 1
        first = deltas[0]
        if np.all(deltas == first):
            prototypes[j] = first
            learned[j] = True
            consistent[j] = True
        else:
            consistent[j] = False

    rank = gf2_rank(prototypes) if np.all(learned) else gf2_rank(prototypes[learned])
    invertible = bool(np.all(learned) and np.all(consistent) and rank == n)
    inverse = gf2_inverse(prototypes.T) if invertible else None
    return dict(
        kind='gf2',
        n=n,
        prototypes=prototypes,
        inverse=inverse,
        learned=learned,
        consistent=consistent,
        rank=int(rank),
        invertible=invertible,
    )


def bits_to_literals(bits: np.ndarray) -> np.ndarray:
    """Convert shape (..., n) binary array to (..., 2n) literal array [pos_0..n-1, neg_0..n-1]."""
    b = np.asarray(bits, dtype=bool)
    return np.concatenate([b, ~b], axis=-1)


def learn_conditional_sam(
    transitions_by_skill: list[tuple[np.ndarray, np.ndarray]],
    n: int = 24,
    *,
    known_empty_pre: bool = False,
    antecedent_mode: str = 'k1',
    strict_safety_guards: bool = False,
) -> dict[str, Any]:
    """Learn safe PDDL domain with conditional effects (Mordoch, Scala, Stern, & Juba, ICAPS 2024).

    Args:
        transitions_by_skill: list of (B_pre, B_post) arrays per action j.
        n: number of propositional variables.
        known_empty_pre: if True, bypass conservative precondition intersection (Pre(j) = empty).
        antecedent_mode: 'k1' (single-literal PosAnte candidates) or 'conj' (general conjunctive
            intersection over T^+(ell), used only in the relaxed variant without disjunctive guards).
        strict_safety_guards: if True, implement full Algorithm 1 + Algorithm 2 (BuildActionModel
            lines 1-16 of ICAPS 2024, arXiv:2403.15251v1), including the {true} antecedent and
            disjunctive safety preconditions (l v NotAnte v Ante) / (l v NotAnte).
    """
    if antecedent_mode not in ('k1', 'conj'):
        raise ValueError(f'Unknown antecedent_mode: {antecedent_mode}')
    if strict_safety_guards and antecedent_mode != 'k1':
        raise ValueError("strict_safety_guards=True is only supported with antecedent_mode='k1'")

    actions = []
    for j, (b_pre, b_post) in enumerate(transitions_by_skill):
        m = len(b_pre)
        if m == 0:
            actions.append(dict(
                applicable=False,
                pre_mask=np.ones(2 * n, dtype=bool),  # unsatisfiable
                rules=[],
                disj_guards=[],
                spurious_pre=2 * n,
                spurious_ante=0,
            ))
            continue

        L_pre = bits_to_literals(b_pre)    # (m, 2n)
        L_post = bits_to_literals(b_post)  # (m, 2n)

        if known_empty_pre:
            pre_mask = np.zeros(2 * n, dtype=bool)
        else:
            pre_mask = np.all(L_pre, axis=0)

        rules = []
        disj_guards: list[dict[str, Any]] = []
        spurious_ante = 0

        if strict_safety_guards:
            # Exact Algorithm 1 + Algorithm 2 of Mordoch, Scala, Stern, & Juba (ICAPS 2024) for k=1
            must_be_result = np.any((~L_pre) & L_post, axis=0)  # Rule 3: l in s' \ s
            not_post = ~L_post                                   # (m, 2n)
            is_add = (~L_pre) & L_post                           # (m, 2n)
            # Rule 2: l not in s' removes c in s and removes trivial {true}
            rule2_elim = (not_post.T.astype(np.int32) @ L_pre.astype(np.int32)) > 0
            rule2_elim_true = np.any(not_post, axis=0)
            # Rule 4: l in s' \ s removes c not in s (never eliminates {true})
            rule4_elim = (is_add.T.astype(np.int32) @ (~L_pre).astype(np.int32)) > 0

            pos_ante = (~rule2_elim) & (~rule4_elim)
            pos_ante_true = ~rule2_elim_true

            for ell in range(2 * n):
                if pre_mask[ell]:
                    continue
                pa_lits = np.flatnonzero(pos_ante[ell] & (~pre_mask))
                has_true = bool(pos_ante_true[ell])
                if not has_true and len(pa_lits) == 0:
                    continue

                if must_be_result[ell]:
                    ante_mask = np.zeros(2 * n, dtype=bool)
                    ante_mask[pa_lits] = True
                    rules.append((ante_mask, ell))
                    comp = (ell + n) % (2 * n)
                    extra = int(np.sum(ante_mask)) - (1 if ante_mask[comp] else 0)
                    spurious_ante += max(extra, 0)

                    num_clauses = int(has_true) + len(pa_lits)
                    if num_clauses > 1:
                        guard_pa = [int(x) for x in pa_lits if not (has_true and int(x) == comp)]
                        # If PA == {true, ~ell}, (ell v False v ~ell) simplifies to tautology True
                        if len(guard_pa) > 0:
                            disj_guards.append(dict(
                                lit=int(ell),
                                has_true=has_true,
                                pa_lits=guard_pa,
                                is_result=True,
                            ))
                else:
                    if has_true:
                        disj_guards.append(dict(
                            lit=int(ell),
                            has_true=True,
                            pa_lits=[int(x) for x in pa_lits],
                            is_result=False,
                        ))
                    else:
                        # Unit propagation (Alg. 2 line 9): (ell v (~ell & R)) == (ell v R);
                        # if PA == {ell} then (ell v ~ell) is a tautology and drops out.
                        guard_pa = [int(x) for x in pa_lits if int(x) != ell]
                        if len(guard_pa) > 0:
                            disj_guards.append(dict(
                                lit=int(ell),
                                has_true=False,
                                pa_lits=guard_pa,
                                is_result=False,
                            ))
        else:
            for ell in range(2 * n):
                is_add = (~L_pre[:, ell]) & L_post[:, ell]
                if not np.any(is_add):
                    continue
                T_plus = L_pre[is_add]
                T_minus = L_pre[~L_post[:, ell]]

                common_plus = np.all(T_plus, axis=0)
                if antecedent_mode == 'conj':
                    # Check soundness against T_minus
                    if len(T_minus) > 0:
                        # A falsifier violates soundness iff ALL literals in common_plus hold in T_minus row
                        if np.any(np.all(T_minus[:, common_plus], axis=1)):
                            continue
                    # Strip literals already enforced by pre_mask for clean PDDL
                    ante_mask = common_plus & (~pre_mask)
                    rules.append((ante_mask, ell))
                    # Count literals beyond the single complementary literal of ell
                    comp = (ell + n) % (2 * n)
                    extra = int(np.sum(ante_mask)) - (1 if ante_mask[comp] else 0)
                    spurious_ante += max(extra, 0)
                else:
                    # k1: safe size-1 literals S_1(ell) = (cap T_plus) \ (cup T_minus)
                    if len(T_minus) > 0:
                        any_minus = np.any(T_minus, axis=0)
                        safe_lits = common_plus & (~any_minus)
                    else:
                        safe_lits = common_plus.copy()
                    if not np.any(safe_lits):
                        # No size-1 safe antecedent can separate T_plus from T_minus
                        continue
                    ante_mask = safe_lits & (~pre_mask)
                    rules.append((ante_mask, ell))
                    comp = (ell + n) % (2 * n)
                    extra = int(np.sum(ante_mask)) - (1 if ante_mask[comp] else 0)
                    spurious_ante += max(extra, 0)

        actions.append(dict(
            applicable=True,
            pre_mask=pre_mask,
            rules=rules,
            disj_guards=disj_guards,
            spurious_pre=int(np.sum(pre_mask)),
            spurious_ante=int(spurious_ante),
        ))

    if strict_safety_guards:
        kind = f'csam_official_{"empty" if known_empty_pre else "safe"}_{antecedent_mode}'
    else:
        kind = f'csam_{"empty" if known_empty_pre else "std"}_{antecedent_mode}'
    model = dict(
        kind=kind,
        n=n,
        actions=actions,
        known_empty_pre=known_empty_pre,
        antecedent_mode=antecedent_mode,
        strict_safety_guards=strict_safety_guards,
    )
    model['model_hash'] = compute_model_hash(model)
    return model


def predict_csam_batch(model: dict[str, Any], b_pre: np.ndarray, action_idx: int) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Conditional-SAM state transition prediction.

    Returns:
        applicable: bool array (N,)
        b_post: uint8 array (N, n)
    """
    n = model['n']
    act = model['actions'][action_idx]
    b = np.asarray(b_pre, dtype=np.uint8)
    single = b.ndim == 1
    if single:
        b = b[None, :]
    N = len(b)
    if not act['applicable']:
        out_app = np.zeros(N, dtype=bool)
        out_b = b.copy()
        return (bool(out_app[0]), out_b[0]) if single else (out_app, out_b)

    L = bits_to_literals(b)  # (N, 2n)
    pre_mask = act['pre_mask']
    if np.any(pre_mask):
        applicable = np.all(L[:, pre_mask], axis=1)
    else:
        applicable = np.ones(N, dtype=bool)

    for g in act.get('disj_guards', []):
        ell = g['lit']
        pa = g['pa_lits']
        has_true = g['has_true']
        if g['is_result']:
            ante_holds = np.all(L[:, pa], axis=1) if len(pa) > 0 else np.ones(N, dtype=bool)
            if has_true:
                not_ante_holds = np.zeros(N, dtype=bool)
            else:
                not_ante_holds = np.all(~L[:, pa], axis=1) if len(pa) > 0 else np.ones(N, dtype=bool)
            applicable &= (L[:, ell] | not_ante_holds | ante_holds)
        else:
            if has_true:
                not_ante_holds = np.zeros(N, dtype=bool)
            else:
                not_ante_holds = np.all(~L[:, pa], axis=1) if len(pa) > 0 else np.ones(N, dtype=bool)
            applicable &= (L[:, ell] | not_ante_holds)

    add_pos = np.zeros((N, n), dtype=bool)
    add_neg = np.zeros((N, n), dtype=bool)
    for ante_mask, ell in act['rules']:
        if np.any(ante_mask):
            fires = np.all(L[:, ante_mask], axis=1)
        else:
            fires = np.ones(N, dtype=bool)
        fires = fires & applicable
        if ell < n:
            add_pos[:, ell] |= fires
        else:
            add_neg[:, ell - n] |= fires

    # Consistency check: contradictory effects should never fire simultaneously
    conflict = add_pos & add_neg
    if np.any(conflict):
        raise RuntimeError(f'Contradictory conditional effects fired in action {action_idx}')

    b_out = b.copy()
    b_out[add_pos] = 1
    b_out[add_neg] = 0
    if single:
        return bool(applicable[0]), b_out[0]
    return applicable, b_out


def export_pddl(model: dict[str, Any], init_bits: np.ndarray, goal_bits: np.ndarray, domain_name: str = 'puzzle') -> tuple[str, str]:
    """Export Conditional-SAM / Oracle model and instance to standard PDDL."""
    n = model['n']
    init_b = np.asarray(init_bits, dtype=np.uint8)
    goal_b = np.asarray(goal_bits, dtype=np.uint8)
    assert init_b.shape == (n,) and goal_b.shape == (n,)

    def lit_str(ell: int) -> str:
        return f'(on_{ell})' if ell < n else f'(not (on_{ell - n}))'

    def neg_lit_str(ell: int) -> str:
        return lit_str((ell + n) % (2 * n))

    preds = ' '.join(f'(on_{i})' for i in range(n))
    has_disj = any(bool(act.get('disj_guards')) for act in model['actions'] if act['applicable'])
    actions_pddl = []
    for j, act in enumerate(model['actions']):
        if not act['applicable']:
            continue
        pre_clauses = [lit_str(idx) for idx in np.flatnonzero(act['pre_mask'])]
        for g in act.get('disj_guards', []):
            ell_s = lit_str(g['lit'])
            pa = g['pa_lits']
            pa_set = set(pa)
            has_comp_pair = any(((c + n) % (2 * n)) in pa_set for c in pa)
            if g['is_result']:
                if len(pa) == 0:
                    continue
                disjuncts = [ell_s]
                if not g['has_true'] and not has_comp_pair:
                    disjuncts.append(ante_str_join([neg_lit_str(c) for c in pa]))
                if not has_comp_pair:
                    disjuncts.append(ante_str_join([lit_str(c) for c in pa]))
                pre_clauses.append(disjuncts[0] if len(disjuncts) == 1 else f'(or {" ".join(disjuncts)})')
            else:
                if g['has_true'] or has_comp_pair:
                    pre_clauses.append(ell_s)
                elif len(pa) > 0:
                    pre_clauses.append(f'(or {ell_s} {ante_str_join([neg_lit_str(c) for c in pa])})')
        pre_str = f'(and {" ".join(pre_clauses)})' if pre_clauses else '(and)'

        eff_strs = []
        for ante_mask, ell in act['rules']:
            ante_idx = np.flatnonzero(ante_mask)
            if len(ante_idx) == 0:
                eff_strs.append(lit_str(ell))
            else:
                ante_str = ante_str_join([lit_str(idx) for idx in ante_idx])
                eff_strs.append(f'(when {ante_str} {lit_str(ell)})')
        eff_body = f'(and {" ".join(eff_strs)})' if eff_strs else '(and)'
        actions_pddl.append(
            f'  (:action act_{j}\n'
            f'    :parameters ()\n'
            f'    :precondition {pre_str}\n'
            f'    :effect {eff_body})'
        )

    req = ':strips :conditional-effects :negative-preconditions'
    if has_disj:
        req += ' :disjunctive-preconditions'
    domain_pddl = (
        f'(define (domain {domain_name})\n'
        f'  (:requirements {req})\n'
        f'  (:predicates {preds})\n'
        + '\n'.join(actions_pddl) + '\n)\n'
    )
    init_lits = ' '.join(f'(on_{i})' for i in range(n) if init_b[i] == 1)
    goal_lits = ' '.join(f'(on_{i})' if goal_b[i] == 1 else f'(not (on_{i}))' for i in range(n))
    problem_pddl = (
        f'(define (problem p_{domain_name})\n'
        f'  (:domain {domain_name})\n'
        f'  (:init {init_lits})\n'
        f'  (:goal (and {goal_lits})))\n'
    )
    return domain_pddl, problem_pddl


def ante_str_join(lits: list[str]) -> str:
    if len(lits) == 1:
        return lits[0]
    return f'(and {" ".join(lits)})'


def compute_model_hash(model: dict[str, Any]) -> str:
    h = hashlib.sha256()
    h.update(f"{model['kind']}:{model['n']}:".encode())
    for j, act in enumerate(model['actions']):
        h.update(f"a{j}:{int(act['applicable'])}:".encode())
        h.update(np.packbits(act['pre_mask']).tobytes())
        for ante, ell in act['rules']:
            h.update(int(ell).to_bytes(2, 'little'))
            h.update(np.packbits(ante).tobytes())
        if act.get('disj_guards'):
            h.update(f'dg:{len(act["disj_guards"])}:'.encode())
            for g in act['disj_guards']:
                h.update(
                    f"{g['lit']}:{int(g['has_true'])}:{int(g['is_result'])}:{','.join(map(str, g['pa_lits']))};".encode()
                )
    return h.hexdigest()[:24]


def learn_nsam_linear(transitions_by_skill: list[tuple[np.ndarray, np.ndarray]], n: int = 24) -> dict[str, Any]:
    """N-SAM linear effect regressor (Mordoch, Juba, & Stern, AAAI 2023) with known empty preconditions.

    Solves Delta b = A_j b + c_j via [B_pre, 1] W_j = B_post - B_pre.
    Requires rank([B_pre, 1]) == n + 1 for unique safe linear identification.
    """
    weights = []
    ranks = []
    exact_safe = []
    max_train_errs = []

    for j, (b_pre, b_post) in enumerate(transitions_by_skill):
        m = len(b_pre)
        if m == 0:
            weights.append(np.zeros((n + 1, n), dtype=np.float64))
            ranks.append(0)
            exact_safe.append(False)
            max_train_errs.append(float('inf'))
            continue
        X = np.hstack([b_pre.astype(np.float64), np.ones((m, 1), dtype=np.float64)])
        delta = b_post.astype(np.float64) - b_pre.astype(np.float64)
        r = int(np.linalg.matrix_rank(X))
        W, *_ = np.linalg.lstsq(X, delta, rcond=None)
        err = float(np.max(np.abs(X @ W - delta)))
        is_safe = bool(r == n + 1 and err < 1e-6)
        weights.append(W)
        ranks.append(r)
        exact_safe.append(is_safe)
        max_train_errs.append(err)

    return dict(
        kind='nsam_linear_empty',
        n=n,
        weights=weights,
        ranks=ranks,
        exact_safe=exact_safe,
        max_train_errs=max_train_errs,
        all_exact_safe=bool(all(exact_safe)),
    )


def predict_nsam_batch(model: dict[str, Any], b_pre: np.ndarray, action_idx: int, *, require_safe: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict post-state under N-SAM linear regression.

    Returns:
        applicable: bool array (N,) — True iff require_safe=False or action is exact_safe
        b_pred: uint8 array (N, n) — rounded predicted bits
        integrality_err: float array (N,) — max |raw_pred - round(raw_pred)|
    """
    b = np.asarray(b_pre, dtype=np.float64)
    single = b.ndim == 1
    if single:
        b = b[None, :]
    N = len(b)
    if require_safe and not model['exact_safe'][action_idx]:
        app = np.zeros(N, dtype=bool)
        b_out = b.astype(np.uint8)
        err = np.full(N, float('inf'), dtype=np.float64)
        return (bool(app[0]), b_out[0], float(err[0])) if single else (app, b_out, err)

    X = np.hstack([b, np.ones((N, 1), dtype=np.float64)])
    raw = b + X @ model['weights'][action_idx]
    rounded = np.rint(raw)
    err = np.max(np.abs(raw - rounded), axis=1)
    in_bounds = np.all((rounded >= 0.0) & (rounded <= 1.0), axis=1) & (err < 1e-4)
    b_out = np.clip(rounded, 0, 1).astype(np.uint8)
    app = np.ones(N, dtype=bool) & in_bounds if require_safe else np.ones(N, dtype=bool)
    if single:
        return bool(app[0]), b_out[0], float(err[0])
    return app, b_out, err


def verify_hypercube_convex_hull(train_bits: np.ndarray, eval_bits: np.ndarray) -> dict[str, Any]:
    """Verify geometrically that every unseen binary vertex lies strictly outside conv(train_bits).

    Every b in {0,1}^n maximizes w^T x with w = 2b - 1 uniquely at x = b (value ||b||_1;
    any other x in {0,1}^n satisfies w^T x <= ||b||_1 - 1). Thus conv(train_bits) never
    contains any unseen binary state b not in train_bits.
    """
    tr = np.asarray(train_bits, dtype=np.int32)
    ev = np.asarray(eval_bits, dtype=np.int32)
    tr_packed = set(map(int, pack_bits(tr)))
    ev_packed = pack_bits(ev)
    unseen_mask = np.array([int(x) not in tr_packed for x in ev_packed], dtype=bool)
    unseen = ev[unseen_mask]
    if len(unseen) == 0:
        return dict(tested_unseen=0, outside_convex_hull=0, fraction_outside=1.0)
    # Vectorized check: for each b in unseen, max_{x in tr} (2b-1)·x <= ||b||_1 - 1
    W = 2 * unseen - 1  # (U, n)
    dots = W @ tr.T     # (U, M)
    margins = unseen.sum(axis=1) - dots.max(axis=1)
    outside = int(np.sum(margins >= 1))
    return dict(
        tested_unseen=len(unseen),
        outside_convex_hull=outside,
        fraction_outside=float(outside / len(unseen)),
        min_separating_margin=int(margins.min()),
    )


def verify_csam_model_on_true_actions(model: dict[str, Any], prototypes: np.ndarray, test_states: np.ndarray) -> dict[str, Any]:
    """Compare a learned Conditional-SAM model against ground-truth XOR prototypes."""
    n = len(prototypes)
    exact_actions = 0
    total_acc = 0.0
    total_app = 0.0
    for j in range(n):
        app, pred = predict_csam_batch(model, test_states, j)
        true_post = test_states ^ prototypes[j]
        match = app & np.all(pred == true_post, axis=1)
        acc = float(np.mean(match))
        total_acc += acc
        total_app += float(np.mean(app))
        if np.all(match):
            exact_actions += 1
    return dict(
        exact_actions=exact_actions,
        exact_model=bool(exact_actions == n),
        mean_transition_accuracy=total_acc / n,
        mean_applicability=total_app / n,
    )
