"""Generalized GF(2) RREF solver and closed-loop executor for arbitrary E in F_2^{n x m}.

Supports:
- Thin full-column-rank effect matrices (m < n, incomplete skill coverage)
- Rank-deficient square or wide effect matrices (dim ker(E) > 0)
- Exact O(n * m^2) / O(n^2) reachability certification (delta in col(E))
- Minimum-weight coset decoding: argmin_{z in ker(E)} ||x0 xor z||_0
- Exact arbitrary RREF particular solution x0 and column-order-invariant random coset baselines
- Closed-loop abstention or fallback execution (with dynamic RREF re-entry into col(E))
"""
from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np


def _gf2_rref_augmented(E_cols: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[int], list[int]]:
    """Compute Gauss-Jordan RREF over GF(2) on [E | I_n].

    Args:
        E_cols: Binary matrix of shape (n, m) whose columns are effect vectors.

    Returns:
        R: (n, m) RREF matrix of E_cols
        U: (n, n) invertible matrix over GF(2) such that (U @ E_cols) & 1 == R
        pivot_cols: ordered list of pivot column indices (length r = rank)
        free_cols: ordered list of non-pivot column indices (length m - r = nullity)
    """
    E = np.asarray(E_cols, dtype=np.uint8) & 1
    if E.ndim != 2:
        raise ValueError(f'E_cols must be 2D, got shape {E.shape}')
    n, m = E.shape
    aug = np.hstack([E.copy(), np.eye(n, dtype=np.uint8)])
    pivot_cols: list[int] = []
    r = 0
    for c in range(m):
        if r >= n:
            break
        ones = np.flatnonzero(aug[r:, c])
        if len(ones) == 0:
            continue
        p = r + int(ones[0])
        if p != r:
            aug[[r, p]] = aug[[p, r]]
        elim_rows = np.flatnonzero(aug[:, c])
        for rr in elim_rows:
            if rr != r:
                aug[rr] ^= aug[r]
        pivot_cols.append(c)
        r += 1
    R = aug[:, :m].copy()
    U = aug[:, m:].copy()
    pivot_set = set(pivot_cols)
    free_cols = [c for c in range(m) if c not in pivot_set]
    return R, U, pivot_cols, free_cols


class GF2RREFSystem:
    """Precomputed GF(2) RREF factorization for E = prototypes.T in F_2^{n x m}."""

    def __init__(self, prototypes: np.ndarray, *, exact_nullity_cap: int = 12):
        proto = np.asarray(prototypes, dtype=np.uint8) & 1
        if proto.ndim != 2 or proto.shape[0] == 0 or proto.shape[1] == 0:
            raise ValueError(f'Invalid prototypes shape {proto.shape}')
        self.prototypes = proto.copy()
        self.m_skills, self.n_bits = proto.shape
        self.E = proto.T.copy()  # shape (n_bits, m_skills)
        self.exact_nullity_cap = int(exact_nullity_cap)

        self.R, self.U, self.pivot_cols, self.free_cols = _gf2_rref_augmented(self.E)
        self.rank = len(self.pivot_cols)
        self.nullity = self.m_skills - self.rank
        self.pivot_arr = np.asarray(self.pivot_cols, dtype=np.int64)

        # Structural invariants
        if not np.array_equal((self.U @ self.E) & 1, self.R):
            raise AssertionError('GF(2) RREF factorization invariant (U @ E) & 1 == R failed')

        # Nullspace basis: rows are kernel vectors in F_2^m
        if self.nullity > 0:
            basis = np.zeros((self.nullity, self.m_skills), dtype=np.uint8)
            for bi, fc in enumerate(self.free_cols):
                basis[bi, fc] = 1
                for row_i, col_i in enumerate(self.pivot_cols):
                    if self.R[row_i, fc]:
                        basis[bi, col_i] = 1
            if np.any((self.E @ basis.T) & 1):
                raise AssertionError('Nullspace basis failed E @ K.T == 0 mod 2')
            self.nullspace_basis = basis
        else:
            self.nullspace_basis = np.zeros((0, self.m_skills), dtype=np.uint8)

        # Precompute all 2^nullity kernel elements when tractable
        self.nullspace_vectors: np.ndarray | None = None
        if 0 < self.nullity <= self.exact_nullity_cap:
            k_count = 1 << self.nullity
            coeffs = ((np.arange(k_count, dtype=np.int64)[:, None] >> np.arange(self.nullity, dtype=np.int64)[None, :]) & 1).astype(np.uint8)
            self.nullspace_vectors = (coeffs @ self.nullspace_basis) & 1

        # Prototype -> skill indices (supports duplicate columns without losing active index)
        self.proto_to_indices: dict[bytes, list[int]] = {}
        for idx in range(self.m_skills):
            key = self.prototypes[idx].tobytes()
            self.proto_to_indices.setdefault(key, []).append(idx)

    def _validate_delta(self, delta: np.ndarray) -> np.ndarray:
        d = np.asarray(delta, dtype=np.uint8) & 1
        if d.shape != (self.n_bits,):
            raise ValueError(f'Delta shape {d.shape} != ({self.n_bits},)')
        return d

    def is_reachable(self, delta: np.ndarray) -> bool:
        """Exact GF(2) certificate deciding delta in col(E)."""
        d = self._validate_delta(delta)
        y = (self.U @ d) & 1
        return bool(not np.any(y[self.rank:]))

    def solve_with_info(
        self,
        delta: np.ndarray,
        *,
        mode: str = 'min_weight',
        rng: np.random.Generator | None = None,
    ) -> tuple[bool, np.ndarray | None, dict[str, Any]]:
        """Solve (E @ x) & 1 == delta over GF(2), returning metadata.

        Modes:
            - 'min_weight': exact argmin over coset when nullity <= exact_nullity_cap; greedy 1-flip descent otherwise.
            - 'particular': canonical RREF particular solution x0 (free vars = 0).
            - 'random_coset': uniform random element of x0 xor ker(E).
            - 'max_weight': maximum-weight element of x0 xor ker(E) (diagnostic worst coset).
        """
        if mode not in ('min_weight', 'particular', 'random_coset', 'max_weight'):
            raise ValueError(f'Unknown solve mode: {mode}')

        d = self._validate_delta(delta)
        y = (self.U @ d) & 1
        if np.any(y[self.rank:]):
            return False, None, dict(reachable=False, exact=True, nullity=self.nullity)

        x0 = np.zeros(self.m_skills, dtype=np.uint8)
        if self.rank > 0:
            x0[self.pivot_arr] = y[:self.rank]

        if self.nullity == 0 or mode == 'particular':
            return True, x0, dict(reachable=True, exact=True, nullity=self.nullity, weight=int(x0.sum()))

        if mode == 'random_coset':
            if rng is None:
                rng = np.random.default_rng()
            bits = rng.integers(0, 2, size=self.nullity, dtype=np.uint8)
            z = (bits @ self.nullspace_basis) & 1
            sol = (x0 ^ z).astype(np.uint8)
            return True, sol, dict(reachable=True, exact=True, nullity=self.nullity, weight=int(sol.sum()))

        if self.nullspace_vectors is not None:
            coset = x0[None, :] ^ self.nullspace_vectors
            weights = coset.sum(axis=1)
            idx = int(np.argmin(weights) if mode == 'min_weight' else np.argmax(weights))
            sol = coset[idx].copy()
            return True, sol, dict(
                reachable=True,
                exact=True,
                nullity=self.nullity,
                weight=int(weights[idx]),
                min_weight=int(weights.min()),
                max_weight=int(weights.max()),
                particular_weight=int(x0.sum()),
            )

        # Fallback for large nullity (> exact_nullity_cap): greedy local coset search (flagged exact=False)
        sol = x0.copy()
        improved = True
        while improved:
            improved = False
            cur_w = int(sol.sum())
            best_w = cur_w
            best_vec = sol
            for bi in range(self.nullity):
                cand = sol ^ self.nullspace_basis[bi]
                cw = int(cand.sum())
                if (mode == 'min_weight' and cw < best_w) or (mode == 'max_weight' and cw > best_w):
                    best_w = cw
                    best_vec = cand
                    improved = True
            sol = best_vec
        return True, sol, dict(reachable=True, exact=False, nullity=self.nullity, weight=int(sol.sum()))

    def solve(
        self,
        delta: np.ndarray,
        *,
        mode: str = 'min_weight',
        rng: np.random.Generator | None = None,
    ) -> tuple[bool, np.ndarray | None]:
        """Solve (E @ x) & 1 == delta over GF(2)."""
        ok, sol, _ = self.solve_with_info(delta, mode=mode, rng=rng)
        return ok, sol


def decode_semantic_bits(obs: np.ndarray, n_bits: int) -> np.ndarray:
    """Extract binary semantic bit vector of length n_bits from OGBench Puzzle observation."""
    arr = np.asarray(obs)
    expected_dim = 19 + 4 * int(n_bits)
    if arr.shape[-1] != expected_dim or not np.isfinite(arr).all():
        raise ValueError(f'Invalid observation shape {arr.shape} (expected * x {expected_dim}) or nonfinite')
    pairs = arr[..., 19:].reshape(*arr.shape[:-1], int(n_bits), 4)[..., :2]
    if np.max(np.abs(pairs.sum(-1) - 1.0)) > 1e-5 or np.any(np.abs(pairs[..., 0] - pairs[..., 1]) < 0.5):
        raise ValueError('Invalid semantic one-hot pairs')
    return np.argmax(pairs, -1).astype(np.uint8)


class RankDeficientPlannerExecutor:
    """Closed-loop algebraic executor over arbitrary GF(2) RREF systems (m skills, n bits)."""

    def __init__(
        self,
        actor_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
        rref: GF2RREFSystem,
        goal_bits: np.ndarray,
        cursor: int,
        *,
        planner_mode: str = 'rref_min_weight',
        unreachable_policy: str = 'abstain',
        ors_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
        rng: np.random.Generator | None = None,
        option_horizon: int = 48,
        action_dim: int = 5,
    ):
        if planner_mode not in ('rref_min_weight', 'rref_particular', 'rref_random_coset'):
            raise ValueError(f'Unknown planner_mode: {planner_mode}')
        if unreachable_policy not in ('abstain', 'ors_fallback'):
            raise ValueError(f'Unknown unreachable_policy: {unreachable_policy}')
        if unreachable_policy == 'ors_fallback' and ors_fn is None:
            raise ValueError('ors_fallback policy requires non-None ors_fn')

        self.actor = actor_fn
        self.rref = rref
        self.prototypes = rref.prototypes
        self.m_skills = rref.m_skills
        self.n_bits = rref.n_bits
        self.goal = np.asarray(goal_bits, dtype=np.uint8) & 1
        if self.goal.shape != (self.n_bits,):
            raise ValueError(f'Goal shape {self.goal.shape} != ({self.n_bits},)')

        self.initial_cursor = int(cursor) % self.m_skills
        self.cursor = self.initial_cursor
        self.planner_mode = planner_mode
        self.solve_mode = {
            'rref_min_weight': 'min_weight',
            'rref_particular': 'particular',
            'rref_random_coset': 'random_coset',
        }[planner_mode]
        self.unreachable_policy = unreachable_policy
        self.ors_fn = ors_fn
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.option_horizon = int(option_horizon)
        self.action_dim = int(action_dim)

        # Runtime state
        self.active: int | None = None
        self.age = 0
        self.steps = 0
        self.previous: np.ndarray | None = None
        self.previous_source: str | None = None
        self.start: np.ndarray | None = None
        self.begin = 0
        self.failed: set[int] = set()
        self.options: list[dict[str, Any]] = []
        self.tracked_x: np.ndarray | None = None
        self.in_ors_fallback = False

        # Diagnostics & accounting counters
        self.actor_calls = 0
        self.zero_actions = 0
        self.ors_calls = 0
        self.semantic_events = 0
        self.rref_solves = 0
        self.certified_unreachable_at_start = False
        self.mid_episode_unreachable_exits = 0
        self.reentered_col_space = 0
        self.initial_plan_weight: int | None = None
        self.stop_reason: str | None = None
        self.finished = False

    def _update_tracked_x_on_event(self, event_delta: np.ndarray, new_delta: np.ndarray) -> None:
        if self.planner_mode != 'rref_random_coset' or self.tracked_x is None:
            return
        candidates = self.rref.proto_to_indices.get(event_delta.tobytes(), ())
        # Prefer canceling an index already active in tracked_x (handles duplicate skill columns cleanly)
        ordered = sorted(candidates, key=lambda i: int(self.tracked_x[i] == 0))
        for idx in ordered:
            cand = self.tracked_x.copy()
            cand[idx] ^= 1
            if np.array_equal((self.rref.E @ cand) & 1, new_delta):
                self.tracked_x = cand
                return
        self.tracked_x = None

    def _close(self, current: np.ndarray, reason: str) -> None:
        act = int(self.active)
        self.options.append(dict(
            invocation=len(self.options),
            requested=act,
            start_step=self.begin,
            end_step=self.steps,
            actions=self.age,
            termination=reason,
            requested_effect_realized=int(np.array_equal(self.start ^ current, self.prototypes[act])),
        ))
        if reason != 'episode-end-noevent':
            self.cursor = (act + 1) % self.m_skills
        if reason == 'timeout':
            self.failed.add(act)
        elif reason == 'event':
            self.failed.clear()
            self._update_tracked_x_on_event((self.start ^ current).astype(np.uint8), (current ^ self.goal).astype(np.uint8))
        self.active = None
        self.age = 0

    def action(self, obs: np.ndarray, goal_obs: np.ndarray | None = None, *, done: bool = False) -> np.ndarray | None:
        """Compute next closed-loop action or None on goal/certification stop/episode end."""
        if self.finished:
            raise RuntimeError('Executor called after terminal done=True')
        current = decode_semantic_bits(obs, self.n_bits)
        step_delta = None if self.previous is None else (self.previous ^ current).astype(np.uint8)
        changed = step_delta is not None and bool(np.any(step_delta))
        if changed:
            self.semantic_events += 1
        self.previous = current.copy()

        if changed and self.previous_source in ('zero', 'ors'):
            self.failed.clear()
            self._update_tracked_x_on_event(step_delta, (current ^ self.goal).astype(np.uint8))

        if self.active is not None:
            if changed:
                self._close(current, 'event')
            elif self.age >= self.option_horizon:
                self._close(current, 'timeout')
                if not done and not np.array_equal(current, self.goal):
                    self.steps += 1
                    self.zero_actions += 1
                    self.previous_source = 'zero'
                    return np.zeros(self.action_dim, dtype=np.float32)

        at_goal = bool(np.array_equal(current, self.goal))
        if done or at_goal:
            if self.active is not None:
                self._close(current, 'episode-end-noevent')
            if at_goal and self.in_ors_fallback:
                self.reentered_col_space += 1
                self.in_ors_fallback = False
            if at_goal and not done and self.stop_reason is None:
                self.stop_reason = 'already_at_goal'
            if done:
                self.finished = True
            return None

        if self.active is None:
            delta = (current ^ self.goal).astype(np.uint8)
            reachable = self.rref.is_reachable(delta)
            if not reachable:
                if self.steps == 0:
                    self.certified_unreachable_at_start = True
                elif not self.in_ors_fallback:
                    self.mid_episode_unreachable_exits += 1
                if self.unreachable_policy == 'abstain':
                    self.stop_reason = 'certified_unreachable'
                    self.finished = True
                    return None
                self.in_ors_fallback = True
                self.tracked_x = None
                if goal_obs is None:
                    raise ValueError('goal_obs must be provided for ors_fallback')
                act = np.asarray(self.ors_fn(obs, goal_obs), dtype=np.float32)
                if act.shape != (self.action_dim,) or not np.all(np.isfinite(act)):
                    raise FloatingPointError('Invalid ORS fallback action')
                self.steps += 1
                self.ors_calls += 1
                self.previous_source = 'ors'
                return np.clip(act, -1.0, 1.0)

            if self.in_ors_fallback:
                self.reentered_col_space += 1
                self.in_ors_fallback = False

            if self.planner_mode == 'rref_random_coset':
                if self.tracked_x is None or not np.array_equal((self.rref.E @ self.tracked_x) & 1, delta):
                    ok, sol = self.rref.solve(delta, mode='random_coset', rng=self.rng)
                    assert ok and sol is not None
                    self.tracked_x = sol
                    self.rref_solves += 1
                x_sol = self.tracked_x
            else:
                ok, x_sol = self.rref.solve(delta, mode=self.solve_mode)
                assert ok and x_sol is not None
                self.rref_solves += 1

            useful = [int(j) for j in np.flatnonzero(x_sol)]
            if not useful:
                raise RuntimeError('Nonterminal reachable state produced empty plan')
            if self.initial_plan_weight is None:
                self.initial_plan_weight = len(useful)

            available = [j for j in useful if j not in self.failed]
            if not available:
                self.failed.clear()
                available = useful
            chosen = min(available, key=lambda j: (j - self.cursor) % self.m_skills)

            self.active = chosen
            self.begin = self.steps
            self.start = current.copy()
            self.age = 0

        act = np.asarray(self.actor(obs, self.prototypes[self.active].astype(np.float32)), dtype=np.float32)
        if act.shape != (self.action_dim,) or not np.all(np.isfinite(act)):
            raise FloatingPointError('Invalid local actor output')
        self.steps += 1
        self.age += 1
        self.actor_calls += 1
        self.previous_source = 'actor'
        return np.clip(act, -1.0, 1.0)


def measure_rref_solve_microseconds(
    rref: GF2RREFSystem,
    deltas: np.ndarray,
    *,
    mode: str = 'min_weight',
    repeats: int = 5,
) -> dict[str, float]:
    """Benchmark pure GF(2) RREF solve time across delta queries in microseconds."""
    per_query_us = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for d in deltas:
            rref.solve(d, mode=mode)
        dt_us = ((time.perf_counter() - t0) * 1e6) / max(len(deltas), 1)
        per_query_us.append(dt_us)
    return dict(
        mean_us=float(np.mean(per_query_us)),
        median_us=float(np.median(per_query_us)),
        min_us=float(np.min(per_query_us)),
    )
