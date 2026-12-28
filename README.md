# Solving for Skills: Algebraic Planning from Offline Data

[![Paper](https://img.shields.io/badge/Paper-alphaXiv-b31b1b)](https://www.alphaxiv.org/abs/2612.algebraic-planning-offline-data)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25545970.svg)](https://doi.org/10.5281/zenodo.25545970)
![AAMAS 2027 Proceedings](https://img.shields.io/badge/AAMAS%202027-Proceedings-0066cc)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776ab)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-2ea44f)](LICENSE)

*AAMAS 2027 Proceedings*

The method uses the same effect to label an offline action window and to
specify a request at deployment. A planner selects a request, a local actor
executes it, and the next decision uses the observed outcome without querying
a simulator.

| Component | Entry point |
| --- | --- |
| Puzzle data and local actor | [puzzle_data.py](experiments/puzzle_data.py), [puzzle_train.py](experiments/puzzle_train.py) |
| Puzzle algebraic planning and Skill-IQL | [puzzle_skill_iql.py](experiments/puzzle_skill_iql.py) |
| Controlled composition (holdout / restored) | [composition_data.py](experiments/composition_data.py), [composition_train.py](experiments/composition_train.py), [composition_evaluate.py](experiments/composition_evaluate.py) |
| Scene planning and execution | [scene_planner.py](experiments/scene_planner.py), [scene_evaluate.py](experiments/scene_evaluate.py) |
| Baselines, planning comparisons, 4x4, noise & Kitchen | [baselines.py](experiments/baselines.py), [experiments/studies/](experiments/studies/) |

[Technical appendix](docs/appendix.pdf) · [Main-paper measurements](paper_data/) · [Citation](CITATION.cff) · [Third-party licenses](THIRD_PARTY.md)

## Quick check

Use Python 3.12 on Linux or WSL2 from the repository root. These checks need
no training datasets or pretrained weights:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python setup_environment_assets.py
JAX_PLATFORMS=cpu python check_method.py --neural
python -m pytest -q
```

`setup_environment_assets.py` copies MuJoCo assets from `ogbench==1.2.1` into
`ogbench/`. The lockfile provides CPU JAX; install the matching GPU JAX build
for GPU training. On Windows, `python check_method.py` runs the NumPy/SciPy
checks; use Linux or WSL2 for the full MuJoCo/JAX pipeline.

## Main-paper reproduction

Datasets and trained checkpoints are not included. `download_data.py` writes to
`datasets/` and training/evaluation scripts write to `results/`. Examples use
Bash. Pass one integer per `--replica`, `--task` or `--shard` in the examples below.

### 1. Puzzle (Table 1, Figures 2–3)

Train one local actor (20k updates) and evaluate on the five native tasks.
For the larger board, download `puzzle-4x6-play-v0` and use `puzzle_4x6`.
Prepare each board once and repeat training and evaluation for replicas 0 through 7.

```bash
python download_data.py --datasets puzzle-4x5-play-v0
python -m experiments.puzzle_data --environment puzzle_4x5
python -m experiments.puzzle_train --environment puzzle_4x5 --replica 0
python -m experiments.puzzle_skill_iql prepare --environment puzzle_4x5
JAX_PLATFORMS=cpu python -m experiments.puzzle_skill_iql evaluate \
    --environment puzzle_4x5 --replica 0 --method ALG-local --panel official
```

For the 120 sampled goals, use `--panel new_targets` and run each shard
from `--shard 0` through `--shard 11`. For
Skill-IQL on the same actor, run
`python -m experiments.puzzle_skill_iql train --environment puzzle_4x5 --replica 0`
and evaluate with `--method Skill-IQL`.

### 2. Controlled composition (Table 2, Figure 2)

After preparing and training the `puzzle_4x6` actors:

```bash
python -m experiments.composition_data
python -m experiments.composition_evaluate --method ALG-B1-local --replica 0 --shard 0
python -m experiments.composition_train --kind iql --view H --replica 0
python -m experiments.composition_evaluate --method Skill-IQL-H --replica 0 --shard 0
```

Run shards 0 through 7 for each replica and method. Switch `H` to `R` for restored
exposure, or use `--kind sharsa` with `--method Sem-SHARSA-H` / `Sem-SHARSA-R`.

### 3. Scene (Tables 1 & 4, Figure 3)

```bash
python download_data.py --datasets scene-play-v0
python -m experiments.scene_prepare
python -m experiments.scene_train --kind actor --replica 0
JAX_PLATFORMS=cpu python -m experiments.scene_evaluate --method full --replica 0 --task 1
```

Evaluate tasks 1 through 5 for each replica. The same actor supports `point`
(fixed drawer target) and `no_handover` (no withdrawal). For `skill_iql`, also
train `--kind iql`. For `lavl`, train `--kind lavl`. The maintained planner's
position-tolerance fix changed four requests in three recorded `point` episodes
and none for `full`. The CSVs retain the original measurements.

### 4. Baselines and additional experiments

<details>
<summary>Baselines, Scene preconditions and training budgets (Tables 1 & 4)</summary>

`experiments.baselines` runs DQC on both Puzzle boards, SHARSA and LAVL on
4x5, and GCBC, GCIQL, HIQL, SHARSA and CTA on Scene. Omit `--shard` to
evaluate all shards. [Puzzle baseline training](experiments/puzzle_baselines.py)
covers GCBC, GCIVL, GCIQL, QRL, CRL and HIQL separately.

Before the Scene comparison, train all eight default actors and evaluate
`full` on all five tasks for each. The loop below supplies the 1M-update CTA
reference. Scaling evaluates the larger actor and CTA at 100k, 200k and 300k.

```bash
for r in {0..7}; do
  python -m experiments.baselines train --environment scene --method CTA --replica "$r"
  JAX_PLATFORMS=cpu python -m experiments.baselines evaluate --environment scene --method CTA --replica "$r"
done
python -m experiments.studies.scene_preconditions sam
python -m experiments.studies.scene_preconditions run
for stage in train-actor eval-actor probe-actor latency-actor train-cta eval-cta summarize; do
  python -m experiments.studies.scene_scaling "$stage"
done
```

</details>

<details>
<summary>Symbolic planning baselines on Puzzle 4x6 (Table 3)</summary>

Build [Fast Downward](https://www.fast-downward.org) and set `FAST_DOWNWARD_PY`
to the path of `fast-downward.py`. Stage 1 times abstract queries. The empty
`--csam-m` list skips the separate learned-model study. Stage 2 requires all
eight trained 4x6 actors.

```bash
python -m experiments.studies.puzzle_planning_eval stage1 --csam-m
python -m experiments.studies.puzzle_planning_eval stage2 \
    --methods greedy_hamming oracle_fd_lama_first oracle_fd_astar_blind \
    --panels official new_targets composition_primary composition_long
python -m experiments.studies.puzzle_planning_eval stage2 \
    --methods ours_gf2 oracle_fd_seq_sat_lama_2011 --panels official
```

Table 3 uses `planning_abstract.csv` for timing and `planning_closed_loop.csv`
for rollout success. The algebraic row reuses `ALG-local` on sampled targets
from `full_play_shared_model_values.csv` and `ALG-B1-local` on short and long
targets from `composition_values.csv` (`held` and `held_length`). Short-goal
success uses 24 held goals; timing uses all 48 short goals.

</details>

<details>
<summary>Puzzle execution controls (Table 4)</summary>

In [the per-model CSV](paper_data/puzzle_results_current_values.csv), select
`puzzle_4x6` and `new_targets`. Compare `Ours` (zero action) with `B1` (ORS
action) for fixed-order timeouts. For the advancing cursor with ORS recovery,
compare `full` (persistent), `one_step` and `delayed_event_feedback`.
The [controller](experiments/puzzle_execution.py) takes `horizon=1` for
`one_step` and 48 otherwise. These ORS controls are not CLI modes of
`puzzle_skill_iql`.

</details>

<details>
<summary>Rank-deficient 4x4, observation debouncing, and Franka Kitchen (Table 5)</summary>

**Puzzle 4x4** (requires `python download_data.py --datasets puzzle-4x4-play-v0`):

```bash
python -m experiments.studies.puzzle_4x4_train
python -m experiments.studies.puzzle_4x4_eval
```

**Observation debouncing** uses the eight 4x6 actors and cyclic selection with
ORS recovery. Train state-based GCIQL policies with [upstream ORS](https://github.com/aravindvenu7/occupancy_reward_shaping)
on `puzzle-4x6-play-v0`. Set `ORS_CHECKPOINT_ROOT` to the parent of
`replica_0/` through `replica_7/`, each containing the run's `flags.json` and
`params_1000000.pkl`. Only load trusted checkpoints.

```bash
python -m experiments.studies.observation_debounce run
```

Without ORS, adding `--zero-timeout-fallback` runs a separate zero-action
control. Its results do not correspond to Table 5.

**Franka Kitchen** (separate PyTorch environment; train all 8 methods per seed
before `formal-eval`):

```bash
python -m pip install -r requirements-kitchen.txt
export MINARI_DATASETS_PATH="$PWD/datasets/minari"
python -c "import minari; minari.load_dataset('D4RL/kitchen/mixed-v2', download=True)"
python -m experiments.studies.kitchen_composition prepare
for seed in {2501..2506}; do
  for method in uncond_diffusion gc_iql_c8 gc_diffusion gc_mlp_bc skill_mlp_bc \
                ours_skill_diffusion ours_factored_mlp_bc ours_factored_diffusion; do
    python -m experiments.studies.kitchen_composition train --method "$method" --seed "$seed"
  done
done
python -m experiments.studies.kitchen_composition formal-eval
```

</details>

## Reported measurements

The 15 CSVs in [paper_data/](paper_data/) cover Tables 1–5 and Figures 2–3.
Table 1 uses `play_model_values.csv` plus the matched 100k rows in
`scene_scaling.csv`. Figure 2 uses `goal_composition_values.csv` for sampled
targets and `composition_values.csv` for held combinations, including the
short goals in Table 2. Figure 3 uses `play_budget_values.csv`.

For per-model rows, report the mean and sample SD across replicas. Normalized
cost divides the action cost by the horizon (1,000 for Puzzle 4x5/4x6, 750 for
Scene). Table 5 reports 4x4 costs in actions: multiply `c500_mean` and
`c500_sd` by 500. Additional [studies](experiments/studies/) and
[Lean proofs](theory/) are included separately.

## License

Original code: [MIT](LICENSE). Vendored code retains its upstream terms; in
particular, [CTA](third_party/cta/LICENSE) uses CC BY-NC-SA 4.0. See
[THIRD_PARTY.md](THIRD_PARTY.md) for all sources and licenses.
