"""Puzzle task panels, reset seeds and training budgets."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'results/puzzle_evaluation'
MASTER_SEED = 20260920
ENVIRONMENTS = {'puzzle_4x5': ('puzzle-4x5-play-v0', 45, 20), 'puzzle_4x6': ('puzzle-4x6-play-v0', 46, 24)}
VARIANTS = {'original': 0, 'topology_a': 1, 'topology_b': 2, 'layout_a': 3, 'layout_b': 4}
ACTIVE_VARIANTS = (1, 2)
PANELS = {'development': 0, 'official': 1, 'new_targets': 2}
METHODS = ['full', 'B1', 'B2', 'B3', 'B4', 'GCBC', 'GCIVL', 'GCIQL', 'QRL', 'CRL', 'HIQL', 'ORS', 'matched', 'agnostic', 'agnostic_matched', 'random', 'one_step', 'horizon_8', 'horizon_16', 'horizon_32', 'horizon_96', 'delayed_event_feedback', 'skip_timeout_fallback', 'zero_timeout_fallback']
MAIN_METHODS = METHODS[:12]
MECHANISM_METHODS = ['matched', 'agnostic', 'one_step', 'delayed_event_feedback', 'skip_timeout_fallback', 'zero_timeout_fallback']
E5_METHODS = ['full', 'B4', 'ORS']
E6_METHODS = ['full', 'B1', 'B2', 'B3', 'B4', 'ORS']
BASELINES = ['GCBC', 'GCIVL', 'GCIQL', 'QRL', 'CRL', 'HIQL']
OFFICIAL_OVERRIDES = {'GCBC': {}, 'GCIVL': {'alpha': 10.0}, 'GCIQL': {'alpha': 1.0}, 'QRL': {'alpha': 0.3}, 'CRL': {'alpha': 3.0}, 'HIQL': {'high_alpha': 3.0, 'low_alpha': 3.0, 'subgoal_steps': 10}}
PURPOSES = {'task': 1, 'reset': 2, 'action_space': 3, 'scheduling': 4, 'perturbation': 5, 'subset': 6, 'training': 7, 'bootstrap': 8, 'collection': 9, 'cursor': 10, 'partition': 11}
RANKS = {'puzzle_4x5': [1, 4, 8, 12, 16, 20], 'puzzle_4x6': [1, 4, 8, 12, 18, 24]}
MODEL_REPLICAS = 8
EVALUATION_RESETS = 20
DEVELOPMENT_RESETS = 20
DEVELOPMENT_TASKS_PER_RANK = 10
TEST_TASKS_PER_RANK = 20
TRAIN_STEPS = 1000000
CHECKPOINT_STEPS = [1000000]
ACTOR_STEPS = 20000
VARIANT_PARENT_STEPS = 1000000
EPISODE_LIMIT = 1000
BOOTSTRAP_REPLICATES = 20000
DATA_FRACTIONS = [0.1, 0.25, 0.5, 1.0]
PERTURBATIONS = {'bit_flip': [0.0, 0.001, 0.01]}
BASELINE_MODELS_REQUIRED = 96
ORS_TRAINING_REQUIRED = 40
ORIGINAL_PARENTS_REQUIRED = 16
ACTOR_CONFIGURATIONS_REQUIRED = 32
DEVELOPMENT_GROUPS_REQUIRED = 112
FORMAL_GROUPS_REQUIRED = 864
FORMAL_EPISODES_REQUIRED = 1411200
ANALYSIS_NOT_BEFORE_UTC = '2026-09-30T16:00:00+00:00'
MAX_ENV_WORKERS = 20
INITIAL_TRAIN_WORKERS = 1
DISK_RESERVE_GIB = {'data': 3, 'system': 5}

def validate_baseline_execution(row):
    """A pure baseline must never execute the effect-composition controller."""
    if row['method'] not in BASELINES + ['ORS', 'ORS_parent_1M']:
        return
    if row.get('actor_seed') not in (None, '') or any((int(row[key]) for key in ['actor_forwards', 'option_invocations', 'scheduling_calls'])):
        raise ValueError('Pure baseline executed an effect actor/controller')
    if not row.get('error') and int(row['base_policy_calls']) != int(row['actions']):
        raise ValueError('Pure baseline must call its base policy for every action')

def seed(purpose, environment, *, variant=0, panel=0, method=0, model=0, task=0, reset=0, axis=0):
    import numpy as np
    env_id = ENVIRONMENTS[environment][1]
    fields = [MASTER_SEED, PURPOSES[purpose], env_id, variant, panel, method, model, task, reset, axis]
    return int(np.random.SeedSequence(fields).generate_state(1, dtype=np.uint32)[0])

def evaluation_in_scope(variant, method, panel, axis='none', level=0.0):
    if panel == 'development':
        return variant == 0 and method in BASELINES + ['ORS'] and (axis == 'none') and (level == 0.0)
    if variant in ACTIVE_VARIANTS:
        return panel == 'new_targets' and method in E6_METHODS and (axis == 'none') and (level == 0.0)
    if variant != 0:
        return False
    if axis == 'none':
        return panel in ['official', 'new_targets'] and method in MAIN_METHODS + MECHANISM_METHODS and (level == 0.0)
    return panel == 'new_targets' and method in E5_METHODS and (axis in PERTURBATIONS) and (level in PERTURBATIONS[axis][1:])

def matrix_rows():
    """Plan rows describe complete cells; aliases are excluded from unique counts."""
    common = dict(models=MODEL_REPLICAS, resets=EVALUATION_RESETS, steps=EPISODE_LIMIT)
    for env in ENVIRONMENTS:
        for panel, tasks in [('official', 5), ('new_targets', 120)]:
            for method in MAIN_METHODS:
                yield dict(group='E1_E2_E4', environment=env, variant='original', panel=panel, method=method, axis='', level='', tasks=tasks, **common)
            for method in MECHANISM_METHODS:
                yield dict(group='E3', environment=env, variant='original', panel=panel, method=method, axis='', level='', tasks=tasks, **common)
        for axis, levels in PERTURBATIONS.items():
            for level in levels[1:]:
                for method in E5_METHODS:
                    yield dict(group='E5', environment=env, variant='original', panel='new_targets', method=method, axis=axis, level=level, tasks=120, **common)
        for variant in ['topology_a', 'topology_b']:
            for method in E6_METHODS:
                yield dict(group='E6', environment=env, variant=variant, panel='new_targets', method=method, axis='', level='', tasks=120, **common)
