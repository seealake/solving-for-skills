import csv, json, time
import numpy as np
from experiments.puzzle_evaluation_config import OUTPUT, ENVIRONMENTS, seed
from experiments.puzzle_execution import bits, topology, make_env

def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def check_variant(environment, variant):
    from ogbench.manipspace.oracles.markov.button_markov import ButtonMarkovOracle
    n = ENVIRONMENTS[environment][2]
    rows = []
    env = make_env(environment, variant, collection=True)
    oracle = ButtonMarkovOracle(env=env, min_norm=0.4, gripper_always_closed=True, max_step=250)
    try:
        for button in range(n):
            run_seed = seed('collection', environment, variant=variant, task=button, axis=99)
            np.random.seed(run_seed)
            env.action_space.seed(run_seed)
            ob, info = env.reset(seed=run_seed)
            u = env.unwrapped
            u._target_button = button
            u._target_button_states = u._cur_button_states.copy()
            u._target_button_states[button] ^= 1
            info = u.get_reset_info()
            oracle.reset(ob, info)
            initial = bits(ob, n)
            pressed = False
            delta = np.zeros(n, np.uint8)
            start = time.monotonic()
            for step in range(1, 251):
                action = oracle.select_action(ob, info)
                ob, _, terminated, truncated, info = env.step(action)
                delta = initial ^ bits(ob, n)
                if np.any(delta):
                    pressed = True
                    break
            if variant in [1, 2]:
                expected = topology(n, variant)[:, button]
            else:
                expected = np.zeros(n, np.uint8)
                x, y = divmod(button, n // 4)
                for dx, dy in [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]:
                    if 0 <= x + dx < 4 and 0 <= y + dy < n // 4:
                        expected[(x + dx) * (n // 4) + y + dy] = 1
            rows.append(dict(environment=environment, variant=variant, button=button, seed=run_seed, pressed=int(pressed), steps=step, effect_matches=int(np.array_equal(delta, expected)), actual_delta=json.dumps(delta.tolist()), expected_delta=json.dumps(expected.tolist()), wall_seconds=time.monotonic() - start))
            save_csv(OUTPUT / 'topology_checks' / f'{environment}_variant_{variant}_button_checks.csv', rows)
        passed = all((r['pressed'] and r['effect_matches'] for r in rows))
        print('VARIANT_BUTTON_CHECK', environment, variant, 'pass', passed, 'buttons', len(rows), flush=True)
        if not passed:
            raise RuntimeError('Variant construction/contact check failed; formal collection prohibited')
    finally:
        env.close()
