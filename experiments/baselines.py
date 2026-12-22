"""Run the common-play and action-chunk baselines, one replica at a time."""
import argparse

from experiments import chunked_baselines, play_baselines


def main():
    runners = {
        (env, method): runner
        for runner in (play_baselines, chunked_baselines)
        for env, config in runner.CFG['environments'].items()
        for method in config['methods']
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['train', 'evaluate'])
    parser.add_argument('--environment', required=True, choices=sorted({env for env, _ in runners}))
    parser.add_argument('--method', required=True, choices=sorted({m for _, m in runners}))
    parser.add_argument('--replica', required=True, type=int)
    parser.add_argument('--shard', type=int, help='Evaluation shard; omit to run all shards')
    args = parser.parse_args()
    runner = runners.get((args.environment, args.method))
    if runner is None:
        parser.error(f'{args.method} is not configured for {args.environment}')
    if not 0 <= args.replica < runner.CFG['replicas']:
        parser.error('Replica outside the configured cohort')
    count = runner.CFG['environments'][args.environment]['evaluation_shards']
    if args.shard is not None and (args.command != 'evaluate' or not 0 <= args.shard < count):
        parser.error(f'--shard is for evaluation only and must be in 0..{count - 1}')

    import jax
    jax.config.update('jax_default_matmul_precision', 'highest')
    if args.command == 'train':
        runner.train(args.environment, args.method, args.replica)
    else:
        for shard in range(count) if args.shard is None else [args.shard]:
            runner.evaluate(args.environment, args.method, args.replica, shard)


if __name__ == '__main__':
    main()
