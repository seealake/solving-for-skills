"""Download public OGBench datasets into the local datasets/ directory."""
import argparse
from pathlib import Path

CORE_DATASETS = [
    'puzzle-4x5-play-v0',
    'puzzle-4x6-play-v0',
    'scene-play-v0',
]

STUDY_DATASETS = [
    'puzzle-4x4-play-v0',
    'puzzle-4x5-noisy-v0',
    'puzzle-4x6-noisy-v0',
]


def main():
    import ogbench
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--datasets',
        nargs='+',
        default=None,
        help='Explicit OGBench dataset names to download.',
    )
    parser.add_argument(
        '--all',
        action='store_true',
        help='Download both core play datasets and Appendix D study datasets (4x4 play and noisy Puzzle).',
    )
    parser.add_argument(
        '--directory',
        type=Path,
        default=Path(__file__).resolve().parent / 'datasets',
    )
    args = parser.parse_args()
    if args.datasets is not None:
        datasets = args.datasets
    elif args.all:
        datasets = CORE_DATASETS + STUDY_DATASETS
    else:
        datasets = CORE_DATASETS
    ogbench.download_datasets(datasets, dataset_dir=str(args.directory))


if __name__ == '__main__':
    main()
