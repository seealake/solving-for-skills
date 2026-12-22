"""Copy environment assets from the public OGBench distribution."""
import importlib.metadata
from pathlib import Path
import shutil


def main():
    root = Path(__file__).resolve().parent
    distribution = importlib.metadata.distribution('ogbench')
    if distribution.version != '1.2.1':
        raise SystemExit('Install ogbench==1.2.1 before setting up assets.')
    source = Path(distribution.locate_file('ogbench')).resolve()
    target = root / 'ogbench'
    count = 0
    for original in source.rglob('*'):
        if not original.is_file() or '__pycache__' in original.parts or original.suffix in ('.py', '.pyc'):
            continue
        # Keep the source distribution's own top-level license intact.
        if original.parent == source and original.name.startswith('LICENSE'):
            continue
        destination = target / original.relative_to(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, destination)
        count += 1
    print(f'Copied {count} environment asset files from OGBench {distribution.version}.')


if __name__ == '__main__':
    main()
