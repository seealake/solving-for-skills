"""Task-level recovery for paired Puzzle evaluations."""
import csv
import gzip
import json

def evaluation_root(source, experiment):
    """Read the original inputs without updating a signed run's episode cache."""
    if (source / 'protocol.json').is_file():
        return source.parent / 'reproductions' / experiment
    return source

def cached_task(folder, task_id, resets):
    stem = f'task_{task_id:03d}'
    marker = folder / f'{stem}_complete.json'
    episodes = folder / f'{stem}_episodes.csv.gz'
    if not marker.is_file() or not episodes.is_file():
        return None
    saved = json.loads(marker.read_text())
    if not saved.get('complete', True) or saved.get('errors', 0):
        return None
    with gzip.open(episodes, 'rt', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != resets or any((row['error'] or int(row['task']) != task_id for row in rows)):
        return None
    if {int(row['reset']) for row in rows} != set(range(resets)):
        return None
    return rows

def completed_summary(folder, expected):
    path = folder / 'summary.json'
    if not path.is_file():
        return None
    summary = json.loads(path.read_text())
    if summary.get('complete') and summary.get('errors') == 0 and (summary.get('episodes') == expected):
        return summary
    return None
