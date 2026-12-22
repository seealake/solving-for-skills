"""Validate matched evaluation grids before reusing or aggregating them."""
from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any


RESETS = 20


def read_episode_grid(path: Path, task_ids, resets: int = RESETS, **identity) -> list[dict] | None:
    """A complete shard has exactly one error-free record per task/reset."""
    if not path.is_file():
        return None
    expected = {(str(task), str(i)) for task in task_ids for i in range(resets)}
    with gzip.open(path, 'rt', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not expected or len(rows) != len(expected):
        return None
    if {(r.get('task'), r.get('reset')) for r in rows} != expected:
        return None
    for row in rows:
        if row.get('error') != '' or any(row.get(k) != str(v) for k, v in identity.items()):
            return None
    return rows


def completed_shard(job: dict[str, Any]) -> tuple[dict, list[dict]] | None:
    folder = Path(job['shard_dir'])
    marker = folder / 'summary.json'
    episodes = folder / 'episodes.csv.gz'
    if not marker.is_file() or not episodes.is_file():
        return None
    summary = json.loads(marker.read_text())
    if not summary.get('complete') or summary.get('errors') != 0:
        return None

    fields = ('d', 'mask_idx', 'policy_mode') if 'd' in job else ('panel', 'planner')
    identity = {key: job[key] for key in (*fields, 'replica')}
    if any(summary.get(key) != value for key, value in identity.items()):
        return None
    expected = {(str(t['task_id']), str(i)) for t in job['tasks'] for i in range(RESETS)}
    if not expected or summary.get('episodes') != len(expected):
        return None
    with gzip.open(episodes, 'rt', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(expected) or {(r['task_id'], r['reset']) for r in rows} != expected:
        return None
    for row in rows:
        if row.get('error') != '' or any(row.get(k) != str(v) for k, v in identity.items()):
            return None
        if 'drop_cols' in job and json.loads(row['drop_cols']) != job['drop_cols']:
            return None
    return summary, rows


def load_episodes(jobs: list[dict[str, Any]]) -> list[dict]:
    # Use the requested jobs, not a directory scan: whole missing shards are
    # otherwise invisible, and stale masks can enter a smaller run.
    if not jobs:
        raise RuntimeError('Cannot summarize an empty evaluation grid')
    rows = []
    for job in sorted(jobs, key=lambda j: j['shard_dir']):
        cached = completed_shard(job)
        if cached is None:
            raise RuntimeError(f"Missing, incomplete or invalid evaluation shard: {job['shard_dir']}")
        rows.extend(cached[1])
    return rows


def publish_summary(folder: Path, rows: list[dict], result: dict) -> None:
    # Finish serializing both files before replacing either previous report.
    with TemporaryDirectory(dir=folder) as tmp:
        table = Path(tmp) / 'summary.csv'
        report = Path(tmp) / 'summary.json'
        with table.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        report.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        table.replace(folder / table.name)
        report.replace(folder / report.name)
