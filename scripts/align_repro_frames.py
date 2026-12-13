"""Retain exactly the annotated 1-based frame IDs and separate trailing media."""
import csv
import json
import sys
from pathlib import Path


def align(work, row):
    record = row['path']
    home = work / 'subset' / record
    n = row['frames']
    with (home / 'sim_gaze_df.csv').open(encoding='utf-8-sig', newline='') as f:
        frames = [float(r['Frame']) for r in csv.DictReader(f)]
    if frames != list(range(1, n + 1)):
        raise ValueError(f'Nonconsecutive Frame column: {record}')
    extra = []
    for folder, ext in [('rgb', 'jpg'), ('DT', 'jpg'), ('saliency', 'jpg'), ('IS', 'png')]:
        items = sorted((home / folder).iterdir())
        if len(items) < n or any(
            item.name != f'{i:06d}.{ext}' or not item.is_file()
            for i, item in enumerate(items, 1)
        ):
            raise ValueError(f'Check missing frames or numbering at {record}/{folder}: {len(items)} vs {n}')
        extra.extend(items[n:])
    for item in extra:
        dest = work / 'unannotated' / record / item.parent.name / item.name
        dest.parent.mkdir(exist_ok=True, parents=True)
        if dest.exists():
            raise FileExistsError(dest)
        item.rename(dest)
        print('Separated unannotated frame:', dest.relative_to(work), flush=True)
    return len(extra)


if __name__ == '__main__':
    work = Path(sys.argv[1]).resolve()
    manifest = json.loads((work / 'subset_manifest.json').read_text(encoding='utf-8'))
    for split in manifest['splits'].values():
        for row in split['recordings']:
            if len(sys.argv) < 3 or row['path'] in sys.argv[2:]:
                align(work, row)
