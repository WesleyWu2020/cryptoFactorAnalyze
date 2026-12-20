"""Private input copies for chronological runs; live updates cannot alter them."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from .artifacts import write_artifact
from .config import SearchConfig


def _digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def create_snapshot(h5_path, destination, config, first_outer, last_outer, *, training_only=False):
    from .walk_forward import configured_research_folds, _chronological_source_snapshot, training_source_folds

    if not config.chronological_search:
        raise ValueError('snapshot launcher requires chronological_search=true')
    folds = configured_research_folds(config, first_outer, last_outer)
    if type(training_only) is not bool:
        raise TypeError('training_only must be boolean')
    if training_only:
        folds = training_source_folds(config, folds)
    source = Path(h5_path).resolve()
    destination = Path(destination).resolve()
    minute_root = source.parent / 'crypto_quant_5m'
    # Never place copies inside the tree being copied/guarded.
    if destination == source.parent or destination.is_relative_to(minute_root):
        raise ValueError('snapshot destination overlaps source data')
    destination.mkdir(parents=True, exist_ok=False)
    try:
        before = _chronological_source_snapshot(source, config, folds)
        records = []
        for name in sorted(before):
            path = Path(name)
            relative = Path('crypto_quant.h5') if path == source else (
                Path('crypto_quant_5m') / path.relative_to(minute_root))
            target = destination / relative
            if path.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            # Independent files: hard links would let live updates mutate copies.
            shutil.copy2(path, target)
            source_digest = _digest(path)
            if source_digest != _digest(target):
                raise ValueError(f'source changed while copying: {path}')
            target.chmod(0o444)
            records.append({'source': str(path), 'path': str(relative),
                            'size': target.stat().st_size, 'sha256': source_digest})
        if before != _chronological_source_snapshot(source, config, folds):
            raise ValueError('source data changed during snapshot creation; retry with a new destination')
        # Includes missing-source directories, so later guards detect additions.
        copied = _chronological_source_snapshot(destination / 'crypto_quant.h5', config, folds)
        expected = {str(destination / (Path('crypto_quant.h5') if Path(p) == source else
                    Path('crypto_quant_5m') / Path(p).relative_to(minute_root))) for p in before}
        if set(copied) != expected:
            raise ValueError('snapshot source inventory differs from original')
        write_artifact(destination / 'snapshot.json', {
            'kind': 'chronological_private_input_snapshot',
            'source_h5': str(source), 'h5': 'crypto_quant.h5',
            'first_outer': str(first_outer), 'last_outer': str(last_outer),
            'source_stats': before, 'snapshot_stats': copied, 'files': records,
            'policy': 'independent read-only copies; bounded historical minute files; no hard links',
            **({'training_only': True, 'last_loaded_stage_end': str(folds[-1][2].end)} if training_only else {}),
        }, immutable=True)
        return destination / 'crypto_quant.h5'
    except Exception as exc:
        (destination / 'failure.json').write_text(json.dumps({'error': str(exc), 'status': 'failed'}) + '\n')
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--h5', required=True)
    parser.add_argument('--destination', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--first-outer', required=True)
    parser.add_argument('--last-outer', required=True)
    parser.add_argument('--training-only', action='store_true')
    args = parser.parse_args()
    config = SearchConfig(**json.loads(Path(args.config).read_text()))
    result = create_snapshot(args.h5, args.destination, config, args.first_outer, args.last_outer,
                             training_only=args.training_only)
    print(f'Input snapshot ready: {result}', flush=True)


if __name__ == '__main__':
    main()
