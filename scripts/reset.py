"""Reset generated project outputs; preserve all authored files and published backups."""
import argparse
from pathlib import Path

from scripts.clean import ROOT, clean, is_link

LOCAL_EVIDENCE = ('fresh_verification.json', 'fresh_verification.log', 'report_evidence.zip')


def reset(root=ROOT, dry_run=True):
    root = Path(root).resolve()
    # Auxiliary verification and evidence collection outputs are not recreated by main.py.
    # Preserve submitted evidence snapshots and all other authored documentation.
    evidence = root / 'docs/evidence'
    for path in (root / 'docs', evidence):
        if is_link(path) or (path.exists() and not path.is_dir()):
            raise RuntimeError(f'Unsafe evidence directory: {path}')
    targets = [evidence / name for name in LOCAL_EVIDENCE]
    for path in targets:
        if is_link(path) or (path.exists() and not path.is_file()):
            raise RuntimeError(f'Unsafe evidence target: {path}')
    clean(root, dry_run=dry_run)
    for path in targets:
        if path.is_file():
            print(f"{'Would remove' if dry_run else 'Removing'}: {path}")
            if not dry_run:
                path.unlink()
    if evidence.is_dir():
        remaining = set(evidence.iterdir()) - set(targets) if dry_run else set(evidence.iterdir())
        if not remaining:
            print(f"{'Would remove empty directory' if dry_run else 'Removing empty directory'}: {evidence}")
            if not dry_run:
                evidence.rmdir()
    print('Reset preview complete.' if dry_run else
          'Reset complete. Run python main.py to regenerate datasets and research artifacts.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='Preview deletions (default).')
    mode.add_argument('--yes', action='store_true', help='Delete generated outputs.')
    args = parser.parse_args()
    reset(dry_run=not args.yes)


if __name__ == '__main__':
    main()
