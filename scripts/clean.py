"""Safely remove generated project data, results and Python caches only."""
import argparse
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]


def is_link(path):
    return path.is_symlink() or getattr(path,'is_junction',lambda:False)()


def remove_tree(path, dry_run=False):
    if is_link(path):
        raise RuntimeError(f'Refusing to remove linked path: {path}')
    if path.exists():
        if not path.is_dir(): raise RuntimeError(f'Expected generated directory: {path}')
        print(f"{'Would remove' if dry_run else 'Removing'}: {path}")
        if not dry_run: shutil.rmtree(path)


def clean(root=ROOT,dry_run=False):
    root=Path(root).resolve()
    if not (root/'src/config.py').is_file() or not (root/'environment/requirements.txt').is_file():
        raise RuntimeError('Project markers missing; refusing cleanup.')
    targets=[root/name for name in ('data','artifacts','.pytest_cache','.mypy_cache','.ruff_cache','htmlcov','__pycache__')]
    for name in ('src','dashboard','checks','scripts'):
        base=root/name
        if is_link(base): raise RuntimeError(f'Refusing linked source path: {base}')
        if base.is_dir():
            for path in base.rglob('__pycache__'):
                if any(is_link(parent) for parent in (path,*path.parents) if parent!=root and root in parent.parents):
                    raise RuntimeError(f'Refusing linked cache path: {path}')
                targets.append(path)
    # Preflight all paths before any deletion.
    for path in targets:
        if is_link(path) or (path.exists() and not path.is_dir()): raise RuntimeError(f'Unsafe cleanup target: {path}')
    for path in sorted(set(targets),key=lambda p:-len(p.parts)):
        remove_tree(path,dry_run)
    for name in ('.coverage',):
        path=root/name
        if path.is_file() and not is_link(path):
            print(f"{'Would remove' if dry_run else 'Removing'}: {path}")
            if not dry_run:path.unlink()
    print('Dry run completed.' if dry_run else 'Cleanup completed. Source, environment and documentation preserved.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    clean(dry_run=args.dry_run)
