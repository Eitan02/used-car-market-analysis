"""Verify or regenerate the research pipeline, then launch the dashboard."""
import argparse
import subprocess
import sys

from src import config
from src.pipeline import run_pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true', help='Verify or regenerate without opening the browser.')
    parser.add_argument('--adopt-existing', action='store_true', help='One-time migration of a previously checked manual run; attest source code is unchanged.')
    args = parser.parse_args()
    run_pipeline(adopt_existing=args.adopt_existing)
    if not args.prepare_only:
        try:
            subprocess.run(
                [sys.executable, '-m', 'streamlit', 'run', str(config.PROJECT_ROOT / 'dashboard/app.py')],
                cwd=config.PROJECT_ROOT,
                check=True,
            )
        except KeyboardInterrupt:
            # A deliberate Ctrl+C is a normal dashboard shutdown.
            print('Dashboard stopped by user.')


if __name__ == '__main__':
    main()
