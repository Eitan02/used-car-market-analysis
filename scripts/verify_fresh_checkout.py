"""Verify cleanup and a complete rebuild in a disposable project and venv.

The original research artifacts are never replaced. Reproduction is an
integrity check, not an opportunity to change the frozen scientific plan.
"""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'docs/evidence'
REPORT = EVIDENCE / 'fresh_verification.json'
LOG = EVIDENCE / 'fresh_verification.log'
LOCK = ROOT / 'environment/requirements-lock.txt'
ROOT_FILES = ('main.py', 'README.md', '.gitignore')
PROTECTED = ('artifacts/model_freeze.json', 'artifacts/pipeline_manifest.json',
             'artifacts/results/metrics.csv', 'artifacts/results/splits.csv')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def run(label, command, cwd, report):
    print(f'\n{label}', flush=True)
    start = time.perf_counter()
    with LOG.open('a', encoding='utf-8') as stream:
        stream.write(f'\n=== {label} ===\n')
        stream.flush()
        env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
        result = subprocess.run(command, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT, env=env)
    elapsed = time.perf_counter() - start
    report['steps'].append(dict(step=label, exit_code=result.returncode, seconds=round(elapsed, 3)))
    if result.returncode:
        print(LOG.read_text(encoding='utf-8', errors='replace')[-6500:])
        raise RuntimeError(f'{label} failed (exit code {result.returncode}). See {LOG.name}.')
    print(f'PASS ({elapsed:.2f} s)', flush=True)


def metrics(root):
    with (root / 'artifacts/results/metrics.csv').open(encoding='utf-8', newline='') as stream:
        return {row['model']: row for row in csv.DictReader(stream)}


def comparison(original, regenerated):
    old, new = metrics(original), metrics(regenerated)
    if old.keys() != new.keys():
        raise AssertionError('Regenerated model inventory differs.')
    result = []
    for name, a in old.items():
        b = new[name]
        delta = {field: float(b[field]) - float(a[field]) for field in ('mae', 'rmse', 'r2')}
        result.append(dict(model=name, same_candidate=a['candidate_id'] == b['candidate_id'],
                           same_default=a['default'] == b['default'], same_n=a['n'] == b['n'],
                           metric_deltas=delta,
                           within_tolerance=all(math.isclose(float(a[f]), float(b[f]), rel_tol=0, abs_tol=t)
                                                for f, t in [('mae', .01), ('rmse', .01), ('r2', 1e-5)])))
    return result


def main():
    original_hashes = {name: sha(ROOT / name) for name in PROTECTED}
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    LOG.write_text('Fresh environment verification\n', encoding='utf-8')
    report = dict(status='incomplete', python=platform.python_version(), platform=platform.platform(),
                  steps=[], original_artifacts_preserved=False)
    try:
        # Freeze actual installed package versions, without changing requirements.txt.
        frozen = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], cwd=ROOT, text=True)
        LOCK.write_text(frozen, encoding='utf-8')
        report['dependency_lock_sha256'] = sha(LOCK)
        with tempfile.TemporaryDirectory(prefix='fods_fresh_') as folder:
            target = Path(folder) / 'project'
            target.mkdir()
            for name in ROOT_FILES:
                shutil.copy2(ROOT / name, target / name)
            for name in ('src', 'dashboard', 'checks', 'scripts', 'environment'):
                shutil.copytree(ROOT / name, target / name, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
            (target / '.streamlit').mkdir()
            shutil.copy2(ROOT / '.streamlit/config.toml', target / '.streamlit/config.toml')
            if (ROOT / 'docs').is_dir():
                shutil.copytree(ROOT / 'docs', target / 'docs', ignore=shutil.ignore_patterns('evidence'))
            if (ROOT / 'report.pdf').is_file():
                shutil.copy2(ROOT / 'report.pdf', target / 'report.pdf')
            # Seed disposable copy with the real generated directories so that
            # cleanup, not just an initially empty directory, is exercised.
            for name in ('data', 'artifacts'):
                shutil.copytree(ROOT / name, target / name)
            protected_source = {p.relative_to(target).as_posix(): sha(p)
                                for p in target.rglob('*') if p.is_file()
                                and p.relative_to(target).parts[0] not in ('data', 'artifacts')}
            run('Create fresh virtual environment', [sys.executable, '-m', 'venv', str(target / '.venv')], target, report)
            python = str(target / '.venv' / ('Scripts/python.exe' if sys.platform == 'win32' else 'bin/python'))
            run('Install pinned dependencies', [python, '-m', 'pip', 'install', '-r', 'environment/requirements.txt', '-r', 'environment/requirements-lock.txt'], target, report)
            run('Check installed dependencies', [python, '-m', 'pip', 'check'], target, report)
            run('Clean disposable copy', [python, '-m', 'scripts.clean'], target, report)
            assert not (target / 'data').exists() and not (target / 'artifacts').exists()
            assert Path(python).is_file()
            assert all(sha(target / name) == digest for name, digest in protected_source.items())
            report['cleanup_preservation_verified'] = True
            run('Regenerate from empty data and artifacts', [python, '-u', 'main.py', '--prepare-only'], target, report)
            manifest = json.loads((target / 'artifacts/pipeline_manifest.json').read_text(encoding='utf-8'))
            assert manifest['origin'] == 'generated by pipeline'
            report['regeneration_seconds'] = manifest['last_regeneration_seconds']
            report['same_split_file'] = sha(ROOT / 'artifacts/results/splits.csv') == sha(target / 'artifacts/results/splits.csv')
            report['model_comparison'] = comparison(ROOT, target)
            run('Execute all automated checks in fresh environment', [python, '-m', 'pytest', 'checks', '-q'], target, report)
            log = LOG.read_text(encoding='utf-8', errors='replace')
            matches = re.findall(r'(\d+) passed', log)
            report['fresh_test_count'] = int(matches[-1]) if matches else None
            regenerated_hashes = {name: sha(target / name) for name in PROTECTED}
            run('Verify repeat execution reuses artifacts', [python, 'main.py', '--prepare-only'], target, report)
            report['repeat_preserved_artifacts'] = all(sha(target / name) == digest for name, digest in regenerated_hashes.items())
            assert report['repeat_preserved_artifacts']
            assert 'Training and evaluation skipped.' in LOG.read_text(encoding='utf-8', errors='replace').split('=== Verify repeat execution reuses artifacts ===')[-1]
            if not report['same_split_file'] or not all(r['same_candidate'] and r['same_default'] and r['same_n'] and r['within_tolerance'] for r in report['model_comparison']):
                raise AssertionError('Reproduction differs from the original frozen run. Review the recorded differences; do not replace original results.')
        report['status'] = 'passed'
    except BaseException as exc:
        report['status'] = 'failed'
        report['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        report['original_artifacts_preserved'] = all((ROOT / name).is_file() and sha(ROOT / name) == digest for name, digest in original_hashes.items())
        if not report['original_artifacts_preserved']:
            report['status'] = 'failed'
        REPORT.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        print(f'\nVerification status: {report["status"]}')
        print(f'Original frozen artifacts preserved: {report["original_artifacts_preserved"]}')
        print(f'Evidence: {REPORT.name}, {LOG.name}, {LOCK.name}')
    if report['status'] != 'passed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
