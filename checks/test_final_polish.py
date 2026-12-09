"""Checks for read-only interpretation and safe full reset."""
import pandas as pd
import pytest

from dashboard.distribution_notes import distribution_notes, price_range
from scripts.reset import reset


def test_distribution_notes_use_saved_values():
    bins = pd.DataFrame({'bin_id': [0, 1], 'lower_gbp': [-float('inf'), 100],
                         'upper_gbp': [100, float('inf')], 'train_proportion': [.5, .5],
                         'validation_proportion': [.4, .6], 'validation_minus_train': [-.1, .1]})
    composition = pd.DataFrame([
        {'partition': partition, 'bin_id': b, 'manufacturer': maker,
         'manufacturer_share': share, 'share_of_all_partition_rows': joint}
        for partition, maker, share, joints in [('train', 'A', .5, [.3, .2]),
            ('train', 'B', .5, [.2, .3]), ('validation', 'A', .5, [.2, .3]),
            ('validation', 'B', .5, [.2, .3])]
        for b, joint in enumerate(joints)])
    notes = ' '.join(distribution_notes(bins, composition, pd.DataFrame({'total_variation': [.1]})))
    assert '0.10000' in notes and '+10.000 percentage points' in notes
    assert '-10.000 percentage points' in notes and 'A contributes' in notes
    assert 'do not establish causality' in notes
    assert price_range(100, 200) == '£100 to below £200'
    assert price_range(-float('inf'), 100) == 'below £100'


def test_distribution_notes_empty():
    assert 'unavailable' in distribution_notes(pd.DataFrame(), pd.DataFrame(), pd.DataFrame())[0]


def put(root, name):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('keep or remove', encoding='utf-8')
    return path


def test_reset_preview_delete_and_preserve(tmp_path):
    root = tmp_path / 'project'
    kept = [put(root, name) for name in ('src/config.py', 'environment/requirements.txt',
            'environment/requirements-lock.txt', 'main.py', 'report.pdf', 'README.md',
            'docs/ai_log.md', 'docs/verification_final_layout.json', 'docs/release_inventory.json',
            '.git/config', '.venv/keep', '.streamlit/config.toml')]
    backup = put(tmp_path, 'project_submission/results.zip')
    gone = [put(root, name) for name in ('data/raw/a.csv', 'artifacts/models/a.joblib',
            'scripts/__pycache__/a.pyc', '.pytest_cache/a', 'docs/evidence/fresh_verification.json',
            'docs/evidence/fresh_verification.log', 'docs/evidence/report_evidence.zip')]
    reset(root, dry_run=True)
    assert all(p.is_file() for p in kept + gone + [backup])
    reset(root, dry_run=False)
    assert all(p.is_file() for p in kept + [backup])
    assert all(not p.exists() for p in gone)
    assert all(not (root / name).exists() for name in ('data', 'artifacts', 'docs/evidence', '.pytest_cache'))
    reset(root, dry_run=False)


def test_reset_refuses_invalid_target_before_cleanup(tmp_path):
    put(tmp_path, 'src/config.py'); put(tmp_path, 'environment/requirements.txt')
    raw = put(tmp_path, 'data/raw/a.csv')
    (tmp_path / 'docs/evidence/fresh_verification.json').mkdir(parents=True)
    with pytest.raises(RuntimeError):
        reset(tmp_path, dry_run=False)
    assert raw.is_file()


def test_reset_keeps_historical_evidence(tmp_path):
    put(tmp_path, 'src/config.py'); put(tmp_path, 'environment/requirements.txt')
    old = put(tmp_path, 'docs/evidence/pre_layout/fresh_verification.json')
    temporary = put(tmp_path, 'docs/evidence/fresh_verification.json')
    reset(tmp_path, dry_run=False)
    assert old.is_file() and not temporary.exists()
