"""Package verified frozen outputs outside the source repository for publication.

No acquisition, fitting, evaluation, deletion of project files or network action
is performed. The publication step must separately verify assessor access.
"""
from pathlib import Path, PurePosixPath
import hashlib
import argparse
import json
import tempfile
import zipfile

from src import config
from src.data import EXPECTED_SHA256, validate_source_files
from src.pipeline import MANIFEST, first_invalid, stages, verify_completed

ROOT = config.PROJECT_ROOT
ARCHIVE_NAME = 'used-car-market-frozen-results.zip'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def checked_path(root, name):
    """Resolve only regular generated files below data/ or artifacts/."""
    path = PurePosixPath(name)
    if (path.is_absolute() or len(path.parts) < 2 or
            path.parts[0] not in ('data', 'artifacts') or
            '..' in path.parts or '\\' in name or ':' in name):
        raise ValueError(f'Invalid generated path: {name}')
    current = root
    for part in path.parts:
        current = current / part
        if current.is_symlink() or current.is_junction():
            raise ValueError(f'Link or junction is not allowed: {name}')
    if not current.is_file() or not current.resolve().is_relative_to(root.resolve()):
        raise FileNotFoundError(name)
    return current


def source_inventory(root, manifest, raw_hashes):
    """Build the exact expected archive inventory, with reference hashes."""
    files = {f'data/raw/{name}': checksum for name, checksum in raw_hashes.items()}
    for stage in manifest['stages'].values():
        for name, checksum in stage['outputs'].items():
            if name in files and files[name] != checksum:
                raise ValueError(f'Inconsistent inventory: {name}')
            files[name] = checksum
        files['data/source_manifest.json'] = stage['inputs']['data/source_manifest.json']
    files['artifacts/pipeline_manifest.json'] = sha(root / 'artifacts/pipeline_manifest.json')
    for name, expected in files.items():
        if sha(checked_path(root, name)) != expected:
            raise ValueError(f'Hash mismatch: {name}')
    return files


def write_archive(root, destination, files):
    """Write and verify archive member hashes before publishing the file."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='submission_', dir=destination.parent) as folder:
        candidate = Path(folder) / destination.name
        with zipfile.ZipFile(candidate, 'w', compression=zipfile.ZIP_DEFLATED,
                             compresslevel=5, allowZip64=True) as archive:
            for name in sorted(files):
                archive.write(checked_path(root, name), name)
        with zipfile.ZipFile(candidate) as archive:
            if sorted(archive.namelist()) != sorted(files):
                raise RuntimeError('Archive inventory differs.')
            for name, expected in files.items():
                with archive.open(name) as stream:
                    actual = hashlib.file_digest(stream, 'sha256').hexdigest()
                if actual != expected:
                    raise RuntimeError(f'Archive member failed verification: {name}')
        candidate.replace(destination)
    return {'archive': destination.name, 'bytes': destination.stat().st_size,
            'sha256': sha(destination), 'file_count': len(files)}


def verified_fresh_report(path):
    report = json.loads(path.read_text(encoding='utf-8'))
    comparison = report['model_comparison']
    if not (report['status'] == 'passed' and report['original_artifacts_preserved']
            and report['cleanup_preservation_verified'] and report['same_split_file']
            and report['repeat_preserved_artifacts'] and report['fresh_test_count'] >= 78
            and len(comparison) == 10 and all(row['same_candidate'] and row['same_default']
                and row['same_n'] and row['within_tolerance'] for row in comparison)
            and all(step['exit_code'] == 0 for step in report['steps'])
            and report['dependency_lock_sha256'] == sha(ROOT / 'environment/requirements-lock.txt')):
        raise RuntimeError('A successful final-layout verification is required.')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verification-report', type=Path,
                        default=ROOT / 'docs/evidence/fresh_verification.json',
                        help='Successful fresh-environment verification snapshot.')
    parser.add_argument('--output-dir', type=Path,
                        default=ROOT.parent / (ROOT.name + '_submission'),
                        help='External directory for the verified results archive.')
    args = parser.parse_args()
    if not (ROOT / 'report.pdf').is_file():
        raise FileNotFoundError('report.pdf must be installed before packaging.')
    report = verified_fresh_report(args.verification_report)
    issues = validate_source_files(config.RAW_DATA_DIR)
    if issues:
        raise RuntimeError('\n'.join(issues))
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    pipeline = stages()
    if manifest.get('schema') != 1 or first_invalid(pipeline, manifest['stages']) != len(pipeline):
        raise RuntimeError('Generated outputs are not current. Packaging refused; no model was fitted.')
    verify_completed()
    files = source_inventory(ROOT, manifest, EXPECTED_SHA256)
    if args.output_dir.is_symlink() or args.output_dir.is_junction():
        raise RuntimeError('Submission destination must not be a link or junction.')
    destination = args.output_dir.resolve() / ARCHIVE_NAME
    if destination.is_relative_to(ROOT.resolve()):
        raise ValueError('Submission archive must be outside the source repository.')
    if destination.exists():
        raise FileExistsError('Archive already exists; select an unused output directory.')
    if destination.parent.is_symlink() or destination.parent.is_junction():
        raise RuntimeError('Submission destination must not be a link or junction.')
    result = write_archive(ROOT, destination, files)
    (destination.parent / (ARCHIVE_NAME + '.sha256')).write_text(
        f"{result['sha256']}  {ARCHIVE_NAME}\n", encoding='ascii')
    (ROOT / 'docs/verification_final_layout.json').write_text(
        json.dumps(report, indent=2) + '\n', encoding='utf-8')
    (ROOT / 'docs/release_inventory.json').write_text(
        json.dumps({**result, 'members': dict(sorted(files.items()))}, indent=2) + '\n', encoding='utf-8')
    print('Frozen output archive verified successfully.')
    print('Archive:', destination)
    print(json.dumps(result, indent=2))
    print('Verification snapshot:', args.verification_report)
    print('Existing models and results were not regenerated or modified.')


if __name__ == '__main__':
    main()
