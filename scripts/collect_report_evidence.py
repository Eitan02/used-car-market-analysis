"""Export a compact subset of saved research artifacts without fitting models."""
import json
from pathlib import Path
import zipfile

import pandas as pd
from src import config
from src.splitting import load_partition
from src.train_evaluate import verify_freeze


def main():
    verify_freeze()
    archive_path=config.PROJECT_ROOT/'docs/evidence/report_evidence.zip'
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    results=config.RESULTS_DIR
    worked=json.loads((config.ARTIFACTS_DIR/'bayesian_worked_example.json').read_text(encoding='utf-8'))
    largest=pd.read_csv(results/'largest_errors.csv')
    ids={worked['listing_id'],*largest.listing_id.tolist()}
    rows=load_partition('test'); rows=rows[rows.listing_id.isin(ids)]
    predictions=pd.read_csv(results/'predictions.csv'); predictions=predictions[predictions.partition.eq('test') & predictions.listing_id.isin(ids)]
    with zipfile.ZipFile(archive_path,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        paths=[*config.ARTIFACTS_DIR.glob('*.json'),*config.PLOTS_DIR.glob('*.png'),
               *[p for p in results.glob('*.csv') if p.stat().st_size<2_000_000],
               config.DATA_DIR/'source_manifest.json',config.PROCESSED_DATA_DIR/'cleaning_rules.json',
               config.PROJECT_ROOT/'docs/ai_log.md']
        for path in paths:
            archive.write(path,path.relative_to(config.PROJECT_ROOT).as_posix())
        archive.writestr('report_cases/listing_provenance.csv',rows.to_csv(index=False))
        archive.writestr('report_cases/frozen_predictions.csv',predictions.to_csv(index=False))
    print(f'Report evidence saved: {archive_path.name} ({archive_path.stat().st_size:,} bytes)')


if __name__=='__main__':
    main()
