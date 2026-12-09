# Used Car Market Analysis Dashboard

A reproducible Foundations of Data Science project analysing historical UK used-car asking prices. The browser application presents statistical inference, controlled model experiments, frozen predictions and diagnostic evidence. It is not a live pricing service, a transaction-price estimator, or a causal or longitudinal study.

## Project highlights

| Project metric | Value |
|---|---:|
| Cleaned listings | 97,711 |
| Test listings | 19,548 |
| Regression model families | 10 |
| Selected MLP test MAE | £1,336.73 |
| Selected MLP test RMSE | £2,188.39 |
| Selected MLP test R² | 0.949834 |
| MAE reduction versus manufacturer/year baseline | 67.08% |
| Passing automated checks (current local suite) | 88/88 |
| Fresh-environment checks (earlier verified revision) | 78/78 |

**Explore:** [Run locally](#setup-and-launch) · [Technical report](report.pdf) · [Frozen results and models](https://github.com/Eitan02/used-car-market-analysis/releases/tag/v1.1.0) · [Reproducibility evidence](docs/verification_final_layout.json)

## Selected findings

### Predictive performance

![Held-out MLP predictions against recorded asking prices, including the equality line](docs/figures/actual_vs_predicted_mlp.png)

The MLP was selected using validation MAE before the final test evaluation. The figure shows the original held-out predictions, including large errors at the high-price end. R² measures performance relative to a mean-price predictor; it is not a percentage of correctly predicted listings.

### Statistical inference

![Raw and adjusted petrol–diesel and automatic–manual price contrasts with 95% bootstrap intervals](docs/figures/group_effects_test.png)

The petrol-minus-diesel contrast reverses from −£4,543.77 before adjustment to +£1,410.24 within eligible strata (95% bootstrap interval: £1,191.25 to £1,654.08; 55.1% common-support coverage). This is an observational association, not a causal estimate. Automatic versus manual also shows a substantial reduction in the contrast after adjustment.

### Engineering and reproducibility

The project separates data acquisition, preprocessing, statistical analysis, model selection, frozen evaluation and the interactive Streamlit dashboard. A group-aware split prevents identical canonical predictor profiles crossing partitions. The five-screen application supports listing replay, predictive intervals, model comparison, failure analysis and CSV export. A fresh-environment rebuild reproduced the split and model selection, with all ten models' metrics matching within numerical tolerance.

The figures are unmodified copies of the original frozen research plots. The following sections document the scientific protocol, limitations and reproducibility instructions.

## Setup and launch

Validated development platform: Windows 11, Python 3.12.10 (64-bit), Intel Core i7-1255U, 12 logical processors, 16 GB RAM; CPU only. Use a clean Python 3.12 environment. The application requires no conversational AI at runtime. Internet access is needed for package installation and the first dataset download.

From the project root in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r environment/requirements.txt -r environment/requirements-lock.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe main.py
```

For an exact dependency snapshot, when `environment/requirements-lock.txt` is supplied, install both `environment/requirements.txt` and `environment/requirements-lock.txt` in the fresh environment. The latter records the installed direct and indirect package versions.

`main.py` verifies the pinned raw source bundle, checks the content-hash inventory of generated outputs, regenerates missing or stale stages and launches Streamlit. A current run skips training and final evaluation. The local browser URL is normally `http://localhost:8501`; use Ctrl+C in the terminal to stop it. To prepare all data and results without launching the browser:

```powershell
.\.venv\Scripts\python.exe main.py --prepare-only
.\.venv\Scripts\python.exe -m pytest checks -v
```

Run the preparation command before the checks because several tests require the real saved artifacts. The first run creates `data/` and `artifacts/`; no generated files are required in the initial source checkout. `--adopt-existing` is only a one-time migration option for previously verified manual artifacts with unchanged source code, not a normal fresh-checkout command.

## Data and analysis protocol

Source: Aditya Desai, [100,000 UK Used Car Data Set](https://www.kaggle.com/datasets/adityadesai13/used-car-dataset-ford-and-mercedes), version 3, CC0: Public Domain. The official KaggleHub handle is `adityadesai13/used-car-dataset-ford-and-mercedes/versions/3`. The source file inventory and SHA256 values are pinned in `src/data.py` and checked before use. The nine primary manufacturer files contain 99,187 records; the four alternate files contain 18,963 records and are audited but not appended.

The cleaning pipeline retains 97,711 records in 95,983 predictor-profile groups. Seed 42 assigns groups to approximate 60/20/20 training, validation and test partitions (58,618 / 19,545 / 19,548 rows). Transformations are fitted on training only; hyperparameters and the default model are selected using validation MAE. The analysis plan and models are frozen before the final test evaluation. The default MLP uses 16 hidden neurons; its original frozen test MAE is GBP 1,336.73, RMSE GBP 2,188.39 and R² 0.949834. These historical results are not a performance guarantee for new markets or future listings.

## Application screens

- Data Overview: source, audit, field definitions, training distributions, price-bin comparison and split inventory.
- Statistical Analysis: correlations, subgroup support, adjusted contrasts and uncertainty, VIF, PCA and cluster profiles.
- Inspect One Listing: select a held-out stable ID and model, estimate, inspect provenance and supported intervals, then separately reveal the recorded price and signed/absolute error.
- Compare Models: fixed full-test and validation scores, filtered exploratory metrics, equality-line scatter and CSV export.
- Inspect Model Behaviour: regularisation, ablation, complexity, learning curves, interval reliability and residual/failure diagnostics.

## Source layout and commands

| Module or command | Responsibility |
|---|---|
| `src/config.py` | Paths, seed and shared constants |
| `src/data.py` | Acquisition, integrity and source inventory |
| `src/data_cleaning.py` | Canonicalisation, audit, exclusion and grouping |
| `src/splitting.py` | Group-aware assignment and partition access |
| `src/features.py` | Training-fitted feature transformations |
| `src/descriptive_analysis.py` | Training descriptions and validation TV |
| `src/statistical_analysis.py` | Correlations, bootstrap, stratified effects and tests |
| `src/latent_structure.py` | VIF, PCA and K-Means |
| `src/models.py`, `src/train_evaluate.py` | Fitting, selection, uncertainty and model freeze |
| `src/final_evaluation.py` | Frozen final evaluation and failure diagnostics |
| `dashboard/services.py`, `dashboard/views.py`, `dashboard/distribution_notes.py`, `dashboard/app.py` | Read-only application and replay |
| `src/pipeline.py`, `main.py` | Dependency-aware orchestration |
| `checks/` | Executable automated checks |
| `scripts/prepare_analysis.py`, `scripts/prepare_statistics.py`, `scripts/train_models.py`, `scripts/evaluate_models.py` | Individual pipeline entry points; `main.py` orchestrates the complete workflow |
| `scripts/clean.py`, `scripts/reset.py` | Safe generated-output cleanup and explicit full reset |
| `scripts/collect_report_evidence.py` | Compact report evidence export; not the complete saved-model bundle |
| `scripts/verify_fresh_checkout.py` | Disposable clean-environment rebuild and verification |

## Generated files and units

- `data/raw/`: unchanged downloaded CSV files; `data/source_manifest.json`: attribution, version, schemas, rows and checksums.
- `data/processed/`: retained and excluded Parquet records and cleaning rules. Stable IDs are source filename plus 1-based data record number; `group_id` identifies canonical predictor profiles, not verified vehicle identities.
- `artifacts/config.json`: integrated scientific configuration; stage JSON files record splits, transformations and statistical settings; `model_freeze.json` and `evaluation_manifest.json` establish the frozen evaluation protocol; `pipeline_manifest.json` records content hashes.
- `artifacts/models/`: ten saved model bundles, preprocessors, latent transformation and shallow-tree diagnostic model. Load only trusted joblib files.
- `artifacts/results/`: audit, split, prediction, validation, metric, statistical, experiment, interval and residual CSV files. `predictions.csv` includes validation and test identifiers, raw/scored means, actual prices, signed residuals and supported intervals; unsupported intervals and empty statistics are missing, not zero. Prices, errors and interval widths use GBP; mileage uses miles; engine size uses litres; predictive variances use GBP squared. Residual = actual minus scored prediction. All fixed dashboard results read saved files.
- `artifacts/plots/`: generated analytical figures.

## Verification and cleanup

The original layout recorded 78 passing automated checks in 51.74 seconds. Initial model training/freeze took 149.47 seconds on the stated hardware. A disposable fresh-environment run then passed: dependency installation 182.07 s, clean regeneration 278.97 s, checks 51.68 s and repeat execution 3.71 s. The original frozen artifacts were preserved. The source-only directory reorganization passed all 78 checks in 40.77 s and a normal preparation run reused all frozen outputs. The independent pre-layout verification is linked below. The final-layout disposable verification also passed all seven steps, including regeneration in 236.48 s (pipeline-reported elapsed time: 215.34 s), 78 automated checks in the fresh environment (49.01 s step time), and repeat execution in 5.20 s. The split file, selected candidates, default model and evaluation counts matched the original; all ten models matched within numerical tolerance (largest absolute metric difference: 4.55e-13 in random forest RMSE). Original frozen artifacts were preserved.

A full reset and regeneration on the same development machine subsequently completed in 267.23 s. Comparison against the original release archive verified 13 raw CSV files and the split file byte-for-byte, plus 46 result tables within relative tolerance 1e-9 and absolute tolerance 1e-8. Timing fields (`fit_seconds` and two nested Bayesian timing fields) were excluded from scientific equality; 77 other archive members were not content-compared. The expanded local suite passed all 88 checks in 83.99 s without warnings, including the five-screen table, export-payload and read-only integration checks. These results are distinct from the earlier 78-test fresh-environment run.

```powershell
.\.venv\Scripts\python.exe -m scripts.clean --dry-run
```

After inspecting the targets, `scripts/clean.py` without `--dry-run` removes generated data, artifacts and listed caches. It preserves source, environment and authored documentation. Stop the dashboard before cleanup.

### Reset to a source-only project

```powershell
python -B -m scripts.reset --dry-run
python -B -m scripts.reset --yes
python main.py
```

The reset removes `data/` (including downloaded raw CSV files and processed datasets), `artifacts/` (including all saved models, predictions, statistics, plots and manifests), generated Python/test caches, and the temporary `docs/evidence/fresh_verification.json`, `fresh_verification.log` and `report_evidence.zip` when present. Empty generated directories are removed as well. The default invocation is a preview; `--yes` explicitly authorises deletion. `-B` prevents new Python bytecode during reset. The next normal launch automatically downloads the pinned dataset again, recreates the required directories, and regenerates the complete research pipeline under the same frozen procedure. Optional verification and evidence exports are recreated only by their respective commands.

Reset preserves source code, tests, the report, README, AI log, dependency files, `.venv`, `.git`, authored documentation, historical verification snapshots and the external submission ZIP. Never use reset to replace the published original research artifacts; keep the verified release archive as the reference. Full regeneration is reproducible within numerical tolerance rather than guaranteed byte-identical.

To verify without deleting the working results, run `python -m scripts.verify_fresh_checkout`. It copies the source and generated directories into a temporary project, installs dependencies in a new environment, cleans the disposable copy, regenerates, runs checks, compares the selected models and scores, and verifies cache reuse. It records `docs/evidence/fresh_verification.json`, `docs/evidence/fresh_verification.log` and `environment/requirements-lock.txt`. The original frozen files are not replaced.

## Deliverables and saved results

- [Technical report](report.pdf) (four required parts, 14 pages).
- [AI development log](docs/ai_log.md).
- [Independent pre-layout verification](docs/verification_pre_layout.json).
- [Actual Bayesian listing replay](docs/examples/listing_replay.csv) and [filtered Hyundai export](docs/examples/mlp_test_filtered.csv).
- [Original dataset](https://www.kaggle.com/datasets/adityadesai13/used-car-dataset-ford-and-mercedes), pinned version 3.
- [Final-layout verification](docs/verification_final_layout.json).
- [Full-reset result comparison](docs/regeneration_comparison.json).
- [Verified release v1.1.0](https://github.com/Eitan02/used-car-market-analysis/releases/tag/v1.1.0) ([matching source tag](https://github.com/Eitan02/used-car-market-analysis/tree/v1.1.0)).
- [Saved models, data and results ZIP](https://github.com/Eitan02/used-car-market-analysis/releases/download/v1.1.0/used-car-market-frozen-results.zip) and [member inventory](docs/release_inventory.json).
- Screen recording: pending; the final recording link will be added after capture and access verification.

The source checkout deliberately omits generated `data/` and `artifacts/`. For use with supplied saved results, download the verified `used-car-market-frozen-results.zip` release asset linked above. The matching release archive is 98,563,260 bytes and contains 137 files. Its SHA256 is `9bc25bc0a81cad4f6dc6af6ef84279ae4da7bfe7b68920fe13d1809b8ad401c8` (also recorded in `docs/release_inventory.json` and the GitHub release). Verify it with `Get-FileHash -Algorithm SHA256 -LiteralPath "used-car-market-frozen-results.zip"` from the download directory, then extract into the repository root (the ZIP contains `data/` and `artifacts/`), install the locked dependencies, and run `python main.py --prepare-only`. If the source revision and generated bytes match the pinned inventory, no training is required. Use the matching v1.1.0 source tag with this archive. The release contains the regenerated outputs checked against the original research archive in the full-reset result comparison; the historical verification snapshots refer to earlier source revisions. Use `python main.py` to launch. Do not load untrusted joblib files. If a release asset is not available, normal preparation regenerates everything.

Maintainer packaging: `python -m scripts.package_submission --verification-report docs/verification_final_layout.json --output-dir "../FoDS_Used_Cars_Project_final_submission"`. Choose an unused output directory for each package. The script verifies the current generated outputs and writes an archive and checksum outside the source repository. `docs/release_inventory.json` records the release member hashes. `docs/verification_final_layout.json` records the earlier successful fresh-environment verification; `docs/regeneration_comparison.json` records the subsequent comparison of regenerated results. No model is refitted by packaging. The recording link and assessor access must be verified before submission.

The report documents observational limitations, missing source conventions, unsupported groups, predictive uncertainty and measured failure cases. The frozen scientific choices are not tuned against the test set.
