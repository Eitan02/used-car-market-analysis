"""Dependency-aware regeneration and content-hash inventory for local runs."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

from src import config

MANIFEST = config.ARTIFACTS_DIR / 'pipeline_manifest.json'


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def relative(path):
    return path.relative_to(config.PROJECT_ROOT).as_posix()


def inventory(paths):
    result = {}
    for path in paths:
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError(f'Missing or invalid file: {path}')
        result[relative(path)] = digest(path)
    return result


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n',encoding='utf-8')
    tmp.replace(path)


@dataclass(frozen=True)
class Stage:
    name: str
    sources: tuple
    outputs: tuple
    run: object


def stages():
    from src.data_cleaning import prepare_data
    from scripts.prepare_analysis import main as prepare_analysis
    from scripts.prepare_statistics import main as prepare_statistics
    from src.train_evaluate import train_and_freeze, model_path
    from src.models import METHODS
    from src.final_evaluation import evaluate_frozen_models
    a,r,p,m,d = config.ARTIFACTS_DIR,config.RESULTS_DIR,config.PLOTS_DIR,config.MODELS_DIR,config.PROCESSED_DATA_DIR
    def files(root, names, suffix=''):
        return tuple(root/(name+suffix) for name in names.split())
    def sources(names):
        return tuple(config.PROJECT_ROOT/name for name in names.split())
    return (
        Stage('cleaning', sources('src/data.py src/data_cleaning.py'),
              files(d,'listings excluded_listings','.parquet')+(d/'cleaning_rules.json',)+files(r,'data_audit alternative_audit field_definitions','.csv'),prepare_data),
        Stage('analysis',sources('src/splitting.py src/features.py src/descriptive_analysis.py scripts/prepare_analysis.py'),
              files(a,'split_config feature_config descriptive_config','.json')+files(m,'preprocessor polynomial_preprocessor','.joblib')+
              files(r,'splits split_counts descriptive_statistics price_group_summary price_bin_counts price_bin_comparison price_bin_manufacturer_composition total_variation','.csv')+
              files(p,'price_histogram price_histogram_log price_by_manufacturer price_by_fuelType price_by_transmission price_vs_year price_vs_mileage price_distribution_comparison','.png'),prepare_analysis),
        Stage('statistics',sources('src/statistical_analysis.py src/latent_structure.py scripts/prepare_statistics.py'),
              files(a,'statistical_plan latent_config','.json')+(m/'latent_structure.joblib',)+
              files(r,'correlation_matrices correlations correlation_subgroups group_comparisons strata resampling_results vif pca_loadings pca_variance cluster_selection cluster_profiles latent_projections cluster_validation_sample','.csv')+
              files(p,'pearson_correlations spearman_correlations group_effects_train pca_projection_train pca_projection_validation cluster_prices_train cluster_prices_validation pca_scree pca_loadings cluster_selection','.png'),prepare_statistics),
        Stage('training',sources('src/models.py src/train_evaluate.py scripts/train_models.py'),
              (config.CONFIG_PATH,a/'model_experiments.json',a/'model_freeze.json',m/'shallow_tree.joblib')+tuple(model_path(method) for method in METHODS)+
              files(r,'validation_results validation_metrics validation_predictions baseline_lookup coefficients coefficient_paths mlp_width_summary ablation_results learning_curves learning_curve_summary forest_permutation_repeats forest_permutation_importance shallow_tree_path polynomial_profiles polynomial_comparison model_reload_checks','.csv')+
              files(p,'polynomial_profiles ridge_penalty lasso_penalty ridge_coefficient_paths lasso_coefficient_paths ridge_ablation ridge_learning_curve mlp_widths forest_permutation_importance','.png'),train_and_freeze),
        Stage('evaluation',sources('src/final_evaluation.py scripts/evaluate_models.py'),
              files(a,'evaluation_manifest bayesian_worked_example','.json')+files(r,'predictions metrics interval_coverage gamma_density residual_groups largest_errors test_replay_checks','.csv')+
              tuple(p/f'actual_vs_predicted_{method}.png' for method in METHODS)+
              files(p,'residual_vs_scored_mean residual_vs_mileage residual_vs_year residual_by_manufacturer residual_by_fuelType residual_by_transmission residual_by_year_band residual_by_mileage_band group_effects_test pca_projection_test cluster_prices_test','.png'),evaluate_frozen_models),
    )


def shared_inputs():
    return (config.PROJECT_ROOT/'src/config.py', config.PROJECT_ROOT/'environment/requirements.txt', config.DATA_DIR/'source_manifest.json')


def stage_record(stage):
    return {'inputs':inventory((*shared_inputs(), *stage.sources)), 'outputs':inventory(stage.outputs)}


def stage_valid(stage, recorded):
    try:
        return stage_record(stage)==recorded
    except (OSError, ValueError):
        return False


def first_invalid(pipeline, records):
    for index,stage in enumerate(pipeline):
        if not stage_valid(stage, records.get(stage.name)):
            return index
    return len(pipeline)


def verify_completed():
    from src.train_evaluate import verify_freeze
    from src.train_evaluate import FROZEN_PATH
    freeze=verify_freeze()
    evaluation=json.loads((config.ARTIFACTS_DIR/'evaluation_manifest.json').read_text(encoding='utf-8'))
    if (evaluation.get('status')!='evaluated_without_refit' or evaluation.get('freeze_sha256')!=digest(FROZEN_PATH)
            or evaluation.get('default_model')!=freeze.get('default_model')):
        raise ValueError('Final evaluation does not match the frozen model set.')


def run_pipeline(adopt_existing=False):
    from src.data import ensure_source_data
    from src.train_evaluate import verify_freeze
    started=time.perf_counter()
    ensure_source_data()
    pipeline=stages()
    if adopt_existing:
        if MANIFEST.exists():
            raise ValueError('A pipeline inventory already exists. Use normal execution; do not overwrite provenance.')
        # Explicit migration of a previously verified manual run. Historical source
        # hashes are unavailable; the operator attests the current source is unchanged.
        verify_completed()
        records={stage.name:stage_record(stage) for stage in pipeline}
        atomic_json(MANIFEST,{'schema':1,'origin':'explicit migration of verified manual run','stages':records})
        print('Adopted existing verified artifacts. No models refitted.')
        return []
    try:
        state=json.loads(MANIFEST.read_text(encoding='utf-8'))
        if state.get('schema')!=1: raise ValueError('Invalid pipeline inventory schema.')
        records=state['stages']
        if not isinstance(records,dict): raise ValueError('Invalid stage records.')
    except (OSError, ValueError, KeyError, TypeError):
        state={}; records={}
    index=first_invalid(pipeline,records)
    # The frozen file list independently detects corruption even if the inventory
    # is otherwise consistent. A changed frozen output requires refitting.
    if index>=3:
        try: verify_freeze()
        except (OSError, ValueError, KeyError, TypeError): index=3
    if index==len(pipeline):
        try: verify_completed()
        except (OSError, ValueError, KeyError, TypeError): index=len(pipeline)-1
    if index==len(pipeline):
        print('All generated artifacts are current and verified. Training and evaluation skipped.')
        return []
    # Remove stale readiness markers before regeneration. The pipeline snapshot
    # is committed only once every dependent stage has completed successfully.
    (config.ARTIFACTS_DIR/'evaluation_manifest.json').unlink(missing_ok=True)
    rebuilt=[]
    for stage in pipeline[index:]:
        print(f'Regenerating stage: {stage.name}',flush=True)
        stage.run()
        rebuilt.append(stage.name)
    verify_completed()
    # Confirmatory evaluation appends test rows to several statistical tables;
    # hash their final state only after the full dependency chain completes.
    records={stage.name:stage_record(stage) for stage in pipeline}
    atomic_json(MANIFEST,{'schema':1,'origin':'generated by pipeline','stages':records,'last_regeneration_seconds':time.perf_counter()-started})
    print('Regenerated:',', '.join(rebuilt))
    print(f'Pipeline elapsed: {time.perf_counter()-started:.2f} seconds')
    return rebuilt
