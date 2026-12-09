"""Evaluate the frozen models and prespecified statistical plan without refitting."""
import json
import time

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src import config
from src.features import RAW_PREDICTORS
from src.models import (METHODS, INTERVAL_COLUMNS, VARIANCE_COLUMNS, point_metrics,
                        prediction_table, design_with_intercept)
from src.splitting import load_partition
from src.statistical_analysis import PLAN_PATH, add_bands, band_labels, confirmatory_analysis
from src.latent_structure import LATENT_PATH, evaluate_latent_test
from src.train_evaluate import verify_freeze, model_path, sha256, write_csv, write_json

SMALL_GROUP = 30
LARGEST_COUNT = 10
REPLAY_RTOL = 1e-9
REPLAY_ATOL = 1e-6
GROUP_FIELDS = ('manufacturer', 'fuelType', 'transmission', 'year_band', 'mileage_band')


def interval_summary(actual, lower, upper):
    """Inclusive empirical coverage and mean width; empty groups unavailable."""
    y, lo, hi = (np.asarray(a, dtype=float) for a in (actual, lower, upper))
    if not (y.shape == lo.shape == hi.shape):
        raise ValueError('Interval arrays must have matching shapes.')
    if not len(y):
        return dict(n=0, covered_n=0, coverage=np.nan, mean_width_gbp=np.nan, status='unavailable')
    if not (np.isfinite(y).all() and np.isfinite(lo).all() and np.isfinite(hi).all()) or np.any(lo > hi):
        raise ValueError('Invalid supported prediction interval.')
    covered = int(((lo <= y) & (y <= hi)).sum())
    return dict(n=len(y), covered_n=covered, coverage=covered/len(y), mean_width_gbp=float(np.mean(hi-lo)), status='available')


def evaluation_groups(training, test, plan):
    """Freeze numeric boundaries; include training categories and empty bands."""
    groups = {}
    for field in GROUP_FIELDS:
        if field.endswith('_band'):
            edges = plan['year_edges' if field == 'year_band' else 'mileage_edges']
            labels = band_labels(pd.Series([edges[0]-1, *edges]), edges).tolist()
            groups[field] = labels + ['__MISSING__']
        else:
            groups[field] = sorted(set(training[field].dropna().astype(str)) | set(test[field].dropna().astype(str)) | {'__MISSING__'})
    return groups


def group_slices(frame, groups, fields):
    yield 'overall', 'ALL', frame
    for field in fields:
        values = frame[field].astype('string').fillna('__MISSING__')
        for label in groups[field]:
            yield field, label, frame.loc[values.eq(label)]


def coverage_table(predictions, groups):
    rows = []
    for method in ('gamma', 'bayesian'):
        block = predictions.loc[predictions.model.eq(method)]
        for field, label, part in group_slices(block, groups, ('manufacturer','year_band','mileage_band')):
            for level in (80,95):
                result = interval_summary(part.actual_price, part[f'lower_{level}'], part[f'upper_{level}'])
                rows.append(dict(model=method, partition='test', grouping=field, group=label,
                                 nominal_level=level, small_group=0 < len(part) < SMALL_GROUP, **result))
    return pd.DataFrame(rows)


def residual_table(predictions, groups, default):
    block = predictions.loc[predictions.model.eq(default)]
    rows = []
    for field, label, part in group_slices(block, groups, GROUP_FIELDS):
        e = part.residual.to_numpy(float)
        rows.append(dict(model=default, partition='test', grouping=field, group=label,
                         n=len(e), small_group=0 < len(e) < SMALL_GROUP,
                         mean_residual_gbp=float(e.mean()) if len(e) else np.nan,
                         mae=float(np.abs(e).mean()) if len(e) else np.nan,
                         rmse=float(np.sqrt(np.mean(e**2))) if len(e) else np.nan,
                         status='available' if len(e) else 'unavailable'))
    return pd.DataFrame(rows)


def largest_errors(predictions, listings, default, count=LARGEST_COUNT):
    frame = predictions.loc[predictions.model.eq(default)].copy()
    frame['absolute_error'] = frame.residual.abs()
    frame = frame.sort_values(['absolute_error','listing_id'], ascending=[False,True], kind='stable').head(count)
    details = listings[['listing_id','model','engineSize','mpg','tax','source_file','source_row']].rename(columns={'model':'vehicle_model'})
    frame = frame.merge(details, on='listing_id', how='left', validate='one_to_one', sort=False)
    frame.insert(0,'error_rank',np.arange(1,len(frame)+1))
    return frame


def bayesian_worked_example(bundle, listing):
    """Store all encoded inputs and terms for a genuine one-listing calculation."""
    x = bundle.preprocessor.transform(listing)
    z = design_with_intercept(x)[0]
    est = bundle.estimator
    mean = est.posterior_mean
    sz = est.posterior_covariance @ z
    result = bundle.predict(listing)
    return dict(listing_id=str(listing.listing_id.iloc[0]), source_file=str(listing.source_file.iloc[0]),
                source_row=int(listing.source_row.iloc[0]), actual_price=float(listing.price.iloc[0]),
                alpha=float(est.alpha), noise_variance=float(est.noise_variance),
                feature_names=['intercept', *map(str,bundle.preprocessor.get_feature_names_out())],
                z=z.tolist(), posterior_mean=mean.tolist(), covariance_times_z=sz.tolist(),
                mean_terms=(z*mean).tolist(), coefficient_variance_terms=(z*sz).tolist(),
                **{k:float(result[k][0]) for k in ('raw_mean','scored_mean','coefficient_variance','predictive_variance',*INTERVAL_COLUMNS)})


def save_plot(fig, name):
    fig.tight_layout(); fig.savefig(config.PLOTS_DIR/name,dpi=140); plt.close(fig)


def evaluation_plots(predictions, residuals, default):
    config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    for method in METHODS:
        block=predictions.loc[predictions.model.eq(method)]
        fig,ax=plt.subplots(figsize=(6,5))
        ax.scatter(block.actual_price,block.scored_mean,s=3,alpha=.22,rasterized=True)
        high=max(block.actual_price.max(),block.scored_mean.max())
        ax.plot([0,high],[0,high],color='black',linestyle='--',label='Equality')
        ax.set(xlabel='Recorded price (GBP)',ylabel='Scored estimate (GBP)',title=f'Final test: {method} (n={len(block):,})');ax.legend()
        save_plot(fig,f'actual_vs_predicted_{method}.png')
    block=predictions.loc[predictions.model.eq(default)]
    for field,label in [('scored_mean','Estimated price (GBP)'),('mileage','Mileage (miles)'),('year','Reported year')]:
        fig,ax=plt.subplots(figsize=(7,4))
        ax.scatter(block[field],block.residual,s=4,alpha=.2,rasterized=True);ax.axhline(0,color='black',linewidth=1)
        ax.set(xlabel=label,ylabel='Actual minus estimate (GBP)',title=f'Final test residuals: {default} (n={len(block):,})')
        save_plot(fig,f'residual_vs_{field}.png')
    for field in GROUP_FIELDS:
        part=residuals.loc[residuals.grouping.eq(field)&residuals.n.gt(0)]
        fig,ax=plt.subplots(figsize=(8,max(3, .35*len(part)+1.4)))
        labels=[f'{r.group} (n={r.n:,})'+(' *' if r.small_group else '') for r in part.itertuples()]
        ax.barh(labels,part.mean_residual_gbp);ax.axvline(0,color='black',linewidth=1)
        ax.set(xlabel='Mean signed residual (GBP)',title=f'Final test: {default}; * n < 30')
        save_plot(fig,f'residual_by_{field}.png')


def evaluate_frozen_models():
    started=time.perf_counter()
    freeze=verify_freeze()  # Must occur before any test outcomes are read.
    (config.ARTIFACTS_DIR/'evaluation_manifest.json').unlink(missing_ok=True)
    plan=json.loads(PLAN_PATH.read_text(encoding='utf-8'))
    default=freeze['default_model']
    training_categories=load_partition('train',columns=['manufacturer','fuelType','transmission'])
    test=load_partition('test')
    groups=evaluation_groups(training_categories,test,plan)
    predictions=[]; metrics=[]; replays=[]
    sample=test.iloc[:32].copy()
    with threadpool_limits(limits=2):
        for method in METHODS:
            bundle=joblib.load(model_path(method))
            table=prediction_table(bundle,test,'test')
            # Replay without access to the recorded target; check every supported output.
            replay=bundle.predict(sample.drop(columns='price'))
            altered=bundle.predict(sample.assign(price=123456789.))
            for field in ('raw_mean','scored_mean',*INTERVAL_COLUMNS,*VARIANCE_COLUMNS):
                np.testing.assert_allclose(replay[field],table[field].iloc[:len(sample)],rtol=REPLAY_RTOL,atol=REPLAY_ATOL,equal_nan=True)
                np.testing.assert_allclose(altered[field],replay[field],rtol=REPLAY_RTOL,atol=REPLAY_ATOL,equal_nan=True)
            replays.append(dict(model=method,n=len(sample),status='passed',rtol=REPLAY_RTOL,atol=REPLAY_ATOL))
            metrics.append(dict(model=method,partition='test',**point_metrics(table.actual_price,table.scored_mean),
                                fit_seconds=bundle.fit_seconds,candidate_id=bundle.settings['candidate_id'],default=method==default))
            predictions.append(table)
            print(f"{method}: test MAE={metrics[-1]['mae']:,.2f} GBP",flush=True)
            if method=='bayesian':
                worked=bayesian_worked_example(bundle,test.iloc[:1])
            del bundle
    test_predictions=add_bands(pd.concat(predictions,ignore_index=True),plan)
    validation=add_bands(pd.read_csv(config.RESULTS_DIR/'validation_predictions.csv',dtype={'listing_id':str,'group_id':str}),plan)
    all_predictions=pd.concat([validation,test_predictions],ignore_index=True)
    metrics=pd.DataFrame(metrics)
    metrics['test_rank']=metrics.mae.rank(method='first').astype(int)
    validation_metrics=pd.read_csv(config.RESULTS_DIR/'validation_metrics.csv').set_index('model')
    metrics['validation_mae']=metrics.model.map(validation_metrics.mae)
    metrics['validation_rank']=metrics.validation_mae.rank(method='first').astype(int)
    coverage=coverage_table(test_predictions,groups)
    residuals=residual_table(test_predictions,groups,default)
    errors=largest_errors(test_predictions,test,default)
    gamma=test_predictions.loc[test_predictions.model.eq('gamma'),'negative_log_density']
    if not np.isfinite(gamma).all(): raise ValueError('Nonfinite Gamma test log density.')
    density=pd.DataFrame([dict(model='gamma',partition='test',n=len(gamma),mean_negative_log_density=float(gamma.mean()),convention='Negative natural log of continuous density with price measured in GBP; not an exact-price probability.')])
    for name,frame in [('predictions.csv',all_predictions),('metrics.csv',metrics),('interval_coverage.csv',coverage),('gamma_density.csv',density),('residual_groups.csv',residuals),('largest_errors.csv',errors),('test_replay_checks.csv',pd.DataFrame(replays))]:
        write_csv(name,frame)
    write_json(config.ARTIFACTS_DIR/'bayesian_worked_example.json',worked)
    print('\nCONFIRMATORY INFERENCE',flush=True)
    correlations,comparisons=confirmatory_analysis(test,plan)
    evaluate_latent_test(test,joblib.load(LATENT_PATH))
    evaluation_plots(test_predictions,residuals,default)
    verify_freeze()  # No frozen artifact may have changed.
    write_json(config.ARTIFACTS_DIR/'evaluation_manifest.json',dict(status='evaluated_without_refit',default_model=default,test_n=len(test),validation_n=freeze['validation_n'],freeze_sha256=sha256(config.ARTIFACTS_DIR/'model_freeze.json'),small_group_threshold=SMALL_GROUP,elapsed_seconds=time.perf_counter()-started))
    print('\nFINAL TEST METRICS\n'+metrics.to_string(index=False))
    print('\nOVERALL INTERVAL COVERAGE\n'+coverage[coverage.grouping.eq('overall')].to_string(index=False))
    print('\nGAMMA DENSITY\n'+density.to_string(index=False))
    print('\nTEST CORRELATIONS\n'+correlations.to_string(index=False))
    print('\nTEST GROUP COMPARISONS\n'+comparisons.to_string(index=False))
    print('\nRESIDUAL GROUPS\n'+residuals.to_string(index=False))
    print('\nLARGEST ERRORS\n'+errors[['error_rank','listing_id','manufacturer','vehicle_model','year','mileage','engineSize','mpg','tax','fuelType','transmission','actual_price','scored_mean','residual','absolute_error']].to_string(index=False))
    print('\nBAYESIAN WORKED EXAMPLE\n'+json.dumps({k:v for k,v in worked.items() if not isinstance(v,list)},indent=2))
    print('Frozen model integrity: PASSED. No model was refitted or reselected.')
    return metrics
