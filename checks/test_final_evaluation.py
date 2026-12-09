"""Independent numerical and frozen final-test artifact checks."""
import json
import joblib
import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from src import config
from src.final_evaluation import (interval_summary,evaluation_groups,coverage_table,residual_table,
                                  largest_errors,bayesian_worked_example,REPLAY_RTOL,REPLAY_ATOL)
from src.models import METHODS, INTERVAL_COLUMNS, VARIANCE_COLUMNS, point_metrics, gamma_distribution
from src.splitting import load_partition
from src.statistical_analysis import make_statistical_plan,add_bands,PLAN_PATH
from src.train_evaluate import verify_freeze,model_path,sha256
from src.latent_structure import LATENT_PATH,project_records


def small_data():
    frame=pd.DataFrame(dict(listing_id=['b','a','c'],group_id=['g1','g2','g3'],manufacturer=['A','A','B'],model=['x','x','y'],
        year=[2015,2020,2020],mileage=[0,25000,50000],fuelType=['Petrol','Diesel','Petrol'],transmission=['Manual','Automatic','Manual'],
        engineSize=[1.,2.,3.],mpg=[50.,40.,30.],tax=[0.,100.,150.],source_file='test.csv',source_row=[1,2,3],price=[10.,20.,30.]))
    plan=make_statistical_plan(frame)
    group_levels=evaluation_groups(frame,frame,plan)
    predictions=add_bands(frame.rename(columns={'price':'actual_price'}),plan)
    predictions['scored_mean']=[12.,18.,31.]; predictions['residual']=predictions.actual_price-predictions.scored_mean
    for level in (80,95):
        predictions[f'lower_{level}']=[10.,15.,31.]; predictions[f'upper_{level}']=[12.,20.,35.]
    predictions=predictions.drop(columns=['model','engineSize','mpg','tax','source_file','source_row']).assign(model='gamma',partition='test')
    return frame,group_levels,predictions


def test_inclusive_interval_example_and_width():
    result=interval_summary([10,20,30],[10,15,31],[12,20,35])
    assert result['coverage']==pytest.approx(2/3)
    assert result['covered_n']==2 and result['mean_width_gbp']==pytest.approx(11/3)


def test_empty_and_invalid_intervals():
    empty=interval_summary([],[],[])
    assert empty['status']=='unavailable' and np.isnan(empty['coverage']) and np.isnan(empty['mean_width_gbp'])
    with pytest.raises(ValueError): interval_summary([1],[2],[1])
    with pytest.raises(ValueError): interval_summary([1],[np.nan],[2])


def test_coverage_support_counts_and_empty_groups():
    _,levels,frame=small_data()
    frame=pd.concat([frame,frame.assign(model='bayesian')],ignore_index=True)
    coverage=coverage_table(frame,levels)
    assert len(coverage.query("grouping == 'overall'"))==4
    assert coverage.query("grouping == 'overall'").coverage.eq(2/3).all()
    assert coverage.loc[coverage.n.eq(0),'status'].eq('unavailable').all()
    assert coverage.loc[coverage.n.gt(0),'small_group'].all()
    for _,block in coverage.query("grouping != 'overall'").groupby(['model','grouping','nominal_level']):
        assert block.n.sum()==3


def test_residual_sign_magnitude_and_empty_groups():
    _,levels,frame=small_data()
    table=residual_table(frame,levels,'gamma')
    overall=table.query("grouping == 'overall'").iloc[0]
    assert overall.mean_residual_gbp==pytest.approx(-1/3)
    assert overall.mae==pytest.approx(5/3) and overall.rmse==pytest.approx(np.sqrt(3))
    assert table.loc[table.n.eq(0),'mae'].isna().all()
    for _,block in table.query("grouping != 'overall'").groupby('grouping'):
        assert block.n.sum()==3


def test_largest_error_tie_break_and_provenance():
    listings,_,predictions=small_data()
    result=largest_errors(predictions,listings,'gamma',2)
    assert result.listing_id.tolist()==['a','b']
    assert result.error_rank.tolist()==[1,2]
    assert result.vehicle_model.tolist()==['x','x']
    assert result.source_row.tolist()==[2,1]


def test_band_inventory_includes_outer_and_missing_levels():
    _,levels,_=small_data()
    assert levels['year_band'][0]=='<2015' and levels['year_band'][-2]=='>=2025'
    assert levels['year_band'][-1]=='__MISSING__'
    assert levels['mileage_band'][-2]=='>=75000'


def test_real_final_prediction_accounting_and_metrics():
    freeze=verify_freeze()
    table=pd.read_csv(config.RESULTS_DIR/'predictions.csv',dtype={'listing_id':str,'group_id':str})
    metrics=pd.read_csv(config.RESULTS_DIR/'metrics.csv')
    test=load_partition('test')
    val=load_partition('validation',columns=['group_id','price'])
    assert len(table)==(len(test)+len(val))*len(METHODS)
    assert not table.duplicated(['partition','model','listing_id']).any()
    assert metrics.model.tolist()==list(METHODS)
    assert metrics.loc[metrics['default'],'model'].tolist()==[freeze['default_model']]
    assert set(table.partition)=={'test','validation'}
    for partition,source in [('test',test),('validation',val)]:
        for method in METHODS:
            block=table[table.partition.eq(partition)&table.model.eq(method)].set_index('listing_id').loc[source.listing_id]
            np.testing.assert_allclose(block.actual_price,source.price)
            np.testing.assert_allclose(block.residual,block.actual_price-block.scored_mean,rtol=1e-9,atol=1e-6)
            if method not in ('gamma','bayesian'): assert block[list(INTERVAL_COLUMNS)].isna().all().all()
            if partition=='test':
                saved=metrics[metrics.model.eq(method)].iloc[0]
                for field,value in point_metrics(block.actual_price,block.scored_mean).items(): assert saved[field]==pytest.approx(value)
    manifest=json.loads((config.ARTIFACTS_DIR/'evaluation_manifest.json').read_text(encoding='utf-8'))
    assert manifest['freeze_sha256']==sha256(config.ARTIFACTS_DIR/'model_freeze.json')


def test_real_interval_density_and_replay():
    test=load_partition('test')
    predictions=pd.read_csv(config.RESULTS_DIR/'predictions.csv',dtype={'listing_id':str}).query("partition == 'test'")
    coverage=pd.read_csv(config.RESULTS_DIR/'interval_coverage.csv')
    density=pd.read_csv(config.RESULTS_DIR/'gamma_density.csv').iloc[0]
    sample=test.iloc[:16]
    with threadpool_limits(limits=2):
        for method in METHODS:
            bundle=joblib.load(model_path(method))
            saved=predictions[predictions.model.eq(method)].set_index('listing_id').loc[sample.listing_id]
            without_target=bundle.predict(sample.drop(columns='price'))
            altered=bundle.predict(sample.assign(price=99999999.))
            for field in ('raw_mean','scored_mean',*INTERVAL_COLUMNS,*VARIANCE_COLUMNS):
                np.testing.assert_allclose(saved[field],without_target[field],rtol=REPLAY_RTOL,atol=REPLAY_ATOL,equal_nan=True)
                np.testing.assert_allclose(altered[field],without_target[field],rtol=REPLAY_RTOL,atol=REPLAY_ATOL,equal_nan=True)
            if method=='gamma':
                block=predictions[predictions.model.eq(method)]
                expected=gamma_distribution(block.raw_mean,bundle.dispersion,block.actual_price)['negative_log_density']
                np.testing.assert_allclose(expected,block.negative_log_density,rtol=1e-9,atol=1e-6)
                assert density.mean_negative_log_density==pytest.approx(expected.mean())
    for row in coverage.itertuples():
        block=predictions[predictions.model.eq(row.model)]
        if row.grouping!='overall': block=block[block[row.grouping].astype('string').fillna('__MISSING__').eq(row.group)]
        result=interval_summary(block.actual_price,block[f'lower_{row.nominal_level}'],block[f'upper_{row.nominal_level}'])
        assert row.n==result['n'] and row.covered_n==result['covered_n']
        np.testing.assert_allclose([row.coverage,row.mean_width_gbp],[result['coverage'],result['mean_width_gbp']],equal_nan=True)
    assert pd.read_csv(config.RESULTS_DIR/'test_replay_checks.csv').status.eq('passed').all()


def test_real_residual_groups_and_largest_cases():
    default=verify_freeze()['default_model']; test=load_partition('test')
    predictions=pd.read_csv(config.RESULTS_DIR/'predictions.csv',dtype={'listing_id':str}).query("partition == 'test' and model == @default")
    errors=pd.read_csv(config.RESULTS_DIR/'largest_errors.csv',dtype={'listing_id':str})
    expected=predictions.assign(absolute_error=predictions.residual.abs()).sort_values(['absolute_error','listing_id'],ascending=[False,True]).head(10)
    assert errors.listing_id.tolist()==expected.listing_id.tolist()
    assert errors.vehicle_model.tolist()==test.set_index('listing_id').loc[errors.listing_id,'model'].tolist()
    groups=pd.read_csv(config.RESULTS_DIR/'residual_groups.csv')
    for row in groups.itertuples():
        part=predictions if row.grouping=='overall' else predictions[predictions[row.grouping].astype('string').fillna('__MISSING__').eq(row.group)]
        assert row.n==len(part)
        if len(part):
            assert row.mean_residual_gbp==pytest.approx(part.residual.mean(),abs=1e-7)
            assert row.mae==pytest.approx(part.residual.abs().mean())
            assert row.rmse==pytest.approx(np.sqrt(np.mean(part.residual**2)))
        else: assert np.isnan(row.mae) and row.status=='unavailable'


def test_real_confirmatory_latent_and_bayesian_example():
    verify_freeze()
    test=load_partition('test')
    plan=json.loads(PLAN_PATH.read_text(encoding='utf-8'))
    correlations=pd.read_csv(config.RESULTS_DIR/'correlations.csv').query("partition == 'test'")
    assert set(correlations.predictor)=={'year','mileage'} and len(correlations)==2
    assert correlations.representative_groups.eq(test.group_id.nunique()).all()
    assert correlations.valid_replicates.eq(plan['bootstrap_resamples']).all()
    assert correlations.p_holm.between(0,1).all()
    effects=pd.read_csv(config.RESULTS_DIR/'group_comparisons.csv').query("partition == 'test'")
    assert set(effects.comparison)=={'fuel','transmission'}
    profiles=pd.read_csv(config.RESULTS_DIR/'cluster_profiles.csv').query("partition == 'test'")
    assert profiles.n.sum()==len(test)
    saved=pd.read_csv(config.RESULTS_DIR/'latent_projections.csv',dtype={'listing_id':str}).query("partition == 'test'")
    assert len(saved)==len(test) and saved.listing_id.is_unique
    bundle=joblib.load(LATENT_PATH)
    expected=project_records(test.iloc[:20],bundle,'test')
    subset=saved.set_index('listing_id').loc[expected.listing_id]
    np.testing.assert_allclose(subset[['pc1','pc2']],expected[['pc1','pc2']],rtol=1e-9,atol=1e-8)
    np.testing.assert_array_equal(subset.cluster,expected.cluster)
    worked=json.loads((config.ARTIFACTS_DIR/'bayesian_worked_example.json').read_text(encoding='utf-8'))
    assert sum(worked['mean_terms'])==pytest.approx(worked['raw_mean'])
    assert sum(worked['coefficient_variance_terms'])==pytest.approx(worked['coefficient_variance'])
    assert worked['noise_variance']+worked['coefficient_variance']==pytest.approx(worked['predictive_variance'])
    row=test[test.listing_id.eq(worked['listing_id'])]
    assert len(row)==1
    replay=bayesian_worked_example(joblib.load(model_path('bayesian')),row)
    assert replay['raw_mean']==pytest.approx(worked['raw_mean'])
