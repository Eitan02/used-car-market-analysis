"""Numerical, selection, persistence and real validation-artifact checks."""
import json
import joblib
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from src import config
from src.features import VehiclePreprocessor, RAW_PREDICTORS
from src.models import (METHODS, INTERVAL_COLUMNS, VARIANCE_COLUMNS, GroupMeanBaseline, StableOLS,
                        BayesianLinear, ModelBundle, bayesian_posterior, gamma_dispersion, gamma_distribution,
                        score_means, point_metrics, prediction_table)
from src import train_evaluate as training
from src.splitting import load_partition


def fixture_rows(n=36,seed=1):
    rng=np.random.default_rng(seed)
    return pd.DataFrame(dict(listing_id=[f'{seed}-{i}' for i in range(n)],group_id=[f'{seed}-g{i//2}' for i in range(n)],
        manufacturer=np.where(np.arange(n)%2,'A','B'),model=np.where(np.arange(n)%3,'x','y'),year=rng.integers(2010,2021,n).astype(float),
        mileage=rng.integers(0,80000,n).astype(float),engineSize=rng.uniform(1,3,n),mpg=rng.uniform(25,80,n),tax=rng.integers(0,300,n).astype(float),
        fuelType=np.where(np.arange(n)%3,'Petrol','Diesel'),transmission=np.where(np.arange(n)%2,'Manual','Automatic'),price=rng.uniform(3000,30000,n)))


def test_baseline_fallbacks():
    frame=pd.DataFrame({'manufacturer':['A','A','B'],'year':[2020,2021,2020],'price':[10.,30.,50.]})
    model=GroupMeanBaseline().fit(frame)
    query=pd.DataFrame({'manufacturer':['A','A','A','C',None],'year':[2020,1999,np.nan,2020,2020],'price':[999]*5})
    values,levels=model.predict_with_fallback(query)
    np.testing.assert_array_equal(values,[10,20,20,30,30]); assert levels==['manufacturer_year','manufacturer','manufacturer','overall','overall']
    assert model.lookup_table().query("level == 'overall'")['n'].iloc[0]==3


def test_known_metrics_and_raw_clipping():
    result=point_metrics([10,20,30],[12,17,31])
    assert result['mae']==2; assert result['rmse']==pytest.approx(np.sqrt(14/3))
    np.testing.assert_array_equal(score_means('ols',[-2,1.234]),[0,1.234])
    np.testing.assert_array_equal(score_means('gamma',[1,2]),[1,2])
    with pytest.raises(ValueError): score_means('gamma',[0,2])


def test_known_bayesian_posterior_and_prediction():
    mean,cov=bayesian_posterior([[1,0],[1,1]],[2,4],1,1)
    np.testing.assert_allclose(mean,[1.6,1.2]); np.testing.assert_allclose(cov,[[.4,-.2],[-.2,.6]])
    model=BayesianLinear(1,1,mean,cov); x=np.array([[2.]])
    assert model.predict(x)[0]==pytest.approx(4)
    result=model.predictive_distribution(x)
    assert result['coefficient_variance'][0]==pytest.approx(2)
    assert result['predictive_variance'][0]==pytest.approx(3)
    assert result['noise_variance'][0]==1
    assert result['lower_95'][0]==pytest.approx(4+stats.norm.ppf(.025)*np.sqrt(3))
    negative=BayesianLinear(1,1,np.array([-10.,0]),np.eye(2)).predictive_distribution(np.array([[0.]]))
    assert negative['upper_95'][0]<0


def test_gamma_distribution_and_floor():
    y=np.array([5.,15.]); mu=np.array([10.,10.]); phi=gamma_dispersion(y,mu)
    assert phi==pytest.approx(.25); assert gamma_dispersion(mu,mu)>0
    result=gamma_distribution(mu,phi,y); dist=stats.gamma(a=4,scale=2.5)
    assert dist.mean()==pytest.approx(10); np.testing.assert_allclose(result['predictive_variance'],dist.var())
    for level in (80,95):
        tail=(1-level/100)/2
        np.testing.assert_allclose(result[f'lower_{level}'],dist.ppf(tail)); np.testing.assert_allclose(result[f'upper_{level}'],dist.ppf(1-tail))
    np.testing.assert_allclose(result['negative_log_density'],-dist.logpdf(y)); assert np.isfinite(result['negative_log_density']).all()


def test_ols_rank_deficiency_and_heldout_independence(tmp_path):
    frame=fixture_rows(); held=fixture_rows(12,2)
    a=VehiclePreprocessor().fit(frame); x=a.transform(frame); y=frame.price.to_numpy()
    model=StableOLS().fit(x,y); bundle=ModelBundle('ols',model,a)
    before=bundle.predict(held)
    changed=held.assign(price=1e15,listing_id='arbitrary',group_id='arbitrary')
    np.testing.assert_allclose(before['raw_mean'],bundle.predict(changed)['raw_mean'])
    assert np.isnan(before['lower_80']).all()
    # Change held-out inputs, then reconstruct the same train-only fit.
    altered=held.assign(mileage=1e9,model='unseen',price=1.)
    bundle.predict(altered)
    b=VehiclePreprocessor().fit(frame); second=StableOLS().fit(b.transform(frame),y)
    assert a.metadata()==b.metadata(); np.testing.assert_allclose(model.coef_,second.coef_)
    path=tmp_path/'ols.joblib'; joblib.dump(bundle,path)
    np.testing.assert_allclose(joblib.load(path).predict(held)['raw_mean'],before['raw_mean'])


def test_candidate_ties_and_mlp_first_seed_policy():
    assert training.choose_candidate([{'validation_mae':4},{'validation_mae':4}])==0
    rows=[dict(width=w,seed=s,training_mae=v,validation_mae=v,parameter_count=10,convergence_warning_count=0) for w,values in [(7,[4,4,4]),(8,[1,2,3])] for s,v in zip(training.SEEDS,values)]
    table,width=training.mlp_width_summary(rows)
    assert width==8 and table.loc[table.selected,'validation_mae_mean'].iloc[0]==2
    assert table.loc[table.selected,'validation_mae_sd'].iloc[0]==1


def test_group_sampling_and_ablation():
    frame=fixture_rows(40); sampled=training.sample_groups(frame,.25,42)
    assert sampled.group_id.nunique()==5 and len(sampled)==10
    pd.testing.assert_frame_equal(sampled,training.sample_groups(frame,.25,42))
    for name,fields in training.ABLATIONS.items():
        transformer=VehiclePreprocessor(raw_features=fields).fit(frame)
        names=transformer.get_feature_names_out().tolist()
        assert set(transformer.raw_features)==set(fields)
        for removed in set(RAW_PREDICTORS)-set(fields):
            assert removed not in names and removed+'__missing' not in names


def test_training_target_validity():
    frame=fixture_rows()
    for invalid in (0,-1,np.nan,np.inf):
        bad=frame.copy(); bad.loc[0,'price']=invalid
        with pytest.raises(ValueError): training.validate_training_targets(bad)


@pytest.fixture(scope='module')
def small_fit():
    train=fixture_rows(60); val=fixture_rows(25,2)
    with threadpool_limits(limits=2):
        pre=VehiclePreprocessor().fit(train); poly=VehiclePreprocessor(polynomial=True).fit(train)
        # Keep the synthetic network/forest budget small; production grids are unchanged.
        result=training.fit_model_set(train,val,pre,poly,forest_trees=3,mlp_epochs=2)
    return train,val,result


def test_all_model_families_and_distributions(small_fit):
    train,val,(bundles,records,paths,widths,shallow)=small_fit
    assert tuple(bundles)==METHODS
    assert records.groupby('model').selected.sum().eq(1).all()
    assert records.validation_n.eq(len(val)).all() and records.training_n.eq(len(train)).all()
    assert len(records)==45
    assert records.loc[records.model.eq('mlp') & records.selected,'seed'].iloc[0]==training.SEEDS[0]
    assert widths.seeds.eq(3).all()
    for method,bundle in bundles.items():
        result=bundle.predict(val,actual=val.price.to_numpy())
        assert np.isfinite(result['raw_mean']).all() and np.all(result['scored_mean']>=0)
        for col in INTERVAL_COLUMNS:
            assert np.isfinite(result[col]).all() if method in ('gamma','bayesian') else np.isnan(result[col]).all()
        np.testing.assert_allclose(bundle.predict(val.assign(price=1e10))['raw_mean'],result['raw_mean'])
    assert not training.shallow_path(shallow,val).empty


def test_experiment_accounting(small_fit):
    train,val,(bundles,records,paths,widths,shallow)=small_fit
    ablation,_=training.ablation_experiment(train,val,bundles['ridge'])
    assert len(ablation)==5*len(training.RIDGE_GRID) and ablation.groupby('variant').selected.sum().eq(1).all()
    detail,summary,_=training.learning_experiment(train,val,bundles['ridge'])
    assert len(detail)==10 and summary.repetitions.tolist()==[3,3,3,1]
    assert np.isnan(summary.iloc[-1].validation_mae_std)
    assert detail.alpha.nunique()==1 and detail.validation_n.eq(len(val)).all()
    repeats,importance=training.forest_importance(bundles['random_forest'],val,repeats=2)
    assert len(repeats)==18 and set(importance.field)==set(RAW_PREDICTORS)


def test_real_frozen_selection_and_validation_artifacts():
    freeze=training.verify_freeze()
    result=pd.read_csv(config.RESULTS_DIR/'validation_results.csv')
    selected=result[result.selected]
    assert set(selected.model)==set(METHODS) and len(selected)==10
    assert len(result)==45 and result.training_n.eq(freeze['training_n']).all() and result.validation_n.eq(freeze['validation_n']).all()
    for method in set(METHODS)-{'mlp'}:
        block=result[result.model.eq(method)]; assert block[block.selected].validation_mae.iloc[0]==pytest.approx(block.validation_mae.min())
    metrics=pd.read_csv(config.RESULTS_DIR/'validation_metrics.csv')
    default=metrics[metrics['default']].iloc[0]
    assert default.model==freeze['default_model'] and default.mae==pytest.approx(metrics.mae.min())
    assert not freeze['test_outcomes_read']
    assert pd.read_csv(config.RESULTS_DIR/'model_reload_checks.csv').status.eq('passed').all()


def test_real_saved_predictions_match_and_target_independence():
    validation=load_partition('validation')
    table=pd.read_csv(config.RESULTS_DIR/'validation_predictions.csv',dtype={'listing_id':str,'group_id':str})
    assert len(table)==len(validation)*len(METHODS) and set(table.partition)=={'validation'}
    sample=validation.iloc[:32]; ids=set(sample.listing_id)
    with threadpool_limits(limits=2):
        for method in METHODS:
            bundle=joblib.load(training.model_path(method))
            expected=table[table.model.eq(method)&table.listing_id.isin(ids)].set_index('listing_id').loc[sample.listing_id]
            actual=prediction_table(bundle,sample,'validation')
            for col in ('raw_mean','scored_mean','residual',*INTERVAL_COLUMNS,*VARIANCE_COLUMNS,'negative_log_density'):
                np.testing.assert_allclose(expected[col],actual[col],rtol=1e-9,atol=1e-6,equal_nan=True)
            altered=sample.assign(price=123456789.)
            np.testing.assert_allclose(bundle.raw_predict(altered),actual.raw_mean,rtol=1e-10,atol=1e-8)
