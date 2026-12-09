"""Numerical and integration checks for inference and latent structure."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from threadpoolctl import threadpool_limits

from src import config
from src import statistical_analysis as sa
from src import latent_structure as ls
from src.splitting import load_partition


def example_frame():
    rng = np.random.default_rng(42)
    n = 60
    i = np.arange(n)
    return pd.DataFrame(dict(listing_id=[f'a:{j:03}' for j in i], group_id=[f'g{j}' for j in i],
                             source_file='a.csv', source_row=i+1, manufacturer='Audi', model='a1',
                             model_qualified='Audi | a1', year=2016+i%3, mileage=10000+i*10,
                             engineSize=rng.uniform(1,3,n), mpg=rng.uniform(30,70,n), tax=rng.uniform(0,300,n),
                             fuelType=np.where(i%2==0,'Petrol','Diesel'), transmission=np.where(i%4<2,'Automatic','Manual'),
                             price=10000+i*20+np.where(i%2==0,1000,0)))


def fast_plan(frame):
    plan=sa.make_statistical_plan(frame)
    plan['bootstrap_resamples']=80
    plan['permutation_iterations']=100
    return plan


def test_bands_and_outer_support():
    values=pd.Series([1970.,2019.,2020.,2025.,np.nan,1969.])
    edges=sa.fit_band_edges(pd.Series([1970.,2020.]),5)
    assert edges[0]==1970 and edges[-1]==2025
    labels=sa.band_labels(values,edges)
    assert labels.iloc[2]!=labels.iloc[1]
    assert labels.iloc[3]=='>=2025'
    assert labels.iloc[4]=='__MISSING__'
    assert labels.iloc[5]=='<1970'
    assert sa.fit_band_edges([0,25000,50000],25000)==[0,25000,50000,75000]


def test_source_order_representatives_ignore_price():
    frame=example_frame().iloc[:3].copy()
    frame.loc[1,'group_id']=frame.loc[0,'group_id']
    original=sa.representatives(frame.sample(frac=1,random_state=5))
    changed=frame.copy();changed['price']=-changed['price']
    assert original['listing_id'].tolist()==sa.representatives(changed)['listing_id'].tolist()
    assert original['source_row'].tolist()==[1,3]


def test_holm_and_weighted_contrast_known_examples():
    np.testing.assert_allclose(sa.holm_adjust([.04,.01,.03]),[.06,.03,.06])
    np.testing.assert_allclose(sa.holm_adjust([.02,np.nan]),[.04,np.nan],equal_nan=True)
    assert sa.weighted_contrast([100,300],[.25,.75])==250
    with pytest.raises(ValueError):
        sa.weighted_contrast([100,300],[.25,.5])


def test_bootstrap_spearman_reproducible_and_reranked():
    x=np.array([1,2,2,3,5,5]);y=np.array([5,4,3,3,2,1])
    actual=sa.bootstrap_spearman(x,y,100,42)
    rng=np.random.default_rng(42); expected=[]
    for _ in range(100):
        idx=rng.integers(0,len(x),size=len(x))
        if np.ptp(x[idx]) and np.ptp(y[idx]):
            expected.append(stats.spearmanr(x[idx],y[idx]).statistic)
    np.testing.assert_allclose(actual,sa.percentile_interval(expected))
    assert actual==sa.bootstrap_spearman(x,y,100,42)
    assert sa.bootstrap_spearman(np.ones(4),np.arange(4),100,42)[2]==0


def test_permutation_preserves_counts_and_stratum_boundaries():
    draws=sa._permuted_differences(np.array([1.,2.]),np.array([5.]),300,np.random.default_rng(42))
    allowed=[(1+2)/2-5,(1+5)/2-2,(2+5)/2-1]
    assert all(any(np.isclose(v,a) for a in allowed) for v in draws)
    # Constant within each of two separate strata: no between-stratum mixing.
    a=sa._permuted_differences(np.full(5,100.),np.full(5,100.),100,np.random.default_rng(1))
    b=sa._permuted_differences(np.full(5,10000.),np.full(5,10000.),100,np.random.default_rng(2))
    np.testing.assert_allclose(.5*a+.5*b,0)


def test_group_comparison_support_weights_and_replicates():
    frame=example_frame();plan=fast_plan(frame)
    table,strata,draws=sa.run_comparisons(frame,plan,'train')
    assert len(table)==2 and len(draws)==2*(80*2+100)
    for row in table.itertuples():
        eligible=strata[(strata.comparison==row.comparison)&strata.eligible]
        assert np.isclose(eligible.weight.sum(),1)
        assert np.isclose((eligible.weight*eligible.mean_difference_gbp).sum(),row.adjusted_difference_gbp)
        assert row.support_n+row.excluded_from_support==row.positive_n+row.negative_n
        assert row.raw_valid_replicates==row.adjusted_valid_replicates==80
        assert row.permutation_valid_replicates==100
        null=draws.loc[(draws.comparison==row.comparison)&(draws.kind=='stratified_permutation'),'contrast_gbp']
        assert np.isclose(row.p_value,(1+(null.abs()>=abs(row.adjusted_difference_gbp)-1e-10).sum())/101)
    second=sa.run_comparisons(frame,plan,'train')
    pd.testing.assert_frame_equal(table,second[0])
    pd.testing.assert_frame_equal(draws,second[2])


def test_insufficient_overlap_is_unavailable():
    frame=example_frame().iloc[:4];plan=fast_plan(frame)
    table,_,_=sa.run_comparisons(frame,plan,'train')
    assert table.adjusted_difference_gbp.isna().all()
    assert table.p_value.isna().all()
    assert table.support_n.eq(0).all()


def test_vif_complete_cases_and_perfect_dependence():
    frame=pd.DataFrame({'a':[1,2,3,4,np.nan],'b':[2,4,6,8,10],'c':[0,1,1,0,1]})
    vif=ls.calculate_vif(frame,('a','b','c')).set_index('field')
    assert vif.n.eq(4).all()
    assert np.isinf(vif.loc['a','vif']) and np.isinf(vif.loc['b','vif'])
    assert np.isclose(vif.loc['c','vif'],1)


def test_latent_fit_uses_training_only_and_ignores_price():
    frame=example_frame(); training=frame.iloc[:40].copy(); validation=frame.iloc[40:].copy()
    training.loc[0,'mpg']=np.nan
    kwargs=dict(ks=(2,3),n_init=10,sample_limit=15)
    first,scores,ids=ls.fit_latent_structure(training,validation,**kwargs)
    changed=validation.copy();changed['price']=-1;changed['tax']+=5
    second,_,_=ls.fit_latent_structure(training,changed,**kwargs)
    np.testing.assert_allclose(first['medians'],second['medians'])
    np.testing.assert_allclose(first['scaler'].mean_,second['scaler'].mean_)
    np.testing.assert_allclose(first['pca'].components_,second['pca'].components_)
    assert len(ids)==15 and scores.selected.sum()==1
    # Only prices change here, so even validation selection and projection must agree.
    changed=validation.copy();changed['price']*=10
    third,third_scores,third_ids=ls.fit_latent_structure(training,changed,**kwargs)
    np.testing.assert_array_equal(ids,third_ids)
    np.testing.assert_allclose(scores.validation_silhouette,third_scores.validation_silhouette)
    np.testing.assert_allclose(first['kmeans'].cluster_centers_,third['kmeans'].cluster_centers_)
    pd.testing.assert_frame_equal(ls.project_records(validation,first,'validation'),ls.project_records(changed,third,'validation'))



def test_no_valid_silhouette_is_rejected():
    frame=example_frame(); training=frame.iloc[:40].copy(); validation=frame.iloc[40:].copy()
    # Identical validation profiles cannot yield a valid multi-cluster silhouette.
    validation.loc[:, list(ls.NUMERIC_PREDICTORS)] = np.repeat(validation[list(ls.NUMERIC_PREDICTORS)].iloc[[0]].to_numpy(),len(validation),axis=0)
    with pytest.raises(ValueError, match='No valid validation silhouette score'):
        ls.fit_latent_structure(training,validation,ks=(2,3),n_init=10,sample_limit=15)

def test_real_saved_statistical_outputs():
    plan=json.loads(sa.PLAN_PATH.read_text(encoding='utf-8'))
    assert plan['bootstrap_resamples']>=1000 and plan['permutation_iterations']>=2000
    assert plan['minimum_correlation_groups']==30 and plan['minimum_stratum_category_groups']==5
    training=load_partition('train')
    assert plan==sa.make_statistical_plan(training)
    matrices=pd.read_csv(config.RESULTS_DIR/'correlation_matrices.csv')
    assert len(matrices)==2*6*6
    subgroup=pd.read_csv(config.RESULTS_DIR/'correlation_subgroups.csv')
    assert subgroup.loc[subgroup.status.eq('available'),'valid_replicates'].gt(0).all()
    assert subgroup.loc[subgroup.grouping.ne('pooled')&subgroup.n.lt(30),'spearman'].isna().all()
    effects=pd.read_csv(config.RESULTS_DIR/'group_comparisons.csv')
    strata=pd.read_csv(config.RESULTS_DIR/'strata.csv')
    for row in effects.itertuples():
        subset=strata[(strata.partition==row.partition)&(strata.comparison==row.comparison)&strata.eligible]
        if row.support_n:
            assert (subset[['positive_n','negative_n']]>=5).all().all()
            assert np.isclose(subset.weight.sum(),1)
            assert np.isclose((subset.weight*subset.mean_difference_gbp).sum(),row.adjusted_difference_gbp)
            assert row.adjusted_valid_replicates==plan['bootstrap_resamples']
            assert row.permutation_valid_replicates==plan['permutation_iterations']


def test_real_saved_latent_outputs():
    bundle=joblib.load(ls.LATENT_PATH)
    training=load_partition('train',columns=ls.NUMERIC_PREDICTORS)
    validation=load_partition('validation',columns=ls.NUMERIC_PREDICTORS)
    assert bundle['training_rows']==len(training)
    np.testing.assert_allclose(bundle['medians'],training[list(ls.NUMERIC_PREDICTORS)].median().to_numpy())
    selection=pd.read_csv(config.RESULTS_DIR/'cluster_selection.csv')
    assert selection.k.tolist()==[2,3,4,5,6]
    assert selection.n_init.ge(10).all()
    assert selection.validation_sample_n.eq(min(5000,len(validation))).all()
    assert bundle['selected_k']==int(selection.sort_values(['validation_silhouette','k'],ascending=[False,True]).iloc[0].k)
    variance=pd.read_csv(config.RESULTS_DIR/'pca_variance.csv')
    assert np.isclose(variance.explained_variance_ratio.sum(),1)
    projections=pd.read_csv(config.RESULTS_DIR/'latent_projections.csv')
    sample=ls.project_records(validation.iloc[:20],bundle,'validation')
    saved=projections.set_index('listing_id').loc[sample.listing_id]
    np.testing.assert_allclose(saved[['pc1','pc2']],sample[['pc1','pc2']],rtol=1e-10,atol=1e-10)
    np.testing.assert_array_equal(saved.cluster,sample.cluster)
