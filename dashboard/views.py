"""Five read-only analytical screens backed by frozen project artifacts."""
import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src import config
from src.features import RAW_PREDICTORS
from src.models import METHODS
from src.splitting import load_partition, LISTINGS_PATH, SPLITS_PATH
from src.train_evaluate import model_path
from dashboard.distribution_notes import distribution_notes
from dashboard.services import ListingState, replay, provenance, select_predictions, filtered_metrics, export_predictions

NAMES = dict(zip(METHODS, ('Group Mean Baseline','OLS','Polynomial Regression','Ridge','Lasso','Gamma Regression','Bayesian Regression','Decision Tree','Random Forest','MLP')))
PAGES = ('Data Overview', 'Statistical Analysis', 'Inspect One Listing', 'Compare Models', 'Inspect Model Behaviour')
GROUPS = ('manufacturer','fuelType','transmission','year_band','mileage_band')


def stamp(path):
    s = path.stat()
    return s.st_mtime_ns, s.st_size


@st.cache_data(show_spinner=False)
def _csv(path, signature):
    return pd.read_csv(path)


def table(name):
    path = config.RESULTS_DIR / name
    return _csv(str(path), stamp(path))


@st.cache_data(show_spinner=False)
def _json(path, signature):
    from pathlib import Path
    return json.loads(Path(path).read_text(encoding='utf-8'))


def settings():
    return _json(str(config.CONFIG_PATH), stamp(config.CONFIG_PATH))


@st.cache_resource(show_spinner=False, max_entries=2)
def _model(path, signature):
    return joblib.load(path)


def model(method):
    path = model_path(method)
    return _model(str(path), stamp(path))


@st.cache_data(show_spinner=False)
def listing_inputs(listings_signature, splits_signature):
    columns = ['source_file','source_row', *RAW_PREDICTORS, *[f'raw_{f}' for f in RAW_PREDICTORS if f != 'manufacturer']]
    return load_partition('test', columns=columns)


def inputs():
    return listing_inputs(stamp(LISTINGS_PATH), stamp(SPLITS_PATH))


def money(value):
    return f'£{value:,.2f}' if np.isfinite(value) else 'Unavailable'


def show_frame(frame, name, key=None):
    st.dataframe(frame, hide_index=True, width='stretch')
    st.download_button('Download CSV', frame.to_csv(index=False).encode('utf-8'), file_name=name, mime='text/csv', key=key or name)


def saved(name, title=None):
    if title:
        st.markdown(f'**{title}**')
    show_frame(table(name), name)


def image(name):
    st.image(str(config.PLOTS_DIR / name), width='stretch')


def images(names):
    for start in range(0,len(names),2):
        for col,name in zip(st.columns(2), names[start:start+2]):
            with col:
                image(name)


def select_method(key, default):
    return st.selectbox('Saved model', METHODS, index=METHODS.index(default), format_func=NAMES.__getitem__, key=key)


def overview():
    st.header('Data overview')
    st.caption('Historical UK asking prices · fixed dataset version 3 · observational study')
    counts = table('split_counts.csv'); all_counts = counts[counts.manufacturer.eq('ALL')].set_index('partition')
    cols=st.columns(4)
    for col,label,number in zip(cols,('Clean listings','Training','Validation','Test'),(all_counts.rows.sum(),all_counts.loc['train','rows'],all_counts.loc['validation','rows'],all_counts.loc['test','rows'])):
        col.metric(label,f'{number:,}')
    audit,distributions,correlations=st.tabs(['Source & audit','Price distributions','Correlation & split inventory'])
    with audit:
        manifest=_json(str(config.DATA_DIR/'source_manifest.json'),stamp(config.DATA_DIR/'source_manifest.json'))
        st.write(f"Source: {manifest['dataset_name']} — {manifest['author']} · {manifest['license']} · version {manifest['dataset_version']}")
        st.markdown(f"[Original dataset]({manifest['source_url']})")
        show_frame(pd.DataFrame(manifest['files']).assign(columns=lambda x:x['columns'].map(lambda v:', '.join(v))), 'source_inventory.csv')
        saved('data_audit.csv','Quality audit')
        saved('alternative_audit.csv','Alternative files (not appended)')
        saved('field_definitions.csv','Field definitions and units')
        st.caption('Incomplete comparison keys are not evidence of no overlap. Original source files are preserved.')
        if st.checkbox('Show original source records (training only)'):
            preview=load_partition('train').head(100)
            show_frame(preview,'training_source_preview.csv')
    with distributions:
        st.caption('Fixed training-only descriptions. Price is measured in GBP; mileage in miles.')
        saved('descriptive_statistics.csv'); saved('price_group_summary.csv')
        images(['price_histogram.png','price_histogram_log.png','price_by_manufacturer.png','price_by_fuelType.png','price_by_transmission.png','price_vs_year.png','price_vs_mileage.png','price_distribution_comparison.png'])
        saved('price_bin_comparison.csv'); saved('price_bin_manufacturer_composition.csv'); saved('total_variation.csv')
        st.markdown('**Interpretation of the frozen price comparison**')
        for note in distribution_notes(table('price_bin_comparison.csv'), table('price_bin_manufacturer_composition.csv'), table('total_variation.csv')):
            st.write(note)
        st.caption('TV compares training and validation on frozen training-derived bins; composition differences are not causal.')
    with correlations:
        saved('split_counts.csv'); images(['pearson_correlations.png','spearman_correlations.png']); saved('correlation_matrices.csv')
        st.caption('Groups are predictor profiles, not verified vehicle identities. Split allocation does not use price.')


def statistics():
    st.header('Statistical analysis')
    st.caption('Training exploration and prespecified final-test confirmation; associations are not causal effects.')
    corr,effects,latent=st.tabs(['Correlations & age/mileage','Adjusted comparisons','Latent structure'])
    with corr:
        saved('correlations.csv','Pooled group-representative Spearman correlations')
        st.caption('95% percentile bootstrap intervals; p-values shown as zero may be numerical underflow, not literal zero.')
        subgroup=table('correlation_subgroups.csv')
        group=st.selectbox('Training subgroup definition',subgroup.grouping.unique(),key='corr_group')
        show_frame(subgroup[subgroup.grouping.eq(group)],'correlation_subgroups.csv')
        images(['pearson_correlations.png','spearman_correlations.png','polynomial_profiles.png'])
        saved('polynomial_comparison.csv'); saved('polynomial_profiles.csv')
    with effects:
        part=st.radio('Analysis partition',('train','test'),horizontal=True,key='effect_partition')
        comparisons=table('group_comparisons.csv'); comparisons=comparisons[comparisons.partition.eq(part)]
        show_frame(comparisons,'group_comparisons.csv')
        image(f'group_effects_{part}.png')
        st.caption('Contrasts are positive category minus negative category; adjusted estimates apply only to eligible common-support strata. Permutations assume exchangeability within strata; this does not establish causality.')
        strata=table('strata.csv'); strata=strata[strata.partition.eq(part)]
        if 'comparison' in strata:
            choice=st.selectbox('Comparison',comparisons.comparison.unique(),key='strata_comparison'); strata=strata[strata.comparison.eq(choice)]
        show_frame(strata,'strata.csv')
    with latent:
        saved('vif.csv'); saved('pca_variance.csv'); saved('pca_loadings.csv'); saved('cluster_selection.csv')
        images(['pca_scree.png','pca_loadings.png','cluster_selection.png'])
        part=st.radio('Frozen projection partition',('train','validation','test'),horizontal=True,key='latent_partition')
        images([f'pca_projection_{part}.png',f'cluster_prices_{part}.png'])
        profiles=table('cluster_profiles.csv'); show_frame(profiles[profiles.partition.eq(part)],'cluster_profiles.csv')
        st.caption('PCA signs are arbitrary. K-Means uses training-standardized numerical attributes, not price; clusters depend on scale and k and are not verified market segments.')


def inspect_listing():
    st.header('Inspect one listing')
    st.caption('Estimate first, then reveal the recorded asking price. No model is fitted here.')
    rows=inputs(); labels=rows.set_index('listing_id').apply(lambda r:f"{r.name} | {r.manufacturer} {r.model} | {r.year:.0f}",axis=1).to_dict()
    listing_id=st.selectbox('Held-out listing ID',rows.listing_id.tolist(),format_func=labels.__getitem__,key='listing_id')
    method=select_method('listing_model',settings()['default_model'])
    state=st.session_state.setdefault('listing_state',ListingState()); state.select(listing_id,method)
    row=rows.loc[rows.listing_id.eq(listing_id)]
    st.caption(f"Source: {row.source_file.iloc[0]} · record {row.source_row.iloc[0]}")
    canonical=row[list(RAW_PREDICTORS)].T.reset_index(); canonical.columns=['Field','Canonical value']; canonical['Canonical value']=canonical['Canonical value'].astype(str)
    st.dataframe(canonical,hide_index=True,width='stretch')
    if st.button('Estimate',type='primary',key='estimate'):
        with st.spinner('Loading frozen model and verifying replay...'):
            predictions=table('predictions.csv'); saved_row=predictions[predictions.partition.eq('test') & predictions.model.eq(method) & predictions.listing_id.eq(listing_id)]
            state.set_estimate(replay(model(method),row,saved_row))
    if state.estimate is None:
        st.button('Reveal asking price',disabled=True,key='reveal')
        return
    est=state.estimate; st.metric('Estimated asking price',money(est['scored_mean']))
    st.caption(f"Raw mean: {money(est['raw_mean'])} · saved replay verified (rtol 1e-9, atol 1e-6 GBP).")
    if method in ('gamma','bayesian'):
        st.dataframe(pd.DataFrame([dict(nominal_level=f'{level}%',lower_gbp=est[f'lower_{level}'],upper_gbp=est[f'upper_{level}']) for level in (80,95)]),hide_index=True,width='stretch')
    else:
        st.info('Prediction intervals unavailable for this method.')
    if method=='bayesian':
        st.dataframe(pd.DataFrame([{'Noise variance (GBP²)':est['noise_variance'],'Coefficient variance (GBP²)':est['coefficient_variance'],'Predictive variance (GBP²)':est['predictive_variance']}]),hide_index=True,width='stretch')
    detail=provenance(model(method),row)
    st.markdown('**Input provenance and transformation**')
    st.dataframe(detail.fillna('').astype(str),hide_index=True,width='stretch')
    if st.button('Reveal asking price',key='reveal'):
        state.reveal()
    if state.revealed:
        predictions=table('predictions.csv'); actual=float(predictions.loc[predictions.partition.eq('test') & predictions.model.eq(method) & predictions.listing_id.eq(listing_id),'actual_price'].iloc[0]); error=actual-est['scored_mean']
        for col,label,value in zip(st.columns(3),('Recorded asking price','Signed error (actual − estimate)','Absolute error'),(actual,error,abs(error))):
            col.metric(label,money(value))
        st.download_button('Download listing replay',pd.DataFrame([dict(listing_id=listing_id,model=method,actual_price=actual,residual=error,absolute_error=abs(error),**est)]).to_csv(index=False).encode(),file_name='listing_replay.csv',mime='text/csv')


def compare():
    st.header('Compare models')
    st.caption('Fixed full-partition scores remain unchanged by exploratory filters.')
    default=settings()['default_model']; st.info(f'Validation-selected default: {NAMES[default]}')
    saved('metrics.csv','Fixed full-test metrics'); saved('validation_metrics.csv','Fixed validation metrics')
    scores=table('metrics.csv').sort_values('mae'); st.plotly_chart(px.bar(scores,x='mae',y='model',orientation='h',labels={'mae':'Test MAE (GBP)','model':'Model'}),width='stretch')
    method=select_method('compare_model',default); part=st.radio('Partition',('test','validation'),horizontal=True,key='compare_partition')
    predictions=table('predictions.csv'); base=select_predictions(predictions,method,part,{})
    filters={}
    for col,field in zip(st.columns(3),('manufacturer','year_band','mileage_band')):
        with col:
            options=sorted(base[field].astype('string').fillna('__MISSING__').unique()); filters[field]=st.multiselect(field.replace('_',' ').title(),options,key=f'filter_{field}')
    filtered=select_predictions(predictions,method,part,filters); metrics=filtered_metrics(filtered)
    st.markdown(f'**Exploratory subset — {NAMES[method]} · {part} · n={len(filtered):,}**'); st.caption(str({k:v or 'All' for k,v in filters.items()}))
    for col,label,value in zip(st.columns(3),('MAE','RMSE','R²'),(money(metrics['mae']),money(metrics['rmse']),f"{metrics['r2']:.4f}" if np.isfinite(metrics['r2']) else 'Unavailable')):
        col.metric(label,value)
    if not filtered.empty:
        fig=px.scatter(filtered,x='actual_price',y='scored_mean',hover_data=['listing_id','manufacturer'],opacity=.35,labels={'actual_price':'Recorded price (GBP)','scored_mean':'Scored estimate (GBP)'})
        high=max(filtered.actual_price.max(),filtered.scored_mean.max()); fig.add_shape(type='line',x0=0,y0=0,x1=high,y1=high,line=dict(dash='dash',color='gray')); st.plotly_chart(fig,width='stretch')
    else: st.info('No rows match the selected filters. Metrics unavailable.')
    st.dataframe(filtered,hide_index=True,width='stretch'); st.download_button('Download filtered predictions',export_predictions(filtered,filters),file_name=f'{method}_{part}_filtered.csv',mime='text/csv')
    saved('gamma_density.csv','Gamma continuous negative log density')
    st.caption('Continuous density in GBP is not the probability of an exact price.')


def open_error(listing_id, default):
    st.session_state['nav']='Inspect One Listing'; st.session_state['listing_id']=listing_id; st.session_state['listing_model']=default
    st.session_state.pop('listing_state',None)


def behaviour():
    st.header('Inspect model behaviour')
    regular,complexity,uncertainty,errors=st.tabs(['Regularisation & information','Complexity & stability','Interval reliability','Residuals & failure cases'])
    with regular:
        saved('coefficients.csv'); saved('coefficient_paths.csv'); images(['lasso_penalty.png','ridge_penalty.png','lasso_coefficient_paths.png','ridge_coefficient_paths.png','ridge_ablation.png']); saved('ablation_results.csv')
        st.caption('Ablation measures predictive information conditional on other features, not causal contribution. Correlated features can redistribute coefficients.')
    with complexity:
        saved('validation_results.csv'); saved('mlp_width_summary.csv'); saved('learning_curve_summary.csv'); saved('learning_curves.csv'); saved('shallow_tree_path.csv'); saved('forest_permutation_importance.csv'); images(['mlp_widths.png','ridge_learning_curve.png','forest_permutation_importance.png'])
        st.caption('Model complexity is selected on validation. MLP warnings are retained; the 100% learning-curve point is a single fit.')
    with uncertainty:
        coverage=table('interval_coverage.csv'); grouping=st.selectbox('Coverage grouping',coverage.grouping.unique(),key='coverage_group'); block=coverage[coverage.grouping.eq(grouping)]; show_frame(block,'interval_coverage.csv')
        st.caption('Inclusive coverage. Empty groups are unavailable; n < 30 is flagged. Compare coverage jointly with interval width.')
        saved('gamma_density.csv'); st.caption('Gamma variance grows as mean squared; Bayesian variance is observation noise plus coefficient uncertainty.')
    with errors:
        default=settings()['default_model']; st.caption(f'Frozen default: {NAMES[default]} · residual = actual minus scored estimate; positive means underestimation.')
        largest=table('largest_errors.csv'); show_frame(largest,'largest_errors.csv'); choice=st.selectbox('Inspect a failure case',largest.listing_id,key='error_case')
        st.button('Open full listing details',key='open_error',on_click=open_error,args=(choice,default))
        residuals=table('residual_groups.csv'); grouping=st.selectbox('Residual grouping',residuals.grouping.unique(),key='resid_group'); show_frame(residuals[residuals.grouping.eq(grouping)],'residual_groups.csv')
        if grouping in GROUPS: image(f'residual_by_{grouping}.png')
        images(['residual_vs_scored_mean.png','residual_vs_mileage.png','residual_vs_year.png'])
        st.caption('Small groups require caution; unmeasured trim, condition and source errors may affect predictions but are not established facts about any listing.')


VIEWS=dict(zip(PAGES,(overview,statistics,inspect_listing,compare,behaviour)))
