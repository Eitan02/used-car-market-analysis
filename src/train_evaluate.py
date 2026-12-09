"""Training/validation-only model selection, controlled experiments and freeze."""
import hashlib
import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import GammaRegressor, Lasso, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from src import config
from src.features import (VehiclePreprocessor, RAW_PREDICTORS, NUMERIC_PREDICTORS,
                          PREPROCESSOR_PATH, POLYNOMIAL_PREPROCESSOR_PATH)
from src.models import (METHODS, VARIANCE_FLOOR, ModelBundle, GroupMeanBaseline, StableOLS,
                        BayesianLinear, posterior_from_statistics, design_with_intercept,
                        score_means, point_metrics, gamma_dispersion, prediction_table)
from src.splitting import load_partition
from src.statistical_analysis import PLAN_PATH, add_bands

RIDGE_GRID = (.1, 1., 10., 100.)
LASSO_GRID = (.1, 1., 10., 100., 1000.)
GAMMA_GRID = (.0001, .001, .01, .1)
BAYES_PRIORS = (1e-8, 1e-6, 1e-4)
BAYES_NOISE_MULTIPLIERS = (.5, 1., 2.)
TREE_DEPTHS = (2, 4, 8, 16, None)
FOREST_SETTINGS = ((12, 2), (20, 2), (None, 2))
FOREST_TREES = 100
MLP_WIDTHS = (7, 8, 9, 16)
SEEDS = (42, 43, 44)
MLP_EPOCHS = 80
MLP_BATCH = 512
ZERO_THRESHOLD = 1e-8
FROZEN_PATH = config.ARTIFACTS_DIR / 'model_freeze.json'
ABLATIONS = {'full': RAW_PREDICTORS, 'manufacturer_model_year': ('manufacturer','model','year'),
             'without_mileage': tuple(c for c in RAW_PREDICTORS if c != 'mileage'),
             'without_fuel_transmission': tuple(c for c in RAW_PREDICTORS if c not in ('fuelType','transmission')),
             'without_mpg_tax_engine': tuple(c for c in RAW_PREDICTORS if c not in ('mpg','tax','engineSize'))}


def model_path(method):
    if method not in METHODS:
        raise ValueError('Unknown method.')
    return config.MODELS_DIR / f'model_{method}.joblib'


def write_csv(name, frame):
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(config.RESULTS_DIR / name, index=False)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    tmp.replace(path)


def sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def validate_training_targets(frame):
    y = frame['price'].to_numpy(float)
    if not len(y) or not np.isfinite(y).all() or np.any(y <= 0):
        raise ValueError('Expected finite, strictly positive recorded prices.')
    return y


def fit_bundle(method, estimator, preprocessor, x, y, settings=None, target_mean=0., target_scale=1.):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ConvergenceWarning)
        start = time.perf_counter()
        estimator.fit(x, (y-target_mean)/target_scale if method == 'mlp' else y)
        elapsed = time.perf_counter()-start
    messages = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
    bundle = ModelBundle(method, estimator, preprocessor, dict(settings or {}), elapsed, target_mean, target_scale)
    bundle.settings['convergence_warnings'] = messages
    for w in caught:
        if not issubclass(w.category, ConvergenceWarning):
            warnings.warn(str(w.message), w.category, stacklevel=2)
    if method == 'gamma':
        bundle.dispersion = gamma_dispersion(y, bundle.raw_from_matrix(x))
        bundle.settings['dispersion'] = bundle.dispersion
    return bundle


def candidate_record(bundle, train_x, val_x, y, vy, index):
    a, b = bundle.raw_from_matrix(train_x), bundle.raw_from_matrix(val_x)
    tr, va = score_means(bundle.method, a), score_means(bundle.method, b)
    model = bundle.estimator
    s = bundle.settings
    result = dict(model=bundle.method, candidate_id=f'{bundle.method}_{index:02d}', selected=False,
                  training_n=len(y), validation_n=len(vy), training_mae=point_metrics(y,tr)['mae'],
                  validation_mae=point_metrics(vy,va)['mae'], fit_seconds=bundle.fit_seconds,
                  train_negative_raw_count=int(np.sum(a<0)), validation_negative_raw_count=int(np.sum(b<0)),
                  alpha=s.get('alpha'), noise_multiplier=s.get('noise_multiplier'), noise_variance=s.get('noise_variance'),
                  max_depth=s.get('max_depth'), min_samples_leaf=s.get('min_samples_leaf'),
                  width=s.get('width'), seed=s.get('seed'), n_estimators=s.get('n_estimators'),
                  dispersion=bundle.dispersion, node_count=getattr(getattr(model,'tree_',None),'node_count',None),
                  leaf_count=model.get_n_leaves() if bundle.method=='tree' else None,
                  fitted_depth=model.get_depth() if bundle.method=='tree' else None,
                  parameter_count=sum(v.size for v in (*model.coefs_, *model.intercepts_)) if bundle.method=='mlp' else None,
                  iterations=getattr(model,'n_iter_',None), convergence_warning_count=len(s.get('convergence_warnings',[])),
                  settings_json=json.dumps(s, sort_keys=True))
    if bundle.method in ('ridge','lasso'):
        result['nonzero_coefficients'] = int(np.sum(np.abs(model.coef_)>ZERO_THRESHOLD))
        result['coefficient_l2_norm'] = float(np.linalg.norm(model.coef_))
    print(f"{result['candidate_id']}: validation MAE={result['validation_mae']:,.2f} GBP; fit={bundle.fit_seconds:.2f}s", flush=True)
    return result


def coefficient_rows(bundle, candidate_id):
    if bundle.method=='bayesian':
        intercept, coefficients = bundle.estimator.posterior_mean[0], bundle.estimator.posterior_mean[1:]
    elif bundle.method in ('ols','polynomial','ridge','lasso','gamma'):
        intercept, coefficients = bundle.estimator.intercept_, bundle.estimator.coef_
    else:
        return []
    unit = 'log GBP' if bundle.method=='gamma' else 'GBP'
    names = bundle.preprocessor.get_feature_names_out().tolist()
    units = {name: ('one training SD' if bundle.preprocessor.scale_numeric else 'one original unit') for name in bundle.preprocessor.numeric_columns_}
    rows = [dict(model=bundle.method, candidate_id=candidate_id, alpha=bundle.settings.get('alpha'), feature='intercept', coefficient=float(intercept), coefficient_unit=unit, feature_unit='intercept')]
    for name, coefficient in zip(names, coefficients):
        rows.append(dict(model=bundle.method, candidate_id=candidate_id, alpha=bundle.settings.get('alpha'), feature=name,
                         coefficient=float(coefficient), coefficient_unit=unit, feature_unit=units.get(name,'one standardized polynomial unit' if name.startswith(('year_scaled','mileage_scaled')) else 'indicator 0 to 1')))
    return rows


def choose_candidate(records):
    if not records or not all(np.isfinite(row['validation_mae']) for row in records):
        raise ValueError('Missing or nonfinite validation score.')
    return min(range(len(records)), key=lambda i: (records[i]['validation_mae'], i))


def mlp_width_summary(records):
    frame = pd.DataFrame(records)
    summary = frame.groupby('width', sort=False).agg(seeds=('seed','count'), training_mae_mean=('training_mae','mean'), training_mae_sd=('training_mae','std'),
                   validation_mae_mean=('validation_mae','mean'), validation_mae_sd=('validation_mae','std'), parameter_count=('parameter_count','first'), warning_count=('convergence_warning_count','sum')).reset_index()
    width = int(summary.sort_values(['validation_mae_mean','width'],kind='stable').iloc[0]['width'])
    summary['selected'] = summary['width'].eq(width)
    return summary, width


def fit_model_set(training, validation, common, polynomial, *, forest_trees=FOREST_TREES, mlp_epochs=MLP_EPOCHS):
    """Select each family using validation only; never accept a test argument."""
    y, vy = validate_training_targets(training), validate_training_targets(validation)
    if common.n_training_rows_ != len(training) or polynomial.n_training_rows_ != len(training):
        raise ValueError('Saved preprocessing training size does not match training partition.')
    x, vx = common.transform(training), common.transform(validation)
    px, pvx = polynomial.transform(training), polynomial.transform(validation)
    selected, records, coefficients = {}, [], []
    shallow = None

    def register(bundle, tx, vtx, local):
        rec = candidate_record(bundle, tx, vtx, y, vy, len(local))
        local.append(rec)
        coefficients.extend(coefficient_rows(bundle, rec['candidate_id']))
        return rec

    def complete(candidates, local, index=None):
        i = choose_candidate(local) if index is None else index
        local[i]['selected'] = True
        chosen = candidates[i]
        chosen.settings['candidate_id'] = local[i]['candidate_id']
        chosen.settings['validation_mae'] = local[i]['validation_mae']
        selected[chosen.method] = chosen
        records.extend(local)

    with threadpool_limits(limits=2):
        start = time.perf_counter()
        baseline = ModelBundle('baseline', GroupMeanBaseline().fit(training), settings={'features':['manufacturer','year']}, fit_seconds=time.perf_counter()-start)
        local=[]; register(baseline, training, validation, local); complete([baseline],local)
        ols=fit_bundle('ols',StableOLS(),common,x,y,{'rcond':1e-10})
        local=[]; register(ols,x,vx,local); complete([ols],local)
        poly=fit_bundle('polynomial',StableOLS(),polynomial,px,y,{'rcond':1e-10})
        local=[]; register(poly,px,pvx,local); complete([poly],local)
        del px,pvx
        for method, grid in [('ridge',RIDGE_GRID),('lasso',LASSO_GRID),('gamma',GAMMA_GRID)]:
            candidates, local = [], []
            # For Lasso, column-major matrices avoid repeated copies during coordinate descent.
            tx = np.asfortranarray(x) if method=='lasso' else x
            for alpha in grid:
                estimator = (Ridge(alpha=alpha, solver='cholesky') if method=='ridge' else
                             Lasso(alpha=alpha, max_iter=3000, tol=1e-4, selection='cyclic', precompute=True) if method=='lasso' else
                             GammaRegressor(alpha=alpha, max_iter=300, tol=1e-6, solver='newton-cholesky'))
                bundle=fit_bundle(method,estimator,common,tx,y,{'alpha':alpha})
                register(bundle,tx,vx,local); candidates.append(bundle)
            complete(candidates,local)
            del tx
        reference_noise=max(float(np.mean((y-ols.raw_from_matrix(x))**2)),VARIANCE_FLOOR)
        # Reuse sufficient statistics computed from training only. Candidate fit time
        # includes the common statistics and its own posterior solves; statistics are reused computationally.
        start=time.perf_counter(); phi=design_with_intercept(x); gram=phi.T@phi; cross=phi.T@y; stats_seconds=time.perf_counter()-start; del phi
        candidates,local=[],[]
        for alpha in BAYES_PRIORS:
            for multiplier in BAYES_NOISE_MULTIPLIERS:
                noise=reference_noise*multiplier
                start=time.perf_counter(); mean,cov=posterior_from_statistics(gram,cross,alpha,noise); elapsed=time.perf_counter()-start
                bundle=ModelBundle('bayesian',BayesianLinear(alpha,noise,mean,cov),common,{'alpha':alpha,'noise_multiplier':multiplier,'noise_variance':noise,'reference_noise_variance':reference_noise,'shared_statistics_seconds':stats_seconds,'posterior_solve_seconds':elapsed},stats_seconds+elapsed)
                register(bundle,x,vx,local); candidates.append(bundle)
        complete(candidates,local)
        candidates,local=[],[]
        for depth in TREE_DEPTHS:
            bundle=fit_bundle('tree',DecisionTreeRegressor(max_depth=depth,random_state=config.RANDOM_SEED),common,x,y,{'max_depth':depth,'min_samples_leaf':1,'seed':config.RANDOM_SEED})
            register(bundle,x,vx,local); candidates.append(bundle)
        shallow=candidates[0]; complete(candidates,local)
        candidates,local=[],[]
        for depth,leaf in FOREST_SETTINGS:
            settings={'max_depth':depth,'min_samples_leaf':leaf,'seed':config.RANDOM_SEED,'n_estimators':forest_trees,'max_features':'sqrt','n_jobs':4}
            bundle=fit_bundle('random_forest',RandomForestRegressor(random_state=settings['seed'],n_estimators=forest_trees,max_depth=depth,min_samples_leaf=leaf,max_features='sqrt',n_jobs=4),common,x,y,settings)
            register(bundle,x,vx,local); candidates.append(bundle)
        complete(candidates,local)
        candidates,local=[],[]
        target_mean,target_scale=float(y.mean()),float(y.std()) or 1.
        for width in MLP_WIDTHS:
            for seed in SEEDS:
                settings={'width':width,'seed':seed,'activation':'relu','solver':'adam','learning_rate_init':.001,'batch_size':min(MLP_BATCH,len(y)),'max_iter':mlp_epochs,'early_stopping':False,'tol':0.,'n_iter_no_change':mlp_epochs+1,'alpha':.0001}
                estimator=MLPRegressor(hidden_layer_sizes=(width,),random_state=seed,activation='relu',solver='adam',learning_rate_init=.001,batch_size=settings['batch_size'],max_iter=mlp_epochs,early_stopping=False,tol=0.,n_iter_no_change=mlp_epochs+1,alpha=.0001)
                bundle=fit_bundle('mlp',estimator,common,x,y,settings,target_mean,target_scale)
                register(bundle,x,vx,local); candidates.append(bundle)
        width_table, chosen_width=mlp_width_summary(local)
        index=next(i for i,row in enumerate(local) if row['width']==chosen_width and row['seed']==SEEDS[0])
        complete(candidates,local,index)
    return selected,pd.DataFrame(records),pd.DataFrame(coefficients),width_table,shallow


def forest_importance(bundle, validation, repeats=3):
    """Permute raw columns, then use the frozen encoding including qualified model."""
    y=validate_training_targets(validation)
    baseline=point_metrics(y,score_means(bundle.method,bundle.raw_predict(validation)))['mae']
    rng=np.random.default_rng(config.RANDOM_SEED)
    rows=[]
    for field in RAW_PREDICTORS:
        for repeat in range(repeats):
            changed=validation[list(RAW_PREDICTORS)].copy()
            changed[field]=rng.permutation(changed[field].to_numpy())
            mae=point_metrics(y,score_means(bundle.method,bundle.raw_predict(changed)))['mae']
            rows.append(dict(field=field,repeat=repeat+1,seed=config.RANDOM_SEED,validation_n=len(y),baseline_mae=baseline,permuted_mae=mae,mae_increase=mae-baseline))
    raw=pd.DataFrame(rows)
    summary=raw.groupby('field',sort=False).agg(validation_n=('validation_n','first'),repeats=('repeat','count'),baseline_mae=('baseline_mae','first'),mae_increase_mean=('mae_increase','mean'),mae_increase_sd=('mae_increase','std')).reset_index()
    return raw,summary


def shallow_path(bundle, frame):
    listing=frame.iloc[[0]]
    x=bundle.preprocessor.transform(listing)
    model=bundle.estimator
    tree=model.tree_; nodes=model.decision_path(x).indices
    names=bundle.preprocessor.get_feature_names_out()
    rows=[]
    for node in nodes:
        j=int(tree.feature[node]); leaf=j<0
        rows.append(dict(listing_id=listing['listing_id'].iloc[0],node=int(node),feature=None if leaf else names[j],threshold=None if leaf else float(tree.threshold[node]),
                         value=None if leaf else float(x[0,j]),direction='leaf' if leaf else ('left' if np.float32(x[0,j])<=tree.threshold[node] else 'right'),node_training_n=int(tree.n_node_samples[node]),node_mean_gbp=float(tree.value[node].ravel()[0])))
    return pd.DataFrame(rows)


def ablation_experiment(training,validation,full):
    y,vy=validate_training_targets(training),validate_training_targets(validation)
    reference=full.settings['validation_mae']; rows=[]; metadata={}
    with threadpool_limits(limits=2):
        for name,fields in ABLATIONS.items():
            pre=full.preprocessor if name=='full' else VehiclePreprocessor(raw_features=fields).fit(training)
            x,vx=pre.transform(training),pre.transform(validation)
            metadata[name]=pre.metadata()
            local=[]
            for alpha in RIDGE_GRID:
                bundle=full if name=='full' and alpha==full.settings['alpha'] else fit_bundle('ridge',Ridge(alpha=alpha,solver='cholesky'),pre,x,y,{'alpha':alpha})
                tr=point_metrics(y,score_means('ridge',bundle.raw_from_matrix(x)))['mae']; va=point_metrics(vy,score_means('ridge',bundle.raw_from_matrix(vx)))['mae']
                local.append(dict(variant=name,alpha=alpha,training_n=len(y),validation_n=len(vy),encoded_features=x.shape[1],raw_features=';'.join(fields),training_mae=tr,validation_mae=va,delta_vs_full=va-reference,fit_seconds=bundle.fit_seconds,selected=False))
            local[choose_candidate(local)]['selected']=True
            rows.extend(local)
    return pd.DataFrame(rows),metadata


def sample_groups(training,fraction,seed):
    groups=np.asarray(sorted(training['group_id'].unique()),dtype=object)
    count=max(1,round(len(groups)*fraction))
    chosen=np.random.default_rng(seed).choice(groups,size=count,replace=False)
    return training[training['group_id'].isin(chosen)].copy()


def learning_experiment(training,validation,full):
    vy=validate_training_targets(validation); alpha=full.settings['alpha']; rows=[]; metadata=[]
    with threadpool_limits(limits=2):
        for fraction in (.10,.25,.50,1.):
            for seed in (SEEDS if fraction<1 else (None,)):
                subset=sample_groups(training,fraction,seed) if fraction<1 else training
                pre=VehiclePreprocessor().fit(subset) if fraction<1 else full.preprocessor
                x,vx=pre.transform(subset),pre.transform(validation); y=validate_training_targets(subset)
                bundle=fit_bundle('ridge',Ridge(alpha=alpha,solver='cholesky'),pre,x,y,{'alpha':alpha}) if fraction<1 else full
                coefs=dict(zip(pre.get_feature_names_out(),bundle.estimator.coef_))
                row=dict(fraction=fraction,seed=seed,training_groups=subset['group_id'].nunique(),training_n=len(subset),validation_n=len(vy),alpha=alpha,
                         validation_mae=point_metrics(vy,score_means('ridge',bundle.raw_from_matrix(vx)))['mae'],training_mae=point_metrics(y,score_means('ridge',bundle.raw_from_matrix(x)))['mae'])
                for field in NUMERIC_PREDICTORS:
                    j=pre.numeric_columns_.index(field); row[f'coef_{field}_standardized']=float(coefs[field]); row[f'coef_{field}_original_unit']=float(coefs[field]/pre.scaler_.scale_[j])
                rows.append(row); metadata.append({'fraction':fraction,'seed':seed,'preprocessor':pre.metadata()})
    detail=pd.DataFrame(rows)
    metrics=['training_mae','validation_mae']+[c for c in detail if c.startswith('coef_')]
    summary=detail.groupby('fraction').agg(repetitions=('validation_mae','size'),training_n_mean=('training_n','mean'),training_groups_mean=('training_groups','mean'),**{f'{c}_{agg}':(c,agg) for c in metrics for agg in ('mean','std')}).reset_index()
    return detail,summary,metadata


def plot_save(fig,name):
    config.PLOTS_DIR.mkdir(parents=True,exist_ok=True)
    fig.tight_layout(); fig.savefig(config.PLOTS_DIR/name,dpi=150); plt.close(fig)


def polynomial_profiles(training,selected,plan):
    """Average fitted values over actual training listings, never synthetic unsupported combinations."""
    frame=add_bands(training,plan)
    for method in ('ols','polynomial'):
        frame[method]=score_means(method,selected[method].raw_predict(training))
    summary=frame.groupby(['year_band','mileage_band'],observed=True).agg(n=('price','size'),mean_year=('year','mean'),mean_mileage=('mileage','mean'),ols_mean_gbp=('ols','mean'),polynomial_mean_gbp=('polynomial','mean')).reset_index()
    # Mark observed joint cells with points rather than interpolating across gaps.
    fig,axes=plt.subplots(1,2,figsize=(12,5),sharex=True,sharey=True)
    low=min(summary['ols_mean_gbp'].min(),summary['polynomial_mean_gbp'].min()); high=max(summary['ols_mean_gbp'].max(),summary['polynomial_mean_gbp'].max())
    for ax,method,title in zip(axes,('ols','polynomial'),('Additive OLS','Degree-two OLS')):
        points=ax.scatter(summary['mean_year'],summary['mean_mileage'],c=summary[f'{method}_mean_gbp'],s=12+10*np.log1p(summary['n']),vmin=low,vmax=high,cmap='viridis')
        ax.set(title=title,xlabel='Mean recorded year in observed cell',ylabel='Mean mileage (miles)')
    fig.colorbar(points,ax=axes.tolist(),label='Fitted asking price (GBP)',shrink=.8); fig.suptitle('Training: observed year/mileage support; controls as observed')
    config.PLOTS_DIR.mkdir(parents=True,exist_ok=True); fig.savefig(config.PLOTS_DIR/'polynomial_profiles.png',dpi=150,bbox_inches='tight'); plt.close(fig)
    return summary


def experiment_plots(candidates,paths,ablation,learning,widths,importance):
    for method in ('ridge','lasso'):
        table=candidates[candidates.model.eq(method)]
        fig,ax=plt.subplots(figsize=(8,4)); ax.plot(table.alpha,table.validation_mae,'o-',label='Validation MAE'); ax.set(xscale='log',xlabel='Penalty alpha',ylabel='MAE (GBP)',title=f'{method.title()} penalty experiment (validation)')
        chosen=table[table.selected].iloc[0]; ax.axvline(chosen.alpha,ls='--',color='grey',label='Selected alpha'); ax.legend(loc='upper left')
        other=ax.twinx(); column='nonzero_coefficients' if method=='lasso' else 'coefficient_l2_norm'; other.plot(table.alpha,table[column],'s--',color='tab:orange'); other.set_ylabel(column.replace('_',' ')); plot_save(fig,f'{method}_penalty.png')
        table=paths[(paths.model.eq(method)) & paths.feature.isin(NUMERIC_PREDICTORS)]
        fig,ax=plt.subplots(figsize=(8,4))
        for name,group in table.groupby('feature'): ax.plot(group.alpha,group.coefficient,'o-',label=name)
        ax.set(xscale='log',xlabel='Penalty alpha',ylabel='Coefficient (GBP / training SD)',title=f'{method.title()} numerical coefficient paths'); ax.legend(); plot_save(fig,f'{method}_coefficient_paths.png')
    table=ablation[ablation.selected]; fig,ax=plt.subplots(figsize=(9,4)); ax.barh(table.variant,table.delta_vs_full); ax.axvline(0,color='black'); ax.set(xlabel='Validation MAE difference vs full (GBP)',title='Ridge feature ablation'); plot_save(fig,'ridge_ablation.png')
    fig,ax=plt.subplots(figsize=(7,4)); ax.plot(learning.fraction*100,learning.validation_mae_mean,'o-'); multi=learning[learning.repetitions>1]; ax.errorbar(multi.fraction*100,multi.validation_mae_mean,yerr=multi.validation_mae_std,fmt='none',capsize=4); ax.set(xlabel='Training predictor groups (%)',ylabel='Validation MAE (GBP)',title='Ridge learning curve (100%: single fit)'); plot_save(fig,'ridge_learning_curve.png')
    fig,ax=plt.subplots(figsize=(7,4)); ax.errorbar(widths.width,widths.validation_mae_mean,yerr=widths.validation_mae_sd,fmt='o-',capsize=4); ax.set(xlabel='Hidden neurons',ylabel='Validation MAE (GBP)',title='MLP width experiment (three seeds)'); plot_save(fig,'mlp_widths.png')
    fig,ax=plt.subplots(figsize=(8,4)); sorted_imp=importance.sort_values('mae_increase_mean'); ax.barh(sorted_imp.field,sorted_imp.mae_increase_mean,xerr=sorted_imp.mae_increase_sd); ax.set(xlabel='Validation MAE increase (GBP)',title='Raw-feature permutation importance'); plot_save(fig,'forest_permutation_importance.png')


def train_and_freeze():
    """Write the complete selected set before any final-test inference or evaluation."""
    started=time.perf_counter()
    FROZEN_PATH.unlink(missing_ok=True)
    training,validation=load_partition('train'),load_partition('validation')
    common,poly=joblib.load(PREPROCESSOR_PATH),joblib.load(POLYNOMIAL_PREPROCESSOR_PATH)
    plan=json.loads(PLAN_PATH.read_text(encoding='utf-8'))
    selected,candidates,paths,widths,shallow=fit_model_set(training,validation,common,poly)
    default=min(METHODS,key=lambda m:(selected[m].settings['validation_mae'],METHODS.index(m)))
    print('\nCONTROLLED EXPERIMENTS',flush=True)
    importance_repeats,importance=forest_importance(selected['random_forest'],validation)
    ablation,ablation_metadata=ablation_experiment(training,validation,selected['ridge'])
    learning,learning_summary,learning_metadata=learning_experiment(training,validation,selected['ridge'])
    profiles=polynomial_profiles(training,selected,plan)
    comparison=candidates[candidates.model.isin(['ols','polynomial'])][['model','training_n','validation_n','training_mae','validation_mae']].copy()
    comparison['delta_vs_ols']=comparison.validation_mae-comparison.loc[comparison.model.eq('ols'),'validation_mae'].iloc[0]
    config.MODELS_DIR.mkdir(parents=True,exist_ok=True)
    joblib.dump(shallow,config.MODELS_DIR/'shallow_tree.joblib',compress=3)
    val_predictions=[]; summaries=[]; reload_rows=[]
    for method in METHODS:
        bundle=selected[method]; path=model_path(method)
        joblib.dump(bundle,path,compress=3)
        restored=joblib.load(path)
        sample=validation.iloc[:min(32,len(validation))]
        a,b=bundle.predict(sample),restored.predict(sample)
        for key in a: np.testing.assert_allclose(a[key],b[key],rtol=1e-10,atol=1e-8,equal_nan=True)
        reload_rows.append({'model':method,'n':len(sample),'status':'passed','rtol':1e-10,'atol':1e-8})
        predictions=prediction_table(restored,validation,'validation'); val_predictions.append(predictions)
        summaries.append({'model':method,'partition':'validation',**point_metrics(predictions.actual_price,predictions.scored_mean),'fit_seconds':bundle.fit_seconds,'candidate_id':bundle.settings['candidate_id'],'default':method==default})
    tables={'validation_results.csv':candidates,'validation_metrics.csv':pd.DataFrame(summaries),'validation_predictions.csv':pd.concat(val_predictions,ignore_index=True),
            'baseline_lookup.csv':selected['baseline'].estimator.lookup_table(),'coefficients.csv':paths[paths.candidate_id.isin(candidates.loc[candidates.selected,'candidate_id'])],
            'coefficient_paths.csv':paths[paths.model.isin(['ridge','lasso'])],'mlp_width_summary.csv':widths,'ablation_results.csv':ablation,
            'learning_curves.csv':learning,'learning_curve_summary.csv':learning_summary,'forest_permutation_repeats.csv':importance_repeats,'forest_permutation_importance.csv':importance,
            'shallow_tree_path.csv':shallow_path(shallow,validation),'polynomial_profiles.csv':profiles,'polynomial_comparison.csv':comparison,'model_reload_checks.csv':pd.DataFrame(reload_rows)}
    for name,table in tables.items(): write_csv(name,table)
    experiment_plots(candidates,paths,ablation,learning_summary,widths,importance)
    experiment_config={'ridge_grid':list(RIDGE_GRID),'lasso_grid':list(LASSO_GRID),'gamma_grid':list(GAMMA_GRID),'bayesian_prior_precisions':list(BAYES_PRIORS),'bayesian_noise_multipliers':list(BAYES_NOISE_MULTIPLIERS),
         'tree_depths':list(TREE_DEPTHS),'forest_settings':[list(v) for v in FOREST_SETTINGS],'forest_trees':FOREST_TREES,'forest_max_features':'sqrt','mlp_widths':list(MLP_WIDTHS),'mlp_seeds':list(SEEDS),'mlp_epochs':MLP_EPOCHS,'mlp_batch_size':MLP_BATCH,
         'ridge_objective':'sum squared residuals + alpha * squared coefficient L2 norm','lasso_objective':'sum squared residuals / (2*n) + alpha * coefficient L1 norm','gamma_objective':'mean half Gamma deviance + alpha/2 * squared coefficient L2 norm',
         'nonzero_threshold':ZERO_THRESHOLD,'variance_floor':VARIANCE_FLOOR,'tie_policy':'First candidate in declared order; MLP width by mean validation MAE then smaller width, representative first seed; default by validation MAE then declared method order.',
         'fit_time_definition':'Selected candidate fit only; preprocessing excluded; Bayesian fit includes sufficient-statistics computation and posterior solves (components separately recorded). No final refit or validation pooling.',
         'permutation_repeats':3,'learning_curve_seeds':list(SEEDS),'learning_curve_fractions':[.1,.25,.5,1.],'ablation_preprocessors':ablation_metadata,'learning_preprocessors':learning_metadata}
    experiment_path=config.ARTIFACTS_DIR/'model_experiments.json'; write_json(experiment_path,experiment_config)
    saved_settings={m:{**selected[m].settings,'fit_seconds':selected[m].fit_seconds,'target_mean':selected[m].target_mean,'target_scale':selected[m].target_scale} for m in METHODS}
    # Include all existing pre-test analysis settings in the required central config.
    previous={}
    for key,path in [('cleaning',config.PROCESSED_DATA_DIR/'cleaning_rules.json'),('split',config.ARTIFACTS_DIR/'split_config.json'),('features',config.ARTIFACTS_DIR/'feature_config.json'),('descriptive',config.ARTIFACTS_DIR/'descriptive_config.json'),('statistical_plan',PLAN_PATH),('latent',config.ARTIFACTS_DIR/'latent_config.json')]:
        previous[key]=json.loads(path.read_text(encoding='utf-8'))
    central={**previous,'seed':config.RANDOM_SEED,'models':saved_settings,'default_model':default,'method_order':list(METHODS),'experiments':experiment_config,'scoring':'Positive methods use raw means; other methods max(0,raw mean); no rounding. Residual=actual-scored. Unsupported intervals blank.','freeze_stage':'before final-test evaluation','training_n':len(training),'validation_n':len(validation)}
    write_json(config.CONFIG_PATH,central)
    frozen_files=[model_path(m) for m in METHODS]+[config.MODELS_DIR/'shallow_tree.joblib',PREPROCESSOR_PATH,POLYNOMIAL_PREPROCESSOR_PATH,config.MODELS_DIR/'latent_structure.joblib',PLAN_PATH,config.CONFIG_PATH,experiment_path,config.RESULTS_DIR/'splits.csv',config.PROCESSED_DATA_DIR/'listings.parquet']+[config.RESULTS_DIR/name for name in tables]
    freeze={'status':'frozen_before_test','default_model':default,'method_order':list(METHODS),'training_n':len(training),'validation_n':len(validation),'test_outcomes_read':False,
            'file_hashes':{str(path.relative_to(config.PROJECT_ROOT)).replace('\\','/'):sha256(path) for path in frozen_files},'elapsed_seconds':time.perf_counter()-started}
    write_json(FROZEN_PATH,freeze)
    print('\nSELECTED MODELS\n'+pd.DataFrame(summaries).to_string(index=False),flush=True)
    print('\nMLP WIDTHS\n'+widths.to_string(index=False)); print('\nABLATIONS\n'+ablation[ablation.selected].to_string(index=False)); print('\nLEARNING CURVE\n'+learning_summary[['fraction','repetitions','training_n_mean','validation_mae_mean','validation_mae_std']].to_string(index=False))
    print('\nPOLYNOMIAL COMPARISON\n'+comparison.to_string(index=False)); print('\nDEFAULT MODEL:',default); print(f"Frozen in {freeze['elapsed_seconds']:.2f} seconds. Test outcomes not read.")
    return freeze


def verify_freeze():
    freeze=json.loads(FROZEN_PATH.read_text(encoding='utf-8'))
    if freeze['status']!='frozen_before_test' or freeze['method_order']!=list(METHODS) or freeze['test_outcomes_read'] is not False:
        raise ValueError('Invalid pre-test freeze.')
    for name,digest in freeze['file_hashes'].items():
        path=config.PROJECT_ROOT/name
        if not path.is_file() or sha256(path)!=digest: raise ValueError(f'Frozen artifact missing or changed: {name}')
    return freeze


if __name__=='__main__':
    train_and_freeze()
