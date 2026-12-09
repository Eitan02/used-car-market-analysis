"""Training-only VIF, PCA and K-Means with validation-based cluster selection."""
import json
import time

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src import config
from src.features import NUMERIC_PREDICTORS
from src.splitting import load_partition

LATENT_PATH = config.MODELS_DIR / 'latent_structure.joblib'
LATENT_CONFIG_PATH = config.ARTIFACTS_DIR / 'latent_config.json'
K_VALUES = (2, 3, 4, 5, 6)
N_INIT = 10
SILHOUETTE_SAMPLE = 5000


def calculate_vif(frame, columns=NUMERIC_PREDICTORS):
    """Complete-case VIF; centered least squares is equivalent to an intercept."""
    matrix = frame[list(columns)].dropna().to_numpy(dtype=float)
    if not np.isfinite(matrix).all():
        raise ValueError('Nonfinite numeric inputs.')
    rows = []
    for j, name in enumerate(columns):
        n = len(matrix)
        vif = r_squared = np.nan
        status = 'insufficient_support'
        if n >= 2:
            x = matrix - matrix.mean(axis=0)
            y = x[:, j]
            total = y @ y
            if total == 0:
                status = 'constant_predictor'
            else:
                predictors = np.delete(x, j, axis=1)
                # Normalize columns for numerical stability; omit constant controls.
                scale = np.linalg.norm(predictors, axis=0)
                predictors = predictors[:, scale > 0] / scale[scale > 0]
                fitted = predictors @ np.linalg.lstsq(predictors, y, rcond=None)[0]
                ratio = ((y - fitted) @ (y - fitted)) / total
                r_squared = 1 - ratio
                if ratio <= 1e-12:
                    vif = np.inf
                    status = 'perfect_or_numerically_perfect_dependence'
                else:
                    vif = 1 / ratio
                    status = 'available'
        rows.append(dict(field=name, n=n, excluded_missing_rows=len(frame)-n, r_squared=r_squared, vif=vif, status=status))
    return pd.DataFrame(rows)


def numeric_matrix(frame):
    matrix = frame[list(NUMERIC_PREDICTORS)].to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(matrix).any():
        raise ValueError('Infinite numeric predictor.')
    return matrix


def transform_numeric(frame, bundle):
    matrix = numeric_matrix(frame)
    return bundle['scaler'].transform(np.where(np.isnan(matrix), bundle['medians'], matrix))


def fit_latent_structure(training, validation, seed=config.RANDOM_SEED, ks=K_VALUES, n_init=N_INIT, sample_limit=SILHOUETTE_SAMPLE):
    """Fit all numerical transformations and cluster candidates on training only."""
    matrix = numeric_matrix(training)
    medians = np.array([np.median(col[~np.isnan(col)]) if np.any(~np.isnan(col)) else 0. for col in matrix.T])
    filled = np.where(np.isnan(matrix), medians, matrix)
    scaler = StandardScaler().fit(filled)
    bundle = {'medians': medians, 'scaler': scaler, 'fields': list(NUMERIC_PREDICTORS), 'training_rows': len(training)}
    train_x = scaler.transform(filled)
    validation_x = transform_numeric(validation, bundle)
    sample_ids = np.sort(np.random.default_rng(seed).choice(len(validation_x), size=min(sample_limit,len(validation_x)), replace=False))
    sample_x = validation_x[sample_ids]
    results, candidates = [], {}
    # Avoid BLAS/OpenMP oversubscription, especially on ordinary Windows laptops.
    with threadpool_limits(limits=2):
        bundle['pca'] = PCA(svd_solver='full').fit(train_x)
        for k in ks:
            if k > len(train_x):
                raise ValueError('Not enough training rows for requested k.')
            start = time.perf_counter()
            model = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(train_x)
            elapsed = time.perf_counter()-start
            labels = model.predict(sample_x)
            score = silhouette_score(sample_x, labels) if 2 <= len(np.unique(labels)) < len(labels) else np.nan
            results.append(dict(k=k, seed=seed, n_init=n_init, training_n=len(train_x), validation_sample_n=len(sample_x),
                                validation_sample_clusters=len(np.unique(labels)), validation_silhouette=score,
                                training_inertia=model.inertia_, fit_seconds=elapsed, iterations=model.n_iter_))
            candidates[k] = model
    scores = pd.DataFrame(results)
    available = scores.dropna(subset=['validation_silhouette']).sort_values(['validation_silhouette','k'],ascending=[False,True],kind='stable')
    if available.empty:
        raise ValueError('No valid validation silhouette score.')
    selected = int(available.iloc[0]['k'])
    bundle['kmeans'] = candidates[selected]
    bundle['selected_k'] = selected
    scores['selected'] = scores['k'].eq(selected)
    return bundle, scores, sample_ids


def project_records(frame, bundle, partition):
    """Apply the frozen scaler, PCA and centroids; do not access target prices."""
    x = transform_numeric(frame, bundle)
    with threadpool_limits(limits=2):
        coordinates = bundle['pca'].transform(x)
        labels = bundle['kmeans'].predict(x)
    return pd.DataFrame(dict(listing_id=frame['listing_id'].to_numpy(), partition=partition,
                             pc1=coordinates[:,0], pc2=coordinates[:,1], cluster=labels,
                             missing_numeric_count=np.isnan(numeric_matrix(frame)).sum(axis=1)))


def cluster_profiles(frame, projections, bundle, partition):
    """Summarize prices only after assignment; centroids are in original units."""
    merged = projections.merge(frame[['listing_id','price',*NUMERIC_PREDICTORS]], on='listing_id', validate='one_to_one')
    centers = bundle['scaler'].inverse_transform(bundle['kmeans'].cluster_centers_)
    rows = []
    for k, center in enumerate(centers):
        group = merged[merged['cluster'].eq(k)]
        price = group['price']
        row = dict(partition=partition, cluster=k, n=len(group), share=len(group)/len(merged),
                   rows_with_missing_numeric=int(group['missing_numeric_count'].gt(0).sum()),
                   mean_price_gbp=price.mean(), median_price_gbp=price.median(),
                   q25_price_gbp=price.quantile(.25), q75_price_gbp=price.quantile(.75),
                   small_group=len(group)<config.SMALL_EVALUATION_GROUP_THRESHOLD)
        row.update({f'centroid_{name}': value for name,value in zip(NUMERIC_PREDICTORS,center)})
        row.update({f'observed_mean_{name}':group[name].mean() for name in NUMERIC_PREDICTORS})
        rows.append(row)
    return pd.DataFrame(rows)


def _plot(fig, name):
    config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / name, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_projection(projections, bundle, partition):
    fig, ax = plt.subplots(figsize=(8, 5))
    for cluster, group in projections.groupby('cluster'):
        ax.scatter(group['pc1'],group['pc2'],s=5,alpha=.3,label=f'Cluster {cluster} (n={len(group):,})',rasterized=True)
    ratio = bundle['pca'].explained_variance_ratio_
    ax.set(xlabel=f'PC1 ({ratio[0]:.1%} variance)',ylabel=f'PC2 ({ratio[1]:.1%} variance)',title=f'{partition.title()} projection — training PCA and K-Means')
    ax.legend(markerscale=2, fontsize=8)
    _plot(fig,f'pca_projection_{partition}.png')


def plot_cluster_prices(frame, projections, partition):
    merged = projections.merge(frame[['listing_id','price']],on='listing_id',validate='one_to_one')
    groups = list(merged.groupby('cluster'))
    fig,ax=plt.subplots(figsize=(8,5))
    ax.boxplot([group['price'] for _,group in groups])
    ax.set_xticks(range(1,len(groups)+1),[f'{k}\n(n={len(g):,})' for k,g in groups])
    ax.set(xlabel='Frozen cluster',ylabel='Asking price (GBP)',title=f'{partition.title()} prices after cluster assignment')
    _plot(fig,f'cluster_prices_{partition}.png')


def prepare_latent_structure():
    training = load_partition('train',columns=['price',*NUMERIC_PREDICTORS])
    validation = load_partition('validation',columns=['price',*NUMERIC_PREDICTORS])
    vif = calculate_vif(training)
    bundle, selection, sample_ids = fit_latent_structure(training,validation)
    pca = bundle['pca']
    components=[f'PC{i+1}' for i in range(len(NUMERIC_PREDICTORS))]
    loadings = pd.DataFrame(pca.components_.T,columns=components)
    loadings.insert(0,'field',NUMERIC_PREDICTORS)
    variance = pd.DataFrame(dict(component=components,explained_variance=pca.explained_variance_,
                                 explained_variance_ratio=pca.explained_variance_ratio_,
                                 cumulative_variance_ratio=np.cumsum(pca.explained_variance_ratio_)))
    profiles, projections = [], []
    for partition, frame in [('train',training),('validation',validation)]:
        projected=project_records(frame,bundle,partition)
        projections.append(projected)
        profiles.append(cluster_profiles(frame,projected,bundle,partition))
        plot_projection(projected,bundle,partition)
        plot_cluster_prices(frame,projected,partition)
    config.RESULTS_DIR.mkdir(parents=True,exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True,exist_ok=True)
    for name, frame in [('vif.csv',vif),('pca_loadings.csv',loadings),('pca_variance.csv',variance),
                        ('cluster_selection.csv',selection),('cluster_profiles.csv',pd.concat(profiles)),
                        ('latent_projections.csv',pd.concat(projections)),
                        ('cluster_validation_sample.csv',validation.iloc[sample_ids][['listing_id']])]:
        frame.to_csv(config.RESULTS_DIR/name,index=False)
    joblib.dump(bundle,LATENT_PATH)
    reloaded=joblib.load(LATENT_PATH)
    pd.testing.assert_frame_equal(project_records(validation.iloc[:20],bundle,'validation'),project_records(validation.iloc[:20],reloaded,'validation'))
    metadata=dict(fit_partition='train',fields=list(NUMERIC_PREDICTORS),training_rows=len(training),
                  training_missing_counts=training[list(NUMERIC_PREDICTORS)].isna().sum().to_dict(),
                  medians=dict(zip(NUMERIC_PREDICTORS,bundle['medians'].tolist())),
                  means=dict(zip(NUMERIC_PREDICTORS,bundle['scaler'].mean_.tolist())),
                  scales=dict(zip(NUMERIC_PREDICTORS,bundle['scaler'].scale_.tolist())),
                  pca_solver='full',pca_signs='Arbitrary; axes may reverse without changing structure.',
                  candidates=list(K_VALUES),seed=config.RANDOM_SEED,n_init=N_INIT,validation_sample_limit=SILHOUETTE_SAMPLE,
                  validation_sample_n=len(sample_ids),selected_k=bundle['selected_k'],tie_rule='Highest finite silhouette; exact ties choose smaller k.',
                  vif_perfect_dependence_relative_residual_floor=1e-12,price_used_for_fit=False,
                  limitations='Scale and k affect profiles; price is summarized only after assignment; clusters are not ground-truth segments.')
    LATENT_CONFIG_PATH.write_text(json.dumps(metadata,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    fig,ax=plt.subplots(figsize=(7,4))
    ax.bar(components,pca.explained_variance_ratio_,label='Individual variance')
    ax.plot(components,np.cumsum(pca.explained_variance_ratio_),marker='o',label='Cumulative variance')
    ax.set(ylim=(0,1.05),ylabel='Explained variance ratio',title='Training PCA scree and cumulative variance');ax.legend()
    _plot(fig,'pca_scree.png')
    fig,ax=plt.subplots(figsize=(8,4)); x=np.arange(len(loadings));width=.35
    ax.bar(x-width/2,loadings['PC1'],width,label='PC1');ax.bar(x+width/2,loadings['PC2'],width,label='PC2')
    ax.set_xticks(x,loadings['field']);ax.axhline(0,color='gray',linewidth=.8);ax.set(title='Training PCA component loadings',ylabel='Component weight');ax.legend()
    _plot(fig,'pca_loadings.png')
    fig,ax=plt.subplots(figsize=(7,4));ax.plot(selection['k'],selection['validation_silhouette'],marker='o');ax.axvline(bundle['selected_k'],linestyle='--',color='gray');ax.set(xlabel='Number of clusters',ylabel='Validation silhouette',title='K-Means validation selection');ax.set_xticks(selection['k']);_plot(fig,'cluster_selection.png')
    print('\nVIF');print(vif.to_string(index=False))
    print('\nPCA LOADINGS');print(loadings.to_string(index=False));print(variance.to_string(index=False))
    print('\nK-MEANS SELECTION');print(selection.to_string(index=False))
    print('\nVALIDATION CLUSTER PROFILES');print(profiles[1].to_string(index=False))
    print('Latent structure fitted on training only; test outcomes not read.')
    return bundle


def evaluate_latent_test(test,bundle):
    """Project final-test records and summarize prices without any refitting."""
    projections=project_records(test,bundle,'test')
    profiles=cluster_profiles(test,projections,bundle,'test')
    for name, frame in [('latent_projections.csv',projections),('cluster_profiles.csv',profiles)]:
        path=config.RESULTS_DIR/name
        prior=pd.read_csv(path)
        pd.concat([prior[prior['partition'].ne('test')],frame],ignore_index=True).to_csv(path,index=False)
    plot_projection(projections,bundle,'test');plot_cluster_prices(test,projections,'test')
    return projections,profiles
