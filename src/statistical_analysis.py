"""Training exploration and pre-specified confirmatory statistical inference.

The preparation entry point reads training prices only. Final-test inference
is called separately by the frozen final-test evaluation pipeline.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src import config
from src.features import NUMERIC_PREDICTORS
from src.splitting import load_partition

PLAN_PATH = config.ARTIFACTS_DIR / 'statistical_plan.json'
NUMERIC_FIELDS = ('price', *NUMERIC_PREDICTORS)
COMPARISONS = (
    ('fuel', 'fuelType', 'Petrol', 'Diesel', 'transmission'),
    ('transmission', 'transmission', 'Automatic', 'Manual', 'fuelType'),
)
SOURCE_ORDER = ['source_file', 'source_row']
SUBGROUP_RULES = (('year_band',), ('mileage_band',), ('manufacturer',),
                  ('manufacturer', 'model_qualified', 'year_band'))


def representatives(frame):
    """Select one stable source-order record per profile, without using price."""
    if frame['group_id'].isna().any():
        raise ValueError('Missing predictor group ID.')
    return (frame.sort_values(SOURCE_ORDER, kind='stable')
            .drop_duplicates('group_id', keep='first').reset_index(drop=True))


def fit_band_edges(values, width):
    """Freeze regular calendar/mileage edges from training; add outer bins."""
    observed = np.asarray(values, dtype=float)
    observed = observed[np.isfinite(observed)]
    if not len(observed) or width <= 0:
        raise ValueError('Finite training values and positive width required.')
    first = int(np.floor(observed.min() / width)) * width
    last = (int(np.floor(observed.max() / width)) + 1) * width
    return list(range(first, last + 1, width))


def band_labels(values, internal_edges):
    """Apply left-closed, right-open frozen intervals with named missing values."""
    edges = np.asarray(internal_edges, dtype=float)
    if len(edges) < 2 or not np.all(np.diff(edges) > 0):
        raise ValueError('Invalid band edges.')
    labels = [f'<{edges[0]:g}'] + [f'{a:g}–<{b:g}' for a, b in zip(edges[:-1], edges[1:])] + [f'>={edges[-1]:g}']
    numeric = np.asarray(values, dtype=float)
    output = np.asarray(labels, dtype=object)[np.searchsorted(edges, numeric, side='right')]
    output[~np.isfinite(numeric)] = '__MISSING__'
    return pd.Series(output, index=values.index, dtype='string')


def make_statistical_plan(training):
    """Declare all confirmatory criteria before any final-test prices are read."""
    return {
        'fit_partition': 'train', 'seed': config.RANDOM_SEED,
        'bootstrap_resamples': config.BOOTSTRAP_RESAMPLES,
        'permutation_iterations': config.PERMUTATION_ITERATIONS,
        'confidence_level': config.CONFIDENCE_LEVEL,
        'year_band_width': config.YEAR_BAND_WIDTH,
        'mileage_band_width': config.MILEAGE_BAND_WIDTH,
        'year_edges': fit_band_edges(training['year'], config.YEAR_BAND_WIDTH),
        'mileage_edges': fit_band_edges(training['mileage'], config.MILEAGE_BAND_WIDTH),
        'band_rule': 'Left-closed, right-open; separate lower/upper outer bands and missing level.',
        'representative_rule': 'First retained record by source filename and numeric source row, independently of price.',
        'correlation_hypotheses': ['Spearman(year, price) = 0', 'Spearman(mileage, price) = 0'],
        'correlation_test': 'Two-sided scipy Spearman rank correlation test on group representatives; asymptotic p-values; Holm family of two.',
        'subgroup_rules': [list(x) for x in SUBGROUP_RULES],
        'minimum_correlation_groups': config.MIN_CORRELATION_GROUPS,
        'minimum_stratum_category_groups': config.MIN_STRATUM_CATEGORY_GROUPS,
        'comparisons': [dict(name=n, field=f, positive=a, negative=b, control=c,
                             strata=['model_qualified', 'year_band', 'mileage_band', c])
                        for n, f, a, b, c in COMPARISONS],
        'adjusted_hypotheses': ['Common-support petrol minus diesel = 0', 'Common-support automatic minus manual = 0'],
        'weights': 'Combined representative counts in eligible strata, normalized to sum to one; fixed in bootstrap and permutation.',
        'bootstrap': 'Percentile 2.5/97.5; independently resample group representatives, within category or stratum/category for mean differences.',
        'permutation': 'Shuffle labels within strata, preserve category counts, two-sided absolute contrast, plus-one p-value; Holm family of two.',
        'assumptions': 'Observed associations only. Stratified permutation assumes conditional exchangeability under the null; unmeasured confounding and dependence may violate it.',
    }


def add_bands(frame, plan):
    frame = frame.copy()
    frame['year_band'] = band_labels(frame['year'], plan['year_edges'])
    frame['mileage_band'] = band_labels(frame['mileage'], plan['mileage_edges'])
    return frame


def holm_adjust(pvalues):
    """Holm step-down adjustment, preserving missing tests and family size."""
    p = np.asarray(pvalues, dtype=float)
    valid = np.flatnonzero(np.isfinite(p))
    if ((p[valid] < 0) | (p[valid] > 1)).any():
        raise ValueError('Invalid p-value.')
    order = valid[np.argsort(p[valid], kind='stable')]
    result = np.full(p.shape, np.nan)
    result[order] = np.minimum(1., np.maximum.accumulate(p[order] * (len(p) - np.arange(len(order))))) if len(order) else []
    return result


def percentile_interval(values):
    values = np.asarray(values, dtype=float)
    valid = values[np.isfinite(values)]
    if not len(valid):
        return np.nan, np.nan, 0
    low, high = np.percentile(valid, [2.5, 97.5])
    return float(low), float(high), len(valid)


def _spearman_rows(x, y):
    """Vectorized Spearman correlation with average ranks for ties."""
    rx = stats.rankdata(x, axis=1, method='average')
    ry = stats.rankdata(y, axis=1, method='average')
    rx -= rx.mean(axis=1, keepdims=True)
    ry -= ry.mean(axis=1, keepdims=True)
    denom = np.sqrt(np.sum(rx * rx, axis=1) * np.sum(ry * ry, axis=1))
    return np.divide(np.sum(rx * ry, axis=1), denom, out=np.full(len(rx), np.nan), where=denom > 0)


def bootstrap_spearman(x, y, resamples, seed):
    """Resample paired representatives with replacement; rerank every replicate."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    n = len(x)
    if n < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan, np.nan, 0
    rng = np.random.default_rng(seed)
    batch = max(1, min(128, 400_000 // n))
    results = []
    for start in range(0, resamples, batch):
        indices = rng.integers(0, n, size=(min(batch, resamples - start), n))
        results.extend(_spearman_rows(x[indices], y[indices]))
    return percentile_interval(results)


def correlation_record(frame, predictor, partition, label, plan, minimum=2, test=False):
    pair = frame[[predictor, 'price']].dropna()
    n = len(pair)
    rho = p = lo = hi = np.nan
    valid = 0
    status = 'insufficient_support'
    if n >= minimum:
        if pair[predictor].nunique() > 1 and pair['price'].nunique() > 1:
            result = stats.spearmanr(pair[predictor], pair['price'], alternative='two-sided')
            rho = float(result.statistic)
            p = float(result.pvalue) if test else np.nan
            lo, hi, valid = bootstrap_spearman(pair[predictor], pair['price'], plan['bootstrap_resamples'], plan['seed'])
            status = 'available'
        else:
            status = 'constant_variable'
    return dict(partition=partition, subgroup=label, predictor=predictor, outcome='price',
                n=n, representative_groups=len(frame), spearman=rho, ci_lower=lo, ci_upper=hi,
                p_value=p, p_holm=np.nan, valid_replicates=valid,
                requested_replicates=plan['bootstrap_resamples'], seed=plan['seed'],
                resampling_unit='source-order predictor-group representative', status=status)


def training_correlations(training, plan):
    """Pooled matrices on all training rows; subgroup inference on representatives."""
    records = []
    for method in ('pearson', 'spearman'):
        matrix = training[list(NUMERIC_FIELDS)].corr(method=method)
        for x in NUMERIC_FIELDS:
            for y in NUMERIC_FIELDS:
                n = int(training[[x, y]].notna().all(axis=1).sum())
                records.append(dict(partition='train', method=method, field_x=x, field_y=y,
                                    n=n, coefficient=matrix.loc[x, y], unit='listing'))
        fig, ax = plt.subplots(figsize=(8, 6))
        image = ax.imshow(matrix, vmin=-1, vmax=1, cmap='coolwarm')
        ax.set_xticks(range(len(matrix)), matrix.columns, rotation=35, ha='right')
        ax.set_yticks(range(len(matrix)), matrix.index)
        for i in range(len(matrix)):
            for j in range(len(matrix)):
                ax.text(j, i, f'{matrix.iloc[i, j]:.2f}', ha='center', va='center', fontsize=9)
        ax.set_title(f'Training {method.title()} correlations')
        fig.colorbar(image, ax=ax, label='Correlation')
        _save_plot(fig, f'{method}_correlations.png')
    reps = add_bands(representatives(training), plan)
    rows = [correlation_record(reps, field, 'train', 'Pooled', plan)
            for field in ('year', 'mileage')]
    for keys in SUBGROUP_RULES:
        predictor = 'year' if keys == ('mileage_band',) else 'mileage'
        for values, group in reps.groupby(list(keys), sort=True, dropna=False):
            if not isinstance(values, tuple):
                values = (values,)
            label = ' | '.join(f'{k}={v}' for k, v in zip(keys, values))
            row = correlation_record(group, predictor, 'train', label, plan, plan['minimum_correlation_groups'])
            row['grouping'] = ' + '.join(keys)
            rows.append(row)
    subgroups = pd.DataFrame(rows)
    subgroups['grouping'] = subgroups['grouping'].fillna('pooled')
    return pd.DataFrame(records), subgroups


def _bootstrap_mean(values, repeats, rng):
    values = np.asarray(values, dtype=float)
    n = len(values)
    if not n:
        return np.full(repeats, np.nan)
    out = np.empty(repeats)
    batch = max(1, min(256, 500_000 // n))
    for start in range(0, repeats, batch):
        stop = min(start + batch, repeats)
        out[start:stop] = values[rng.integers(0, n, size=(stop - start, n))].mean(axis=1)
    return out


def _permuted_differences(a, b, repeats, rng):
    """Shuffle labels by uniformly selecting the original positive sample size."""
    combined = np.concatenate([a, b])
    n, na, nb = len(combined), len(a), len(b)
    out = np.empty(repeats)
    batch = max(1, min(256, 400_000 // n))
    total = combined.sum()
    for start in range(0, repeats, batch):
        stop = min(start + batch, repeats)
        indices = np.argpartition(rng.random((stop - start, n)), na - 1, axis=1)[:, :na]
        positive_sum = combined[indices].sum(axis=1)
        out[start:stop] = positive_sum / na - (total - positive_sum) / nb
    return out


def weighted_contrast(differences, weights):
    differences, weights = np.asarray(differences, dtype=float), np.asarray(weights, dtype=float)
    if differences.shape != weights.shape or not len(weights) or (weights < 0).any() or not np.isclose(weights.sum(), 1):
        raise ValueError('Normalized nonnegative weights and matching contrasts required.')
    return float(weights @ differences)


def compare_groups(frame, plan, comparison, partition):
    """Raw and common-support effects using source-order representatives."""
    reps = add_bands(representatives(frame), plan)
    field, positive, negative = (comparison[k] for k in ('field', 'positive', 'negative'))
    selected = reps[reps[field].isin([positive, negative])].copy()
    a = selected.loc[selected[field].eq(positive), 'price'].to_numpy(dtype=float)
    b = selected.loc[selected[field].eq(negative), 'price'].to_numpy(dtype=float)
    # Record listing-level counts separately from the representative estimand.
    raw_a = frame.loc[frame[field].eq(positive), 'price']
    raw_b = frame.loc[frame[field].eq(negative), 'price']
    repeats, permutations, seed = plan['bootstrap_resamples'], plan['permutation_iterations'], plan['seed']
    rng = np.random.default_rng(seed)
    raw_diff = a.mean() - b.mean() if len(a) and len(b) else np.nan
    pooled_sd = np.sqrt(((len(a)-1)*a.var(ddof=1)+(len(b)-1)*b.var(ddof=1))/(len(a)+len(b)-2)) if min(len(a), len(b)) > 1 else np.nan
    raw_boot = _bootstrap_mean(a, repeats, rng) - _bootstrap_mean(b, repeats, rng)
    raw_lo, raw_hi, raw_valid = percentile_interval(raw_boot)
    strata_records, supported = [], []
    # Missing stratum fields do not constitute comparable measured attributes.
    keys = comparison['strata']
    complete = selected[keys].notna().all(axis=1) & ~selected[keys].eq('__MISSING__').any(axis=1)
    for values, block in selected[complete].groupby(keys, sort=True, dropna=False):
        sa = block.loc[block[field].eq(positive), 'price'].to_numpy(dtype=float)
        sb = block.loc[block[field].eq(negative), 'price'].to_numpy(dtype=float)
        eligible = min(len(sa), len(sb)) >= plan['minimum_stratum_category_groups']
        item = dict(partition=partition, comparison=comparison['name'], **dict(zip(keys, values)),
                    positive_n=len(sa), negative_n=len(sb), eligible=eligible,
                    mean_difference_gbp=sa.mean()-sb.mean() if len(sa) and len(sb) else np.nan,
                    weight=0.)
        strata_records.append(item)
        if eligible:
            supported.append((item, sa, sb))
    support_n = sum(len(sa)+len(sb) for _, sa, sb in supported)
    support_positive = sum(len(sa) for _, sa, _ in supported)
    support_negative = sum(len(sb) for _, _, sb in supported)
    adjusted = adj_lo = adj_hi = p = np.nan
    adj_valid = perm_valid = 0
    bootstrap = np.zeros(repeats)
    null = np.zeros(permutations)
    if support_n:
        for item, sa, sb in supported:
            w = (len(sa)+len(sb))/support_n
            item['weight'] = w
            bootstrap += w * (_bootstrap_mean(sa, repeats, rng) - _bootstrap_mean(sb, repeats, rng))
            null += w * _permuted_differences(sa, sb, permutations, rng)
        adjusted = weighted_contrast([i['mean_difference_gbp'] for i, _, _ in supported], [i['weight'] for i, _, _ in supported])
        adj_lo, adj_hi, adj_valid = percentile_interval(bootstrap)
        perm_valid = int(np.isfinite(null).sum())
        # Floating-point tolerance treats numerically tied values as equally extreme.
        p = (1 + np.count_nonzero(np.abs(null) >= abs(adjusted) - 1e-10)) / (1 + perm_valid)
    result = dict(partition=partition, comparison=comparison['name'], positive=positive, negative=negative,
                  positive_n=len(a), negative_n=len(b), positive_mean_gbp=a.mean() if len(a) else np.nan,
                  negative_mean_gbp=b.mean() if len(b) else np.nan, positive_median_gbp=np.median(a) if len(a) else np.nan,
                  negative_median_gbp=np.median(b) if len(b) else np.nan,
                  positive_listing_n=len(raw_a), negative_listing_n=len(raw_b),
                  positive_listing_mean_gbp=raw_a.mean(), negative_listing_mean_gbp=raw_b.mean(),
                  positive_listing_median_gbp=raw_a.median(), negative_listing_median_gbp=raw_b.median(),
                  raw_difference_gbp=raw_diff, standardized_mean_difference=raw_diff/pooled_sd if pooled_sd > 0 else np.nan,
                  raw_ci_lower=raw_lo, raw_ci_upper=raw_hi, raw_valid_replicates=raw_valid,
                  adjusted_difference_gbp=adjusted, adjusted_ci_lower=adj_lo, adjusted_ci_upper=adj_hi,
                  adjusted_valid_replicates=adj_valid, support_n=support_n, support_positive_n=support_positive,
                  support_negative_n=support_negative, support_coverage=support_n/len(selected) if len(selected) else np.nan,
                  excluded_from_support=len(selected)-support_n, incomplete_stratum_n=int((~complete).sum()),
                  other_category_groups=len(reps)-len(selected), eligible_strata=len(supported),
                  p_value=p, p_holm=np.nan, permutation_valid_replicates=perm_valid,
                  bootstrap_resamples=repeats, permutation_iterations=permutations, seed=seed,
                  resampling_unit='predictor-group representative within category or stratum/category',
                  status='available' if support_n else 'insufficient_support')
    # Store replicate-level values so exported uncertainty calculations are auditable.
    draws = pd.concat([
        pd.DataFrame({'kind':'raw_bootstrap', 'replicate':np.arange(1,repeats+1), 'contrast_gbp':raw_boot}),
        pd.DataFrame({'kind':'adjusted_bootstrap', 'replicate':np.arange(1,repeats+1), 'contrast_gbp':bootstrap if support_n else np.nan}),
        pd.DataFrame({'kind':'stratified_permutation', 'replicate':np.arange(1,permutations+1), 'contrast_gbp':null if support_n else np.nan}),
    ], ignore_index=True)
    draws.insert(0, 'comparison', comparison['name'])
    draws.insert(0, 'partition', partition)
    return result, pd.DataFrame(strata_records), draws


def run_comparisons(frame, plan, partition):
    results, strata, draws = [], [], []
    for comparison in plan['comparisons']:
        result, s, d = compare_groups(frame, plan, comparison, partition)
        results.append(result); strata.append(s); draws.append(d)
    table = pd.DataFrame(results)
    table['p_holm'] = holm_adjust(table['p_value'])
    return table, pd.concat(strata, ignore_index=True), pd.concat(draws, ignore_index=True)


def _save_plot(fig, filename):
    config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / filename, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_effects(table, partition):
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, row in enumerate(table.itertuples()):
        for j, kind in enumerate(('raw', 'adjusted')):
            estimate = getattr(row, f'{kind}_difference_gbp')
            lo, hi = getattr(row, f'{kind}_ci_lower'), getattr(row, f'{kind}_ci_upper')
            y = 2*i+j
            n = row.positive_n+row.negative_n if kind == 'raw' else row.support_n
            if np.isfinite(estimate):
                ax.plot(estimate, y, 'o', color=f'C{j}')
                if np.isfinite(lo) and np.isfinite(hi):
                    ax.hlines(y, lo, hi, color=f'C{j}', linewidth=2)
            ax.text(.99, y, f'n={n:,}', transform=ax.get_yaxis_transform(), ha='right', va='bottom', fontsize=8)
    ax.set_yticks(range(2*len(table)), [f'{r.positive} − {r.negative}: {kind}' for r in table.itertuples() for kind in ('raw','adjusted')])
    ax.axvline(0, color='gray', linestyle='--')
    ax.set_xlabel('Mean asking-price difference (GBP); 95% percentile interval')
    ax.set_title(f'{partition.title()} associations on predictor-group representatives')
    _save_plot(fig, f'group_effects_{partition}.png')


def _write_table(name, frame, append_partition=False):
    path = config.RESULTS_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if append_partition and path.exists():
        previous = pd.read_csv(path)
        previous = previous[~previous['partition'].isin(frame['partition'].unique())]
        frame = pd.concat([previous, frame], ignore_index=True)
    frame.to_csv(path, index=False)


def prepare_statistical_analysis():
    """Explore training data and save the prespecified confirmatory analysis plan."""
    training = load_partition('train')
    plan = make_statistical_plan(training)
    matrices, subgroup = training_correlations(training, plan)
    comparisons, strata, draws = run_comparisons(training, plan, 'train')
    for name, frame in [('correlation_matrices.csv', matrices), ('correlations.csv', subgroup[subgroup['grouping'].eq('pooled')]),
                        ('correlation_subgroups.csv', subgroup), ('group_comparisons.csv', comparisons),
                        ('strata.csv', strata), ('resampling_results.csv', draws)]:
        _write_table(name, frame)
    plot_effects(comparisons, 'train')
    PLAN_PATH.write_text(json.dumps(plan, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print('\nTRAINING CORRELATIONS (GROUP REPRESENTATIVES)')
    print(subgroup.loc[subgroup['grouping'].eq('pooled'), ['predictor','n','spearman','ci_lower','ci_upper','valid_replicates']].to_string(index=False))
    print('\nSUBGROUP STATUS COUNTS')
    print(subgroup.groupby(['grouping','status']).size().to_string())
    print('\nTRAINING EFFECTS')
    print(comparisons[['comparison','positive_n','negative_n','raw_difference_gbp','raw_ci_lower','raw_ci_upper','adjusted_difference_gbp','adjusted_ci_lower','adjusted_ci_upper','support_n','support_coverage','eligible_strata','p_holm']].to_string(index=False))
    print('Training analysis plan saved; final-test inference not run.')
    return plan


def confirmatory_analysis(test, frozen_plan):
    """Evaluate a supplied final-test partition only after the caller freezes all models.

    The final evaluation orchestrator must verify the saved frozen-plan hash before
    supplying test outcomes. This function never fits a model or changes criteria.
    """
    if frozen_plan != json.loads(PLAN_PATH.read_text(encoding='utf-8')):
        raise ValueError('Confirmatory plan differs from the saved training plan.')
    reps = representatives(test)
    principal = pd.DataFrame([correlation_record(reps, f, 'test', 'Pooled', frozen_plan, test=True) for f in ('year','mileage')])
    principal['grouping'] = 'pooled'
    principal['p_holm'] = holm_adjust(principal['p_value'])
    comparisons, strata, draws = run_comparisons(test, frozen_plan, 'test')
    for name, frame in [('correlations.csv',principal),('group_comparisons.csv',comparisons),('strata.csv',strata),('resampling_results.csv',draws)]:
        # Empty strata need no append; all other results still document unavailable support.
        if len(frame):
            _write_table(name, frame, append_partition=True)
    plot_effects(comparisons,'test')
    return principal, comparisons
