"""Integration checks for the displayed tables, export payloads and frozen results.

Streamlit AppTest executes the real application. Download payloads are captured
at the Streamlit boundary because AppTest does not download browser files.
"""
import hashlib
import io
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config
from src.features import RAW_PREDICTORS
from src.models import METHODS


def same_frame(actual, expected):
    actual = actual.reset_index(drop=True).copy()
    expected = expected.reset_index(drop=True).copy()
    pd.testing.assert_index_equal(actual.columns, expected.columns)
    # Missing values have the same meaning in the dashboard and CSV artifacts.
    # Check their locations explicitly before normalising their representation.
    pd.testing.assert_frame_equal(actual.isna(), expected.isna())
    for column in actual.columns:
        if actual[column].isna().any():
            # Normalise only non-numeric missing-value representations. Keep
            # numeric columns in their original dtype for tolerance checks.
            if not (pd.api.types.is_numeric_dtype(actual[column]) and
                    pd.api.types.is_numeric_dtype(expected[column])):
                for frame in (actual, expected):
                    values = frame[column].astype(object)
                    frame[column] = values.where(values.notna(), np.nan)
    pd.testing.assert_frame_equal(
        actual, expected, check_dtype=False, check_exact=False,
        rtol=1e-9, atol=1e-6,
    )


def saved(name):
    return pd.read_csv(config.RESULTS_DIR / name)


def money(value):
    return f'£{value:,.2f}' if np.isfinite(value) else 'Unavailable'


class Screen:
    """Observe real rendering calls without substituting application computations."""
    def __init__(self, monkeypatch):
        import streamlit as st
        from streamlit.testing.v1 import AppTest
        self.frames, self.downloads, self.images, self.figures = [], {}, [], []
        original_dataframe = st.dataframe
        original_download = st.download_button
        original_image = st.image
        original_plot = st.plotly_chart

        def dataframe(data=None, *args, **kwargs):
            self.frames.append(data.copy(deep=True))
            return original_dataframe(data, *args, **kwargs)

        def download(label, data, *args, **kwargs):
            name = kwargs['file_name']
            assert name not in self.downloads, name
            self.downloads[name] = bytes(data)
            return original_download(label, data, *args, **kwargs)

        def image(image, *args, **kwargs):
            self.images.append(Path(image))
            return original_image(image, *args, **kwargs)

        def plot(figure_or_data, *args, **kwargs):
            self.figures.append(figure_or_data)
            return original_plot(figure_or_data, *args, **kwargs)

        monkeypatch.setattr(st, 'dataframe', dataframe)
        monkeypatch.setattr(st, 'download_button', download)
        monkeypatch.setattr(st, 'image', image)
        monkeypatch.setattr(st, 'plotly_chart', plot)
        self.app = AppTest.from_file(str(config.PROJECT_ROOT / 'dashboard/app.py'), default_timeout=180)
        self.run()

    def run(self):
        self.frames.clear(); self.downloads.clear(); self.images.clear(); self.figures.clear()
        self.app.run()
        assert not self.app.exception, list(self.app.exception)
        return self

    def page(self, name):
        self.app.radio(key='nav').set_value(name)
        return self.run()

    def set(self, widget, key, value):
        getattr(self.app, widget)(key=key).set_value(value)

    def check_tables(self, expected):
        # All table exports must contain exactly the expected rows and order.
        assert set(self.downloads) == set(expected)
        assert len(self.frames) == len(expected)
        assert len(self.app.dataframe) == len(expected)
        for index, (name, frame) in enumerate(expected.items()):
            same_frame(self.frames[index], frame)
            same_frame(self.app.dataframe[index].value, frame)
            assert self.downloads[name] == frame.to_csv(index=False).encode('utf-8'), name

    def check_images(self, names):
        assert self.images == [config.PLOTS_DIR / name for name in names]
        assert all(path.is_file() for path in self.images)

    def metric(self, label):
        values = [item.value for item in self.app.metric if item.label == label]
        assert len(values) == 1, label
        return values[0]


@pytest.fixture
def screen(monkeypatch):
    # Ensure the dashboard does not modify any scientific output during the tests.
    def snapshot():
        return {str(p.relative_to(config.PROJECT_ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for root in (config.DATA_DIR, config.ARTIFACTS_DIR)
                for p in root.rglob('*') if p.is_file()}
    before = snapshot()
    assert before, 'Run python main.py --prepare-only before these integration checks.'
    yield Screen(monkeypatch)
    assert snapshot() == before, 'The dashboard modified generated research artifacts.'


def test_overview_tables_exports_and_interpretation(screen):
    manifest = json.loads((config.DATA_DIR / 'source_manifest.json').read_text(encoding='utf-8'))
    source = pd.DataFrame(manifest['files'])
    source['columns'] = source['columns'].map(lambda values: ', '.join(values))
    expected = {'source_inventory.csv': source}
    for name in ('data_audit.csv', 'alternative_audit.csv', 'field_definitions.csv',
                 'descriptive_statistics.csv', 'price_group_summary.csv', 'price_bin_comparison.csv',
                 'price_bin_manufacturer_composition.csv', 'total_variation.csv',
                 'split_counts.csv', 'correlation_matrices.csv'):
        expected[name] = saved(name)
    screen.check_tables(expected)
    counts = expected['split_counts.csv'].query("manufacturer == 'ALL'").set_index('partition').rows
    for label, count in [('Clean listings', counts.sum()), ('Training', counts['train']),
                         ('Validation', counts['validation']), ('Test', counts['test'])]:
        assert screen.metric(label) == f'{count:,}'
    tv = expected['total_variation.csv'].total_variation.iloc[0]
    text = ' '.join(str(item.value) for item in screen.app.markdown)
    assert f'Total variation is {tv:.5f}' in text
    assert 'Largest increase:' in text and 'Largest decrease:' in text
    screen.check_images(['price_histogram.png','price_histogram_log.png','price_by_manufacturer.png',
                         'price_by_fuelType.png','price_by_transmission.png','price_vs_year.png',
                         'price_vs_mileage.png','price_distribution_comparison.png',
                         'pearson_correlations.png','spearman_correlations.png'])
    from src.splitting import load_partition
    screen.app.checkbox[0].check(); screen.run()
    preview = dict(list(expected.items())[:4])
    preview['training_source_preview.csv'] = load_partition('train').head(100)
    preview.update(list(expected.items())[4:])
    screen.check_tables(preview)


def test_statistical_tables_all_selector_options(screen):
    screen.page('Statistical Analysis')
    corr = saved('correlation_subgroups.csv'); effects = saved('group_comparisons.csv')
    strata = saved('strata.csv'); clusters = saved('cluster_profiles.csv')
    groups = corr.grouping.unique().tolist()
    contrasts = list(itertools.product(['train','test'], effects.comparison.unique()))
    partitions = ['train','validation','test']
    for i in range(max(len(groups),len(contrasts),len(partitions))):
        group = groups[i % len(groups)]; part, contrast = contrasts[i % len(contrasts)]
        latent = partitions[i % len(partitions)]
        screen.set('selectbox','corr_group',group); screen.set('radio','effect_partition',part)
        screen.set('selectbox','strata_comparison',contrast); screen.set('radio','latent_partition',latent)
        screen.run()
        screen.check_tables({
            'correlations.csv': saved('correlations.csv'),
            'correlation_subgroups.csv': corr[corr.grouping.eq(group)],
            'polynomial_comparison.csv': saved('polynomial_comparison.csv'),
            'polynomial_profiles.csv': saved('polynomial_profiles.csv'),
            'group_comparisons.csv': effects[effects.partition.eq(part)],
            'strata.csv': strata[strata.partition.eq(part) & strata.comparison.eq(contrast)],
            **{name: saved(name) for name in ('vif.csv','pca_variance.csv','pca_loadings.csv','cluster_selection.csv')},
            'cluster_profiles.csv': clusters[clusters.partition.eq(latent)],
        })
        screen.check_images(['pearson_correlations.png','spearman_correlations.png','polynomial_profiles.png',
                             f'group_effects_{part}.png','pca_scree.png','pca_loadings.png','cluster_selection.png',
                             f'pca_projection_{latent}.png',f'cluster_prices_{latent}.png'])


def test_behaviour_tables_all_groupings_and_failure_navigation(screen):
    screen.page('Inspect Model Behaviour')
    coverage = saved('interval_coverage.csv'); residuals = saved('residual_groups.csv')
    cg = coverage.grouping.unique().tolist(); rg = residuals.grouping.unique().tolist()
    largest = saved('largest_errors.csv')
    for i in range(max(len(cg),len(rg))):
        c, r = cg[i % len(cg)], rg[i % len(rg)]
        screen.set('selectbox','coverage_group',c); screen.set('selectbox','resid_group',r); screen.run()
        screen.check_tables({
            **{name: saved(name) for name in ('coefficients.csv','coefficient_paths.csv','ablation_results.csv',
                'validation_results.csv','mlp_width_summary.csv','learning_curve_summary.csv','learning_curves.csv',
                'shallow_tree_path.csv','forest_permutation_importance.csv')},
            'interval_coverage.csv': coverage[coverage.grouping.eq(c)], 'gamma_density.csv': saved('gamma_density.csv'),
            'largest_errors.csv': largest, 'residual_groups.csv': residuals[residuals.grouping.eq(r)],
        })
        images = ['lasso_penalty.png','ridge_penalty.png','lasso_coefficient_paths.png','ridge_coefficient_paths.png',
                  'ridge_ablation.png','mlp_widths.png','ridge_learning_curve.png','forest_permutation_importance.png']
        if r != 'overall':
            images.append(f'residual_by_{r}.png')
        screen.check_images(images + ['residual_vs_scored_mean.png','residual_vs_mileage.png','residual_vs_year.png'])
    case = largest.listing_id.iloc[0]
    screen.set('selectbox','error_case',case); screen.run()
    screen.app.button(key='open_error').click(); screen.run()
    assert screen.app.radio(key='nav').value == 'Inspect One Listing'
    assert screen.app.selectbox(key='listing_id').value == case
    assert screen.app.button(key='reveal').disabled


def test_compare_metrics_filters_and_export_payloads(screen):
    screen.page('Compare Models')
    predictions = saved('predictions.csv')
    metrics = saved('metrics.csv'); validation = saved('validation_metrics.csv'); density = saved('gamma_density.csv')
    fields = ('manufacturer','year_band','mileage_band')

    def check(method, part, filters):
        expected = predictions[predictions.model.eq(method) & predictions.partition.eq(part)]
        for field, values in filters.items():
            if values:
                expected = expected[expected[field].astype('string').fillna('__MISSING__').isin(values)]
        name = f'{method}_{part}_filtered.csv'
        export = expected.assign(filter_definition=json.dumps(filters,sort_keys=True),filtered_n=len(expected))
        assert set(screen.downloads) == {'metrics.csv','validation_metrics.csv',name,'gamma_density.csv'}
        for i, (filename, frame) in enumerate((('metrics.csv',metrics),('validation_metrics.csv',validation),
                                               (name,expected),('gamma_density.csv',density))):
            same_frame(screen.frames[i],frame)
            same_frame(screen.app.dataframe[i].value,frame)
            csv_frame = export if filename == name else frame
            assert screen.downloads[filename] == csv_frame.to_csv(index=False).encode('utf-8')
        y = expected.actual_price.to_numpy(); yhat = expected.scored_mean.to_numpy()
        mae = np.mean(abs(y-yhat)) if len(y) else np.nan
        rmse = np.sqrt(np.mean((y-yhat)**2)) if len(y) else np.nan
        denom = np.sum((y-y.mean())**2) if len(y) else 0
        r2 = 1-np.sum((y-yhat)**2)/denom if len(y) >= 2 and np.ptp(y) > 0 else np.nan
        assert screen.metric('MAE') == money(mae)
        assert screen.metric('RMSE') == money(rmse)
        assert screen.metric('R²') == (f'{r2:.4f}' if np.isfinite(r2) else 'Unavailable')
        assert any(f'n={len(expected):,}' in str(m.value) for m in screen.app.markdown)
        if len(y):
            assert len(screen.figures) == 2
            scatter = screen.figures[1]
            np.testing.assert_allclose(scatter.data[0].x,y)
            np.testing.assert_allclose(scatter.data[0].y,yhat)
            shape = scatter.layout.shapes[0]
            assert shape.x0 == shape.y0 == 0 and shape.x1 == shape.y1 == max(y.max(),yhat.max())
        else:
            assert len(screen.figures) == 1
            assert any('No rows match' in item.value for item in screen.app.info)

    empty_filters = {field: [] for field in fields}
    for method,part in itertools.product(METHODS, ('test','validation')):
        screen.set('selectbox','compare_model',method); screen.set('radio','compare_partition',part)
        for field in fields:
            screen.set('multiselect',f'filter_{field}',[])
        screen.run(); check(method,part,empty_filters)
    # Exercise simultaneous filters and a genuinely empty combination from the real data.
    method,part = 'mlp','test'
    screen.set('selectbox','compare_model',method); screen.set('radio','compare_partition',part); screen.run()
    base = predictions[predictions.model.eq(method)&predictions.partition.eq(part)]
    first = base.iloc[0]
    filters = {field:[str(first[field])] for field in fields}
    for field,values in filters.items():
        screen.set('multiselect',f'filter_{field}',values)
    screen.run(); check(method,part,filters)
    present = set(base[list(fields)].astype(str).itertuples(index=False,name=None))
    options = [sorted(base[field].astype(str).unique()) for field in fields]
    missing = next(combo for combo in itertools.product(*options) if combo not in present)
    filters = {field:[value] for field,value in zip(fields,missing)}
    for field,values in filters.items():
        screen.set('multiselect',f'filter_{field}',values)
    screen.run(); check(method,part,filters)


def test_listing_reveal_intervals_provenance_and_export(screen):
    from src.splitting import load_partition
    screen.page('Inspect One Listing')
    listing = 'audi.csv:000012'
    row = load_partition('test').set_index('listing_id').loc[listing]
    predictions = saved('predictions.csv')
    screen.set('selectbox','listing_id',listing)
    for method in ('bayesian','gamma','baseline','polynomial'):
        screen.set('selectbox','listing_model',method); screen.run()
        assert screen.app.button(key='reveal').disabled and not screen.downloads
        assert not any(m.label == 'Recorded asking price' for m in screen.app.metric)
        screen.app.button(key='estimate').click(); screen.run()
        reference = predictions[predictions.partition.eq('test') & predictions.model.eq(method) & predictions.listing_id.eq(listing)].iloc[0]
        assert screen.metric('Estimated asking price') == money(reference.scored_mean)
        assert not any(m.label == 'Recorded asking price' for m in screen.app.metric)
        assert not screen.downloads
        provenance = screen.frames[-1].set_index('field')
        for field in RAW_PREDICTORS:
            assert provenance.loc[field,'source_file'] == str(row.source_file)
            assert float(provenance.loc[field,'source_row']) == float(row.source_row)
            assert provenance.loc[field,'canonical_value'] == str(row[field])
            assert provenance.loc[field,'raw_value'] == str(row.get(f'raw_{field}',row[field]))
        if method == 'baseline':
            assert set(provenance.index[provenance.used.eq('True')]) == {'manufacturer','year'}
        if method in ('bayesian','gamma'):
            intervals = screen.frames[1]
            np.testing.assert_allclose(intervals.lower_gbp,[reference.lower_80,reference.lower_95],rtol=1e-9,atol=1e-6)
            np.testing.assert_allclose(intervals.upper_gbp,[reference.upper_80,reference.upper_95],rtol=1e-9,atol=1e-6)
        else:
            assert any('intervals unavailable' in item.value.lower() for item in screen.app.info)
        if method == 'bayesian':
            np.testing.assert_allclose(screen.frames[2].iloc[0].astype(float),
                                       [reference.noise_variance,reference.coefficient_variance,reference.predictive_variance],rtol=1e-9,atol=1e-6)
        screen.app.button(key='reveal').click(); screen.run()
        assert screen.metric('Recorded asking price') == money(reference.actual_price)
        assert screen.metric('Signed error (actual − estimate)') == money(reference.residual)
        assert screen.metric('Absolute error') == money(abs(reference.residual))
        assert set(screen.downloads) == {'listing_replay.csv'}
        export = pd.read_csv(io.BytesIO(screen.downloads['listing_replay.csv']))
        assert len(export) == 1 and export.listing_id.iloc[0] == listing and export.model.iloc[0] == method
        fields = ['actual_price','residual','raw_mean','scored_mean','lower_80','upper_80','lower_95','upper_95',
                  'noise_variance','coefficient_variance','predictive_variance']
        np.testing.assert_allclose(export.loc[0,fields].astype(float),reference[fields].astype(float),rtol=1e-9,atol=1e-6,equal_nan=True)
        assert np.isclose(export.absolute_error.iloc[0],abs(reference.residual),rtol=1e-9,atol=1e-6)
