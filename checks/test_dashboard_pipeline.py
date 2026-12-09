"""Read-only presentation, cache invalidation and safe cleanup checks."""
import io
import json

import numpy as np
import pandas as pd
import pytest

from scripts.clean import clean
from dashboard.services import ListingState, replay, provenance, select_predictions, filtered_metrics, export_predictions
from src import config
from src.models import GroupMeanBaseline, ModelBundle, METHODS
from src.pipeline import Stage, stage_record, first_invalid, verify_completed


def test_listing_state_clears_on_change_and_requires_estimate():
    state=ListingState(); state.select('a','ols')
    with pytest.raises(ValueError): state.reveal()
    state.set_estimate({'scored_mean':20}); state.reveal(); assert state.revealed
    state.select('a','ols'); assert state.revealed
    state.select('a','gamma'); assert not state.revealed and state.estimate is None
    state.set_estimate({'scored_mean':30}); state.reveal(); state.select('b','gamma')
    assert state.estimate is None and not state.revealed


def test_replay_uses_allowlist_and_detects_mismatch():
    row=pd.DataFrame(dict(manufacturer=['A'],year=[2020],price=[20.],model=['x'],mileage=[0.],transmission=['Manual'],fuelType=['Petrol'],engineSize=[1.],mpg=[50.],tax=[0.],source_file=['a.csv'],source_row=[1]))
    bundle=ModelBundle('baseline',GroupMeanBaseline().fit(row))
    saved=pd.DataFrame(bundle.predict(row)); result=replay(bundle,row.assign(price=999999.),saved)
    assert result['scored_mean']==20 and np.isnan(result['lower_80'])
    assert set(provenance(bundle,row).query('used').field)=={'manufacturer','year'}
    with pytest.raises(AssertionError): replay(bundle,row,saved.assign(scored_mean=21.))


def test_filter_export_and_empty_metrics():
    data=pd.DataFrame(dict(model=['ols','ols','ols','ridge'],partition=['test','test','validation','test'],manufacturer=['A','B','A','A'],actual_price=[10.,20.,30.,40.],scored_mean=[12.,17.,30.,39.]))
    filters={'manufacturer':['B']}; frame=select_predictions(data,'ols','test',filters)
    metrics=filtered_metrics(frame); assert metrics['n']==1 and metrics['mae']==3 and np.isnan(metrics['r2'])
    parsed=pd.read_csv(io.BytesIO(export_predictions(frame,filters)))
    assert len(parsed)==1 and parsed.filtered_n.iloc[0]==1 and json.loads(parsed.filter_definition.iloc[0])==filters
    assert parsed.scored_mean.iloc[0]==17
    empty=select_predictions(data,'ols','test',{'manufacturer':['C']}); assert np.isnan(filtered_metrics(empty)['mae'])


def test_content_cache_detects_missing_changed_and_upstream_files(tmp_path,monkeypatch):
    monkeypatch.setattr(config,'PROJECT_ROOT',tmp_path); monkeypatch.setattr(config,'DATA_DIR',tmp_path/'data')
    (tmp_path/'src').mkdir(); (tmp_path/'data').mkdir(); (tmp_path/'environment').mkdir()
    for name in ('src/config.py','environment/requirements.txt','data/source_manifest.json','one.py','two.py','one.out','two.out'):
        (tmp_path/name).write_text(name,encoding='utf-8')
    stages=[Stage('one',(tmp_path/'one.py',),(tmp_path/'one.out',),None),Stage('two',(tmp_path/'two.py',),(tmp_path/'two.out',),None)]
    records={s.name:stage_record(s) for s in stages}; assert first_invalid(stages,records)==2
    (tmp_path/'two.out').unlink(); assert first_invalid(stages,records)==1
    (tmp_path/'two.out').write_text('two.out'); (tmp_path/'one.py').write_text('changed'); assert first_invalid(stages,records)==0


def test_cleanup_dry_run_and_preservation(tmp_path):
    for name in ('src/config.py','environment/requirements.txt','data/raw/a.csv','artifacts/results/a.csv','src/__pycache__/a.pyc','.pytest_cache/a','.venv/keep','docs/report.pdf','docs/ai_log.md','main.py','report.pdf','.streamlit/config.toml'):
        path=tmp_path/name; path.parent.mkdir(parents=True,exist_ok=True); path.write_text('test')
    clean(tmp_path,dry_run=True); assert (tmp_path/'data/raw/a.csv').is_file()
    clean(tmp_path)
    for name in ('data','artifacts','.pytest_cache','src/__pycache__'): assert not (tmp_path/name).exists()
    for name in ('src/config.py','environment/requirements.txt','.venv/keep','docs/report.pdf','docs/ai_log.md','main.py','report.pdf','.streamlit/config.toml'): assert (tmp_path/name).is_file()


def test_real_pipeline_inventory_and_replays():
    import joblib
    from src.pipeline import stages, MANIFEST
    from src.splitting import load_partition
    from src.train_evaluate import model_path
    verify_completed()
    records=json.loads(MANIFEST.read_text(encoding='utf-8'))['stages']
    pipeline=stages(); assert first_invalid(pipeline,records)==len(pipeline)
    row=load_partition('test').iloc[:1]; predictions=pd.read_csv(config.RESULTS_DIR/'predictions.csv')
    for method in METHODS:
        saved=predictions.loc[predictions.partition.eq('test') & predictions.model.eq(method) & predictions.listing_id.eq(row.listing_id.iloc[0])]
        result=replay(joblib.load(model_path(method)),row,saved)
        assert np.isfinite(result['scored_mean'])


def test_real_app_estimate_reveal_and_switch():
    from streamlit.testing.v1 import AppTest
    from src.splitting import load_partition
    app=AppTest.from_file(str(config.PROJECT_ROOT/'dashboard/app.py'),default_timeout=180).run()
    assert not app.exception
    app.radio(key='nav').set_value('Inspect One Listing').run(); assert not app.exception
    assert app.button(key='reveal').disabled
    app.selectbox(key='listing_model').set_value('bayesian').run()
    app.button(key='estimate').click().run(); assert not app.exception
    assert any(m.label=='Estimated asking price' for m in app.metric)
    assert not any(m.label=='Recorded asking price' for m in app.metric)
    app.button(key='reveal').click().run(); assert not app.exception
    assert any(m.label=='Recorded asking price' for m in app.metric)
    app.selectbox(key='listing_model').set_value('baseline').run(); assert not app.exception
    assert app.button(key='reveal').disabled
    app.button(key='estimate').click().run(); assert not app.exception
    assert any('unavailable' in i.value.lower() for i in app.info)
    other=load_partition('test',columns=[]).listing_id.iloc[1]
    app.selectbox(key='listing_id').set_value(other).run(); assert not app.exception
    assert app.button(key='reveal').disabled


def test_real_app_other_screens_and_failure_navigation():
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_file(str(config.PROJECT_ROOT/'dashboard/app.py'),default_timeout=180).run()
    for name in ('Statistical Analysis','Compare Models','Inspect Model Behaviour'):
        app.radio(key='nav').set_value(name).run(); assert not app.exception, name
    app.button(key='open_error').click().run(); assert not app.exception
    assert app.radio(key='nav').value=='Inspect One Listing'
    assert app.button(key='reveal').disabled
