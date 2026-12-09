"""Streamlit entry point. Presentation never fits or downloads data."""
import streamlit as st
from src import config

st.set_page_config(page_title='Used Car Market Analysis',page_icon='🚙',layout='wide')
if not (config.ARTIFACTS_DIR/'evaluation_manifest.json').is_file():
    st.error('Frozen results are missing. Run python main.py first.')
    st.stop()
from dashboard.views import PAGES, VIEWS, settings, NAMES

st.sidebar.title('Used Car Market')
st.sidebar.caption('Foundations of Data Science')
page=st.sidebar.radio('Analysis screens',PAGES,key='nav')
st.sidebar.divider()
st.sidebar.markdown('**Frozen research pipeline**')
st.sidebar.caption('Historical UK listings · GBP · no live pricing')
st.sidebar.caption(f"Default model: {NAMES[settings()['default_model']]}")
VIEWS[page]()
