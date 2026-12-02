# legacy/streamlit/

The original Streamlit application, kept untouched until the React version is verified in production.

- `app.py`: Streamlit app (also deployed on Streamlit Community Cloud)
- `prepare_deploy.py`: builds the `deploy/` folder used by that deployment
- `dashboard.py`: first, simpler dashboard (superseded by `app.py`)
- `config.toml`: Streamlit theme

Run it from a folder that contains `app.py`, `fl_common.py`, `data/`, `models/`, `results/` (the original FG001 layout):
`streamlit run app.py`. Streamlit is **not** a dependency of the new project.
