# Deploying DataPilot

No API keys, secrets or environment variables are needed.

## Streamlit Community Cloud
1. Push this folder to a GitHub repository (`.gitignore` already excludes virtual environments and secrets).
2. Sign in at share.streamlit.io and create a new app from the repository.
3. Set the main file to `app.py`. Under the advanced settings choose Python 3.12.
4. Deploy. Dependencies are installed from `requirements.txt`.

A public app accepts uploads from anyone who has the link. Do not use it for personal or confidential data.

## Another server
    pip install -r requirements.txt
    streamlit run app.py --server.port 8501 --server.address 0.0.0.0
Put HTTPS and authentication in front of it before exposing it to a network you do not control.

## Settings
`.streamlit/config.toml` holds the theme, the 50 MB upload limit and disables usage statistics.

These steps have not been run against a live host.
