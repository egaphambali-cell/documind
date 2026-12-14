#!/usr/bin/env bash
# Starts the API and the web app (macOS / Linux).
cd "$(dirname "$0")"
python -m uvicorn api:app --port 8000 &
API_PID=$!
trap "kill $API_PID" EXIT
sleep 3
python -m streamlit run app.py
