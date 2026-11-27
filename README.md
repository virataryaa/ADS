# Ten Thousand Tomorrows

Streamlit app for a softs risk desk. Four tools behind one password gate:

- **Monte Carlo**: portfolio VaR / CVaR with fat tails, correlation stress, component CVaR, diversification.
- **Physical**: physical book risk (demo book): net delta, basis risk, variation-margin cash calls and 20-day cash paths.
- **Optimiser**: linear programme for the cheapest way to fund a cargo.
- **Regimes**: Gaussian HMM regime monitor with walk-forward refits and an alert rule.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The password is read from `st.secrets["app_password"]` (or the `ADS_APP_PASSWORD` environment variable).
Locally put it in `.streamlit/secrets.toml`; on Streamlit Cloud add it under **Settings → Secrets**:

```toml
app_password = "..."
```

## Data

`data/` holds the prepared price and regime files. Rebuild them with `python build_data.py` (needs the source database).
