# EV / NEV Sales Forecast 2026-2030

This repository contains a compact machine-learning forecast for electric / new-energy vehicle sales in China, the United States, and Europe from 2026 to 2030.

The China model is based on feature engineering around market size, replacement pressure, technology pull, infrastructure, residual value, and policy drag. The US and Europe projections are scenario-transfer extensions anchored to 2025 public market data from IEA, ACEA, Cox Automotive / Kelley Blue Book, CAAM, and MPS.

![EV / NEV forecast](assets/three_market_ev_forecast_visual_light.svg)

## Key Results

| Market | 2025 anchor | 2030 base forecast | Main growth logic | Main constraint |
|---|---:|---:|---|---|
| China | 16.49 million | 27.19 million | Technology upgrade, high repurchase, ICE-to-NEV conversion, infrastructure density | Penetration approaching ceiling; policy support fading |
| United States | 1.50 million | 2.45 million | Premium EV demand, repeat buyers, broader model supply | Tax-credit removal, charging convenience, ICE path dependence |
| Europe | 4.20 million | 7.05 million | EU CO2 standards, company-car incentives, BEV supply expansion | Price sensitivity, regional gaps, policy uncertainty |

## Repository Structure

```text
.
├── assets/
│   ├── three_market_ev_forecast_visual_light.svg
│   ├── three_market_ev_forecast_visual.png
│   └── three_market_ev_forecast_visual.svg
├── data/
│   ├── china_nev_feature_dataset.csv
│   ├── china_nev_forecast_assumptions_2026_2030.csv
│   ├── three_market_ev_forecast_2026_2030.csv
│   └── three_market_feature_scores.csv
├── docs/
│   ├── china_nev_ml_forecast_report.md
│   └── three_market_ev_forecast_analysis.md
├── src/
│   ├── create_three_market_visual.py
│   └── forecast_china_nev.py
├── .gitignore
├── DATA_NOTES.md
├── README.md
└── requirements.txt
```

## Model Choice

The main model is **Ridge regression with a logit transformation constrained by EV penetration ceiling**.

This choice is intentional:

- Annual observations are limited, so deep or highly flexible models would overfit.
- Market variables are strongly correlated, and Ridge regression handles multicollinearity better than ordinary least squares.
- EV sales cannot grow without limit, so the target is transformed as:

```text
logit((EV sales / total auto sales) / Ceiling_EV)
```

This keeps forecasts bounded by each market's adoption ceiling and avoids unrealistic linear extrapolation.

## Reproduce

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the China model:

```bash
python src/forecast_china_nev.py
```

Regenerate the chart:

```bash
python src/create_three_market_visual.py
```

## Outputs

The scripts generate forecast CSVs and the three-market visualization under `outputs/` when run locally.

The checked-in `assets/` chart is included for quick reading on GitHub.

## Sources

- IEA Global EV Outlook 2026
- ACEA 2025 new-car registrations
- Cox Automotive / Kelley Blue Book Q4 2025 EV report
- CAAM China vehicle sales data
- MPS China vehicle stock data
