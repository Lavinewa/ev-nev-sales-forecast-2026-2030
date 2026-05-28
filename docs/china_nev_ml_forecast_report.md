# China NEV Sales Forecast 2026-2030

Scope: China new-energy vehicle sales, CAAM wholesale口径，包含国内销量和出口。单位为百万辆。

## Data anchors

- 2023 NEV sales: 9.495 million; market share 31.6%.
- 2024 NEV sales: 12.866 million; market share 40.9%; total auto sales 31.436 million.
- 2025 NEV sales: 16.49 million; CAAM wholesale including exports.
- 2023 NEV stock: 20.41 million; 2024 NEV stock: 31.40 million; 2025 NEV stock: 43.97 million.
- 2025 charging infrastructure and used-car residual value were used to calibrate `index_infra` and `rv_5year`.
- 2026-2027 purchase-tax policy tightening was used to calibrate `decay_subsidy`.

Main sources are listed at the end of this file.

## Feature engineering

The raw features follow the user's taxonomy:

- Base market: `stock_init_mn`, `ceiling_ev`, `growth_macro`
- Driving force: `cycle_replace`, `rate_repurchase`, `rate_convert`, `factor_tech`
- Resistance: `rv_5year`, `index_infra`, `decay_subsidy`

I added derived variables:

- `nev_stock_share = nev_stock_mn / stock_init_mn`
- `remaining_to_ceiling = ceiling_ev - nev_stock_share`
- `replacement_pressure_mn = stock_init_mn / cycle_replace * factor_tech`
- `conversion_force = remaining_to_ceiling * weighted conversion/repurchase * index_infra`
- `resistance_drag = decay_subsidy * (1 - rv_5year)`

## Model

Because there are only 10 annual observations, I used a regularized Ridge model rather than a deep tree model. The target is transformed as:

`logit((NEV sales / total auto sales) / ceiling_ev)`

This keeps the forecast bounded by the market ceiling and avoids unrealistic extrapolation.

Validation: leave-one-year-out MAPE = 13.7%.

## Feature weights

Top normalized permutation weights:

| Feature | Weight |
|---|---:|
| `factor_tech` | 15.93% |
| `rate_repurchase` | 11.08% |
| `rv_5year` | 10.77% |
| `cycle_replace` | 10.08% |
| `remaining_to_ceiling` | 8.53% |
| `replacement_pressure_mn` | 7.20% |
| `rate_convert` | 6.69% |
| `ceiling_ev` | 6.15% |
| `stock_init_mn` | 5.56% |
| `index_infra` | 4.39% |

## Forecast

| Year | Base forecast | Low | High |
|---:|---:|---:|---:|
| 2026 | 20.82 | 19.91 | 21.73 |
| 2027 | 23.05 | 22.14 | 23.96 |
| 2028 | 25.10 | 24.19 | 26.01 |
| 2029 | 26.39 | 25.49 | 27.30 |
| 2030 | 27.19 | 26.29 | 28.10 |

## Interpretation

The model says the main swing variables are not just market size, but the technology-driven shortening of replacement cycle, NEV-owner repurchase, residual value, and ICE-to-NEV conversion. Growth slows after 2028 because penetration approaches the ceiling and known tax benefits weaken after 2027.

## Files

- `data/china_nev_feature_dataset.csv`
- `data/china_nev_forecast_assumptions_2026_2030.csv`
- `src/forecast_china_nev.py`
- `outputs/china_nev_sales_forecast_2026_2030.csv`
- `outputs/feature_importance_weights.csv`
- `outputs/loo_backtest.csv`

## Source URLs

- https://cnevpost.com/2026/01/14/china-nev-sales-1-71-million-dec-2025-caam/
- https://finance.sina.cn/2025-01-13/detail-ineevenx2146006.d.html
- https://news.cnstock.com/news%2Cbwkx-202401-5175212.htm
- https://www.cnfin.com/yw-lb/detail/20250117/4175970_1.html
- https://finance.sina.cn/2024-01-11/detail-inaccytx6009500.d.html
- https://finance.sina.com.cn/roll/2026-01-26/doc-inhircpa0680230.shtml
- https://wap.miit.gov.cn/jgsj/zbys/qcgy/art/2025/art_b5bddedd228d4344a4a697881b084f90.html
- https://www.ne-time.cn/web/article/37714
- https://k.sina.com.cn/article_7880068201_1d5b04c6901901xx34.html
