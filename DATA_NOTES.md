# Data Notes

## Scope

This project compares three EV / NEV markets:

- China: CAAM NEV wholesale sales, including exports.
- United States: electric-car sales estimate, BEV + PHEV, anchored to IEA and Cox / Kelley Blue Book data.
- Europe: electric-car sales estimate, BEV + PHEV, anchored to IEA and ACEA data.

Because these sources use different reporting scopes, the cross-market comparison should be read as a market-size and adoption-direction comparison rather than a perfectly harmonized accounting dataset.

## Feature Groups

The feature engineering follows three groups:

1. Base market parameters
   - `stock_init`
   - `ceiling_ev`
   - `growth_macro`

2. Driving force parameters
   - `cycle_replace`
   - `rate_repurchase`
   - `rate_convert`
   - `factor_tech`

3. Resistance parameters
   - `rv_5year`
   - `index_infra`
   - `decay_subsidy`

## Important Caveats

- The China model is data-driven and validated with leave-one-year-out cross validation.
- The US and Europe forecasts are scenario-transfer extensions, not fully retrained local models.
- Annual EV data is sparse, so exact point estimates should be treated as directional forecasts.
- Policy changes after 2025 can materially affect 2026-2030 outcomes, especially in the United States and Europe.
