from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "china_nev_feature_dataset.csv"
ASSUMPTIONS = ROOT / "data" / "china_nev_forecast_assumptions_2026_2030.csv"
OUT_DIR = ROOT / "outputs"

BASE_FEATURES = [
    "total_auto_sales_mn",
    "stock_init_mn",
    "nev_stock_mn",
    "ceiling_ev",
    "growth_macro",
    "cycle_replace",
    "rate_repurchase",
    "rate_convert",
    "factor_tech",
    "rv_5year",
    "index_infra",
    "decay_subsidy",
]


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["nev_stock_share"] = df["nev_stock_mn"] / df["stock_init_mn"]
    df["remaining_to_ceiling"] = (df["ceiling_ev"] - df["nev_stock_share"]).clip(lower=0)
    df["replacement_pressure_mn"] = df["stock_init_mn"] / df["cycle_replace"] * df["factor_tech"]
    df["conversion_force"] = (
        df["remaining_to_ceiling"]
        * (0.55 * df["rate_convert"] + 0.45 * df["rate_repurchase"])
        * df["index_infra"]
    )
    df["resistance_drag"] = df["decay_subsidy"] * (1 - df["rv_5year"])
    return df


def build_model(feature_names: list[str]) -> Pipeline:
    return Pipeline(
        [
            ("scale", ColumnTransformer([("num", StandardScaler(), feature_names)])),
            (
                "model",
                RidgeCV(
                    alphas=np.logspace(-2, 3, 50),
                    cv=3,
                    scoring="neg_mean_absolute_error",
                ),
            ),
        ]
    )


def to_ceiling_logit(sales_mn: pd.Series, total_sales_mn: pd.Series, ceiling: pd.Series) -> pd.Series:
    share_of_ceiling = (sales_mn / total_sales_mn / ceiling).clip(0.01, 0.99)
    return np.log(share_of_ceiling / (1 - share_of_ceiling))


def from_ceiling_logit(z: np.ndarray, total_sales_mn: pd.Series, ceiling: pd.Series) -> np.ndarray:
    share_of_ceiling = 1 / (1 + np.exp(-z))
    return share_of_ceiling * ceiling.to_numpy() * total_sales_mn.to_numpy()


def fit_and_forecast() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, float]:
    history = add_derived_features(pd.read_csv(DATA))
    future = add_derived_features(pd.read_csv(ASSUMPTIONS))

    feature_names = BASE_FEATURES + [
        "nev_stock_share",
        "remaining_to_ceiling",
        "replacement_pressure_mn",
        "conversion_force",
        "resistance_drag",
    ]

    X = history[feature_names]
    y = to_ceiling_logit(
        history["nev_sales_mn"], history["total_auto_sales_mn"], history["ceiling_ev"]
    )
    model = build_model(feature_names)

    loo_pred_z = cross_val_predict(model, X, y, cv=LeaveOneOut())
    loo_pred = from_ceiling_logit(
        loo_pred_z, history["total_auto_sales_mn"], history["ceiling_ev"]
    )
    mape = mean_absolute_percentage_error(history["nev_sales_mn"], loo_pred)

    model.fit(X, y)
    pred_z = model.predict(future[feature_names])
    pred = from_ceiling_logit(pred_z, future["total_auto_sales_mn"], future["ceiling_ev"])
    future_out = future[["year"]].copy()
    future_out["pred_nev_sales_mn"] = np.maximum(pred, 0)

    # Add a simple uncertainty band using historical leave-one-out residual dispersion.
    residual = history["nev_sales_mn"].to_numpy() - loo_pred
    sigma = float(np.std(residual, ddof=1))
    future_out["low_mn"] = np.maximum(future_out["pred_nev_sales_mn"] - 1.28 * sigma, 0)
    future_out["high_mn"] = future_out["pred_nev_sales_mn"] + 1.28 * sigma
    future_out["pred_nev_sales_mn"] = future_out["pred_nev_sales_mn"].round(2)
    future_out["low_mn"] = future_out["low_mn"].round(2)
    future_out["high_mn"] = future_out["high_mn"].round(2)

    fitted = history[["year", "nev_sales_mn"]].copy()
    fitted["loo_pred_nev_sales_mn"] = loo_pred.round(2)
    fitted["loo_error_mn"] = (fitted["nev_sales_mn"] - fitted["loo_pred_nev_sales_mn"]).round(2)

    perm = permutation_importance(model, X, y, n_repeats=200, random_state=7)
    raw = np.maximum(perm.importances_mean, 0)
    if raw.sum() == 0:
        raw = np.abs(model.named_steps["model"].coef_)
    weights = pd.DataFrame(
        {
            "feature": feature_names,
            "importance_weight": raw / raw.sum(),
        }
    ).sort_values("importance_weight", ascending=False)
    weights["importance_weight"] = weights["importance_weight"].round(4)

    return future_out, weights, fitted, mape


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    forecast, weights, fitted, mape = fit_and_forecast()
    forecast.to_csv(OUT_DIR / "china_nev_sales_forecast_2026_2030.csv", index=False)
    weights.to_csv(OUT_DIR / "feature_importance_weights.csv", index=False)
    fitted.to_csv(OUT_DIR / "loo_backtest.csv", index=False)

    print("LOO MAPE:", round(mape, 3))
    print("\nForecast:")
    print(forecast.to_string(index=False))
    print("\nTop feature weights:")
    print(weights.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
