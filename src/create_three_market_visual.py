from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    forecast = pd.read_csv(ROOT / "data" / "three_market_ev_forecast_2026_2030.csv")
    scores = pd.read_csv(ROOT / "data" / "three_market_feature_scores.csv")

    colors = {
        "China": "#0F766E",
        "United States": "#2563EB",
        "Europe": "#C2410C",
    }

    fig = plt.figure(figsize=(14, 8), dpi=180)
    gs = fig.add_gridspec(2, 1, height_ratios=[2.2, 1.3], hspace=0.34)

    ax = fig.add_subplot(gs[0])
    for market, group in forecast.groupby("market", sort=False):
        group = group.sort_values("year")
        ax.plot(
            group["year"],
            group["sales_mn"],
            marker="o",
            linewidth=2.8,
            markersize=5.5,
            color=colors[market],
            label=market,
        )
        ax.fill_between(
            group["year"],
            group["low_mn"],
            group["high_mn"],
            color=colors[market],
            alpha=0.13,
            linewidth=0,
        )

    ax.set_title("EV / NEV Sales Forecast, 2026-2030", loc="left", fontsize=18, weight="bold")
    ax.text(
        2025,
        29.4,
        "China uses CAAM NEV wholesale including exports; US and Europe use electric-car sales scenarios anchored to IEA 2025.",
        fontsize=9.5,
        color="#4B5563",
    )
    ax.set_ylabel("Sales (million vehicles)")
    ax.set_xticks([2025, 2026, 2027, 2028, 2029, 2030])
    ax.set_ylim(0, 31)
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 0.92))

    ax2 = fig.add_subplot(gs[1])
    feature_cols = [
        "ceiling_ev",
        "policy_support",
        "infra_convenience",
        "tech_cycle_pull",
        "repurchase_strength",
        "ice_to_ev_conversion",
        "residual_value",
    ]
    heat = scores.set_index("market")[feature_cols]
    img = ax2.imshow(heat.values, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax2.set_title("Feature Score Heatmap", loc="left", fontsize=14, weight="bold")
    ax2.set_yticks(np.arange(len(heat.index)), labels=heat.index)
    ax2.set_xticks(np.arange(len(feature_cols)), labels=[c.replace("_", "\n") for c in feature_cols])
    ax2.tick_params(axis="x", labelsize=8.5)
    ax2.tick_params(axis="y", labelsize=10)
    ax2.spines[["top", "right", "left", "bottom"]].set_visible(False)
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            value = heat.values[i, j]
            ax2.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8.5, color="#111827")

    cbar = fig.colorbar(img, ax=ax2, fraction=0.025, pad=0.02)
    cbar.set_label("0 = weak, 1 = strong", rotation=270, labelpad=14)

    fig.text(
        0.01,
        0.01,
        "Sources: CAAM/MPS for China anchors; IEA Global EV Outlook 2026; ACEA 2025 registrations; Cox/KBB Q4 2025 EV report.",
        fontsize=8.5,
        color="#6B7280",
    )
    fig.savefig(OUT_DIR / "three_market_ev_forecast_visual.png", bbox_inches="tight")
    fig.savefig(OUT_DIR / "three_market_ev_forecast_visual.svg", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
