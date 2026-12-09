"""Offline accuracy metrics of the surrogates (state level) on held-out scenarios.

Metrics are computed on the predicted extra travel time Delta (network time units) and on the learned congestion
target y. Ranking quality is measured *within* each scenario (Kendall tau-b and Spearman rho between predicted and
exact Delta of the scenario's states), which is what the search needs; the ensemble spread is checked with the
empirical coverage of mean +/- 2 sd intervals.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr


def _r2(y, p):
    ss = np.sum((y - np.mean(y)) ** 2)
    return float(1 - np.sum((y - p) ** 2) / ss) if ss > 0 else np.nan


def state_metrics(meta: pd.DataFrame, pred_y: np.ndarray, tstt0: float, penalty: float, model: str,
                  subset: str) -> dict:
    """pred_y: per-member predictions [M, S] of y for the rows of meta."""
    mu_y = pred_y.mean(0)
    sd_y = pred_y.std(0, ddof=1) if pred_y.shape[0] > 1 else np.zeros_like(mu_y)
    y = meta["y"].to_numpy()
    delta = meta["delta"].to_numpy()
    d_hat = tstt0 * mu_y + penalty * meta["unmet"].to_numpy()
    d_sd = tstt0 * sd_y
    rel = np.abs(d_hat - delta) / np.maximum(np.abs(delta), 1e-9 * tstt0)
    taus, rhos = [], []
    for _, g in meta.assign(_dh=d_hat).groupby("scenario_id"):
        if len(g) >= 3 and g["delta"].nunique() > 1:
            taus.append(kendalltau(g["_dh"], g["delta"]).statistic)
            rhos.append(spearmanr(g["_dh"], g["delta"]).statistic)
    z = np.arcsinh(y)
    zh = np.arcsinh(mu_y)
    cover = np.mean(np.abs(d_hat - delta) <= 2 * d_sd) if np.any(d_sd > 0) else np.nan
    return dict(model=model, subset=subset, n_states=len(meta), n_scenarios=meta["scenario_id"].nunique(),
                r2_delta=_r2(delta, d_hat), r2_asinh_y=_r2(z, zh),
                mae_delta_rel_tstt0=float(np.mean(np.abs(d_hat - delta)) / tstt0),
                median_rel_err_delta=float(np.median(rel)), p90_rel_err_delta=float(np.quantile(rel, 0.9)),
                mean_within_scenario_kendall=float(np.nanmean(taus)) if taus else np.nan,
                mean_within_scenario_spearman=float(np.nanmean(rhos)) if rhos else np.nan,
                coverage_2sd=float(cover), mean_sd_rel=float(np.mean(d_sd / np.maximum(np.abs(delta), 1e-9 * tstt0))))


def grouped_metrics(meta, pred_y, tstt0, penalty, model):
    rows = [state_metrics(meta, pred_y, tstt0, penalty, model, "all")]
    if "config_in_train" in meta:
        g = meta[~meta["config_in_train"].astype(bool)]
        if len(g):
            rows.append(state_metrics(g, pred_y[:, g.index.to_numpy()], tstt0, penalty, model, "config_unseen_in_train"))
    for col in ["damage_type"]:
        for v, g in meta.groupby(col):
            rows.append(state_metrics(g, pred_y[:, g.index.to_numpy()], tstt0, penalty, model, f"{col}={v}"))
    disc = meta["unmet"] > 0
    for flag, g in meta.groupby(disc):
        rows.append(state_metrics(g, pred_y[:, g.index.to_numpy()], tstt0, penalty, model,
                                  f"disconnected={bool(flag)}"))
    for v, g in meta.groupby("n"):
        rows.append(state_metrics(g, pred_y[:, g.index.to_numpy()], tstt0, penalty, model, f"n={v}"))
    return rows
