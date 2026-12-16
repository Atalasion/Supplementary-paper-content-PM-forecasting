"""Data preparation for multi-horizon PM2.5 forecasting in Isfahan.

Implements Sections 2.2 and 2.6 of the manuscript:
hourly index -> chronological 60/20/20 split -> short-gap forward fill inside
each subset -> Min-Max scaling and DTW groups from the training subset only.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange

# Raw station IDs kept in the study, in the order of the manuscript labels 1..8.
RAW_STATIONS = [1, 2, 5, 6, 8, 9, 12, 13]
N_STATIONS = len(RAW_STATIONS)
PM_MIN, PM_MAX = 4.0, 96.0
WINDOW = 72
GROUP_SIZE = 5                  # target station + 4 peers
SPLIT = (0.60, 0.20, 0.20)
SUBSETS = ("train", "val", "test")
# IsfMet.csv is stamped in UTC and the PM2.5 records in local time (UTC+3:30).
# A shift of 4 h is the first whole hour at which each reading is available.
MET_SHIFT_HOURS = 4


@dataclass
class Dataset:
    index: pd.DatetimeIndex
    observed: np.ndarray        # (hours, 8) measured PM2.5 in ug/m3, NaN if missing
    pm: np.ndarray              # (hours, 8) scaled and gap-filled, NaN if unresolved
    met: np.ndarray             # (hours, 4) temperature, wind speed, sin, cos
    subset: np.ndarray          # (hours,) 0 = train, 1 = val, 2 = test
    pm_range: tuple             # training minimum and maximum, for inverse scaling
    groups: np.ndarray          # (8, 5) station positions; column 0 is the target
    dtw: np.ndarray             # (8, 8) DTW distances on the training subset


def load_pm25(path):
    """Hourly PM2.5 table; readings outside 4-96 ug/m3 are excluded."""
    raw = pd.read_csv(path, encoding="utf-8-sig", parse_dates=["Date"])
    value = next(c for c in raw.columns if c.startswith("PM2.5"))
    raw = raw[raw["Station"].isin(RAW_STATIONS) & (raw["Date"].dt.minute == 0)]
    table = (raw.drop_duplicates(["Station", "Date"], keep="first")
                .pivot(index="Date", columns="Station", values=value)[RAW_STATIONS])
    table = table.where((table >= PM_MIN) & (table <= PM_MAX))
    return table.reindex(pd.date_range(table.index.min(), table.index.max(), freq="h"))


def load_met(path, index):
    """City-level meteorology on the PM2.5 time index."""
    met = pd.read_csv(path, usecols=["date", "ws", "wd", "air_temp"])
    met.index = pd.to_datetime(met.pop("date"), format="mixed")
    return met.shift(freq=f"{MET_SHIFT_HOURS}h").reindex(index)


def chronological_subsets(n_hours):
    edges = np.round(np.cumsum(SPLIT)[:2] * n_hours).astype(int)
    return np.searchsorted(edges, np.arange(n_hours), side="right")


def fill_short_gaps(frame, subset, max_gap):
    """Forward-fill runs of at most `max_gap` missing hours, inside one subset.

    Longer runs stay missing in full, so no window contains a partly filled gap.
    """
    filled = frame.copy()
    for s in np.unique(subset):
        part = frame[subset == s]
        for column in frame:
            missing = part[column].isna()
            run = missing.ne(missing.shift()).cumsum()
            short = missing & (missing.groupby(run).transform("sum") <= max_gap)
            filled.loc[part.index, column] = part[column].where(~short, part[column].ffill())
    return filled


@njit(fastmath=True)
def _dtw(a, b):
    previous = np.full(len(b) + 1, np.inf)
    previous[0] = 0.0
    current = np.empty_like(previous)
    for x in a:
        current[0] = np.inf
        left = np.inf
        for j in range(len(b)):
            left = abs(x - b[j]) + min(left, previous[j], previous[j + 1])
            current[j + 1] = left
        previous, current = current, previous
    return previous[-1]


@njit(parallel=True)
def _dtw_pairs(series, pairs):
    out = np.empty(len(pairs))
    for p in prange(len(pairs)):
        out[p] = _dtw(series[pairs[p, 0]], series[pairs[p, 1]])
    return out


def dtw_matrix(train_pm):
    """Exact DTW distances over the training hours available at every station."""
    series = np.ascontiguousarray(train_pm[~np.isnan(train_pm).any(axis=1)].T)
    pairs = np.array([(i, j) for i in range(N_STATIONS) for j in range(i)])
    matrix = np.zeros((N_STATIONS, N_STATIONS))
    distances = _dtw_pairs(series, pairs)
    matrix[pairs[:, 0], pairs[:, 1]] = distances
    return matrix + matrix.T


def station_groups(distances):
    """Target station first, followed by its nearest peers."""
    ranked = distances.copy()
    np.fill_diagonal(ranked, -1.0)
    groups = np.argsort(ranked, axis=1)[:, :GROUP_SIZE]
    assert (groups[:, 0] == np.arange(N_STATIONS)).all()
    return groups


def build_dataset(data_dir, max_gap):
    data_dir = Path(data_dir)
    observed = load_pm25(data_dir / "data.csv")
    subset = chronological_subsets(len(observed))
    train = subset == 0

    pm = fill_short_gaps(observed, subset, max_gap)
    low, high = observed[train].min().min(), observed[train].max().max()
    pm = (pm - low) / (high - low)

    met = fill_short_gaps(load_met(data_dir / "IsfMet.csv", observed.index), subset, max_gap)
    scaled = met[["air_temp", "ws"]]
    scaled = (scaled - scaled[train].min()) / (scaled[train].max() - scaled[train].min())
    angle = np.deg2rad(met["wd"])
    features = np.column_stack([scaled, np.sin(angle), np.cos(angle)])

    distances = dtw_matrix(pm[train].to_numpy())
    return Dataset(observed.index, observed.to_numpy(), pm.to_numpy(np.float32),
                   features.astype(np.float32), subset, (low, high),
                   station_groups(distances), distances)


def forecast_origins(data, horizon, name):
    """Positions t whose 72 h input window is complete and whose target hour t + H
    lies in the requested subset with at least one station observed."""
    complete = ~(np.isnan(data.pm).any(axis=1) | np.isnan(data.met).any(axis=1))
    run = np.convolve(complete, np.ones(WINDOW), "full")[:len(complete)]
    origins = np.flatnonzero(run == WINDOW)
    origins = origins[origins + horizon < len(data.index)]
    target = origins + horizon
    keep = (data.subset[target] == SUBSETS.index(name)) & ~np.isnan(data.observed[target]).all(axis=1)
    return origins[keep]
