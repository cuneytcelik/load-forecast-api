"""Synthetic hourly electricity load with daily, weekly and temperature effects."""

import numpy as np
import pandas as pd


def make_load(days: int = 365, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2025-01-01", periods=days * 24, freq="h")
    hour, day = ts.hour.to_numpy(), ts.day_of_year.to_numpy()
    noise = np.zeros(len(ts))
    shocks = rng.normal(0, 0.4, len(ts))
    for i in range(1, len(ts)):
        noise[i] = 0.98 * noise[i - 1] + shocks[i]
    temperature = 10 - 9 * np.cos(2 * np.pi * day / 365) + 4 * np.sin(2 * np.pi * (hour - 9) / 24) + noise
    load = (
        100
        + 25 * np.sin(2 * np.pi * (hour - 7) / 24)
        - 18 * (ts.day_of_week.to_numpy() >= 5)
        + 1.5 * np.abs(temperature - 17)
        + rng.normal(0, 2, len(ts))
    )
    return pd.DataFrame({"ts": ts, "temperature": temperature.round(1), "load_mw": load.round(1)})
