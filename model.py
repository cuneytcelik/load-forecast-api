"""Day-ahead load forecast with LightGBM."""

import lightgbm as lgb
import pandas as pd

FEATURES = ["hour", "weekday", "temperature", "load_lag_24", "load_lag_168"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Only use load values that are at least 24 hours old, so a day-ahead forecast can be made."""
    out = df.copy()
    out["hour"] = out["ts"].dt.hour
    out["weekday"] = out["ts"].dt.day_of_week
    out["load_lag_24"] = out["load_mw"].shift(24)
    out["load_lag_168"] = out["load_mw"].shift(168)
    return out


def mape(actual, predicted) -> float:
    return float(((actual - predicted).abs() / actual).mean() * 100)


def fit(df: pd.DataFrame) -> lgb.LGBMRegressor:
    data = add_features(df).dropna()
    model = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=1, verbose=-1)
    return model.fit(data[FEATURES], data["load_mw"])


def evaluate(df: pd.DataFrame, test_days: int = 28) -> dict:
    """Train on the past, test on the last days, and compare with 'same hour last week'."""
    cut = df["ts"].max() - pd.Timedelta(days=test_days)
    model = fit(df[df["ts"] <= cut])
    test = add_features(df)
    test = test[test["ts"] > cut]
    return {
        "test_hours": len(test),
        "model_mape": round(mape(test["load_mw"], model.predict(test[FEATURES])), 2),
        "baseline_mape": round(mape(test["load_mw"], test["load_lag_168"]), 2),
    }


def forecast(model, history: pd.DataFrame, temperatures: list[float]) -> pd.DataFrame:
    """Forecast the hours after ``history``, one per temperature value (at most 24)."""
    if not 1 <= len(temperatures) <= 24:
        raise ValueError("Give between 1 and 24 temperatures.")
    start = history["ts"].max() + pd.Timedelta(hours=1)
    future = pd.DataFrame({"ts": pd.date_range(start, periods=len(temperatures), freq="h"), "temperature": temperatures})
    rows = add_features(pd.concat([history.tail(168), future], ignore_index=True)).tail(len(future))
    return pd.DataFrame({"ts": rows["ts"], "load_mw": model.predict(rows[FEATURES]).round(1)})
