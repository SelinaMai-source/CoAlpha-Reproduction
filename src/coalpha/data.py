"""Point-in-time feature and label contracts."""
from dataclasses import dataclass
import numpy as np
import pandas as pd

KEYS = ["date", "instrument_id"]
MEMBER_SCOPE = "scope_member"
OHLCV = ["open", "high", "low", "close", "volume"]


@dataclass
class Panel:
    inputs: pd.DataFrame
    labels: pd.DataFrame
    fields: tuple

    def validate(self):
        for name, data, required in (
            ("inputs", self.inputs, KEYS + ["available_at", "decision_at"] + list(self.fields)),
            ("labels", self.labels, KEYS + ["target", "matured_at", "valid"]),
        ):
            if set(required) - set(data):
                raise ValueError(f"{name} lacks required columns")
            if data[KEYS].isna().any().any() or data.duplicated(KEYS).any():
                raise ValueError(f"Unusable {name} keys")
        if (set(self.fields) & set(self.labels)) or set(self.fields) & {"target", "available_at", "decision_at", "valid", "matured_at"}:
            raise ValueError("Labels and input fields overlap")
        if self.inputs[["available_at", "decision_at"]].isna().any().any():
            raise ValueError("Input availability timestamps are required")
        if (self.inputs.available_at > self.inputs.decision_at).any():
            raise ValueError("Input arrives after the decision")
        valid = self.labels["valid"].eq(True)
        if (self.labels.loc[valid, "matured_at"].isna().any() or
                not np.isfinite(self.labels.loc[valid, "target"]).all()):
            raise ValueError("A valid label requires a finite target and a maturity time")
        return self

    def features(self, last=None, *, scoped=False):
        mask = self.inputs.date <= pd.Timestamp(last) if last is not None else pd.Series(True, index=self.inputs.index)
        out = self.inputs.loc[mask, KEYS + list(self.fields)].copy()
        if scoped:
            rows = self.inputs.loc[mask]
            valid_quote = rows[list(self.fields)].notna().all(axis=1)
            if "paused" in rows:
                valid_quote &= ~rows.paused.fillna(True)
            if "quote_missing" in rows:
                valid_quote &= ~rows.quote_missing.fillna(True)
            membership = rows.member.fillna(False) if "member" in rows else pd.Series(True, index=rows.index)
            out[MEMBER_SCOPE] = membership & valid_quote
            out.loc[~valid_quote, list(self.fields)] = np.nan
        elif "quote_missing" in self.inputs:
            out = out.loc[~self.inputs.quote_missing & ~self.inputs.paused.fillna(True)]
        return out.sort_values(KEYS).reset_index(drop=True)

    def known(self, start, end, *, asof):
        cut = pd.Timestamp(asof)
        dates = self.labels.date.between(pd.Timestamp(start), pd.Timestamp(end))
        return self.labels.loc[dates & self.labels.valid & self.labels.matured_at.lt(cut),
                               KEYS + ["target", "matured_at"]].copy()


def paper_panel(bars, calendar, horizon):
    """The entry and exit are indexed by exchange sessions, including missing quotes."""
    required = KEYS + OHLCV
    data = bars.loc[:, list(dict.fromkeys(required + [c for c in ("member", "paused", "quote_missing") if c in bars]))].copy()
    data["date"] = pd.to_datetime(data.date).dt.normalize()
    if data.duplicated(KEYS).any():
        raise ValueError("Duplicate bars")
    days = pd.DatetimeIndex(pd.to_datetime(calendar)).normalize()
    if not days.is_unique or not days.is_monotonic_increasing or not data.date.isin(days).all():
        raise ValueError("Data and exchange calendar disagree")
    schedule = pd.DataFrame({"date": days, "entry": pd.Series(days).shift(-1),
                             "exit": pd.Series(days).shift(-(1 + horizon))})
    open_quotes = data[KEYS + ["open"]].copy()
    open_quotes["open"] = open_quotes.open.where(open_quotes.open.gt(0))
    if "paused" in data:
        open_quotes["open"] = open_quotes.open.where(~data.paused.fillna(True))
    eligible = data.member.fillna(False) if "member" in data else pd.Series(True, index=data.index)
    if "paused" in data:
        eligible &= ~data.paused.fillna(True)
    if "quote_missing" in data:
        eligible &= ~data.quote_missing.fillna(True)
    labels = data[KEYS].merge(schedule, on="date", validate="many_to_one")
    for name in ("entry", "exit"):
        labels = labels.merge(open_quotes.rename(columns={"date": name, "open": f"{name}_price"}),
                              how="left", on=[name, "instrument_id"], validate="many_to_one", sort=False)
    labels["target"] = labels.exit_price.div(labels.entry_price).sub(1)
    labels["matured_at"] = labels["exit"] + pd.Timedelta(hours=9, minutes=30)
    labels["valid"] = np.isfinite(labels.target) & labels.set_index(KEYS).index.isin(data.loc[eligible].set_index(KEYS).index)
    data["available_at"] = data["decision_at"] = data.date + pd.Timedelta(hours=16)
    return Panel(data, labels[KEYS + ["target", "matured_at", "valid"]], tuple(OHLCV)).validate()


def coverage(frame, column="value", keys=KEYS):
    data = frame.dropna(subset=[column])
    return {
        "rows": len(frame), "valid_rows": len(data), "dates": int(data.date.nunique()),
        "names": int(data[keys[1]].nunique()) if len(keys) == 2 else None,
        "missing_fraction": float(frame[column].isna().mean()) if len(frame) else None,
        "zero_fraction": float(data[column].eq(0).mean()) if len(data) else None,
        "constant_date_fraction": (float(data.groupby("date")[column].nunique().le(1).mean())
                                   if len(keys) == 2 and len(data) else None),
    }
