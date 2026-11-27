"""CSV / Excel auto-analyzer. Everything happens in memory; nothing is written to disk."""
from __future__ import annotations

import io
import re
import warnings
from typing import Any

import numpy as np
import pandas as pd

MAX_BYTES = 5 * 1024 * 1024
MAX_ROWS = 50_000
MAX_COLS = 60
SCATTER_POINTS = 500


class AnalyzeError(ValueError):
    pass


# ---------------------------------------------------------------- loading
def load_table(data: bytes, filename: str) -> tuple[pd.DataFrame, list[str]]:
    notes: list[str] = []
    if len(data) > MAX_BYTES:
        raise AnalyzeError(f"This file is larger than the {MAX_BYTES // 1024 // 1024} MB limit. Try a smaller file or remove columns you do not need.")
    if not data.strip():
        raise AnalyzeError("The file is empty.")
    name = (filename or "").lower()
    try:
        if name.endswith((".xlsx", ".xlsm")):
            df = pd.read_excel(io.BytesIO(data), nrows=MAX_ROWS + 1)
        elif name.endswith((".csv", ".txt", ".tsv")) or True:
            df = None
            for enc in ("utf-8-sig", "cp1252", "latin-1"):
                try:
                    df = pd.read_csv(io.BytesIO(data), sep=None, engine="python", encoding=enc, nrows=MAX_ROWS + 1)
                    break
                except UnicodeDecodeError:
                    continue
            if df is None:
                raise AnalyzeError("Could not read the file's text encoding.")
    except AnalyzeError:
        raise
    except Exception:
        raise AnalyzeError("Could not read this file. Please upload a CSV or .xlsx file with a header row.")
    if len(df) > MAX_ROWS:
        df = df.iloc[:MAX_ROWS]
        notes.append(f"Large file: only the first {MAX_ROWS:,} rows were analyzed.")
    if df.shape[1] > MAX_COLS:
        df = df.iloc[:, :MAX_COLS]
        notes.append(f"Wide file: only the first {MAX_COLS} columns were analyzed.")
    df = df.dropna(axis=1, how="all").dropna(axis=0, how="all")
    df.columns = [re.sub(r"\s+", " ", str(c)).strip() or f"column_{i + 1}" for i, c in enumerate(df.columns)]
    # make names unique
    seen: dict[str, int] = {}
    cols = []
    for c in df.columns:
        seen[c] = seen.get(c, 0) + 1
        cols.append(c if seen[c] == 1 else f"{c} ({seen[c]})")
    df.columns = cols
    if df.shape[0] < 5 or df.shape[1] < 1:
        raise AnalyzeError("The file needs a header row and at least 5 rows of data.")
    return df, notes


# ---------------------------------------------------------------- typing
_NUM_CLEAN = re.compile(r"[,\s₹$€£%]")


def _is_text(s: pd.Series) -> bool:
    """True for string columns in both pandas 2 (object dtype) and pandas 3 (str dtype)."""
    return s.dtype == object or pd.api.types.is_string_dtype(s)


def _as_numeric(s: pd.Series) -> pd.Series | None:
    if pd.api.types.is_bool_dtype(s):
        return None
    if pd.api.types.is_numeric_dtype(s):
        return s
    if _is_text(s):
        nn = s.dropna().astype(str)
        if nn.empty:
            return None
        cleaned = nn.str.replace(_NUM_CLEAN, "", regex=True)
        num = pd.to_numeric(cleaned, errors="coerce")
        if num.notna().mean() >= 0.9:
            return pd.to_numeric(s.astype(str).str.replace(_NUM_CLEAN, "", regex=True), errors="coerce").where(s.notna())
    return None


def _as_datetime(s: pd.Series) -> pd.Series | None:
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    if not _is_text(s):
        return None
    nn = s.dropna().astype(str).head(300)
    if nn.empty or nn.str.contains(r"\d").mean() <= 0.9:
        return None
    if nn.str.fullmatch(r"-?\d+(\.\d+)?").mean() > 0.5:  # plain numbers are not dates
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(nn, errors="coerce", dayfirst=True)
        if parsed.notna().mean() < 0.9:
            return None
        full = pd.to_datetime(s, errors="coerce", dayfirst=True)
    return full


def infer_kinds(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    df = df.copy()
    kinds: dict[str, str] = {}
    n = len(df)
    for c in df.columns:
        s = df[c]
        nunique = s.nunique(dropna=True)
        if nunique == 0:
            kinds[c] = "empty"
            continue
        if pd.api.types.is_bool_dtype(s) or (nunique == 2 and set(map(str, s.dropna().unique())) <= {"0", "1", "True", "False", "true", "false", "Yes", "No", "yes", "no", "Y", "N"}):
            kinds[c] = "boolean"
            continue
        dt = _as_datetime(s)
        if dt is not None:
            df[c] = dt
            kinds[c] = "datetime"
            continue
        num = _as_numeric(s)
        if num is not None:
            df[c] = num
            nu = num.nunique(dropna=True)
            is_int = bool((num.dropna() % 1 == 0).all())
            if is_int and nu >= 0.95 * num.notna().sum() and num.notna().sum() > 20 and re.search(r"(^|[\s_])(id|no|number|code|sr|index)($|[\s_])", c.lower()):
                kinds[c] = "id"
            elif nu == 1:
                kinds[c] = "constant"
            else:
                kinds[c] = "numeric"
            continue
        if nunique == 1:
            kinds[c] = "constant"
        elif nunique >= 0.95 * s.notna().sum() and s.notna().sum() > 20:
            kinds[c] = "id" if s.astype(str).str.len().mean() < 40 else "text"
        elif nunique <= 30 or nunique <= 0.2 * n:
            kinds[c] = "category"
        else:
            kinds[c] = "text" if s.astype(str).str.len().mean() > 30 else "category"
    return df, kinds


# ---------------------------------------------------------------- helpers
def _f(x: Any, nd: int = 4):
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    if np.isnan(x) or np.isinf(x):
        return None
    return round(x, nd)


def _label(v: Any) -> str:
    if isinstance(v, pd.Timestamp):
        return v.strftime("%Y-%m-%d")
    return str(v)


def _numeric_profile(s: pd.Series) -> dict:
    v = s.dropna().astype(float)
    q1, med, q3 = v.quantile([0.25, 0.5, 0.75])
    iqr = q3 - q1
    outliers = int(((v < q1 - 1.5 * iqr) | (v > q3 + 1.5 * iqr)).sum()) if iqr > 0 else 0
    extreme = int(((v < q1 - 3 * iqr) | (v > q3 + 3 * iqr)).sum()) if iqr > 0 else 0
    counts, edges = np.histogram(v, bins=min(20, max(5, int(np.sqrt(len(v))))))
    skew = float(v.skew()) if len(v) > 2 else 0.0
    return {
        "min": _f(v.min()), "max": _f(v.max()), "mean": _f(v.mean()), "median": _f(med), "std": _f(v.std()),
        "q1": _f(q1), "q3": _f(q3), "skew": _f(skew, 2), "outliers": outliers, "extreme": extreme, "sum": _f(v.sum()),
        "hist": {"edges": [_f(e) for e in edges], "counts": [int(c) for c in counts]},
    }


def _category_profile(s: pd.Series) -> dict:
    vc = s.dropna().astype(str).value_counts()
    top = vc.head(10)
    return {"top": [{"label": k, "count": int(c)} for k, c in top.items()],
            "top_share": _f(vc.iloc[0] / vc.sum(), 3) if len(vc) else None, "other": int(vc.iloc[10:].sum())}


def _date_profile(s: pd.Series) -> dict:
    v = s.dropna()
    span = (v.max() - v.min()).days
    freq = "M" if span > 120 else "D"
    per = v.dt.to_period(freq)
    vc = per.value_counts().sort_index()
    return {"min": _label(v.min()), "max": _label(v.max()), "span_days": int(span), "freq": freq,
            "series": {"labels": [str(p) for p in vc.index], "counts": [int(c) for c in vc.values]}}


# ---------------------------------------------------------------- main
def analyze_frame(df_raw: pd.DataFrame, filename: str = "", notes: list[str] | None = None) -> dict:
    notes = list(notes or [])
    df, kinds = infer_kinds(df_raw)
    n = len(df)
    dup = int(df.duplicated().sum())
    cols = []
    for c in df.columns:
        k = kinds[c]
        s = df[c]
        miss = int(s.isna().sum())
        entry = {"name": c, "kind": k, "missing": miss, "missing_pct": _f(miss * 100 / n, 1), "unique": int(s.nunique(dropna=True))}
        if k == "numeric":
            entry["stats"] = _numeric_profile(s)
        elif k in ("category", "boolean"):
            entry["stats"] = _category_profile(s)
        elif k == "datetime":
            entry["stats"] = _date_profile(s)
        elif k == "text":
            entry["stats"] = {"avg_len": _f(s.dropna().astype(str).str.len().mean(), 1)}
        cols.append(entry)

    nums = [c for c in df.columns if kinds[c] == "numeric"]
    cats = [c for c in df.columns if kinds[c] in ("category", "boolean") and 2 <= df[c].nunique() <= 30]
    dates = [c for c in df.columns if kinds[c] == "datetime"]

    # correlations (top 12 numeric columns by variance share of non-missing)
    corr_cols = sorted(nums, key=lambda c: -df[c].notna().sum())[:12]
    corr = {"cols": [], "matrix": []}
    pairs = []
    if len(corr_cols) >= 2:
        cm = df[corr_cols].corr(method="spearman", numeric_only=True)
        corr = {"cols": corr_cols, "matrix": [[_f(cm.loc[a, b], 2) for b in corr_cols] for a in corr_cols]}
        for i, a in enumerate(corr_cols):
            for b in corr_cols[i + 1:]:
                r = cm.loc[a, b]
                if pd.notna(r) and abs(r) >= 0.5:
                    pairs.append((a, b, float(r)))
        pairs.sort(key=lambda p: -abs(p[2]))

    # group-by tables: category x numeric
    pivots = []
    for cat in cats[:6]:
        top_labels = df[cat].astype(str).value_counts().head(12).index.tolist()
        sub = df[df[cat].astype(str).isin(top_labels)]
        for num in nums[:6]:
            g = sub.groupby(sub[cat].astype(str))[num].agg(["sum", "mean", "count"])
            g = g.sort_values("sum", ascending=False)
            pivots.append({"cat": cat, "num": num, "labels": list(g.index), "sum": [_f(x, 2) for x in g["sum"]],
                           "mean": [_f(x, 2) for x in g["mean"]], "count": [int(x) for x in g["count"]]})

    # trends: first date column x numeric
    trends = []
    if dates:
        d = dates[0]
        span = (df[d].max() - df[d].min()).days if df[d].notna().any() else 0
        freq = "M" if span > 120 else "D"
        per = df[d].dt.to_period(freq)
        for num in nums[:6]:
            g = df.groupby(per)[num].agg(["sum", "mean"]).dropna(how="all")
            trends.append({"date": d, "num": num, "freq": freq, "labels": [str(i) for i in g.index],
                           "sum": [_f(x, 2) for x in g["sum"]], "mean": [_f(x, 2) for x in g["mean"]]})

    # scatter sample
    sc_cols = corr_cols
    scatter = {"cols": sc_cols, "rows": []}
    if sc_cols:
        samp = df[sc_cols].dropna(how="all")
        samp = samp.sample(min(SCATTER_POINTS, len(samp)), random_state=1) if len(samp) else samp
        scatter["rows"] = [[_f(x, 4) for x in row] for row in samp.itertuples(index=False)]

    insights = _insights(df, kinds, cols, dup, pairs, n)
    miss_cells = int(df.isna().sum().sum())
    return {
        "ok": True, "filename": filename, "notes": notes,
        "overview": {"rows": n, "cols": df.shape[1], "duplicates": dup, "missing_cells": miss_cells,
                     "missing_pct": _f(miss_cells * 100 / (n * df.shape[1]), 1),
                     "kinds": {k: sum(1 for v in kinds.values() if v == k) for k in sorted(set(kinds.values()))}},
        "columns": cols, "correlation": corr, "pivots": pivots, "trends": trends, "scatter": scatter,
        "insights": insights,
        "preview": {"cols": list(df_raw.columns), "rows": [[("" if pd.isna(v) else str(v)) for v in r] for r in df_raw.head(8).itertuples(index=False)]},
    }


def _nice(x) -> str:
    if x is None:
        return "n/a"
    return f"{x:,.0f}" if abs(x) >= 100 else f"{x:,.2f}".rstrip("0").rstrip(".")


def _insights(df, kinds, cols, dup, pairs, n) -> list[dict]:
    out: list[dict] = []

    def add(level: str, text: str):
        out.append({"level": level, "text": text})

    if dup:
        add("warn", f"{dup:,} duplicate rows ({dup * 100 / n:.1f}%). Check whether they should be removed.")
    for c in cols:
        name, k = c["name"], c["kind"]
        if c["missing_pct"] and c["missing_pct"] >= 20:
            add("warn", f"“{name}” is missing in {c['missing_pct']}% of rows.")
        elif c["missing"] and c["missing_pct"] and c["missing_pct"] >= 5:
            add("info", f"“{name}” has {c['missing']:,} missing values ({c['missing_pct']}%).")
        if k == "constant":
            add("info", f"“{name}” has the same value in every row, so it carries no information.")
        if k == "id":
            add("info", f"“{name}” looks like an ID column, so it is left out of the statistics and charts.")
        if k == "numeric":
            st = c["stats"]
            if st["extreme"] or (st["outliers"] and st["outliers"] / max(n - c["missing"], 1) >= 0.01):
                n_out = st["extreme"] or st["outliers"]
                add("warn", f"“{name}” has {n_out:,} outlier value(s) far outside the usual range (full range {_nice(st['min'])} to {_nice(st['max'])}, typical {_nice(st['q1'])} to {_nice(st['q3'])}).")
            if st["skew"] is not None and abs(st["skew"]) >= 1.5:
                add("info", f"“{name}” is strongly skewed ({'right' if st['skew'] > 0 else 'left'}): the average ({_nice(st['mean'])}) and the median ({_nice(st['median'])}) differ a lot.")
        if k == "category" and c["stats"]["top_share"] and c["stats"]["top_share"] >= 0.6 and c["unique"] > 2:
            top = c["stats"]["top"][0]["label"]
            add("info", f"“{name}” is dominated by “{top}” ({c['stats']['top_share'] * 100:.0f}% of rows).")
        if k == "category" and c["unique"] > 30:
            add("info", f"“{name}” has {c['unique']:,} different values, which is a lot for a category.")
    for a, b, r in pairs[:5]:
        strength = "very strong" if abs(r) >= 0.8 else "strong" if abs(r) >= 0.65 else "moderate"
        direction = "rise together" if r > 0 else "move in opposite directions"
        add("good", f"{strength.capitalize()} link between “{a}” and “{b}” (rank correlation {r:.2f}): they tend to {direction}. A link does not prove one causes the other.")
    for c in cols:
        if c["kind"] == "datetime":
            s = c["stats"]
            add("good", f"“{c['name']}” runs from {s['min']} to {s['max']} ({s['span_days']:,} days), so trends over time are available.")
    order = {"warn": 0, "good": 1, "info": 2}
    out.sort(key=lambda i: order[i["level"]])
    return out[:18]


def analyze_bytes(data: bytes, filename: str) -> dict:
    df, notes = load_table(data, filename)
    return analyze_frame(df, filename, notes)
