import io
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from openai import OpenAI
from pydantic import BaseModel, ValidationError


ANNUALIZATION_DEFAULT = 252


class AnalysisPlan(BaseModel):
    detected_datasets: List[str]
    recommended_metrics: List[str]
    recommended_charts: List[str]
    data_quality_flags: List[str]
    follow_up_questions: List[str]


@dataclass
class DetectedSpec:
    dataset_type: str
    confidence: str
    date_candidates: List[str]
    return_candidates: List[str]
    id_candidates: List[str]
    value_candidates: List[str]
    sector_candidates: List[str]


def safe_read_csv(uploaded_file) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    try:
        df = pd.read_csv(uploaded_file)
        return df, None
    except Exception as exc:
        return None, f"Could not parse CSV '{uploaded_file.name}': {exc}"


def missing_percent(df: pd.DataFrame) -> float:
    if df.empty:
        return 0.0
    return float(df.isna().sum().sum()) / float(df.shape[0] * df.shape[1]) * 100.0


def parseable_date_ratio(series: pd.Series) -> float:
    if series.dropna().empty:
        return 0.0
    parsed = pd.to_datetime(series, errors="coerce", infer_datetime_format=True)
    ratio = parsed.notna().mean()
    return float(ratio)


def detect_columns(df: pd.DataFrame) -> DetectedSpec:
    cols = list(df.columns)
    cols_lower = [str(c).strip().lower() for c in cols]

    numeric_cols = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    date_candidates = []
    for col in cols:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            date_candidates.append(col)
            continue
        if parseable_date_ratio(df[col]) >= 0.8:
            date_candidates.append(col)

    return_name_tokens = ["return", "ret", "rtn", "performance", "pnl"]
    id_tokens = ["asset", "ticker", "isin", "cusip", "symbol", "security", "id", "name"]
    value_tokens = ["weight", "wgt", "market_value", "market value", "mv", "value", "notional", "amount"]
    sector_tokens = ["sector", "industry", "gics", "classification"]

    return_candidates = []
    id_candidates = []
    value_candidates = []
    sector_candidates = []

    for col, col_l in zip(cols, cols_lower):
        if any(tok in col_l for tok in return_name_tokens) and col in numeric_cols:
            return_candidates.append(col)
        if any(tok in col_l for tok in id_tokens):
            id_candidates.append(col)
        if any(tok in col_l for tok in value_tokens) and col in numeric_cols:
            value_candidates.append(col)
        if any(tok in col_l for tok in sector_tokens):
            sector_candidates.append(col)

    if not return_candidates:
        fallback_numeric = []
        for col in numeric_cols:
            s = df[col].dropna()
            if s.empty:
                continue
            if s.abs().quantile(0.95) <= 1.5:
                fallback_numeric.append(col)
        return_candidates = fallback_numeric[:5]

    ts_signal = len(date_candidates) > 0 and (len(return_candidates) > 0 or len(numeric_cols) > 0)
    holdings_signal = len(id_candidates) > 0 and len(value_candidates) > 0

    if ts_signal and not holdings_signal:
        dataset_type = "time_series"
        confidence = "high" if len(date_candidates) > 0 and len(return_candidates) > 0 else "medium"
    elif holdings_signal and not ts_signal:
        dataset_type = "holdings"
        confidence = "high"
    elif ts_signal and holdings_signal:
        dataset_type = "uncertain"
        confidence = "low"
    else:
        dataset_type = "unknown"
        confidence = "low"

    return DetectedSpec(
        dataset_type=dataset_type,
        confidence=confidence,
        date_candidates=date_candidates,
        return_candidates=return_candidates,
        id_candidates=id_candidates,
        value_candidates=value_candidates,
        sector_candidates=sector_candidates,
    )


def standardize_time_series(df: pd.DataFrame, date_col: str, return_col: str) -> pd.DataFrame:
    out = df[[date_col, return_col]].copy()
    out[date_col] = pd.to_datetime(out[date_col], errors="coerce", infer_datetime_format=True)
    out[return_col] = pd.to_numeric(out[return_col], errors="coerce")
    out = out.dropna(subset=[date_col, return_col]).sort_values(date_col)
    out = out.rename(columns={date_col: "date", return_col: "return"})
    return out


def compute_drawdown(returns: pd.Series) -> pd.Series:
    wealth = (1.0 + returns).cumprod()
    peak = wealth.cummax()
    drawdown = wealth / peak - 1.0
    return drawdown


def time_series_metrics(series_df: pd.DataFrame, annualization: int, conf_level: float, rolling_window: int) -> Dict[str, Any]:
    r = series_df["return"].astype(float)
    n = len(r)
    if n == 0:
        raise ValueError("No valid rows after parsing date/return columns.")

    cumulative_return = float((1.0 + r).prod() - 1.0)
    annualized_return = float((1.0 + cumulative_return) ** (annualization / n) - 1.0)
    annualized_vol = float(r.std(ddof=1) * np.sqrt(annualization)) if n > 1 else np.nan

    drawdown = compute_drawdown(r)
    max_drawdown = float(drawdown.min())

    rolling_vol = r.rolling(rolling_window).std(ddof=1) * np.sqrt(annualization)
    alpha = 1.0 - conf_level
    var_threshold = float(np.quantile(r.dropna(), alpha))
    var_hist = -var_threshold
    tail = r[r <= var_threshold]
    cvar_hist = float(-tail.mean()) if not tail.empty else np.nan

    return {
        "metrics": {
            "rows": n,
            "cumulative_return": cumulative_return,
            "annualized_return": annualized_return,
            "annualized_vol": float(annualized_vol),
            "max_drawdown": max_drawdown,
            "hist_var": float(var_hist),
            "hist_cvar": float(cvar_hist),
            "confidence_level": conf_level,
            "annualization": annualization,
        },
        "drawdown": drawdown,
        "rolling_vol": rolling_vol,
    }


def standardize_holdings(df: pd.DataFrame, id_col: str, value_col: str, sector_col: Optional[str]) -> pd.DataFrame:
    cols = [id_col, value_col] + ([sector_col] if sector_col else [])
    out = df[cols].copy()
    out[value_col] = pd.to_numeric(out[value_col], errors="coerce")
    out = out.dropna(subset=[id_col, value_col])
    out = out.rename(columns={id_col: "asset", value_col: "value"})
    if sector_col:
        out = out.rename(columns={sector_col: "sector"})
    total = out["value"].sum()
    if total == 0:
        raise ValueError("Selected value/weight column sums to zero.")
    # Normalize values into weights to support both weight and market value inputs.
    out["weight"] = out["value"] / total
    return out


def holdings_metrics(holdings_df: pd.DataFrame) -> Dict[str, Any]:
    w = holdings_df["weight"].astype(float)
    top10_concentration = float(w.sort_values(ascending=False).head(10).sum())
    herfindahl = float((w ** 2).sum())
    out = {
        "rows": len(holdings_df),
        "top10_concentration": top10_concentration,
        "herfindahl_index": herfindahl,
    }
    if "sector" in holdings_df.columns:
        out["sector_count"] = int(holdings_df["sector"].nunique())
    return out


def build_profile(df: pd.DataFrame) -> Dict[str, Any]:
    dtypes = pd.DataFrame({"column": df.columns, "dtype": [str(t) for t in df.dtypes]})
    return {
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "missing_pct": missing_percent(df),
        "duplicates": int(df.duplicated().sum()),
        "dtypes": dtypes,
    }


def dataframe_download_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def json_download_bytes(obj: Any) -> bytes:
    return json.dumps(obj, indent=2).encode("utf-8")


def extract_response_text(response: Any) -> str:
    text = getattr(response, "output_text", None)
    if text:
        return text
    if hasattr(response, "output"):
        chunks = []
        for item in response.output:
            content = getattr(item, "content", None)
            if not content:
                continue
            for c in content:
                if getattr(c, "type", "") == "output_text":
                    chunks.append(getattr(c, "text", ""))
        return "\n".join(chunks)
    return ""


def generate_plan_with_retry(summary: Dict[str, Any], model: str) -> Tuple[Optional[AnalysisPlan], Optional[str], Optional[str]]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None, None, "OPENAI_API_KEY is not set."

    client = OpenAI(api_key=api_key)

    system_prompt = (
        "You are an investment analytics assistant. "
        "Return ONLY a strict JSON object with exactly these keys: "
        "detected_datasets, recommended_metrics, recommended_charts, data_quality_flags, follow_up_questions. "
        "Each value must be an array of strings."
    )

    user_payload = json.dumps(summary, default=str)

    def attempt(user_msg: str) -> str:
        resp = client.responses.create(
            model=model,
            input=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_msg},
            ],
            temperature=0,
        )
        return extract_response_text(resp).strip()

    first_text = attempt(f"Data summary:\n{user_payload}\nGenerate the analysis plan JSON.")

    try:
        parsed = json.loads(first_text)
        validated = AnalysisPlan.model_validate(parsed)
        return validated, first_text, None
    except (json.JSONDecodeError, ValidationError) as err1:
        retry_msg = (
            "Your prior output failed validation. "
            "Fix and return ONLY valid JSON. "
            f"Validation error: {err1}. "
            f"Prior output: {first_text}"
        )
        second_text = attempt(retry_msg)
        try:
            parsed2 = json.loads(second_text)
            validated2 = AnalysisPlan.model_validate(parsed2)
            return validated2, second_text, None
        except (json.JSONDecodeError, ValidationError) as err2:
            return None, second_text, f"Plan generation failed after retry: {err2}"
    except Exception as exc:
        return None, first_text, f"Unexpected error while validating output: {exc}"


def main() -> None:
    st.set_page_config(page_title="Total Portfolio Analytics", layout="wide")
    st.title("Total Portfolio Analytics")
    st.caption("Upload portfolio CSV files (returns, benchmarks, positions) and compute analytics.")

    with st.sidebar:
        st.header("Controls")
        annualization = st.number_input("Annualization periods", min_value=1, max_value=365, value=ANNUALIZATION_DEFAULT)
        rolling_window = st.slider("Rolling volatility window (days)", min_value=5, max_value=252, value=63)
        conf_level = st.slider("VaR/CVaR confidence", min_value=0.80, max_value=0.99, value=0.95, step=0.01)
        model_name = st.text_input("OpenAI model", value="gpt-4.1-mini")

    uploaded_files = st.file_uploader("Upload one or more CSV files", type=["csv"], accept_multiple_files=True)

    datasets: List[Dict[str, Any]] = []

    if uploaded_files:
        st.subheader("Uploaded Data")

    for idx, up in enumerate(uploaded_files or []):
        df, err = safe_read_csv(up)
        with st.expander(f"{up.name}", expanded=False):
            if err:
                st.error(err)
                continue

            assert df is not None
            profile = build_profile(df)
            detected = detect_columns(df)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Rows", profile["rows"])
            c2.metric("Columns", profile["cols"])
            c3.metric("Missing %", f"{profile['missing_pct']:.2f}%")
            c4.metric("Duplicates", profile["duplicates"])

            st.write("Detected type:", f"**{detected.dataset_type}** (confidence: {detected.confidence})")
            st.dataframe(profile["dtypes"], use_container_width=True)
            st.dataframe(df.head(20), use_container_width=True)

            mode_default = detected.dataset_type if detected.dataset_type in {"time_series", "holdings"} else "time_series"
            mode = st.radio(
                "Treat this file as",
                ["time_series", "holdings", "ignore"],
                index=["time_series", "holdings", "ignore"].index(mode_default),
                key=f"mode_{idx}",
                horizontal=True,
            )

            config: Dict[str, Any] = {"mode": mode}

            if mode == "time_series":
                date_candidates = detected.date_candidates or list(df.columns)
                numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
                return_candidates = detected.return_candidates or numeric_cols or list(df.columns)

                date_col = st.selectbox("Date column", options=date_candidates, key=f"ts_date_{idx}")
                return_cols = st.multiselect(
                    "Return columns",
                    options=return_candidates,
                    default=return_candidates[:1],
                    key=f"ts_ret_{idx}",
                )
                if not return_cols:
                    st.warning("Select at least one return column for time-series analytics.")
                config.update({"date_col": date_col, "return_cols": return_cols})

            elif mode == "holdings":
                id_candidates = detected.id_candidates or list(df.columns)
                numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
                value_candidates = detected.value_candidates or numeric_cols
                sector_options = ["<none>"] + (detected.sector_candidates or list(df.columns))

                id_col = st.selectbox("Asset identifier column", options=id_candidates, key=f"h_id_{idx}")
                value_col = st.selectbox("Weight/value column", options=value_candidates, key=f"h_val_{idx}")
                sector_col = st.selectbox("Sector column (optional)", options=sector_options, key=f"h_sec_{idx}")
                config.update({"id_col": id_col, "value_col": value_col, "sector_col": None if sector_col == "<none>" else sector_col})

            datasets.append({
                "name": up.name,
                "df": df,
                "profile": profile,
                "detected": detected,
                "config": config,
            })

    ts_series: Dict[str, pd.DataFrame] = {}
    ts_metric_rows: List[Dict[str, Any]] = []
    holdings_map: Dict[str, pd.DataFrame] = {}
    holdings_metric_rows: List[Dict[str, Any]] = []
    dataset_flags: List[str] = []

    for ds in datasets:
        name = ds["name"]
        df = ds["df"]
        cfg = ds["config"]
        mode = cfg.get("mode")

        if mode == "time_series":
            date_col = cfg.get("date_col")
            ret_cols = cfg.get("return_cols", [])
            if not date_col or not ret_cols:
                dataset_flags.append(f"{name}: missing date or return column selection.")
                continue

            for ret_col in ret_cols:
                label = f"{name}::{ret_col}"
                try:
                    standardized = standardize_time_series(df, date_col, ret_col)
                    metrics_pack = time_series_metrics(standardized, int(annualization), float(conf_level), int(rolling_window))
                    ts_series[label] = standardized
                    ts_metric_rows.append({"series": label, **metrics_pack["metrics"]})
                except Exception as exc:
                    dataset_flags.append(f"{label}: {exc}")

        elif mode == "holdings":
            id_col = cfg.get("id_col")
            value_col = cfg.get("value_col")
            sector_col = cfg.get("sector_col")
            if not id_col or not value_col:
                dataset_flags.append(f"{name}: missing identifier/value selection.")
                continue
            try:
                standardized_h = standardize_holdings(df, id_col, value_col, sector_col)
                holdings_map[name] = standardized_h
                holdings_metric_rows.append({"dataset": name, **holdings_metrics(standardized_h)})
            except Exception as exc:
                dataset_flags.append(f"{name}: {exc}")

    st.subheader("Analytics")

    if dataset_flags:
        with st.expander("Data quality / parsing flags", expanded=False):
            for flg in dataset_flags:
                st.warning(flg)

    if ts_series:
        st.markdown("### Time Series Analytics")
        ts_metrics_df = pd.DataFrame(ts_metric_rows)
        st.dataframe(ts_metrics_df, use_container_width=True)

        # Cumulative return chart
        cum_data = []
        dd_data = []
        hist_data = []
        rv_data = []

        for label, sdf in ts_series.items():
            temp = sdf.copy()
            temp["series"] = label
            temp["cumulative"] = (1.0 + temp["return"]).cumprod() - 1.0
            temp["drawdown"] = compute_drawdown(temp["return"])
            temp["rolling_vol"] = temp["return"].rolling(int(rolling_window)).std(ddof=1) * np.sqrt(int(annualization))
            cum_data.append(temp[["date", "series", "cumulative"]])
            dd_data.append(temp[["date", "series", "drawdown"]])
            hist_data.append(temp[["series", "return"]])
            rv_data.append(temp[["date", "series", "rolling_vol"]])

        cum_df = pd.concat(cum_data, ignore_index=True)
        dd_df = pd.concat(dd_data, ignore_index=True)
        hist_df = pd.concat(hist_data, ignore_index=True)
        rv_df = pd.concat(rv_data, ignore_index=True)

        st.altair_chart(
            alt.Chart(cum_df).mark_line().encode(x="date:T", y=alt.Y("cumulative:Q", title="Cumulative Return"), color="series:N"),
            use_container_width=True,
        )

        st.altair_chart(
            alt.Chart(dd_df).mark_line().encode(x="date:T", y=alt.Y("drawdown:Q", title="Drawdown"), color="series:N"),
            use_container_width=True,
        )

        st.altair_chart(
            alt.Chart(rv_df).mark_line().encode(x="date:T", y=alt.Y("rolling_vol:Q", title="Rolling Ann. Vol"), color="series:N"),
            use_container_width=True,
        )

        st.altair_chart(
            alt.Chart(hist_df).mark_bar(opacity=0.6).encode(
                x=alt.X("return:Q", bin=alt.Bin(maxbins=60)),
                y=alt.Y("count()", title="Frequency"),
                color="series:N",
            ),
            use_container_width=True,
        )

        if len(ts_series) > 1:
            st.markdown("#### Correlation Heatmap")
            aligned = []
            for label, sdf in ts_series.items():
                t = sdf[["date", "return"]].rename(columns={"return": label})
                aligned.append(t)
            corr_df = aligned[0]
            for nxt in aligned[1:]:
                corr_df = corr_df.merge(nxt, on="date", how="inner")
            if corr_df.shape[0] > 1:
                corr = corr_df.drop(columns=["date"]).corr()
                corr_long = corr.reset_index().melt(id_vars="index", var_name="series_2", value_name="corr")
                corr_long = corr_long.rename(columns={"index": "series_1"})
                heat = (
                    alt.Chart(corr_long)
                    .mark_rect()
                    .encode(x="series_1:N", y="series_2:N", color=alt.Color("corr:Q", scale=alt.Scale(scheme="redblue", domain=[-1, 1])))
                )
                text = alt.Chart(corr_long).mark_text(size=10).encode(x="series_1:N", y="series_2:N", text=alt.Text("corr:Q", format=".2f"))
                st.altair_chart((heat + text), use_container_width=True)
            else:
                st.info("Not enough overlapping dates to compute correlations.")

    if holdings_map:
        st.markdown("### Holdings Analytics")
        holdings_metrics_df = pd.DataFrame(holdings_metric_rows)
        st.dataframe(holdings_metrics_df, use_container_width=True)

        for name, hdf in holdings_map.items():
            st.markdown(f"#### {name}")
            top_holdings = hdf.sort_values("weight", ascending=False).head(15)
            st.altair_chart(
                alt.Chart(top_holdings)
                .mark_bar()
                .encode(x=alt.X("weight:Q", title="Weight"), y=alt.Y("asset:N", sort="-x", title="Asset")),
                use_container_width=True,
            )

            st.altair_chart(
                alt.Chart(hdf)
                .mark_bar()
                .encode(x=alt.X("weight:Q", bin=alt.Bin(maxbins=40)), y=alt.Y("count()", title="Frequency")),
                use_container_width=True,
            )

            if "sector" in hdf.columns:
                sector = hdf.groupby("sector", as_index=False)["weight"].sum().sort_values("weight", ascending=False)
                st.altair_chart(
                    alt.Chart(sector).mark_bar().encode(x=alt.X("weight:Q", title="Weight"), y=alt.Y("sector:N", sort="-x", title="Sector")),
                    use_container_width=True,
                )

    st.subheader("OpenAI Analysis Plan")

    summary = {
        "dataset_count": len(datasets),
        "datasets": [],
        "flags": dataset_flags,
    }
    for ds in datasets:
        row: Dict[str, Any] = {
            "name": ds["name"],
            "mode": ds["config"].get("mode"),
            "rows": ds["profile"]["rows"],
            "columns": ds["profile"]["cols"],
            "missing_pct": round(ds["profile"]["missing_pct"], 4),
            "duplicates": ds["profile"]["duplicates"],
            "dtypes": ds["profile"]["dtypes"].to_dict(orient="records"),
            "detected_type": ds["detected"].dataset_type,
            "detected_confidence": ds["detected"].confidence,
            "selected_config": ds["config"],
            "columns_list": list(ds["df"].columns),
        }

        if ds["config"].get("mode") == "time_series":
            date_col = ds["config"].get("date_col")
            if date_col and date_col in ds["df"].columns:
                parsed = pd.to_datetime(ds["df"][date_col], errors="coerce", infer_datetime_format=True)
                if parsed.notna().any():
                    row["date_range"] = {
                        "start": str(parsed.min().date()),
                        "end": str(parsed.max().date()),
                    }

        summary["datasets"].append(row)

    if st.button("Generate Analysis Plan (JSON)"):
        with st.spinner("Calling OpenAI Responses API..."):
            plan, raw, plan_err = generate_plan_with_retry(summary, model_name)
        if plan_err:
            st.error(plan_err)
            if raw:
                st.code(raw, language="json")
        else:
            assert plan is not None
            plan_json = plan.model_dump()
            st.json(plan_json)
            st.download_button(
                "Download Analysis Plan JSON",
                data=json_download_bytes(plan_json),
                file_name="analysis_plan.json",
                mime="application/json",
            )

    st.subheader("Download Results")
    results_json: Dict[str, Any] = {
        "time_series_metrics": ts_metric_rows,
        "holdings_metrics": holdings_metric_rows,
        "data_quality_flags": dataset_flags,
    }

    if ts_metric_rows:
        st.download_button(
            "Download Time Series Metrics CSV",
            data=dataframe_download_bytes(pd.DataFrame(ts_metric_rows)),
            file_name="time_series_metrics.csv",
            mime="text/csv",
        )
    if holdings_metric_rows:
        st.download_button(
            "Download Holdings Metrics CSV",
            data=dataframe_download_bytes(pd.DataFrame(holdings_metric_rows)),
            file_name="holdings_metrics.csv",
            mime="text/csv",
        )

    st.download_button(
        "Download Results JSON",
        data=json_download_bytes(results_json),
        file_name="analytics_results.json",
        mime="application/json",
    )

    with st.expander("Explain assumptions", expanded=False):
        st.markdown(
            """
- **Annualization**: Assumes periodic returns are daily by default, with annualization factor `252` (configurable in sidebar). Annualized return is `(1 + cumulative_return)^(annualization / periods) - 1`; annualized volatility is `std(periodic_returns) * sqrt(annualization)`.
- **VaR/CVaR (Historical)**: Historical VaR at confidence `c` uses the empirical quantile at `1-c`; VaR is shown as positive loss (`-quantile`). CVaR is the mean loss of returns less than or equal to that VaR threshold.
- **Cleaning rules**: Date parsing uses `to_datetime(..., errors='coerce')`; return/value columns use numeric coercion with non-parseable values dropped. Rows missing selected required columns are removed. Holdings values are normalized to weights by dividing by total selected value column.
            """
        )


if __name__ == "__main__":
    main()
