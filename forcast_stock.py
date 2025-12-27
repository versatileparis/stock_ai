import pandas as pd
import numpy as np
import math
import logging
import os
import argparse
from datetime import datetime
import sys
from prophet import Prophet

# --- LOGGING CONFIGURATION ---
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)

# ----------------------------
# CLI
# ----------------------------
def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Forecast (360d) + Replenishment recommendations (Prophet).",
        usage=(
            "python forecast_stock.py "
            "--input <sales_file> --filter <sku_file> --output <out.csv> "
            "[--stock <stock.csv>] [--params <params.csv>]"
        ),
    )
    parser.add_argument("-i", "--input", required=True, help="Sales CSV (history).")
    parser.add_argument("-f", "--filter", required=True, help="SKU list CSV (one sku per line).")
    parser.add_argument("-o", "--output", required=True, help="Output CSV path (forecast). Reco will be _reco.csv")

    # Optional inputs for recommendations
    parser.add_argument("--stock", required=False, default=None, help="Optional stock CSV: sku,on_hand (or item_code,on_hand).")
    parser.add_argument(
        "--params",
        required=False,
        default=None,
        help=(
            "Optional params CSV: sku,lead_time_days,review_days,moq,pack_size "
            "(optional: series, service_mode)."
        ),
    )

    # Horizon config
    parser.add_argument("--horizon_days", type=int, default=360, help="Forecast horizon in days for B2C (default 360).")
    parser.add_argument("--horizon_weeks", type=int, default=52, help="Forecast horizon in weeks for B2B (default 52).")

    return parser.parse_args()


# ----------------------------
# IO
# ----------------------------
def load_sales_data(filepath):
    if not os.path.exists(filepath):
        print(f"❌ FATAL ERROR: Input file '{filepath}' does not exist.")
        sys.exit(1)

    print(f"📂 Reading data: '{filepath}'")
    try:
        df = pd.read_csv(filepath)
    except Exception as e:
        print(f"❌ ERROR: Unable to read CSV. Details: {e}")
        sys.exit(1)

    required = {"sku", "start_date"}
    if not required.issubset(df.columns):
        print(f"❌ ERROR: CSV must contain at least {required}. Found: {list(df.columns)}")
        sys.exit(1)

    cols = ["sku", "start_date"]
    for c in ["total_qty", "b2b_qty", "b2c_qty"]:
        if c in df.columns:
            cols.append(c)

    df = df[cols].copy()
    df["start_date"] = pd.to_datetime(df["start_date"], errors="coerce")
    df = df.dropna(subset=["start_date"])

    for c in ["total_qty", "b2b_qty", "b2c_qty"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

    return df


def get_target_skus(filter_path):
    if not os.path.exists(filter_path):
        print(f"❌ FATAL ERROR: Filter file '{filter_path}' does not exist.")
        sys.exit(1)

    print(f"📄 Reading filter: '{filter_path}'")
    try:
        df_filter = pd.read_csv(filter_path, header=None)
        skus = df_filter[0].astype(str).str.strip().tolist()
        blacklist = {"sku", "id", "ref", "product", "code"}
        skus = [s for s in skus if s and s.lower() not in blacklist]
        return skus
    except Exception as e:
        print(f"❌ ERROR: Unable to read filter file. Details: {e}")
        sys.exit(1)


def load_stock(filepath):
    """
    Optional stock file: sku,on_hand OR item_code,on_hand.
    Returns dict sku -> on_hand (float).
    """
    if filepath is None:
        return {}

    if not os.path.exists(filepath):
        print(f"❌ ERROR: Stock file '{filepath}' does not exist.")
        sys.exit(1)

    print(f"📦 Reading stock: '{filepath}'")
    try:
        s = pd.read_csv(filepath)
    except Exception as e:
        print(f"❌ ERROR: Unable to read stock CSV. Details: {e}")
        sys.exit(1)

    # Normalize column names
    cols = [c.lower() for c in s.columns]
    s.columns = cols

    sku_col = "sku" if "sku" in s.columns else ("item_code" if "item_code" in s.columns else None)
    if sku_col is None or "on_hand" not in s.columns:
        print("❌ ERROR: Stock CSV must have columns sku/on_hand (or item_code/on_hand).")
        sys.exit(1)

    s["on_hand"] = pd.to_numeric(s["on_hand"], errors="coerce").fillna(0)
    s[sku_col] = s[sku_col].astype(str).str.strip()
    return dict(zip(s[sku_col], s["on_hand"]))


def load_params(filepath):
    """
    Optional params CSV expected columns:
      - sku
      - lead_time_days
      - review_days
      - moq (optional)
      - pack_size (optional)
      - series (optional): B2C or B2B or blank => applies to both
      - service_mode (optional): "mean" or "upper" (default: upper)
    Returns dataframe normalized.
    """
    if filepath is None:
        return pd.DataFrame(columns=["sku", "series", "lead_time_days", "review_days", "moq", "pack_size", "service_mode"])

    if not os.path.exists(filepath):
        print(f"❌ ERROR: Params file '{filepath}' does not exist.")
        sys.exit(1)

    print(f"⚙️ Reading params: '{filepath}'")
    try:
        p = pd.read_csv(filepath)
    except Exception as e:
        print(f"❌ ERROR: Unable to read params CSV. Details: {e}")
        sys.exit(1)

    p.columns = [c.lower() for c in p.columns]
    if "sku" not in p.columns or "lead_time_days" not in p.columns or "review_days" not in p.columns:
        print("❌ ERROR: Params CSV must include at least: sku, lead_time_days, review_days.")
        sys.exit(1)

    if "series" not in p.columns:
        p["series"] = ""
    if "moq" not in p.columns:
        p["moq"] = np.nan
    if "pack_size" not in p.columns:
        p["pack_size"] = np.nan
    if "service_mode" not in p.columns:
        p["service_mode"] = "upper"

    p["sku"] = p["sku"].astype(str).str.strip()
    p["series"] = p["series"].fillna("").astype(str).str.strip().str.upper()
    p["lead_time_days"] = pd.to_numeric(p["lead_time_days"], errors="coerce").fillna(0).astype(int)
    p["review_days"] = pd.to_numeric(p["review_days"], errors="coerce").fillna(0).astype(int)
    p["moq"] = pd.to_numeric(p["moq"], errors="coerce")
    p["pack_size"] = pd.to_numeric(p["pack_size"], errors="coerce")
    p["service_mode"] = p["service_mode"].fillna("upper").astype(str).str.lower()

    return p


# ----------------------------
# Helpers
# ----------------------------
def complete_date_range(df_sku, freq):
    df_sku = df_sku.sort_values("ds")
    start, end = df_sku["ds"].min(), df_sku["ds"].max()
    full = pd.date_range(start, end, freq=freq)
    df_sku = df_sku.set_index("ds").reindex(full).fillna(0).rename_axis("ds").reset_index()
    return df_sku


def classify_b2b_group(y_weekly):
    """
    A/B classification for B2B:
      - A: pilotable
      - B: noisy but continuous
    """
    y = np.asarray(y_weekly, dtype=float)
    if len(y) == 0 or np.sum(y) <= 0:
        return "B"

    zero_share = float(np.mean(y == 0))
    non_zero = int(np.sum(y > 0))
    mu = float(np.mean(y))
    sigma = float(np.std(y, ddof=1)) if len(y) > 1 else 0.0
    cv = float(sigma / mu) if mu > 0 else 999.0

    if non_zero >= 25 and zero_share <= 0.60 and cv <= 1.50:
        return "A"
    return "B"


def clamp(value, lo, hi):
    return float(min(max(value, lo), hi))


def compute_business_bounds_weekly(y_weekly, lead_weeks=8, tail_weeks=13, max_quantile=0.85):
    """
    Bounds for group B domestication:
      - Based on last ~3 months by default (tail_weeks=13)
      - max bound uses quantile on rolling lead_time sums (p85 by default)
    """
    y = pd.Series(y_weekly).astype(float).reset_index(drop=True)

    if len(y) < max(lead_weeks * 2, 12) or y.sum() <= 0:
        level = float(y.mean()) if len(y) else 0.0
        base = level * lead_weeks
        return base * 0.8, base * 1.2

    tail = y.tail(tail_weeks)
    avg_week = float(tail.mean())
    min_bound = avg_week * lead_weeks

    roll = y.rolling(lead_weeks).sum().dropna()
    if len(roll) == 0:
        max_bound = min_bound * 1.5
    else:
        max_bound = float(np.quantile(roll.values, max_quantile))
        max_bound = max(max_bound, min_bound * 1.1)

    return float(min_bound), float(max_bound)


def round_to_pack_and_moq(qty, pack_size=None, moq=None):
    qty = float(max(0, qty))
    if pack_size is not None and not np.isnan(pack_size) and pack_size > 0:
        qty = math.ceil(qty / float(pack_size)) * float(pack_size)
    if moq is not None and not np.isnan(moq) and moq > 0 and qty > 0:
        qty = max(qty, float(moq))
    return int(round(qty))


def get_params_for(pdf, sku, series, defaults):
    """
    defaults: dict keys lead_time_days, review_days, moq, pack_size, service_mode
    """
    if pdf is None or pdf.empty:
        return defaults

    # Prefer exact series match, else generic
    sub = pdf[(pdf["sku"] == sku) & (pdf["series"] == series)]
    if sub.empty:
        sub = pdf[(pdf["sku"] == sku) & (pdf["series"] == "")]
    if sub.empty:
        return defaults

    row = sub.iloc[0]
    out = defaults.copy()
    out["lead_time_days"] = int(row["lead_time_days"]) if int(row["lead_time_days"]) > 0 else defaults["lead_time_days"]
    out["review_days"] = int(row["review_days"]) if int(row["review_days"]) > 0 else defaults["review_days"]
    out["moq"] = row["moq"] if not pd.isna(row["moq"]) else defaults["moq"]
    out["pack_size"] = row["pack_size"] if not pd.isna(row["pack_size"]) else defaults["pack_size"]
    out["service_mode"] = row["service_mode"] if str(row["service_mode"]).strip() else defaults["service_mode"]
    return out


# ----------------------------
# Prophet builders
# ----------------------------
def build_prophet_b2c_daily():
    m = Prophet(
        growth="linear",
        weekly_seasonality=True,
        yearly_seasonality=True,
        daily_seasonality=False,
        seasonality_mode="multiplicative",
        changepoint_prior_scale=0.15,
        seasonality_prior_scale=10,
        holidays_prior_scale=10,
        changepoint_range=0.9,
        interval_width=0.8,
    )
    m.add_country_holidays(country_name="FR")
    m.add_seasonality(name="monthly", period=30.5, fourier_order=5)
    return m


def build_prophet_b2b_weekly():
    m = Prophet(
        growth="linear",
        weekly_seasonality=False,
        yearly_seasonality=True,
        daily_seasonality=False,
        seasonality_mode="multiplicative",
        changepoint_prior_scale=0.30,
        seasonality_prior_scale=5,
        holidays_prior_scale=5,
        changepoint_range=0.9,
        interval_width=0.8,
    )
    m.add_country_holidays(country_name="FR")
    return m


# ----------------------------
# Forecasting
# ----------------------------
def forecast_b2c(df_raw_sku, sku, horizon_days=360):
    if "b2c_qty" not in df_raw_sku.columns:
        return None

    df = df_raw_sku.rename(columns={"start_date": "ds", "b2c_qty": "y"})[["ds", "y"]].copy()
    df["ds"] = pd.to_datetime(df["ds"])
    df["y"] = pd.to_numeric(df["y"], errors="coerce").fillna(0)

    df = complete_date_range(df, freq="D")

    if len(df) < 120 or df["y"].sum() < 20:
        return None

    try:
        model = build_prophet_b2c_daily()
        model.fit(df)
        future = model.make_future_dataframe(periods=horizon_days, freq="D")
        fc = model.predict(future)

        out = fc[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
        out[["yhat", "yhat_lower", "yhat_upper"]] = out[["yhat", "yhat_lower", "yhat_upper"]].clip(lower=0)

        out["sku"] = sku
        out["series"] = "B2C"
        out["group"] = ""
        out["model"] = "PROPHET_B2C_DAILY"
        return out
    except Exception:
        return None


def forecast_b2b(df_raw_sku, sku, horizon_weeks=52, lead_weeks=8):
    if "b2b_qty" not in df_raw_sku.columns:
        return None

    df = df_raw_sku.rename(columns={"start_date": "ds", "b2b_qty": "y"})[["ds", "y"]].copy()
    df["ds"] = pd.to_datetime(df["ds"])
    df["y"] = pd.to_numeric(df["y"], errors="coerce").fillna(0)

    # Weekly first
    df = df.set_index("ds").resample("W-MON").sum().reset_index()
    df = complete_date_range(df, freq="W-MON")

    if len(df) < 26 or df["y"].sum() < 10:
        return None

    group = classify_b2b_group(df["y"].values)

    try:
        model = build_prophet_b2b_weekly()
        model.fit(df)

        future = model.make_future_dataframe(periods=horizon_weeks, freq="W-MON")
        fc = model.predict(future)

        out = fc[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
        out[["yhat", "yhat_lower", "yhat_upper"]] = out[["yhat", "yhat_lower", "yhat_upper"]].clip(lower=0)

        # Domestication for group B: clamp lead-time sum over first lead_weeks
        if group == "B":
            hist_last = df["ds"].max()
            future_only = out[out["ds"] > hist_last].copy()
            lt = future_only.head(lead_weeks)
            if len(lt) > 0:
                mean_lt = float(lt["yhat"].sum())
                min_lt, max_lt = compute_business_bounds_weekly(
                    df["y"].values,
                    lead_weeks=lead_weeks,
                    tail_weeks=13,        # 3 months
                    max_quantile=0.85     # safer upper bound
                )
                clamped = clamp(mean_lt, min_lt, max_lt)

                denom = float(lt["yhat"].sum()) if float(lt["yhat"].sum()) > 0 else 1.0
                factor = clamped / denom

                idx = lt.index
                out.loc[idx, "yhat"] = (out.loc[idx, "yhat"] * factor).clip(lower=0)
                out.loc[idx, "yhat_lower"] = (out.loc[idx, "yhat_lower"] * factor).clip(lower=0)
                out.loc[idx, "yhat_upper"] = (out.loc[idx, "yhat_upper"] * factor).clip(lower=0)

        out["sku"] = sku
        out["series"] = "B2B"
        out["group"] = group
        out["model"] = "PROPHET_B2B_WEEKLY"
        return out
    except Exception:
        return None


# ----------------------------
# Replenishment (from forecast)
# ----------------------------
def compute_reco_from_forecast(forecast_df, stock_map, params_df):
    """
    Builds replenishment recommendations per (sku, series) using forecast + params + stock.
    service_mode:
      - "upper": uses yhat_upper for ROP (more conservative)
      - "mean": uses yhat for ROP
    """
    if forecast_df.empty:
        return pd.DataFrame()

    rows = []
    for (sku, series), g in forecast_df.groupby(["sku", "series"]):
        g = g.sort_values("ds").copy()

        # Defaults (tune here if no params file)
        if series == "B2C":
            defaults = {
                "lead_time_days": 21,   # default B2C lead time
                "review_days": 7,       # weekly review
                "moq": np.nan,
                "pack_size": np.nan,
                "service_mode": "upper",
            }
            freq = "D"
        else:  # B2B
            defaults = {
                "lead_time_days": 56,   # default B2B lead time (~8 weeks)
                "review_days": 14,      # review every 2 weeks
                "moq": np.nan,
                "pack_size": np.nan,
                "service_mode": "upper",
            }
            freq = "W-MON"

        p = get_params_for(params_df, sku, series, defaults)

        lead_time_days = int(p["lead_time_days"])
        review_days = int(p["review_days"])
        service_mode = str(p["service_mode"]).lower().strip() or "upper"

        # Determine horizon slices from forecast:
        # Use future points only (>= today)
        today = pd.to_datetime(datetime.now().strftime("%Y-%m-%d"))
        gf = g[g["ds"] >= today].copy()
        if gf.empty:
            continue

        # Build demand over lead time + review window
        if freq == "D":
            lt_points = lead_time_days
            rv_points = review_days
        else:
            # Weekly series: convert days to weeks (ceil)
            lt_points = max(1, math.ceil(lead_time_days / 7))
            rv_points = max(1, math.ceil(review_days / 7))

        lt = gf.head(lt_points)
        rv = gf.iloc[lt_points: lt_points + rv_points]

        if lt.empty:
            continue

        yhat_sum = float(lt["yhat"].sum())
        yupper_sum = float(lt["yhat_upper"].sum())
        ylower_sum = float(lt["yhat_lower"].sum())
        review_sum = float(rv["yhat"].sum()) if not rv.empty else 0.0

        # Safety / ROP
        if service_mode == "mean":
            rop = yhat_sum
        else:
            rop = yupper_sum  # conservative (uses Prophet uncertainty)

        safety = max(0.0, yupper_sum - yhat_sum)

        on_hand = float(stock_map.get(sku, 0.0))

        # Order qty aims to cover ROP + review window
        raw_need = max(0.0, rop + review_sum - on_hand)
        order_qty = round_to_pack_and_moq(raw_need, pack_size=p["pack_size"], moq=p["moq"])

        rows.append(
            {
                "sku": sku,
                "series": series,
                "group": (g["group"].iloc[0] if "group" in g.columns else ""),
                "model": (g["model"].iloc[0] if "model" in g.columns else ""),
                "lead_time_days": lead_time_days,
                "review_days": review_days,
                "service_mode": service_mode,
                "on_hand": int(round(on_hand)),
                "lead_time_demand_mean": int(round(yhat_sum)),
                "lead_time_demand_lower": int(round(ylower_sum)),
                "lead_time_demand_upper": int(round(yupper_sum)),
                "safety_stock": int(round(safety)),
                "reorder_point": int(round(rop)),
                "review_window_demand": int(round(review_sum)),
                "raw_need": int(round(raw_need)),
                "recommended_order_qty": int(order_qty),
            }
        )

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["series", "recommended_order_qty"], ascending=[True, False])
    return out


# ----------------------------
# Main
# ----------------------------
def run():
    args = parse_arguments()

    df = load_sales_data(args.input)
    target_skus = get_target_skus(args.filter)

    print("🔍 Filtering data...")
    count_before = df["sku"].nunique()
    df = df[df["sku"].isin(target_skus)]
    count_after = df["sku"].nunique()
    print(f"   - SKUs in sales file: {count_before}")
    print(f"   - SKUs requested: {len(target_skus)}")
    print(f"   - SKUs found & kept: {count_after}")

    if df.empty:
        print("⛔ STOP: None of the requested SKUs were found in the sales file.")
        return

    stock_map = load_stock(args.stock)
    params_df = load_params(args.params)

    has_b2c = "b2c_qty" in df.columns
    has_b2b = "b2b_qty" in df.columns
    has_total = "total_qty" in df.columns

    if not (has_b2c or has_b2b or has_total):
        print("❌ ERROR: No qty columns found. Need total_qty and/or b2c_qty/b2b_qty.")
        return

    all_fc = []
    unique_skus = df["sku"].unique()
    print(f"🚀 Running Prophet for {len(unique_skus)} SKUs...")

    for sku in unique_skus:
        df_sku = df[df["sku"] == sku].copy()

        # B2C
        if has_b2c and float(df_sku["b2c_qty"].sum()) > 0:
            fc = forecast_b2c(df_sku, sku, horizon_days=args.horizon_days)
            if fc is not None:
                all_fc.append(fc)

        # B2B
        if has_b2b and float(df_sku["b2b_qty"].sum()) > 0:
            fc = forecast_b2b(df_sku, sku, horizon_weeks=args.horizon_weeks, lead_weeks=8)
            if fc is not None:
                all_fc.append(fc)

        # If you only have total_qty (no b2c/b2b), we do a weekly total vision only
        if (not has_b2c and not has_b2b) and has_total and float(df_sku["total_qty"].sum()) > 0:
            dft = df_sku.rename(columns={"start_date": "ds", "total_qty": "y"})[["ds", "y"]].copy()
            dft["ds"] = pd.to_datetime(dft["ds"])
            dft["y"] = pd.to_numeric(dft["y"], errors="coerce").fillna(0)
            dft = dft.set_index("ds").resample("W-MON").sum().reset_index()
            dft = complete_date_range(dft, freq="W-MON")
            if len(dft) >= 26 and dft["y"].sum() >= 10:
                try:
                    m = build_prophet_b2b_weekly()
                    m.fit(dft)
                    future = m.make_future_dataframe(periods=args.horizon_weeks, freq="W-MON")
                    fc = m.predict(future)
                    out = fc[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
                    out[["yhat", "yhat_lower", "yhat_upper"]] = out[["yhat", "yhat_lower", "yhat_upper"]].clip(lower=0)
                    out["sku"] = sku
                    out["series"] = "TOTAL"
                    out["group"] = ""
                    out["model"] = "PROPHET_TOTAL_WEEKLY"
                    all_fc.append(out)
                except Exception:
                    pass

    if not all_fc:
        print("❌ No forecasts generated (insufficient data or errors).")
        return

    fc_df = pd.concat(all_fc, ignore_index=True)
    fc_df = fc_df.rename(columns={"ds": "Date", "yhat": "Forecast_Qty", "yhat_lower": "Min_Pessimistic", "yhat_upper": "Max_Optimistic"})
    fc_df["Date"] = pd.to_datetime(fc_df["Date"])

    # Round to ints
    for col in ["Forecast_Qty", "Min_Pessimistic", "Max_Optimistic"]:
        fc_df[col] = fc_df[col].round().astype(int)

    fc_df = fc_df.sort_values(["sku", "series", "Date"])

    # Build replenishment recommendations from the *raw* forecast (needs ds,yhat etc)
    # Reconstruct raw format for reco (keep ds + yhat fields)
    raw_fc = pd.concat(all_fc, ignore_index=True)
    raw_fc = raw_fc.rename(columns={"ds": "ds"})
    reco_df = compute_reco_from_forecast(raw_fc, stock_map, params_df)

    # Output paths
    out_forecast = args.output
    if not out_forecast.lower().endswith(".csv"):
        out_forecast = out_forecast + ".csv"
    out_reco = out_forecast[:-4] + "_reco.csv"

    try:
        fc_df.to_csv(out_forecast, index=False)
        print(f"💾 Forecast saved: {out_forecast}")
    except Exception as e:
        print(f"❌ ERROR writing forecast file: {e}")

    try:
        reco_df.to_csv(out_reco, index=False)
        print(f"💾 Reco saved: {out_reco}")
    except Exception as e:
        print(f"❌ ERROR writing reco file: {e}")


if __name__ == "__main__":
    run()