"""
forecast_tracker.py  —  SupplyMind AI v3
Rolling Forecast Loop:
  - Saves predictions after each agent run
  - Accepts manually logged actual sales
  - Compares predicted vs actual + explains gap
  - Appends real row to sales CSV (all 11 features) so next run is smarter
  - Tracks accuracy statistics over time
"""

import os, json
import pandas as pd
import numpy as np
from datetime import date, timedelta, datetime

BASE    = os.path.dirname(os.path.abspath(__file__))
DATA    = os.path.join(BASE, "data")
TRACKER = os.path.join(DATA, "forecast_tracker.json")
def _derive_start() -> date:
    """Return the date of week 1 from the first available sales CSV."""
    for product in ["rice", "wheat_flour", "milk", "butter", "ice_cream", "cooking_oil", "sugar"]:
        p = os.path.join(DATA, f"sales_{product}.csv")
        try:
            df = pd.read_csv(p, nrows=1)
            if "date" in df.columns:
                return datetime.strptime(str(df["date"].iloc[0]), "%Y-%m-%d").date()
        except Exception:
            pass
    return date(2022, 4, 18)   # fallback only if no CSV exists yet

START = _derive_start()


def week_date(n: int) -> str:
    return (START + timedelta(weeks=n - 1)).strftime("%d %b %Y")


def sales_path(product: str) -> str:
    return os.path.join(DATA, f"sales_{product.replace(' ','_').lower()}.csv")


def load() -> list:
    try:
        return json.load(open(TRACKER)) if os.path.exists(TRACKER) else []
    except Exception:
        return []


def save(data: list):
    json.dump(data, open(TRACKER, "w"), indent=2)


def next_week(product: str) -> int:
    try:
        return len(pd.read_csv(sales_path(product))) + 1
    except Exception:
        return 201


def product_entries(product: str) -> list:
    return [e for e in load() if e.get("product") == product]


def save_prediction(product: str, week_num: int, result: dict):
    """Save a prediction from an agent run result dict."""
    tracker = [e for e in load()
               if not (e["product"] == product and e["week"] == week_num)]
    tracker.append({
        "product":           product,
        "week":              week_num,
        "date":              week_date(week_num),
        "predicted_demand":  result.get("demand", {}).get("demand", 0),
        "predicted_reorder": result.get("inventory", {}).get("reorder_qty", 0),
        "reorder_action":    result.get("inventory", {}).get("action", ""),
        "eoq_qty":           result.get("inventory", {}).get("eoq_qty", 0),
        "supplier":          result.get("supplier", {}).get("supplier", ""),
        "demand_confidence": result.get("demand", {}).get("confidence", 0),
        "risk_score":        result.get("demand", {}).get("risk_score", 0),
        "bullwhip_detected": result.get("bullwhip_detected", False),
        "consensus_rounds":  result.get("consensus_rounds", 0),
        "actual_sales":      None,
        "actual_price":      None,
        "actual_holiday_days": None,
        "actual_promotion":  None,
        "actual_temperature":None,
        "actual_fuel_price": None,
        "gap_pct":           None,
        "analysis":          None,
        "logged_at":         None,
        "saved_at":          datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })
    save(tracker)


def log_actual(product: str, week_num: int,
               actual_sales: int, actual_price: float,
               actual_holiday_days: int, actual_promotion: int,
               actual_temperature: float, actual_fuel_price: float) -> dict:
    """
    Log what actually happened.
    Appends a full 11-feature row to the product CSV.
    Returns {gap_pct, analysis, predicted}.
    """
    tracker = load()
    entry   = next((e for e in tracker
                    if e["product"] == product and e["week"] == week_num), None)
    predicted = entry["predicted_demand"] if entry else actual_sales
    gap_pct   = round((actual_sales - predicted) / max(predicted, 1) * 100, 1)
    analysis  = _analyse_gap(predicted, actual_sales, gap_pct,
                              actual_holiday_days, actual_promotion,
                              actual_temperature, actual_price, product)

    # Update tracker entry
    for e in tracker:
        if e["product"] == product and e["week"] == week_num:
            e.update({
                "actual_sales":        actual_sales,
                "actual_price":        actual_price,
                "actual_holiday_days": actual_holiday_days,
                "actual_promotion":    actual_promotion,
                "actual_temperature":  actual_temperature,
                "actual_fuel_price":   actual_fuel_price,
                "gap_pct":             gap_pct,
                "analysis":            analysis,
                "logged_at":           datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            })
    save(tracker)

    # Append full 11-feature row to CSV so next GBM run uses real data
    _append_to_csv(product, week_num, actual_sales, actual_price,
                   actual_holiday_days, actual_promotion,
                   actual_temperature, actual_fuel_price)

    return {"gap_pct": gap_pct, "analysis": analysis, "predicted": predicted}


def _append_to_csv(product, week_num, sales, price, holiday_days,
                   promotion, temperature, fuel_price):
    path = sales_path(product)
    df   = pd.read_csv(path)

    prev_sales  = int(df["sales"].iloc[-1]) if len(df) > 0 else sales
    roll4       = round(float(df["sales"].tail(4).mean()), 1) if len(df) >= 4 else float(sales)
    roll12      = round(float(df["sales"].tail(12).mean()), 1) if len(df) >= 12 else float(sales)
    woy         = ((week_num - 1) % 52) + 1
    phol        = 1 if promotion and holiday_days > 0 else 0

    new_row = {
        "week":             week_num,
        "date":             week_date(week_num),
        "week_of_year":     woy,
        "price":            round(price, 2),
        "holiday_days":     holiday_days,
        "promotion":        promotion,
        "promo_x_holiday":  phol,
        "temperature":      round(temperature, 1),
        "fuel_price":       round(fuel_price, 2),
        "prev_week_sales":  prev_sales,
        "rolling_avg_4wk":  roll4,
        "rolling_avg_12wk": roll12,
        "sales":            sales,
    }
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    df.to_csv(path, index=False)


def _analyse_gap(predicted, actual, gap_pct, holiday_days,
                 promotion, temperature, price, product) -> str:
    abs_gap   = abs(gap_pct)
    direction = "over-predicted" if gap_pct < 0 else "under-predicted"

    if abs_gap < 5:
        return f"✅ Excellent accuracy — only {abs_gap:.1f}% off. Model is well-calibrated."

    reasons = []
    if holiday_days >= 3 and gap_pct > 10:
        reasons.append(f"Major festival ({holiday_days} holiday days) drove a bigger spike than expected")
    elif holiday_days == 0 and gap_pct < -10:
        reasons.append("No holidays — model may have expected a festival boost that didn't occur")

    if promotion and gap_pct > 8:
        reasons.append("Promotion drove stronger demand than the historical lift suggested")
    elif not promotion and gap_pct < -8:
        reasons.append("No promotion — model may have expected promo uplift that was absent")

    if product == "Ice Cream":
        if temperature > 38 and gap_pct > 10:
            reasons.append(f"Extreme heat ({temperature}°C) caused a surge beyond model range")
        elif temperature < 24 and gap_pct < -10:
            reasons.append(f"Cool weather ({temperature}°C) suppressed demand more than expected")

    if not reasons:
        if abs_gap > 20:
            reasons.append("Large unexplained variance — possible external event (local disruption, competitor)")
        else:
            reasons.append("Normal forecasting variance — within acceptable range")

    icon = "⚠️" if abs_gap > 15 else "🟡"
    return f"{icon} Model {direction} by {abs_gap:.1f}%. {'; '.join(reasons)}."


def accuracy_summary(product: str) -> dict:
    entries = [e for e in load()
               if e["product"] == product and e.get("actual_sales") is not None]
    if not entries:
        return {}
    gaps = [abs(e["gap_pct"]) for e in entries]
    return {
        "total_logged":  len(entries),
        "avg_abs_error": round(float(np.mean(gaps)), 1),
        "best_week":     min(entries, key=lambda e: abs(e["gap_pct"])),
        "worst_week":    max(entries, key=lambda e: abs(e["gap_pct"])),
        "within_5pct":   sum(1 for g in gaps if g <= 5),
        "within_10pct":  sum(1 for g in gaps if g <= 10),
        "entries":       entries,
    }
