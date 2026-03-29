"""
generate_data.py  —  SupplyMind AI v3
Run:  python data/generate_data.py          (backs up learned data first)
      python data/generate_data.py --fresh  (wipes everything)
"""

import os, sys, json, shutil
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)
RNG        = np.random.default_rng(42)
WEEKS      = 200
START      = datetime(2022, 4, 18)
HERE       = os.path.dirname(os.path.abspath(__file__))
FRESH      = "--fresh" in sys.argv

# ── Backup protection ─────────────────────────────────────────────────────────
PROTECTED = ["suppliers.csv", "performance.csv", "inventory.csv",
             "memory.json", "forecast_tracker.json", "inventory_log.json"]

def backup(fname):
    path = os.path.join(HERE, fname)
    if os.path.exists(path):
        stamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
        shutil.copy2(path, os.path.join(HERE, f"{fname}.bak_{stamp}"))
        print(f"  📦 Backed up: {fname}")

if FRESH:
    print("⚠️  --fresh: overwriting all data")
else:
    print("🔒 Backup mode: protecting learned data")
    for f in PROTECTED:
        backup(f)

os.chdir(HERE)

# ── Product config: (base_price, low, high, price_vol, base_sales, unit) ──────
PRODUCTS = {
    "Rice":        (280, 250, 340, 1.5, 420, "5kg bag"),
    "Wheat Flour": (220, 195, 270, 1.2, 380, "5kg bag"),
    "Milk":        (58,   52,  72, 0.3, 650, "1 litre"),
    "Butter":      (260, 235, 300, 1.0, 180, "500g"),
    "Ice Cream":   (180, 155, 230, 1.5, 220, "1 litre"),
    "Cooking Oil": (140, 118, 168, 0.8, 310, "1 litre"),
    "Sugar":       (45,   38,  58, 0.2, 500, "1 kg"),
}

SUPPLIERS = {
    "Supplier A": (1.20, 3,  0.97, 0.96),  # cost_mult, delivery_days, reliability, quality
    "Supplier B": (1.00, 5,  0.88, 0.90),
    "Supplier C": (0.78, 8,  0.72, 0.76),
    "Supplier D": (0.62, 11, 0.55, 0.60),
}

# Indian festival calendar: week_of_year → holiday_days (0-5)
FESTIVALS = {
    3:2, 4:1, 8:1, 13:2, 15:1, 16:1, 20:3,
    27:1, 36:1, 40:1, 42:3, 44:1, 45:4, 46:1, 52:2,
}

# ── Shared time-series ────────────────────────────────────────────────────────
def make_temperature():
    out = []
    for w in range(WEEKS):
        m = (w % 52) / 52 * 12
        if m < 2 or m >= 11:   base = 26
        elif m < 5:             base = 30 + (m - 2) * 4
        elif m < 6:             base = 40
        elif m < 10:            base = 33
        else:                   base = 29
        out.append(np.clip(base + np.random.normal(0, 1.5), 18, 44))
    return np.round(out, 1)

def make_fuel():
    p, out = 90.0, []
    for _ in range(WEEKS):
        d  = np.random.normal(0, 0.3)
        if np.random.random() < 0.05:
            d += np.random.choice([-3, -2, 2, 3, 4])
        d += (90.0 - p) * 0.06
        p  = float(np.clip(p + d, 78, 108))
        out.append(round(p, 2))
    return out

def make_holiday_days():
    out = []
    for w in range(WEEKS):
        woy     = (w % 52) + 1
        sunday  = 1 if (w % 7 == 0) else 0
        fest    = FESTIVALS.get(woy, 0)
        out.append(int(min(5, fest + (sunday if fest == 0 else 0))))
    return out

def make_price(base, low, high, vol):
    p, out = float(base), []
    for _ in range(WEEKS):
        d  = np.random.normal(0, vol)
        d += (base - p) * 0.08
        p  = float(np.clip(p + d, low, high))
        out.append(round(p, 2))
    return out

def rolling(series, w):
    return [round(float(np.mean(series[max(0,i-w):i+1])), 1) for i in range(len(series))]

TEMPS    = make_temperature()
FUEL     = make_fuel()
HOLIDAYS = make_holiday_days()
DATES    = [(START + timedelta(weeks=w)).strftime("%d %b %Y") for w in range(WEEKS)]

# ── Sales CSVs ────────────────────────────────────────────────────────────────
print("\n📊 Generating sales CSVs...")
for name, (bp, lo, hi, vol, bs, unit) in PRODUCTS.items():
    prices = make_price(bp, lo, hi, vol)
    promos = [1 if p < bp * 0.92 else 0 for p in prices]
    sales  = []

    for w in range(WEEKS):
        s  = float(bs)
        t  = TEMPS[w]
        hd = HOLIDAYS[w]

        # Temperature effects
        if name == "Ice Cream":
            s *= 1.45 if t > 38 else (1.25 if t > 34 else (0.70 if t < 24 else 1.0))
        elif name == "Milk":
            s *= 0.92 if t > 36 else 1.0
        elif name == "Butter":
            s *= 1.15 if t < 24 else (0.85 if t > 36 else 1.0)
        elif name == "Cooking Oil":
            s *= 1.08 if t > 36 else 1.0
        elif name in ("Rice", "Wheat Flour"):
            if 24 <= (w % 52) + 1 <= 36:
                s *= 1.12

        # Holiday effect (0-5 scale)
        if hd > 0:
            if name in ("Rice", "Wheat Flour", "Cooking Oil", "Sugar"):
                s *= 1.0 + hd * 0.08
            elif name == "Butter":
                s *= 1.0 + hd * 0.12
            elif name == "Ice Cream":
                s *= 1.0 + hd * 0.09
            elif name == "Milk":
                s *= 1.0 + hd * 0.06
            s = min(s, bs * 1.5)

        if promos[w]:
            s *= 1.15
        s *= (1 / (prices[w] / bp)) ** 0.4
        if FUEL[w] > 100:
            s *= 0.97
        s += np.random.normal(0, bs * 0.08)
        sales.append(max(10, int(s)))

    prev  = [sales[0]] + sales[:-1]
    r4    = rolling(sales, 4)
    r12   = rolling(sales, 12)
    phol  = [1 if promos[w] and HOLIDAYS[w] > 0 else 0 for w in range(WEEKS)]
    woy   = [(w % 52) + 1 for w in range(WEEKS)]

    df = pd.DataFrame({
        "week":             range(1, WEEKS + 1),
        "date":             DATES,
        "week_of_year":     woy,
        "price":            prices,
        "holiday_days":     HOLIDAYS,
        "promotion":        promos,
        "promo_x_holiday":  phol,
        "temperature":      [round(float(x), 1) for x in TEMPS],
        "fuel_price":       FUEL,
        "prev_week_sales":  prev,
        "rolling_avg_4wk":  r4,
        "rolling_avg_12wk": r12,
        "sales":            sales,
    })
    fname = f"sales_{name.replace(' ','_').lower()}.csv"
    df.to_csv(fname, index=False)
    print(f"  ✅ {fname}")

# ── inventory.csv ─────────────────────────────────────────────────────────────
print("\n📦 Generating inventory.csv...")
pd.DataFrame({
    "product":         list(PRODUCTS.keys()),
    "unit":            [v[5] for v in PRODUCTS.values()],
    "base_price_inr":  [v[0] for v in PRODUCTS.values()],
    "current_stock":   [850, 620, 1400, 280, 180, 520, 900],
    "reorder_level":   [300, 200,  500,  80,  60, 150, 300],
    "holding_cost":    [2.80, 2.20, 0.58, 2.60, 1.80, 1.40, 0.45],
    "lead_time":       [5, 4, 2, 4, 3, 5, 3],
    "past_delay":      [1, 0, 1, 2, 0, 1, 0],
    "pending_reorder": [0, 0, 0, 0, 0, 0, 0],
    "stockout_count":  [0, 0, 0, 0, 0, 0, 0],
}).to_csv("inventory.csv", index=False)
print("  ✅ inventory.csv")

# ── suppliers.csv ─────────────────────────────────────────────────────────────
print("\n🏭 Generating suppliers.csv...")
BASE_COST = 12000
tiers     = ["Premium", "Balanced", "Budget", "Risky"]
rows      = []
for i, (name, (mult, deliv, rel, qual)) in enumerate(SUPPLIERS.items()):
    rows.append({
        "supplier":              name,
        "tier":                  tiers[i],
        "cost_per_100":          int(BASE_COST * mult),
        "delivery_time":         deliv,
        "past_delays":           max(0, int((1 - rel) * 8)),
        "quality_score":         qual,
        "reliability":           rel,
        "consecutive_failures":  0,
        "total_orders":          0,
        "successful_orders":     0,
    })
pd.DataFrame(rows).to_csv("suppliers.csv", index=False)
print("  ✅ suppliers.csv")

# ── performance.csv  (20 records per supplier) ───────────────────────────────
print("\n📋 Generating performance.csv...")
SEASONS = ["winter", "spring", "summer", "monsoon"]
perf    = []
for sup, (mult, deliv, rel, qual) in SUPPLIERS.items():
    for j in range(20):
        season_idx = j % 4
        # Monsoon degrades unreliable suppliers
        eff_rel = rel * (0.85 if season_idx == 3 and rel < 0.75 else 1.0)
        delay   = 0 if np.random.random() < eff_rel else int(np.random.exponential(2 / max(eff_rel, 0.1)))
        delay   = min(delay, 10)
        qissue  = int(np.random.random() > qual)
        osize   = int(np.random.choice([100, 200, 300, 400, 500]))
        perf.append({
            "supplier":             sup,
            "order_size":           osize,
            "season":               SEASONS[season_idx],
            "delivery_delay_days":  delay,
            "quality_issue":        qissue,
            "actual_delivery_time": deliv + delay,
            "return_rate_pct":      round((1 - qual) * 15 + np.random.uniform(0, 2), 1),
            "order_fill_rate":      round(eff_rel * 100 - np.random.uniform(0, 5), 1),
            "on_time":              int(delay == 0),
        })
perf_df = pd.DataFrame(perf)
perf_df.to_csv("performance.csv", index=False)
print(f"  ✅ performance.csv ({len(perf_df)} records, {len(perf_df)//4} per supplier)")

# ── inventory_training.csv  (real labels, not formula) ───────────────────────
print("\n🤖 Generating inventory_training.csv...")
N = 1200
pred_demand   = RNG.integers(50, 900, N)
current_stock = RNG.integers(10, 1500, N)
past_delay    = RNG.integers(0, 6, N)
holding_cost  = RNG.uniform(0.3, 5.0, N).round(2)
lead_time     = RNG.integers(1, 10, N)
dem_conf      = RNG.uniform(0.3, 1.0, N).round(2)
dem_trend     = RNG.uniform(-80, 80, N).round(1)
hol_next      = RNG.integers(0, 5, N)
stockout_occ  = RNG.integers(0, 2, N)
days_rem      = np.clip(current_stock / np.maximum(pred_demand / 7, 0.1), 0, 60).round(1)

# EOQ-based realistic label
eoq       = np.sqrt(2 * pred_demand * 500 / np.maximum(holding_cost, 0.1))
safety    = lead_time * (pred_demand / 7) * (1 + (1 - dem_conf))
t_adj     = np.where(dem_trend > 20, 1.15, np.where(dem_trend < -20, 0.90, 1.0))
h_adj     = 1.0 + hol_next * 0.06
s_adj     = np.where(stockout_occ == 1, 1.2, 1.0)
c_adj     = np.where(dem_conf < 0.5, 0.75, 1.0)
reorder_q = ((eoq * 0.5 + safety * 0.5) * t_adj * h_adj * s_adj * c_adj
             - current_stock * 0.15).clip(0).astype(int)
reorder_q = np.where(days_rem > lead_time * 2, 0, reorder_q)

pd.DataFrame({
    "predicted_demand":     pred_demand,
    "current_stock":        current_stock,
    "past_delay":           past_delay,
    "holding_cost":         holding_cost,
    "lead_time":            lead_time,
    "days_stock_remaining": days_rem,
    "demand_confidence":    dem_conf,
    "demand_trend":         dem_trend,
    "holiday_days_next":    hol_next,
    "stockout_occurred":    stockout_occ,
    "reorder_qty":          reorder_q,
}).to_csv("inventory_training.csv", index=False)
print(f"  ✅ inventory_training.csv (1200 rows)")

# ── supplier_training.csv  (real probability labels) ─────────────────────────
print("\n🤖 Generating supplier_training.csv...")
cost        = RNG.integers(7000, 20000, N)
deliv_t     = RNG.integers(2, 12, N)
p_delays    = RNG.integers(0, 8, N)
qual_s      = RNG.uniform(0.5, 1.0, N).round(2)
reliab      = RNG.uniform(0.5, 1.0, N).round(2)
ord_size    = RNG.integers(50, 600, N)
urgency     = RNG.integers(0, 2, N)
consec_fail = RNG.integers(0, 5, N)

prob = np.clip(
    reliab * 0.35
    + (1 - p_delays / 8) * 0.25
    + qual_s * 0.15
    + (1 - deliv_t / 12) * 0.10
    + (1 - ord_size / 600) * 0.10
    + (1 - urgency * 0.3) * 0.05
    - (consec_fail / 5) * 0.20,
    0.05, 0.98
)
on_time = RNG.binomial(1, prob).astype(int)

pd.DataFrame({
    "cost_per_100":         cost,
    "delivery_time":        deliv_t,
    "past_delays":          p_delays,
    "quality_score":        qual_s,
    "reliability":          reliab,
    "order_size":           ord_size,
    "urgency_flag":         urgency,
    "consecutive_failures": consec_fail,
    "on_time_delivery":     on_time,
}).to_csv("supplier_training.csv", index=False)
print(f"  ✅ supplier_training.csv (1200 rows)")

# ── JSON state files ─────────────────────────────────────────────────────────
for fname, default in [("memory.json", []), ("forecast_tracker.json", []), ("inventory_log.json", [])]:
    if not os.path.exists(os.path.join(HERE, fname)) or FRESH:
        json.dump(default, open(os.path.join(HERE, fname), "w"))
        print(f"  ✅ {fname} initialised")

print(f"""
{'='*52}
✅  V3 DATA GENERATION COMPLETE
{'='*52}
  7 sales CSVs  × {WEEKS} weeks × 11 features
  inventory.csv — dynamic stock tracking
  suppliers.csv — 4 suppliers with tracking
  performance.csv — 80 records (20 per supplier)
  inventory_training.csv — 1200 rows, EOQ labels
  supplier_training.csv  — 1200 rows, prob labels
{'='*52}
""")
