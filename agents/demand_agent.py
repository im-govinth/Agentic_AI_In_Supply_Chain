"""
demand_agent.py  —  SupplyMind AI v3
GradientBoostingRegressor on 11 real features + risk scoring.
Partial observability: reads ONLY its sales CSV.
"""

import os
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from agents.base_agent import BaseAgent
from llm import llm_client as llm
from llm import memory as mem

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")

FEATURES = [
    "week", "week_of_year", "price",
    "holiday_days", "promotion", "promo_x_holiday",
    "temperature", "fuel_price",
    "prev_week_sales", "rolling_avg_4wk", "rolling_avg_12wk",
]

SYSTEM = """You are DemandAgent in an autonomous supply chain AI.
You received a GradientBoosting ML baseline trained on 11 real features and a risk score.

Respond ONLY with this JSON:
{
  "predicted_demand": <int>,
  "confidence": <float 0-1>,
  "action_type": "PREDICT_NORMAL" | "PREDICT_WITH_CAUTION" | "ALERT_LOW_CONFIDENCE",
  "risk_score": <float 0-1>,
  "adjustment_applied": "<what you changed from ML baseline and why>",
  "reasoning": "<2-3 specific sentences>",
  "flags": ["ANOMALY","HIGH_RISK","PROMOTION_BOOST","HOLIDAY_BOOST","TREND_CONCERN"],
  "challenge_message": "<challenge to another agent or null>"
}

Rules:
- holiday_days 0=normal 1=minor 2=moderate 3=major 4=peak(Diwali) 5=biggest
- risk_score > 0.6 → reduce confidence, be conservative
- anomaly_detected AND high volatility → distrust baseline
- If memory shows stable demand → flag CONSISTENT_WITH_MEMORY"""


class DemandAgent(BaseAgent):

    def __init__(self, product: str = "Rice"):
        super().__init__("DemandAgent")
        self.goal    = "Forecast demand accurately and score risk"
        self.product = product
        self.model   = None

    def perceive(self, **kwargs) -> dict:
        fname = f"sales_{self.product.replace(' ', '_').lower()}.csv"
        path  = os.path.join(DATA, fname)
        if not os.path.exists(path):
            path = os.path.join(DATA, "sales_rice.csv")
        df = pd.read_csv(path)

        # Ensure holiday_days exists
        if "holiday_days" not in df.columns and "holiday" in df.columns:
            df["holiday_days"] = df["holiday"]
        elif "holiday_days" not in df.columns:
            df["holiday_days"] = 0

        recent      = df["sales"].tail(10)
        avg         = float(df["sales"].mean())
        recent_avg  = float(recent.mean())
        std         = float(df["sales"].std())
        trend       = float(recent_avg - float(df["sales"].head(10).mean()))
        anomaly     = bool(abs(recent_avg - avg) > 1.5 * std)
        avg_hd      = float(df["holiday_days"].tail(5).mean())
        has_promo   = int(df["promotion"].tail(5).sum() > 0)

        # Actual lift values from data
        p_rows = df[df["promotion"] == 1]["sales"]
        n_rows = df[df["promotion"] == 0]["sales"]
        promo_lift = round(
            (p_rows.mean() - n_rows.mean()) / max(n_rows.mean(), 1) * 100, 1
        ) if len(p_rows) > 2 and len(n_rows) > 2 else 0.0

        h_rows  = df[df["holiday_days"] > 0]["sales"]
        nh_rows = df[df["holiday_days"] == 0]["sales"]
        hol_lift = round(
            (h_rows.mean() - nh_rows.mean()) / max(nh_rows.mean(), 1) * 100, 1
        ) if len(h_rows) > 2 and len(nh_rows) > 2 else 0.0

        ml_pred = self._train_predict(df)

        # Risk scoring
        demand_risk = min(1.0, (std / max(avg, 1)) * (1.5 if anomaly else 1.0))
        trend_risk  = min(1.0, abs(trend) / max(avg * 0.2, 1))
        hol_risk    = min(1.0, avg_hd / 5.0 * 0.5)
        risk_score  = round(demand_risk * 0.5 + trend_risk * 0.3 + hol_risk * 0.2, 3)

        self.current_state = {
            "product":            self.product,
            "total_weeks":        len(df),
            "avg_sales":          round(avg, 1),
            "recent_avg":         round(recent_avg, 1),
            "trend":              round(trend, 1),
            "volatility":         round(std, 1),
            "avg_holiday_days":   round(avg_hd, 2),
            "has_promotion":      has_promo,
            "anomaly_detected":   anomaly,
            "ml_baseline":        ml_pred,
            "promo_lift_pct":     promo_lift,
            "holiday_lift_pct":   hol_lift,
            "risk_score":         risk_score,
        }
        return self.current_state

    def _train_predict(self, df: pd.DataFrame) -> int:
        avail = [c for c in FEATURES if c in df.columns]
        if len(avail) < 3:
            return self._linear(df)
        try:
            clean = df.dropna(subset=avail + ["sales"])
            X, y  = clean[avail].values, clean["sales"].values
            model = GradientBoostingRegressor(
                n_estimators=200, learning_rate=0.05,
                max_depth=4, random_state=42)
            model.fit(X, y)
            self.model = model

            last = df[avail].iloc[-1].copy().to_dict()
            last["week"]             = int(last.get("week", len(df))) + 1
            last["week_of_year"]     = ((int(last.get("week", len(df))) - 1) % 52) + 1
            last["prev_week_sales"]  = float(df["sales"].iloc[-1])
            last["rolling_avg_4wk"]  = float(df["sales"].tail(4).mean())
            last["rolling_avg_12wk"] = float(df["sales"].tail(12).mean())
            X_pred = np.array([[last[c] for c in avail]])
            return max(0, int(model.predict(X_pred)[0]))
        except Exception as e:
            print(f"  ⚠️  GBM failed ({e}) — linear fallback")
            return self._linear(df)

    def _linear(self, df: pd.DataFrame) -> int:
        """Simple rolling-average fallback when GBM cannot run."""
        if len(df) >= 4:
            return max(0, int(df["sales"].tail(4).mean()))
        return max(0, int(df["sales"].mean()))

    def deliberate(self) -> dict:
        if llm.is_available():
            return self._llm_deliberate()
        return self._rule_deliberate()

    def _llm_deliberate(self) -> dict:
        print(f"  🧠 [{self.name}] GBM + LLM reasoning...")
        past    = mem.query_for_agent(self.name, self.current_state, 3)
        mem_txt = mem.format_for_llm(past)
        raw     = llm.deliberate(self.name, SYSTEM, self.current_state, mem_txt)
        result  = llm.parse_json(raw, self._rule_deliberate())
        result["predicted_demand"] = max(0, int(result.get("predicted_demand",
                                                            self.current_state["ml_baseline"])))
        result["confidence"]       = float(np.clip(result.get("confidence", 0.7), 0.1, 1.0))
        result["risk_score"]       = float(np.clip(result.get("risk_score",
                                                               self.current_state["risk_score"]), 0, 1))
        result["anomaly"]          = self.current_state["anomaly_detected"]
        result["trend"]            = self.current_state["trend"]
        self.confidence            = result["confidence"]
        print(f"  💬 {str(result.get('reasoning',''))[:120]}...")
        return result

    def _rule_deliberate(self) -> dict:
        s    = self.current_state
        pred = s["ml_baseline"]
        conf = 0.85
        adj  = []

        if s["anomaly_detected"]:
            pred = int(pred * 0.85); conf -= 0.20; adj.append("anomaly -15%")
        if s["has_promotion"] and s["promo_lift_pct"]:
            pred = int(pred * (1 + s["promo_lift_pct"] / 100)); adj.append(f"promo +{s['promo_lift_pct']}%")
        if s["avg_holiday_days"] > 0 and s["holiday_lift_pct"]:
            pred = int(pred * (1 + s["holiday_lift_pct"] / 100)); adj.append(f"hol +{s['holiday_lift_pct']}%")
        if s["risk_score"] > 0.6:
            pred = int(pred * 0.95); conf -= 0.10; adj.append("high risk -5%")

        conf   = round(float(np.clip(conf, 0.3, 1.0)), 2)
        action = ("ALERT_LOW_CONFIDENCE"   if conf < 0.5
                  else "PREDICT_WITH_CAUTION" if s["anomaly_detected"] or s["risk_score"] > 0.6
                  else "PREDICT_NORMAL")
        return {
            "predicted_demand":  pred,
            "confidence":        conf,
            "action_type":       action,
            "risk_score":        s["risk_score"],
            "adjustment_applied":"; ".join(adj) or "none",
            "reasoning":         f"GBM={s['ml_baseline']} adj=[{', '.join(adj)}] risk={s['risk_score']}",
            "flags":             ["ANOMALY"] if s["anomaly_detected"] else [],
            "anomaly":           s["anomaly_detected"],
            "trend":             s["trend"],
            "challenge_message": None,
        }

    def act(self, decision: dict) -> dict:
        icons = {"PREDICT_NORMAL": "✅", "PREDICT_WITH_CAUTION": "⚠️",
                 "ALERT_LOW_CONFIDENCE": "🚨"}
        print(f"  {icons.get(decision['action_type'],'❓')} demand={decision['predicted_demand']} "
              f"conf={decision['confidence']} risk={decision.get('risk_score','?')}")
        return {
            "agent":            self.name,
            "demand":           decision["predicted_demand"],
            "confidence":       decision["confidence"],
            "action_type":      decision["action_type"],
            "risk_score":       decision.get("risk_score", 0),
            "anomaly":          decision.get("anomaly", False),
            "trend":            decision.get("trend", 0),
            "reasoning":        decision.get("reasoning", ""),
            "flags":            decision.get("flags", []),
            "adjustment":       decision.get("adjustment_applied", ""),
            "challenge_message":decision.get("challenge_message"),
            "ml_baseline":      self.current_state.get("ml_baseline", 0),
        }
