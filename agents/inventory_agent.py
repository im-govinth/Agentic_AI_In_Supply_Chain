"""
inventory_agent.py  —  SupplyMind AI v3
Real RandomForest + EOQ optimizer + lead time estimator.
Partial observability: reads ONLY inventory.csv + receives demand result.
"""

import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from agents.base_agent import BaseAgent
from llm import llm_client as llm
from llm import memory as mem

BASE       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA       = os.path.join(BASE, "data")
TRAIN_PATH = os.path.join(DATA, "inventory_training.csv")
INV_PATH   = os.path.join(DATA, "inventory.csv")
PERF_PATH  = os.path.join(DATA, "performance.csv")
ORDERING_COST = 500  # ₹ fixed cost per order

INV_FEATURES = [
    "predicted_demand", "current_stock", "past_delay",
    "holding_cost", "lead_time", "days_stock_remaining",
    "demand_confidence", "demand_trend",
    "holiday_days_next", "stockout_occurred",
]

SYSTEM = """You are InventoryAgent in an autonomous supply chain AI.
You have EOQ (mathematical optimum) and RF (data-driven) qty estimates.

Respond ONLY with this JSON:
{
  "action": "HOLD" | "REORDER_NORMAL" | "REORDER_URGENT" | "REORDER_CONSERVATIVE",
  "reorder_qty": <int, 0 if HOLD>,
  "eoq_qty": <int — EOQ anchor value>,
  "confidence": <float 0-1>,
  "days_stock_remaining": <float>,
  "estimated_lead_time": <float>,
  "reasoning": "<2-3 specific sentences>",
  "risk_assessment": "<one sentence on main risk>",
  "challenge_message": "<challenge to DemandAgent or null>"
}

Rules:
- days_stock_remaining < estimated_lead_time → REORDER_URGENT always
- current_stock > 2x predicted_demand → HOLD
- demand_confidence < 0.5 → REORDER_CONSERVATIVE (reduce 25%)
- stockout_count > 0 → add 20% safety buffer minimum
- EOQ is your anchor — deviate only with clear reason"""


class InventoryAgent(BaseAgent):

    def __init__(self):
        super().__init__("InventoryAgent")
        self.goal          = "Optimal stock — avoid stockout and overstock"
        self.demand_result = {}
        self.product_row   = {}
        self.product_name  = ""

    def perceive(self, product: str = None, demand_result: dict = None, **kwargs) -> dict:
        self.demand_result = demand_result or {}
        self.product_name  = product or ""
        inv = pd.read_csv(INV_PATH)

        if product:
            mask = inv["product"].str.lower() == product.lower()
            row  = inv[mask].iloc[0].to_dict() if mask.any() else inv.iloc[0].to_dict()
        else:
            row = inv.iloc[0].to_dict()
        self.product_row = row

        pred   = int(self.demand_result.get("demand", 300))
        lead   = float(row["lead_time"])
        stock  = int(row["current_stock"])
        hold   = float(row["holding_cost"])
        days   = round(stock / max(pred / 7, 0.1), 1)
        eoq    = round(float(np.sqrt(2 * pred * ORDERING_COST / max(hold, 0.01))), 0)
        est_lt = self._estimate_lead_time(lead)

        self.current_state = {
            "product":              row.get("product", product),
            "current_stock":        stock,
            "reorder_level":        int(row.get("reorder_level", 50)),
            "lead_time":            lead,
            "estimated_lead_time":  est_lt,
            "holding_cost":         hold,
            "past_delay":           int(row.get("past_delay", 0)),
            "stockout_count":       int(row.get("stockout_count", 0)),
            "pending_reorder":      int(row.get("pending_reorder", 0)),
            "predicted_demand":     pred,
            "demand_confidence":    float(self.demand_result.get("confidence", 1.0)),
            "demand_risk_score":    float(self.demand_result.get("risk_score", 0.0)),
            "anomaly_detected":     bool(self.demand_result.get("anomaly", False)),
            "days_stock_remaining": days,
            "demand_trend":         float(self.demand_result.get("trend", 0)),
            "eoq_qty":              int(eoq),
            "holiday_days_next":    int(self.demand_result.get("avg_holiday_days", 0)),
        }
        return self.current_state

    def _estimate_lead_time(self, base: float) -> float:
        try:
            perf = pd.read_csv(PERF_PATH)
            if len(perf) < 5 or "actual_delivery_time" not in perf.columns:
                return base
            # Filter to supplier for this product if known
            chosen = self.current_state.get("chosen_supplier", "") if hasattr(self, "current_state") else ""
            if chosen and "supplier" in perf.columns:
                sub = perf[perf["supplier"].str.lower() == chosen.lower()]
                if len(sub) >= 3:
                    perf = sub
            feats = [c for c in ["delivery_delay_days", "order_size"] if c in perf.columns]
            X = perf[feats].values
            y = perf["actual_delivery_time"].values
            m = RandomForestRegressor(n_estimators=50, random_state=42)
            m.fit(X, y)
            row_vals = [[float(perf[f].mean()) for f in feats]]
            est = float(m.predict(row_vals)[0])
            return round(max(base, est), 1)
        except Exception:
            return base

    def deliberate(self) -> dict:
        train  = pd.read_csv(TRAIN_PATH)
        rf_qty = self._rf_predict(train)
        extra  = (
            f"RF suggested qty: {rf_qty}. EOQ anchor: {self.current_state['eoq_qty']}. "
            f"Estimated lead time: {self.current_state['estimated_lead_time']} days."
        )
        if llm.is_available():
            return self._llm_deliberate(extra, rf_qty)
        return self._rule_deliberate(rf_qty)

    def _rf_predict(self, train: pd.DataFrame) -> int:
        try:
            avail = [c for c in INV_FEATURES if c in train.columns]
            clean = train.dropna(subset=avail + ["reorder_qty"])
            X, y  = clean[avail].values, clean["reorder_qty"].values
            model = RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)
            model.fit(X, y)
            s = self.current_state
            row = []
            for c in avail:
                key = "stockout_occurred" if c == "stockout_occurred" else c
                row.append(s.get(key if key != "stockout_occurred" else "stockout_count", 0))
            return max(0, int(model.predict([row])[0]))
        except Exception as e:
            print(f"  ⚠️  Inventory RF failed ({e})")
            return self.current_state["eoq_qty"]

    def _llm_deliberate(self, extra: str, rf_qty: int) -> dict:
        print(f"  🧠 [{self.name}] EOQ + RF + LLM reasoning...")
        past    = mem.query_for_agent(self.name, self.current_state, 3)
        mem_txt = mem.format_for_llm(past)
        raw     = llm.deliberate(self.name, SYSTEM, self.current_state,
                                  mem_txt, extra)
        fb      = self._rule_deliberate(rf_qty)
        result  = llm.parse_json(raw, fb)
        result["reorder_qty"]        = max(0, int(result.get("reorder_qty", rf_qty)))
        result["confidence"]         = float(np.clip(result.get("confidence", 0.8), 0.1, 1.0))
        result["eoq_qty"]            = self.current_state["eoq_qty"]
        result["estimated_lead_time"]= self.current_state["estimated_lead_time"]
        result["ml_baseline"]        = rf_qty
        self.confidence              = result["confidence"]
        print(f"  💬 {str(result.get('reasoning',''))[:120]}...")
        return result

    def _rule_deliberate(self, rf_qty: int) -> dict:
        s    = self.current_state
        eoq  = s["eoq_qty"]
        base = int((eoq + rf_qty) / 2)

        if s["current_stock"] > s["predicted_demand"] * 2:
            action, qty, conf, reason = "HOLD", 0, 0.90, "Stock > 2× demand."
        elif s["days_stock_remaining"] < s["estimated_lead_time"]:
            qty    = int(max(base * 1.4, eoq * 1.2))
            if s["stockout_count"] > 0:
                qty = int(qty * 1.2)
            action, conf = "REORDER_URGENT", 0.95
            reason = f"Only {s['days_stock_remaining']}d stock vs {s['estimated_lead_time']}d lead time."
        elif s["demand_confidence"] < 0.5 or (s["anomaly_detected"] and s["demand_risk_score"] > 0.6):
            qty    = int(base * 0.75)
            action, conf = "REORDER_CONSERVATIVE", 0.65
            reason = "Low demand confidence — conservative order."
        else:
            qty = int(base * (1.1 if s["holiday_days_next"] >= 3 else 1.0))
            action, conf = "REORDER_NORMAL", 0.85
            reason = f"Normal — EOQ={eoq} RF={rf_qty} final={qty}."

        return {
            "action": action, "reorder_qty": qty, "eoq_qty": eoq,
            "confidence": conf, "days_stock_remaining": s["days_stock_remaining"],
            "estimated_lead_time": s["estimated_lead_time"],
            "reasoning": reason, "risk_assessment": "Balanced.",
            "challenge_message": None, "ml_baseline": rf_qty,
        }

    def negotiate(self, proposal: dict, messages: list) -> dict:
        for msg in messages:
            nl  = msg.get("content", {}).get("natural_language", "")
            sndr= msg.get("from", "")
            if not nl:
                continue
            print(f"  📨 [{self.name}] negotiating with [{sndr}]...")
            if llm.is_available():
                r = llm.negotiate(sndr, self.name, SYSTEM,
                                  {k: v for k, v in proposal.items() if k != "scored_df"},
                                  nl, self.cycle)
                if r.get("negotiation_outcome") in ("ADJUST", "REJECT"):
                    proposal.update(r.get("updated_proposal", {}))
                    proposal["negotiation_note"] = r.get("reasoning", "")
            else:
                if any(w in nl.lower() for w in ("reject", "unreliable")):
                    proposal["reorder_qty"] = int(proposal.get("reorder_qty", 0) * 1.3)
                    proposal["negotiation_note"] = "+30% buffer — supplier concern"
                elif "warn" in nl.lower():
                    proposal["reorder_qty"] = int(proposal.get("reorder_qty", 0) * 1.2)
                    proposal["negotiation_note"] = "+20% buffer — supplier warning"
        return proposal

    def act(self, decision: dict) -> dict:
        icons = {"HOLD": "🟡", "REORDER_NORMAL": "🟢",
                 "REORDER_URGENT": "🔴", "REORDER_CONSERVATIVE": "🔵"}
        action  = decision.get("action", "REORDER_NORMAL")
        qty     = decision.get("reorder_qty", 0)
        conf_v  = decision.get("confidence", 0.85)
        eoq_v   = decision.get("eoq_qty", 0)
        print(f"  {icons.get(action,'⚪')} {action}: {qty} units  "
              f"(EOQ={eoq_v}  "
              f"lead={decision.get('estimated_lead_time','?')}d)")
        self._update_stock(qty, action=action, confidence=conf_v, eoq_qty=eoq_v)
        return {
            "agent":               self.name,
            "action":              action,
            "reorder_qty":         qty,
            "eoq_qty":             decision.get("eoq_qty", 0),
            "estimated_lead_time": decision.get("estimated_lead_time", 0),
            "reasoning":           decision.get("reasoning", ""),
            "risk":                decision.get("risk_assessment", ""),
            "confidence":          decision.get("confidence", 0.8),
            "ml_baseline":         decision.get("ml_baseline", qty),
            "negotiation":         decision.get("negotiation_note", ""),
            "challenge_message":   decision.get("challenge_message"),
        }

    def _update_stock(self, reorder_qty: int,
                      action: str = "REORDER_NORMAL",
                      confidence: float = 0.85,
                      eoq_qty: int = 0):
        try:
            inv  = pd.read_csv(INV_PATH)
            prod = self.product_row.get("product", "")
            mask = inv["product"].str.lower() == prod.lower()
            if not mask.any():
                return
            demand  = self.current_state.get("predicted_demand", 0)
            old_stk = int(inv.loc[mask, "current_stock"].values[0])
            new_stk = max(0, old_stk - demand)
            stockout= (old_stk - demand) < 0
            inv.loc[mask, "current_stock"]  = new_stk
            inv.loc[mask, "pending_reorder"]= reorder_qty
            if stockout:
                inv.loc[mask, "stockout_count"] = int(inv.loc[mask, "stockout_count"].values[0]) + 1
                print(f"  🚨 STOCKOUT: {prod}")
            inv.to_csv(INV_PATH, index=False)
            print(f"  💾 Stock updated: {old_stk} → {new_stk}  pending={reorder_qty}")

            # ── Write to persistent inventory log ──────────────────────────
            try:
                import sys
                sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                from inventory_log import append_entry
                from forecast_tracker import next_week
                wk       = next_week(prod) - 1   # current week just processed
                supplier = self.current_state.get("chosen_supplier", "")
                append_entry(
                    product=prod, week=wk,
                    old_stock=old_stk, demand=demand, new_stock=new_stk,
                    reorder_qty=reorder_qty, action=action,
                    stockout=stockout, confidence=confidence,
                    eoq_qty=eoq_qty, supplier=supplier,
                )
            except Exception as le:
                print(f"  ⚠️  inventory_log write failed: {le}")
            # ───────────────────────────────────────────────────────────────

        except Exception as e:
            print(f"  ⚠️  Stock update failed: {e}")
