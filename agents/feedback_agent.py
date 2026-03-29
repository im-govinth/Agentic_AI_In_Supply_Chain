"""
feedback_agent.py  —  SupplyMind AI v3
Real stats from 20 records per supplier + dynamic reliability + bullwhip detection.
Partial observability: reads ONLY performance.csv + receives supplier name.
"""

import os
import numpy as np
import pandas as pd
from agents.base_agent import BaseAgent
from llm import llm_client as llm
from llm import memory as mem

BASE      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA      = os.path.join(BASE, "data")
PERF_PATH = os.path.join(DATA, "performance.csv")
SUP_PATH  = os.path.join(DATA, "suppliers.csv")

SYSTEM = """You are FeedbackAgent in an autonomous supply chain AI.
You now have 20 performance records per supplier — enough for real statistical assessment.

Respond ONLY with this JSON:
{
  "recommendation": "APPROVE_SUPPLIER" | "WARN_SUPPLIER" | "REJECT_SUPPLIER",
  "new_reliability": <float 0-1>,
  "confidence": <float 0-1>,
  "reasoning": "<2-3 specific statistical sentences>",
  "message_to_inventory_agent": "<NL with specific numbers and action>",
  "message_to_supplier_agent": "<NL explaining recommendation>",
  "trigger_reselect": <true | false>,
  "bullwhip_warning": <true | false>,
  "bullwhip_note": "<explain bullwhip or null>"
}

Rules:
- APPROVE: avg_delay <= 1.0 AND quality_rate >= 0.88 AND on_time_rate >= 0.80
- WARN:    avg_delay <= 2.5 OR quality_rate >= 0.72 OR on_time_rate >= 0.65
- REJECT:  avg_delay > 2.5 AND (quality_rate < 0.72 OR on_time_rate < 0.55)
- consecutive_failures > 2 → always at least WARN
- >= 10 records → be definitive, < 10 → express uncertainty"""


class FeedbackAgent(BaseAgent):

    def __init__(self):
        super().__init__("FeedbackAgent")
        self.goal          = "Monitor supplier quality and protect supply chain"
        self.supplier_name = ""

    def perceive(self, supplier_result: dict = None, **kwargs) -> dict:
        sup_res            = supplier_result or {}
        raw_name           = str(sup_res.get("supplier", "")).strip()
        self.supplier_name = raw_name.lower()

        perf = pd.read_csv(PERF_PATH)
        perf["supplier"] = perf["supplier"].str.strip().str.lower()
        sup_perf          = perf[perf["supplier"] == self.supplier_name]

        # Fuzzy match fallback
        if sup_perf.empty:
            from difflib import get_close_matches
            m = get_close_matches(self.supplier_name, perf["supplier"].tolist(), n=1, cutoff=0.6)
            if m:
                self.supplier_name = m[0]
                sup_perf = perf[perf["supplier"] == self.supplier_name]

        if sup_perf.empty:
            avg_delay, q_rate, ot_rate, n_rec, consec = 0.0, 1.0, 1.0, 0, 0
        else:
            avg_delay = float(sup_perf["delivery_delay_days"].mean())
            q_rate    = float(1.0 - sup_perf["quality_issue"].mean())
            ot_rate   = float(sup_perf["on_time"].mean()) if "on_time" in sup_perf.columns else q_rate
            n_rec     = len(sup_perf)
            try:
                sdf   = pd.read_csv(SUP_PATH)
                sdf["supplier"] = sdf["supplier"].str.lower()
                mask  = sdf["supplier"] == self.supplier_name
                consec= int(sdf.loc[mask, "consecutive_failures"].values[0]) if mask.any() else 0
            except Exception:
                consec = 0

        # Bullwhip detection
        if "order_size" in perf.columns:
            orders    = perf["order_size"].values
            bull_ratio= round(float(np.std(orders) / max(np.mean(orders) * 0.1, 1)), 2)
        else:
            bull_ratio = 0.0
        bullwhip = bull_ratio > 1.5

        self.current_state = {
            "supplier":             self.supplier_name,
            "avg_delay":            round(avg_delay, 2),
            "quality_rate":         round(q_rate, 2),
            "on_time_rate":         round(ot_rate, 2),
            "num_records":          n_rec,
            "consecutive_failures": consec,
            "insufficient_data":    n_rec < 10,
            "current_reliability":  float(sup_res.get("reliability", 0.8)),
            "reorder_qty":          int(sup_res.get("reorder_qty", 100)),
            "bullwhip_ratio":       bull_ratio,
            "bullwhip_risk":        bullwhip,
        }
        return self.current_state

    def deliberate(self) -> dict:
        if llm.is_available():
            return self._llm_deliberate()
        return self._rule_deliberate()

    def _llm_deliberate(self) -> dict:
        s   = self.current_state
        print(f"  🧠 [{self.name}] LLM assessing {s['supplier']} ({s['num_records']} records)...")
        past    = mem.query_for_agent(self.name, s, 3)
        mem_txt = mem.format_for_llm(past)
        raw     = llm.deliberate(self.name, SYSTEM, s, mem_txt)
        result  = llm.parse_json(raw, self._rule_deliberate())
        result["new_reliability"]  = float(np.clip(result.get("new_reliability",
                                                               s["current_reliability"]), 0, 1))
        result["confidence"]       = float(np.clip(result.get("confidence", 0.8), 0.1, 1.0))
        result["trigger_reselect"] = bool(result.get("trigger_reselect", False))
        result["bullwhip_warning"] = bool(result.get("bullwhip_warning", s["bullwhip_risk"]))
        self.confidence            = result["confidence"]
        print(f"  💬 {str(result.get('reasoning',''))[:120]}...")
        return result

    def _rule_deliberate(self) -> dict:
        s    = self.current_state
        rel  = s["current_reliability"]

        # EWA reliability update
        lr = 0.1
        if s["avg_delay"] > 2.5:    target = 0.3
        elif s["avg_delay"] > 1.0:  target = 0.7
        else:                       target = 1.0
        rel = rel * (1 - lr) + target * lr
        if s["quality_rate"] < 0.72: rel *= 0.92
        elif s["quality_rate"] < 0.88: rel *= 0.97
        if s["consecutive_failures"] > 2: rel *= 0.85
        rel = round(float(np.clip(rel, 0, 1)), 3)

        if rel < 0.5 or (s["avg_delay"] > 2.5 and s["quality_rate"] < 0.72):
            rec, trigger = "REJECT_SUPPLIER", True
        elif rel < 0.70 or s["consecutive_failures"] > 2:
            rec, trigger = "WARN_SUPPLIER", False
        else:
            rec, trigger = "APPROVE_SUPPLIER", False

        bull_note = (f"Bullwhip ratio={s['bullwhip_ratio']} — order amplification detected."
                     if s["bullwhip_risk"] else None)

        msg_inv = (
            f"{s['supplier']}: delay={s['avg_delay']}d quality={s['quality_rate']:.0%} "
            f"on_time={s['on_time_rate']:.0%} consec_fail={s['consecutive_failures']} "
            f"→ {rec}."
            + (" Add 25% safety buffer." if rec == "WARN_SUPPLIER" else "")
            + (" REJECT — use alternative." if rec == "REJECT_SUPPLIER" else "")
            + (f" ⚠️ {bull_note}" if bull_note else "")
        )
        msg_sup = (
            f"{s['supplier']} reliability={rel:.2f}. "
            + ("Performing well." if rec == "APPROVE_SUPPLIER"
               else f"{rec} — please reconsider selection.")
        )
        return {
            "recommendation":             rec,
            "new_reliability":            rel,
            "confidence":                 0.90 if not s["insufficient_data"] else 0.65,
            "reasoning":                  (
                f"{s['num_records']} records: delay={s['avg_delay']} "
                f"quality={s['quality_rate']:.0%} on_time={s['on_time_rate']:.0%} → {rec}"
            ),
            "message_to_inventory_agent": msg_inv,
            "message_to_supplier_agent":  msg_sup,
            "trigger_reselect":           trigger,
            "bullwhip_warning":           s["bullwhip_risk"],
            "bullwhip_note":              bull_note,
        }

    def act(self, decision: dict) -> dict:
        self._write_back(decision)
        icons = {"APPROVE_SUPPLIER": "✅", "WARN_SUPPLIER": "⚠️", "REJECT_SUPPLIER": "🚨"}
        rec   = decision.get("recommendation", "APPROVE_SUPPLIER")
        print(f"  {icons.get(rec,'❓')} {rec}  "
              f"new_reliability={decision.get('new_reliability','?')}")
        if decision.get("bullwhip_warning"):
            print(f"  📈 Bullwhip risk detected!")
        return {
            "agent":                      self.name,
            "supplier":                   self.supplier_name,
            "new_reliability":            decision["new_reliability"],
            "recommendation":             rec,
            "confidence":                 decision.get("confidence", 0.85),
            "reasoning":                  decision.get("reasoning", ""),
            "message_to_inventory_agent": decision.get("message_to_inventory_agent", ""),
            "message_to_supplier_agent":  decision.get("message_to_supplier_agent", ""),
            "trigger_reselect":           decision.get("trigger_reselect", False),
            "bullwhip_warning":           decision.get("bullwhip_warning", False),
            "bullwhip_note":              decision.get("bullwhip_note"),
        }

    def _write_back(self, decision: dict):
        try:
            sup  = pd.read_csv(SUP_PATH)
            sup["supplier"] = sup["supplier"].str.lower()
            mask = sup["supplier"] == self.supplier_name
            if not mask.any():
                return
            sup.loc[mask, "reliability"] = float(np.clip(decision["new_reliability"], 0, 1))
            rec = decision.get("recommendation", "")
            cf  = int(sup.loc[mask, "consecutive_failures"].values[0])
            if rec == "REJECT_SUPPLIER":
                sup.loc[mask, "consecutive_failures"] = cf + 1
            elif rec == "APPROVE_SUPPLIER":
                sup.loc[mask, "consecutive_failures"] = max(0, cf - 1)
                sup.loc[mask, "successful_orders"] = int(sup.loc[mask, "successful_orders"].values[0]) + 1
            sup.to_csv(SUP_PATH, index=False)
            print(f"  💾 {self.supplier_name}: reliability={decision['new_reliability']:.3f} saved")
        except Exception as e:
            print(f"  ⚠️  Supplier write-back failed: {e}")
