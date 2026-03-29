"""
supplier_agent.py  —  SupplyMind AI v3
Real RandomForestClassifier predicts on_time_prob per supplier for THIS order.
Partial observability: reads ONLY suppliers.csv + receives reorder context.
"""

import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from agents.base_agent import BaseAgent
from llm import llm_client as llm
from llm import memory as mem

BASE       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA       = os.path.join(BASE, "data")
TRAIN_PATH = os.path.join(DATA, "supplier_training.csv")
SUP_PATH   = os.path.join(DATA, "suppliers.csv")

SUP_FEATURES = [
    "cost_per_100", "delivery_time", "past_delays",
    "quality_score", "reliability",
    "order_size", "urgency_flag", "consecutive_failures",
]

SYSTEM = """You are SupplierAgent in an autonomous supply chain AI.
Each supplier has an RF-predicted on_time_prob for THIS specific order size and urgency.

Respond ONLY with this JSON:
{
  "supplier": "<name>",
  "strategy": "URGENT_RELIABLE" | "LARGE_ORDER_RELIABLE" | "BALANCED_COST",
  "confidence": <float 0-1>,
  "reasoning": "<2-3 specific sentences>",
  "selection_message": "<NL for other agents>",
  "alternatives_considered": ["<sup>: <why rejected>"],
  "risk_note": "<any concern>",
  "challenge_message": "<challenge to InventoryAgent or null>"
}

Rules:
- URGENT: delivery speed + reliability above cost
- order_size > 300: reliability > cost
- consecutive_failures > 2: never select regardless of other metrics
- on_time_prob is specific to this order — use it as primary selection signal"""


class SupplierAgent(BaseAgent):

    def __init__(self):
        super().__init__("SupplierAgent")
        self.goal              = "Select best supplier for this specific order context"
        self.suppliers_df      = None
        self.reorder_qty       = 100
        self.urgency           = "NORMAL"
        self.rejected_suppliers= []

    def perceive(self, inventory_result: dict = None, **kwargs) -> dict:
        self.suppliers_df = pd.read_csv(SUP_PATH)
        inv = inventory_result or {}
        self.reorder_qty  = int(inv.get("reorder_qty", 100))
        self.urgency      = "URGENT" if inv.get("action") == "REORDER_URGENT" else "NORMAL"

        self.current_state = {
            "reorder_qty":       self.reorder_qty,
            "urgency":           self.urgency,
            "inventory_action":  inv.get("action", "REORDER_NORMAL"),
            "num_suppliers":     len(self.suppliers_df),
            "avg_reliability":   round(float(self.suppliers_df["reliability"].mean()), 3),
            "rejected_suppliers":self.rejected_suppliers,
        }
        return self.current_state

    def deliberate(self) -> dict:
        train = pd.read_csv(TRAIN_PATH)
        df    = self.suppliers_df.copy()

        # Filter rejected suppliers
        if self.rejected_suppliers:
            df = df[~df["supplier"].str.lower().isin(
                [r.lower() for r in self.rejected_suppliers])]
        if df.empty:
            df = self.suppliers_df.copy()
            self.rejected_suppliers = []

        df = self._rf_score(train, df)

        extra = (
            f"Scored suppliers (order_size={self.reorder_qty} urgency={self.urgency}):\n"
            + df[["supplier", "cost_per_100", "delivery_time", "reliability",
                  "on_time_prob", "consecutive_failures"]].to_string(index=False)
        )
        if llm.is_available():
            return self._llm_deliberate(extra, df)
        return self._rule_deliberate(df)

    def _rf_score(self, train: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
        try:
            avail = [c for c in SUP_FEATURES if c in train.columns]
            clean = train.dropna(subset=avail + ["on_time_delivery"])
            X     = clean[avail].values
            y     = clean["on_time_delivery"].values
            model = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
            model.fit(X, y)

            urg_val = 1 if self.urgency == "URGENT" else 0
            rows    = []
            for _, row in df.iterrows():
                r = {}
                for c in avail:
                    if c == "order_size":       r[c] = self.reorder_qty
                    elif c == "urgency_flag":   r[c] = urg_val
                    else:                       r[c] = row.get(c, 0)
                rows.append([r[c] for c in avail])

            df = df.copy()
            df["on_time_prob"] = model.predict_proba(rows)[:, 1].round(3)
        except Exception as e:
            print(f"  ⚠️  Supplier RF failed ({e}) — reliability as proxy")
            df = df.copy()
            df["on_time_prob"] = df["reliability"]
        return df

    def _llm_deliberate(self, extra: str, scored: pd.DataFrame) -> dict:
        print(f"  🧠 [{self.name}] RF + LLM reasoning...")
        past    = mem.query_for_agent(self.name, self.current_state, 3)
        mem_txt = mem.format_for_llm(past)
        raw     = llm.deliberate(self.name, SYSTEM, self.current_state, mem_txt, extra)
        fb      = self._rule_deliberate(scored)
        result  = llm.parse_json(raw, fb)

        # Validate supplier name
        valid = self.suppliers_df["supplier"].str.lower().tolist()
        if str(result.get("supplier", "")).lower() not in valid:
            print(f"  ⚠️  Invalid supplier name — using rule fallback")
            result = fb

        result["confidence"] = float(np.clip(result.get("confidence", 0.7), 0.1, 1.0))
        result["scored_df"]  = scored
        self._enrich(result, scored)
        self.confidence = result["confidence"]
        print(f"  💬 {str(result.get('reasoning',''))[:120]}...")
        return result

    def _rule_deliberate(self, scored: pd.DataFrame) -> dict:
        df = scored.copy()

        # Block consecutive_failures > 2
        if "consecutive_failures" in df.columns:
            df = df[df["consecutive_failures"].fillna(0) <= 2]
        if df.empty:
            df = scored.copy()

        max_cost = df["cost_per_100"].max()
        max_del  = df["delivery_time"].max()

        if self.urgency == "URGENT":
            df = df.copy()
            df["score"] = (df["reliability"] * 0.45 + df["on_time_prob"] * 0.40
                           - (df["delivery_time"] / max_del) * 0.15)
            strategy = "URGENT_RELIABLE"
        elif self.reorder_qty > 300:
            df = df.copy()
            df["score"] = (df["reliability"] * 0.50 + df["on_time_prob"] * 0.35
                           - (df["cost_per_100"] / max_cost) * 0.15)
            strategy = "LARGE_ORDER_RELIABLE"
        else:
            df = df.copy()
            df["score"] = (df["reliability"] * 0.35 + df["on_time_prob"] * 0.30
                           - (df["cost_per_100"] / max_cost) * 0.35)
            strategy = "BALANCED_COST"

        df = df.sort_values("score", ascending=False)
        best = df.iloc[0]
        alts = [f"{r['supplier']}: score={r['score']:.3f}"
                for _, r in df.iloc[1:3].iterrows()]
        result = {
            "supplier":               best["supplier"],
            "strategy":               strategy,
            "confidence":             round(float(best["score"]), 2),
            "reasoning":              (
                f"Rule {strategy}: {best['supplier']} reliability={best['reliability']} "
                f"on_time_prob={best['on_time_prob']:.2f}"
            ),
            "selection_message":      f"Selected {best['supplier']} via {strategy}.",
            "alternatives_considered":alts,
            "risk_note":              "",
            "challenge_message":      None,
            "scored_df":              df,
        }
        self._enrich(result, df)
        return result

    def _enrich(self, result: dict, df: pd.DataFrame):
        name = result.get("supplier", "")
        mask = self.suppliers_df["supplier"].str.lower() == name.lower()
        if mask.any():
            row = self.suppliers_df.loc[mask].iloc[0]
            result["reliability"]  = float(row["reliability"])
            result["cost_per_100"] = int(row["cost_per_100"])
            result["delivery_time"]= int(row["delivery_time"])
            prob_rows = df[df["supplier"].str.lower() == name.lower()]
            result["on_time_prob"] = float(prob_rows["on_time_prob"].values[0]
                                           if not prob_rows.empty else row["reliability"])

    def negotiate(self, proposal: dict, messages: list) -> dict:
        for msg in messages:
            nl   = msg.get("content", {}).get("natural_language", "")
            sndr = msg.get("from", "")
            if not nl:
                continue
            print(f"  📨 [{self.name}] negotiating with [{sndr}]...")
            rejected = proposal.get("supplier", "")
            if rejected and rejected.lower() not in [r.lower() for r in self.rejected_suppliers]:
                self.rejected_suppliers.append(rejected)
            if llm.is_available():
                r = llm.negotiate(sndr, self.name, SYSTEM,
                                  {k: v for k, v in proposal.items() if k != "scored_df"},
                                  nl, self.cycle)
                if r.get("negotiation_outcome") in ("ADJUST", "REJECT"):
                    return self.deliberate()
            else:
                return self.deliberate()
        return proposal

    def act(self, decision: dict) -> dict:
        sup = decision.get("supplier", "Unknown")
        print(f"  ✅ Selected: {sup}  "
              f"cost=₹{decision.get('cost_per_100','?')}  "
              f"reliability={decision.get('reliability','?')}  "
              f"on_time_prob={decision.get('on_time_prob','?')}")
        self._update_order_count(sup)
        return {
            "agent":             self.name,
            "supplier":          sup,
            "reliability":       decision.get("reliability", 0),
            "cost_per_100":      decision.get("cost_per_100", 0),
            "delivery_time":     decision.get("delivery_time", 0),
            "on_time_prob":      decision.get("on_time_prob", 0),
            "strategy":          decision.get("strategy", ""),
            "confidence":        decision.get("confidence", 0),
            "reasoning":         decision.get("reasoning", ""),
            "selection_message": decision.get("selection_message", ""),
            "alternatives":      decision.get("alternatives_considered", []),
            "risk_note":         decision.get("risk_note", ""),
            "negotiation":       decision.get("negotiation_note", ""),
            "challenge_message": decision.get("challenge_message"),
            "scored_df":         decision.get("scored_df"),
        }

    def _update_order_count(self, name: str):
        try:
            sup  = pd.read_csv(SUP_PATH)
            mask = sup["supplier"].str.lower() == name.lower()
            if mask.any():
                sup.loc[mask, "total_orders"] = int(sup.loc[mask, "total_orders"].values[0]) + 1
                sup.to_csv(SUP_PATH, index=False)
        except Exception:
            pass
