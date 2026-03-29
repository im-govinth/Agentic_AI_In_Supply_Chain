"""
orchestrator.py  —  SupplyMind AI v3
AgentController: multi-round consensus, bidirectional communication,
bullwhip monitoring, up to 3 decision cycles.
"""

import os, json, time, sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.demand_agent    import DemandAgent
from agents.inventory_agent import InventoryAgent
from agents.supplier_agent  import SupplierAgent
from agents.feedback_agent  import FeedbackAgent
from llm import memory as mem
import inventory_log as _inv_log
import forecast_tracker as _ft

MAX_CYCLES        = 3
MAX_CONSENSUS_ROUNDS = 3


class AgentController:
    """
    Controls the full multi-agent run for one product:
      1. Instantiates all 4 agents
      2. Runs up to 3 decision cycles
      3. Each cycle: all agents run → communicate → negotiate
      4. Consensus voting in round 3 if still disagreeing
      5. Bullwhip monitoring throughout
      6. Saves rich state to memory
    """

    def __init__(self, product: str = "Rice"):
        self.product          = product
        self.demand_agent     = DemandAgent(product)
        self.inventory_agent  = InventoryAgent()
        self.supplier_agent   = SupplierAgent()
        self.feedback_agent   = FeedbackAgent()
        self.all_agents       = [
            self.demand_agent, self.inventory_agent,
            self.supplier_agent, self.feedback_agent,
        ]
        self.consensus_rounds   = 0
        self.disagreements      = []
        self.negotiation_log    = []
        self.bullwhip_triggered = False

    def _log(self, msg: str):
        ts = datetime.now().strftime("%H:%M:%S")
        print(f"  [{ts}] {msg}")

    # ── Bullwhip Monitor ──────────────────────────────────────────────────────
    def _check_bullwhip(self, demand_result: dict, inv_result: dict) -> dict:
        demand   = demand_result.get("demand", 0)
        reorder  = inv_result.get("reorder_qty", 0)
        if demand < 1:
            return {"detected": False, "ratio": 0.0}
        ratio    = round(reorder / demand, 2) if demand > 0 else 0
        detected = ratio > 1.5
        if detected:
            self._log(f"📈 Bullwhip detected! ratio={ratio} (reorder={reorder} vs demand={demand})")
            self.bullwhip_triggered = True
        return {"detected": detected, "ratio": ratio}

    # ── Consensus round ───────────────────────────────────────────────────────
    def _consensus_round(self, proposals: dict, round_num: int) -> dict:
        """
        Each agent reads all other agents' proposals and votes.
        Returns updated proposals after negotiation.
        """
        self._log(f"🗳️  Consensus round {round_num}/{MAX_CONSENSUS_ROUNDS}")
        self.consensus_rounds += 1

        disagreements = []

        # Check if FeedbackAgent wants SupplierAgent to reselect
        fb_rec = proposals.get("feedback", {}).get("recommendation", "")
        if proposals.get("feedback", {}).get("trigger_reselect"):
            self._log(f"  FeedbackAgent REJECT → forcing SupplierAgent reselect")
            disagreements.append(f"FeedbackAgent rejected {proposals.get('supplier',{}).get('supplier','?')}")

            # Send rejection message to SupplierAgent
            fb_msg = proposals["feedback"].get("message_to_supplier_agent", "Supplier rejected.")
            self.supplier_agent.inbox.append({
                "from": "FeedbackAgent", "to": "SupplierAgent",
                "cycle": round_num, "content": {"natural_language": fb_msg},
            })
            # SupplierAgent re-runs negotiation
            sup_msgs = self.supplier_agent.read_inbox()
            new_sup  = self.supplier_agent.negotiate(proposals["supplier"], sup_msgs)
            proposals["supplier"] = new_sup
            self.negotiation_log.append({
                "round": round_num, "from": "FeedbackAgent",
                "to": "SupplierAgent", "message": fb_msg,
                "outcome": "RESELECT",
            })

        # FeedbackAgent warns InventoryAgent about buffer
        if fb_rec in ("WARN_SUPPLIER", "REJECT_SUPPLIER"):
            inv_msg = proposals["feedback"].get("message_to_inventory_agent", "")
            if inv_msg:
                self.inventory_agent.inbox.append({
                    "from": "FeedbackAgent", "to": "InventoryAgent",
                    "cycle": round_num, "content": {"natural_language": inv_msg},
                })
                inv_msgs = self.inventory_agent.read_inbox()
                new_inv  = self.inventory_agent.negotiate(proposals["inventory"], inv_msgs)
                if new_inv.get("reorder_qty") != proposals["inventory"].get("reorder_qty"):
                    disagreements.append("InventoryAgent adjusted qty after FeedbackAgent warning")
                proposals["inventory"] = new_inv
                self.negotiation_log.append({
                    "round": round_num, "from": "FeedbackAgent",
                    "to": "InventoryAgent", "message": inv_msg,
                    "outcome": "ADJUSTED",
                })

        # DemandAgent challenge message → InventoryAgent or SupplierAgent
        demand_challenge = proposals.get("demand", {}).get("challenge_message")
        if demand_challenge:
            self._log(f"  DemandAgent challenges: {demand_challenge[:80]}")
            self.inventory_agent.inbox.append({
                "from": "DemandAgent", "to": "InventoryAgent",
                "cycle": round_num,
                "content": {"natural_language": demand_challenge},
            })
            disagreements.append(f"DemandAgent: {demand_challenge[:60]}")

        # InventoryAgent challenge message → DemandAgent
        inv_challenge = proposals.get("inventory", {}).get("challenge_message")
        if inv_challenge:
            self._log(f"  InventoryAgent challenges DemandAgent: {inv_challenge[:80]}")
            disagreements.append(f"InventoryAgent: {inv_challenge[:60]}")

        # SupplierAgent challenge → InventoryAgent (capacity concern)
        sup_challenge = proposals.get("supplier", {}).get("challenge_message")
        if sup_challenge:
            self._log(f"  SupplierAgent challenges: {sup_challenge[:80]}")
            self.inventory_agent.inbox.append({
                "from": "SupplierAgent", "to": "InventoryAgent",
                "cycle": round_num,
                "content": {"natural_language": sup_challenge},
            })
            inv_msgs = self.inventory_agent.read_inbox()
            new_inv  = self.inventory_agent.negotiate(proposals["inventory"], inv_msgs)
            proposals["inventory"] = new_inv
            disagreements.append(f"SupplierAgent: {sup_challenge[:60]}")

        if disagreements:
            self.disagreements.extend(disagreements)
            self._log(f"  {len(disagreements)} disagreement(s) this round")
        else:
            self._log(f"  No disagreements — consensus reached")

        return proposals

    # ── Main run ──────────────────────────────────────────────────────────────
    def run(self) -> dict:
        start = time.time()
        print(f"\n{'='*60}")
        print(f"🚀  SupplyMind AI v3  —  {self.product}")
        print(f"{'='*60}")

        proposals = {}

        for cycle in range(1, MAX_CYCLES + 1):
            # Set cycle number on all agents
            for a in self.all_agents:
                a.cycle = cycle

            self._log(f"{'─'*50}")
            self._log(f"🔄  Decision cycle {cycle}/{MAX_CYCLES}")
            self._log(f"{'─'*50}")

            # ── Step 1: DemandAgent ───────────────────────────────────────────
            demand_result = self.demand_agent.run()
            proposals["demand"] = demand_result

            # ── Step 2: InventoryAgent (receives demand) ──────────────────────
            inv_result = self.inventory_agent.run(
                product=self.product,
                demand_result=demand_result,
            )
            proposals["inventory"] = inv_result

            # ── Bullwhip check ────────────────────────────────────────────────
            bull = self._check_bullwhip(demand_result, inv_result)

            # ── Step 3: SupplierAgent (receives inventory context) ────────────
            # Skip supplier if HOLD
            if inv_result.get("action") == "HOLD":
                self._log("🟡 HOLD — skipping SupplierAgent and FeedbackAgent")
                sup_result = {
                    "agent": "SupplierAgent", "supplier": "N/A",
                    "action": "HOLD", "reorder_qty": 0,
                    "reasoning": "InventoryAgent decided HOLD — no order needed.",
                }
                fb_result = {
                    "agent": "FeedbackAgent", "recommendation": "HOLD",
                    "bullwhip_warning": bull["detected"],
                    "bullwhip_note": f"Bullwhip ratio={bull['ratio']}" if bull["detected"] else None,
                }
                proposals["supplier"] = sup_result
                proposals["feedback"] = fb_result
            else:
                sup_result = self.supplier_agent.run(inventory_result=inv_result)
                proposals["supplier"] = sup_result

                # Back-fill chosen supplier into the inventory log entry
                chosen_sup = sup_result.get("supplier", "")
                self.inventory_agent.current_state["chosen_supplier"] = chosen_sup
                try:
                    _entries = _inv_log.load()
                    if _entries and _entries[-1].get("supplier", "") == "":
                        _entries[-1]["supplier"] = chosen_sup
                        _inv_log.save(_entries)
                except Exception as _e:
                    self._log(f"⚠️  inventory_log supplier back-fill failed: {_e}")

                # ── Step 4: FeedbackAgent (receives supplier name) ────────────
                fb_result = self.feedback_agent.run(supplier_result=sup_result)
                proposals["feedback"] = fb_result

                # ── Consensus rounds ──────────────────────────────────────────
                for rnd in range(1, MAX_CONSENSUS_ROUNDS + 1):
                    self._log(f"\n📬 Consensus check (cycle {cycle} round {rnd})")

                    # Check if we already have agreement
                    still_disagree = (
                        fb_result.get("trigger_reselect", False)
                        or bool(demand_result.get("challenge_message"))
                        or bool(inv_result.get("challenge_message"))
                        or bool(sup_result.get("challenge_message"))
                    )

                    if not still_disagree:
                        self._log(f"  ✅ All agents agree — consensus at round {rnd}")
                        break

                    proposals = self._consensus_round(proposals, rnd)

                    # Refresh local variables after consensus
                    demand_result = proposals.get("demand", demand_result)
                    inv_result    = proposals.get("inventory", inv_result)
                    sup_result    = proposals.get("supplier", sup_result)
                    fb_result     = proposals.get("feedback", fb_result)

                    if rnd == MAX_CONSENSUS_ROUNDS:
                        self._log(f"  ⚖️  Round {rnd} — forcing majority outcome")

            # Check if another cycle is needed
            still_needs_cycle = (
                cycle < MAX_CYCLES
                and proposals.get("feedback", {}).get("trigger_reselect", False)
            )
            if not still_needs_cycle:
                self._log(f"  ✅ Stable — stopping at cycle {cycle}")
                break

        # ── Final result assembly ─────────────────────────────────────────────
        elapsed = round(time.time() - start, 1)
        final   = {
            "product":           self.product,
            "timestamp":         datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_seconds":   elapsed,
            # Per-agent results
            "demand":            proposals.get("demand", {}),
            "inventory":         proposals.get("inventory", {}),
            "supplier":          proposals.get("supplier", {}),
            "feedback":          proposals.get("feedback", {}),
            # Consensus metadata
            "consensus_rounds":  self.consensus_rounds,
            "disagreements":     self.disagreements,
            "negotiation_log":   self.negotiation_log,
            # Bullwhip — use stored flag; compute ratio once without side effects
            "bullwhip_detected": self.bullwhip_triggered,
            "bullwhip_ratio":    round(
                proposals.get("inventory", {}).get("reorder_qty", 0)
                / max(proposals.get("demand", {}).get("demand", 1), 1), 2
            ),
        }

        # ── Save prediction to forecast tracker ──────────────────────────────
        try:
            wk = _ft.next_week(self.product)
            _ft.save_prediction(self.product, wk, final)
            self._log(f"📋 Prediction saved → forecast_tracker.json (Week {wk})")
        except Exception as e:
            self._log(f"⚠️  forecast_tracker save failed: {e}")

        # ── Save to memory ────────────────────────────────────────────────────
        mem_state = {
            "product":           self.product,
            "demand":            final["demand"].get("demand", 0),
            "demand_confidence": final["demand"].get("confidence", 0),
            "risk_score":        final["demand"].get("risk_score", 0),
            "reorder_action":    final["inventory"].get("action", ""),
            "reorder_qty":       final["inventory"].get("reorder_qty", 0),
            "eoq_qty":           final["inventory"].get("eoq_qty", 0),
            "supplier":          final["supplier"].get("supplier", ""),
            "reliability":       final["supplier"].get("reliability", 0),
            "recommendation":    final["feedback"].get("recommendation", ""),
            "anomaly":           final["demand"].get("anomaly", False),
            "bullwhip_detected": final["bullwhip_detected"],
            "bullwhip_ratio":    final["bullwhip_ratio"],
            "consensus_rounds":  self.consensus_rounds,
            "disagreements":     self.disagreements,
        }
        mem.save(mem_state)

        self._log(f"\n{'='*60}")
        self._log(f"✅  Run complete in {elapsed}s  |  "
                  f"consensus_rounds={self.consensus_rounds}  |  "
                  f"disagreements={len(self.disagreements)}  |  "
                  f"bullwhip={final['bullwhip_detected']}")
        self._log(f"{'='*60}")

        return final


def run_supply_chain(product: str = "Rice") -> dict:
    """Entry point — called by Streamlit app and main.py."""
    controller = AgentController(product)
    return controller.run()
