"""
memory.py  —  SupplyMind AI v3
Vector memory (ChromaDB). Falls back to memory.json if ChromaDB unavailable.
"""

import os, json
from datetime import datetime

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
JSON = os.path.join(DATA, "memory.json")

_col       = None
_chroma_ok = False

try:
    import chromadb
    from chromadb.utils import embedding_functions
    _client = chromadb.PersistentClient(path=os.path.join(DATA, "chroma_db"))
    _ef     = embedding_functions.SentenceTransformerEmbeddingFunction(
                  model_name="all-MiniLM-L6-v2")
    _col    = _client.get_or_create_collection("supply_chain_v3", embedding_function=_ef,
                  metadata={"hnsw:space": "cosine"})
    _chroma_ok = True
except Exception:
    pass


def backend() -> str:
    return "ChromaDB" if _chroma_ok else "JSON"


def _text(s: dict) -> str:
    parts = [
        f"Product {s.get('product','?')}.",
        f"Demand {s.get('demand','?')} confidence {s.get('demand_confidence','?')} risk {s.get('risk_score','?')}.",
        f"Action {s.get('reorder_action','?')} qty {s.get('reorder_qty','?')} EOQ {s.get('eoq_qty','?')}.",
        f"Supplier {s.get('supplier','?')} reliability {s.get('reliability','?')}.",
        f"Feedback {s.get('recommendation','?')}.",
        f"Consensus rounds {s.get('consensus_rounds',0)}.",
    ]
    if s.get('bullwhip_detected'):
        parts.append(f"Bullwhip ratio {s.get('bullwhip_ratio','?')}.")
    if s.get('environment_outcome'):
        e = s['environment_outcome']
        parts.append(f"Outcome stockout={e.get('stockout',False)} error={e.get('forecast_error_pct','?')}%.")
    return " ".join(parts)


def _meta(s: dict) -> dict:
    return {
        "product":          str(s.get("product", "")),
        "demand":           int(s.get("demand", 0) or 0),
        "demand_confidence":float(s.get("demand_confidence", 0) or 0),
        "risk_score":       float(s.get("risk_score", 0) or 0),
        "reorder_action":   str(s.get("reorder_action", "")),
        "reorder_qty":      int(s.get("reorder_qty", 0) or 0),
        "supplier":         str(s.get("supplier", "")),
        "recommendation":   str(s.get("recommendation", "")),
        "consensus_rounds": int(s.get("consensus_rounds", 0)),
        "bullwhip":         bool(s.get("bullwhip_detected", False)),
        "timestamp":        datetime.now().isoformat(),
    }


def save(state: dict):
    text = _text(state)
    meta = _meta(state)
    rid  = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    if _chroma_ok:
        try:
            _col.add(documents=[text], metadatas=[meta], ids=[rid])
            return
        except Exception:
            pass
    try:
        mem = json.load(open(JSON)) if os.path.exists(JSON) else []
    except Exception:
        mem = []
    mem.append({"id": rid, "text": text, "metadata": meta})
    json.dump(mem[-100:], open(JSON, "w"), indent=2)


def query(q: str, n: int = 5, product: str = None) -> list:
    if _chroma_ok:
        try:
            kw = {"query_texts": [q], "n_results": min(n, 10)}
            if product:
                kw["where"] = {"product": product}
            r   = _col.query(**kw)
            return [{"text": doc, "metadata": r["metadatas"][0][i],
                     "similarity": round(1 - r["distances"][0][i], 3)}
                    for i, doc in enumerate(r["documents"][0])]
        except Exception:
            pass
    try:
        mem = json.load(open(JSON)) if os.path.exists(JSON) else []
    except Exception:
        mem = []
    filtered = [m for m in mem if not product
                or m.get("metadata", {}).get("product") == product]
    return [{"text": m["text"], "metadata": m["metadata"], "similarity": 0.5}
            for m in filtered[-n:]]


def query_for_agent(agent: str, state: dict, n: int = 3) -> list:
    prod = state.get("product", "")
    if agent == "DemandAgent":
        q = f"{prod} demand {state.get('ml_baseline','')} risk {state.get('risk_score','')}"
    elif agent == "InventoryAgent":
        q = f"{prod} inventory stock {state.get('current_stock','')} eoq {state.get('eoq_qty','')}"
    elif agent == "SupplierAgent":
        q = f"{prod} supplier {state.get('urgency','')} qty {state.get('reorder_qty','')}"
    else:
        q = f"{prod} supplier {state.get('supplier','')} feedback"
    return query(q, n=n, product=prod or None)


def format_for_llm(results: list) -> str:
    if not results:
        return "No relevant past runs."
    lines = []
    for i, r in enumerate(results, 1):
        m = r.get("metadata", {})
        lines.append(
            f"[Run {i} sim={r.get('similarity',0):.2f}] "
            f"product={m.get('product','?')} demand={m.get('demand','?')} "
            f"risk={m.get('risk_score','?')} action={m.get('reorder_action','?')} "
            f"qty={m.get('reorder_qty','?')} supplier={m.get('supplier','?')} "
            f"feedback={m.get('recommendation','?')} "
            f"consensus_rounds={m.get('consensus_rounds','?')}"
        )
    return "\n".join(lines)


def stats() -> dict:
    if _chroma_ok:
        try:
            return {"total_runs": _col.count(), "backend": "ChromaDB"}
        except Exception:
            pass
    try:
        return {"total_runs": len(json.load(open(JSON))), "backend": "JSON"}
    except Exception:
        return {"total_runs": 0, "backend": "JSON"}
