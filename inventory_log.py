"""
inventory_log.py  —  SupplyMind AI v3
Persistent inventory movement log.
Every time InventoryAgent runs, it appends a record:
  - product, week, date, old_stock, demand_used, new_stock,
    reorder_qty, action, stockout, pending_reorder, confidence
This makes the inventory tab dynamic — you can see the full history
of how stock has moved week by week, and when stockouts occurred.
"""

import os, json
from datetime import datetime

BASE = os.path.dirname(os.path.abspath(__file__))
LOG  = os.path.join(BASE, "data", "inventory_log.json")


def load() -> list:
    try:
        return json.load(open(LOG)) if os.path.exists(LOG) else []
    except Exception:
        return []


def save(data: list):
    json.dump(data, open(LOG, "w"), indent=2)


def append_entry(product: str, week: int, old_stock: int, demand: int,
                 new_stock: int, reorder_qty: int, action: str,
                 stockout: bool, confidence: float,
                 eoq_qty: int = 0, supplier: str = ""):
    """Append one stock movement record."""
    entries = load()
    entries.append({
        "product":       product,
        "week":          week,
        "logged_at":     datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "old_stock":     old_stock,
        "demand_used":   demand,
        "new_stock":     new_stock,
        "reorder_qty":   reorder_qty,
        "eoq_qty":       eoq_qty,
        "action":        action,
        "stockout":      stockout,
        "confidence":    round(float(confidence), 2),
        "supplier":      supplier,
    })
    save(entries)


def get_product_log(product: str) -> list:
    return [e for e in load() if e.get("product", "").lower() == product.lower()]


def get_all_log() -> list:
    return load()


def clear_product_log(product: str):
    entries = [e for e in load() if e.get("product", "").lower() != product.lower()]
    save(entries)
