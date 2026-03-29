"""
main.py  —  SupplyMind AI v3
CLI entry point.

Usage:
  python main.py                  # runs for Rice (default)
  python main.py --product "Milk"
  python main.py --all            # runs all 7 products
"""

import sys, os, argparse, json

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PRODUCTS = ["Rice", "Wheat Flour", "Milk", "Butter", "Ice Cream", "Cooking Oil", "Sugar"]


def main():
    parser = argparse.ArgumentParser(description="SupplyMind AI v3")
    parser.add_argument("--product", default="Rice", help="Product to run (default: Rice)")
    parser.add_argument("--all",     action="store_true", help="Run all 7 products")
    args = parser.parse_args()

    from llm.orchestrator import run_supply_chain

    if args.all:
        results = {}
        for p in PRODUCTS:
            print(f"\n{'#'*60}")
            print(f"#  {p}")
            print(f"{'#'*60}")
            try:
                results[p] = run_supply_chain(p)
            except Exception as e:
                print(f"  ❌ Failed: {e}")
                results[p] = {"error": str(e)}
        print(f"\n\n{'='*60}")
        print("SUMMARY")
        print(f"{'='*60}")
        for p, r in results.items():
            if "error" in r:
                print(f"  {p}: ERROR — {r['error']}")
                continue
            d   = r.get("demand", {})
            inv = r.get("inventory", {})
            sup = r.get("supplier", {})
            fb  = r.get("feedback", {})
            print(
                f"  {p}: demand={d.get('demand','?')} "
                f"action={inv.get('action','?')} qty={inv.get('reorder_qty','?')} "
                f"supplier={sup.get('supplier','?')} "
                f"feedback={fb.get('recommendation','?')} "
                f"consensus_rounds={r.get('consensus_rounds','?')} "
                f"bullwhip={r.get('bullwhip_detected','?')}"
            )
    else:
        product = args.product
        if product not in PRODUCTS:
            print(f"Unknown product '{product}'. Available: {', '.join(PRODUCTS)}")
            sys.exit(1)
        result = run_supply_chain(product)
        print(f"\n\nFINAL RESULT:\n{json.dumps(result, indent=2, default=str)}")


if __name__ == "__main__":
    main()
