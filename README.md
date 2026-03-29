# SupplyMind AI v3

Autonomous multi-agent supply chain system with GradientBoosting demand forecasting,
EOQ optimization, real Random Forest models, multi-round consensus, bullwhip monitoring,
and a Streamlit dashboard.

---

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set your Groq API key (.env file)
echo "GROQ_API_KEY=your_key_here" > .env

# 3. Generate all data
python data/generate_data.py --fresh

# 4. Run dashboard
streamlit run app.py

# OR run CLI
python main.py --product "Rice"
python main.py --all
```

---

## Architecture

```
4 Agents (partial observability — each sees only its own data):

  DemandAgent     → reads sales CSV only
                  → GradientBoosting (11 features) + risk scoring
                  
  InventoryAgent  → reads inventory.csv only + receives demand result
                  → Real RandomForest + EOQ optimizer + lead time estimator
                  
  SupplierAgent   → reads suppliers.csv only + receives inventory context
                  → Real RandomForestClassifier → on_time_prob per supplier
                  
  FeedbackAgent   → reads performance.csv only + receives supplier name
                  → 20 records per supplier, EWA reliability update, bullwhip detection

AgentController:
  → Up to 3 decision cycles
  → Up to 3 consensus rounds per cycle
  → Bidirectional messaging (any agent → any agent)
  → Bullwhip monitor
  → Saves rich state to ChromaDB (or JSON fallback)
```

---

## V3 Feature List

| # | Feature |
|---|---------|
| 1 | GradientBoosting demand (11 features, replaces LinearRegression) |
| 2 | Real RF inventory (EOQ-based labels, not formula) |
| 3 | Real RF supplier (order_size, urgency, consecutive_failures) |
| 4 | EOQ optimizer (mathematical anchor for reorder qty) |
| 5 | Lead time estimator (ML-predicted, not fixed CSV) |
| 6 | Risk scoring (demand, trend, holiday risk → composite) |
| 7 | Multi-round consensus (max 3 rounds, majority vote) |
| 8 | performance.csv: 20 records per supplier (was 2) |
| 9 | Sales CSVs: 11 clean features (was 5) |
| 10 | Dynamic inventory stock tracking (updates per run) |
| 11 | holiday → holiday_days fix (0-5 scale) |
| 12 | generate_data.py backup protection (--fresh to skip) |
| 13 | Dashboard polish (risk gauge, bullwhip index, negotiation log) |
| 14 | Bidirectional agent communication |
| 15 | Multi-round negotiation with counter-proposals |
| 16 | AgentController (replaces linear orchestrator) |
| 17 | Decision cycles (up to 3 per run) |
| 18 | Rich shared memory (consensus_rounds, disagreements, outcomes) |
| 19 | Partial observability (each agent bounded to its own data) |
| 20 | Bullwhip Effect monitor + dashboard metric |

---

## Data Files

| File | Description |
|------|-------------|
| `data/sales_*.csv` | 7 products × 200 weeks × 11 features |
| `data/inventory.csv` | Current stock with dynamic tracking columns |
| `data/suppliers.csv` | 4 suppliers with reliability learning |
| `data/performance.csv` | 80 records (20 per supplier) |
| `data/inventory_training.csv` | 1200 rows, EOQ-based labels |
| `data/supplier_training.csv` | 1200 rows, probability-based labels |

---

## Products

Rice, Wheat Flour, Milk, Butter, Ice Cream, Cooking Oil, Sugar
(Chennai seasonal patterns, INR pricing)
