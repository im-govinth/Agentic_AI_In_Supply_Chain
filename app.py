"""
app.py  —  SupplyMind AI v3  —  Streamlit Dashboard
Run: streamlit run app.py
"""

import sys, os, json, time
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st

st.set_page_config(
    page_title="SupplyMind AI v3",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA     = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
PRODUCTS = ["Rice", "Wheat Flour", "Milk", "Butter", "Ice Cream", "Cooking Oil", "Sugar"]

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;700;800&family=DM+Sans:ital,wght@0,300;0,400;0,500;1,400&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #060811 !important;
    color: #e2e8f0;
}
.stApp { background: #060811 !important; }
.stApp::before {
    content: '';
    position: fixed; inset: 0;
    background:
        radial-gradient(ellipse 70% 50% at 15% 15%, rgba(99,102,241,0.07) 0%, transparent 60%),
        radial-gradient(ellipse 50% 40% at 85% 85%, rgba(16,185,129,0.05) 0%, transparent 60%),
        radial-gradient(ellipse 40% 60% at 55% 5%,  rgba(245,158,11,0.03) 0%, transparent 50%);
    pointer-events: none; z-index: 0;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: rgba(8,10,20,0.97) !important;
    border-right: 1px solid rgba(99,102,241,0.12) !important;
}
section[data-testid="stSidebar"] * { color: #94a3b8 !important; }
section[data-testid="stSidebar"] strong,
section[data-testid="stSidebar"] b { color: #e2e8f0 !important; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: transparent !important;
    gap: 2px;
    border-bottom: 1px solid rgba(255,255,255,0.06);
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: #475569 !important;
    font-family: 'Syne', sans-serif !important;
    font-size: 12.5px !important;
    font-weight: 600 !important;
    letter-spacing: 0.06em;
    padding: 10px 22px !important;
    border-radius: 8px 8px 0 0 !important;
    border: none !important;
    transition: all 0.2s;
}
.stTabs [aria-selected="true"] {
    background: rgba(99,102,241,0.1) !important;
    color: #818cf8 !important;
    border-bottom: 2px solid #6366f1 !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #4338ca 0%, #6d28d9 100%) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 13.5px !important;
    letter-spacing: 0.04em;
    padding: 11px 26px !important;
    box-shadow: 0 4px 20px rgba(79,70,229,0.3) !important;
    transition: all 0.22s !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 30px rgba(79,70,229,0.5) !important;
}

/* Selectbox */
.stSelectbox > div > div {
    background: rgba(12,15,28,0.9) !important;
    border: 1px solid rgba(99,102,241,0.2) !important;
    border-radius: 10px !important;
    color: #e2e8f0 !important;
}

/* Progress */
.stProgress > div > div { background: #4f46e5 !important; border-radius: 4px !important; }

/* Alerts */
.stSuccess { background: rgba(16,185,129,0.08) !important; border-color: rgba(16,185,129,0.25) !important; color: #6ee7b7 !important; border-radius: 10px !important; }
.stError   { background: rgba(239,68,68,0.08)  !important; border-color: rgba(239,68,68,0.25)  !important; border-radius: 10px !important; }
.stInfo    { background: rgba(99,102,241,0.08) !important; border-color: rgba(99,102,241,0.25) !important; border-radius: 10px !important; }

/* Expanders */
.streamlit-expanderHeader {
    background: rgba(12,15,28,0.7) !important;
    border-radius: 8px !important;
    font-family: 'Syne', sans-serif !important;
    font-size: 12.5px !important;
    color: #64748b !important;
    border: 1px solid rgba(99,102,241,0.12) !important;
}

.block-container { padding-top: 1.8rem !important; padding-bottom: 4rem !important; }

/* ── Components ── */

.page-title {
    font-family: 'Syne', sans-serif;
    font-size: 34px;
    font-weight: 800;
    letter-spacing: -0.025em;
    line-height: 1.1;
    background: linear-gradient(130deg, #f1f5f9 0%, #a5b4fc 45%, #6ee7b7 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 3px;
}
.page-sub {
    font-size: 11.5px;
    color: #334155;
    font-family: 'Space Mono', monospace;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 20px;
}

.kpi {
    background: rgba(12,15,28,0.88);
    border: 1px solid rgba(99,102,241,0.16);
    border-radius: 14px;
    padding: 18px 20px;
    position: relative;
    overflow: hidden;
    backdrop-filter: blur(10px);
}
.kpi::before {
    content:'';
    position:absolute;
    top:0;left:0;right:0;
    height:2px;
    background:linear-gradient(90deg,#4f46e5,#818cf8 50%,transparent);
}
.kpi-lbl {
    font-family:'Space Mono',monospace;
    font-size:9.5px;
    font-weight:700;
    letter-spacing:0.15em;
    text-transform:uppercase;
    color:#334155;
    margin-bottom:10px;
}
.kpi-val {
    font-family:'Syne',sans-serif;
    font-size:30px;
    font-weight:800;
    color:#f1f5f9;
    line-height:1;
    margin-bottom:5px;
}
.kpi-foot {
    font-size:11.5px;
    color:#334155;
}
.kpi-ico {
    position:absolute;
    top:14px;right:16px;
    font-size:20px;
    opacity:0.4;
}

.badge {
    display:inline-block;
    padding:2px 9px;
    border-radius:20px;
    font-size:10.5px;
    font-weight:700;
    font-family:'Space Mono',monospace;
    letter-spacing:0.04em;
}
.bg  { background:rgba(16,185,129,0.12);  color:#34d399; border:1px solid rgba(16,185,129,0.25); }
.by  { background:rgba(245,158,11,0.12);  color:#fbbf24; border:1px solid rgba(245,158,11,0.25); }
.br  { background:rgba(239,68,68,0.12);   color:#f87171; border:1px solid rgba(239,68,68,0.25);  }
.bb  { background:rgba(99,102,241,0.12);  color:#818cf8; border:1px solid rgba(99,102,241,0.25); }
.bt  { background:rgba(20,184,166,0.12);  color:#2dd4bf; border:1px solid rgba(20,184,166,0.25); }

.acard {
    background:rgba(10,12,22,0.92);
    border:1px solid rgba(99,102,241,0.13);
    border-radius:13px;
    padding:16px;
}
.aname {
    font-family:'Syne',sans-serif;
    font-size:11px;
    font-weight:700;
    letter-spacing:0.12em;
    text-transform:uppercase;
    color:#6366f1;
    margin-bottom:12px;
    padding-bottom:9px;
    border-bottom:1px solid rgba(99,102,241,0.12);
}
.arow {
    display:flex;
    justify-content:space-between;
    align-items:center;
    padding:5px 0;
    border-bottom:1px solid rgba(255,255,255,0.025);
}
.ak { color:#334155; font-size:10.5px; font-family:'Space Mono',monospace; }
.av { color:#cbd5e1; font-size:12.5px; font-weight:500; }
.areason {
    margin-top:11px;
    font-size:11px;
    color:#334155;
    line-height:1.65;
    font-style:italic;
    border-left:2px solid rgba(99,102,241,0.2);
    padding-left:9px;
}

.neg {
    background:rgba(8,10,20,0.85);
    border:1px solid rgba(99,102,241,0.1);
    border-left:3px solid #4f46e5;
    border-radius:0 10px 10px 0;
    padding:11px 15px;
    margin:7px 0;
    font-size:12px;
}
.neg-m { color:#334155; font-family:'Space Mono',monospace; font-size:10px; margin-bottom:5px; }
.neg-t { color:#94a3b8; line-height:1.55; }
.neg-o { color:#818cf8; font-size:10.5px; font-weight:700; margin-top:5px; font-family:'Space Mono',monospace; }

.bull {
    background:rgba(127,29,29,0.2);
    border:1px solid rgba(239,68,68,0.25);
    border-radius:11px;
    padding:13px 17px;
    color:#fca5a5;
    font-size:12.5px;
    line-height:1.6;
    margin:8px 0;
}

.sh {
    font-family:'Syne',sans-serif;
    font-size:10px;
    font-weight:700;
    letter-spacing:0.18em;
    text-transform:uppercase;
    color:#334155;
    margin:22px 0 13px;
    display:flex;
    align-items:center;
    gap:10px;
}
.sh::after {
    content:'';
    flex:1;
    height:1px;
    background:rgba(255,255,255,0.05);
}

.sup-card {
    background:rgba(10,12,22,0.88);
    border:1px solid rgba(99,102,241,0.12);
    border-radius:13px;
    padding:18px 22px;
    margin-bottom:10px;
}

.run-bar {
    background:rgba(16,185,129,0.07);
    border:1px solid rgba(16,185,129,0.18);
    border-radius:10px;
    padding:9px 18px;
    font-size:12px;
    color:#6ee7b7;
    font-family:'Space Mono',monospace;
    display:flex;
    flex-wrap:wrap;
    gap:20px;
    margin-bottom:6px;
}
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────
def safe_read(fname):
    p = os.path.join(DATA, fname)
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()

def gauge_html(val: float, label: str, color: str, w: int = 200) -> str:
    pct  = int(round(val * 100))
    fill = int(w * min(val, 1.0))
    return (
        f'<div style="margin:7px 0">'
        f'<div style="display:flex;justify-content:space-between;'
        f'font-family:Space Mono,monospace;font-size:10px;color:#334155;margin-bottom:4px">'
        f'<span>{label}</span>'
        f'<span style="color:{color};font-weight:700">{pct}%</span></div>'
        f'<div style="width:{w}px;height:5px;background:rgba(255,255,255,0.05);border-radius:4px;overflow:hidden">'
        f'<div style="width:{fill}px;height:5px;background:{color};border-radius:4px"></div>'
        f'</div></div>'
    )

def risk_col(s): return "#10b981" if s<0.3 else "#f59e0b" if s<0.6 else "#ef4444"
def risk_lbl(s): return "LOW" if s<0.3 else "MEDIUM" if s<0.6 else "HIGH"

def act_badge(a):
    m = {"REORDER_NORMAL":("NORMAL","bg"), "REORDER_URGENT":("URGENT","br"),
         "REORDER_CONSERVATIVE":("CONSERVATIVE","by"), "HOLD":("HOLD","bb")}
    l, c = m.get(a,(a,"bb"))
    return f'<span class="badge {c}">{l}</span>'

def rec_badge(r):
    m = {"APPROVE_SUPPLIER":("✓ APPROVED","bg"), "WARN_SUPPLIER":("⚠ WARNING","by"),
         "REJECT_SUPPLIER":("✕ REJECTED","br"), "HOLD":("HOLD","bb")}
    l, c = m.get(r,(r,"bb"))
    return f'<span class="badge {c}">{l}</span>'


# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        '<div style="font-family:Syne,sans-serif;font-size:19px;font-weight:800;'
        'background:linear-gradient(130deg,#818cf8,#6ee7b7);'
        '-webkit-background-clip:text;-webkit-text-fill-color:transparent;'
        'background-clip:text;margin-bottom:2px">SupplyMind AI</div>'
        '<div style="font-family:Space Mono,monospace;font-size:10px;'
        'letter-spacing:0.1em;color:#1e293b;text-transform:uppercase;'
        'margin-bottom:16px">Version 3.0 · Autonomous</div>',
        unsafe_allow_html=True
    )

    try:
        from llm.memory import backend, stats
        be, s = backend(), stats()
        ico = "🔵" if be == "ChromaDB" else "🟡"
        st.markdown(
            f'<div style="background:rgba(12,15,28,0.8);border:1px solid rgba(99,102,241,0.14);'
            f'border-radius:8px;padding:8px 12px;font-size:12px;margin:3px 0">'
            f'{ico} <b>{be}</b> · {s["total_runs"]} runs stored</div>',
            unsafe_allow_html=True)
    except Exception:
        st.markdown('<div style="color:#334155;font-size:12px">🟡 Memory offline</div>', unsafe_allow_html=True)

    try:
        from llm.llm_client import is_available
        ok = is_available()
        st.markdown(
            f'<div style="background:rgba(12,15,28,0.8);border:1px solid rgba(99,102,241,0.14);'
            f'border-radius:8px;padding:8px 12px;font-size:12px;margin:3px 0">'
            f'{"🟢 Groq LLM · Active" if ok else "🔴 Rule-based mode"}</div>',
            unsafe_allow_html=True)
    except Exception:
        pass

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        '<div style="font-family:Syne,sans-serif;font-size:10px;font-weight:700;'
        'letter-spacing:0.14em;text-transform:uppercase;color:#1e293b;margin-bottom:8px">'
        'Select Product</div>', unsafe_allow_html=True
    )
    product = st.selectbox("", PRODUCTS, label_visibility="collapsed")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        '<div style="font-family:Syne,sans-serif;font-size:10px;font-weight:700;'
        'letter-spacing:0.14em;text-transform:uppercase;color:#1e293b;margin-bottom:10px">'
        'v3 Capabilities</div>', unsafe_allow_html=True
    )
    feats = [
        ("🤖","GradientBoosting · 11 features"),("📦","Real RF Inventory + EOQ"),
        ("🏭","Real RF Supplier · on_time_prob"),("⚖️","Multi-round Consensus (3)"),
        ("📈","Bullwhip Effect Monitor"),       ("🎯","Composite Risk Scoring"),
        ("🔄","Up to 3 Decision Cycles"),       ("🔒","Partial Observability"),
        ("🧠","Vector Memory (ChromaDB)"),      ("💾","Dynamic Stock Tracking"),
    ]
    for ico, txt in feats:
        st.markdown(
            f'<div style="padding:6px 0;font-size:11.5px;color:#475569;'
            f'border-bottom:1px solid rgba(255,255,255,0.03);display:flex;gap:8px;align-items:center">'
            f'<span style="font-size:13px">{ico}</span>{txt}</div>',
            unsafe_allow_html=True
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        '<div style="font-size:10.5px;color:#4b2222;font-family:Space Mono,monospace;'
        'margin-bottom:4px;letter-spacing:0.04em">⚠ wipes forecast & inventory logs</div>',
        unsafe_allow_html=True
    )
    if st.button("↺  Regenerate All Data", use_container_width=True):
        with st.spinner("Regenerating..."):
            import subprocess
            r = subprocess.run(
                [sys.executable, os.path.join(DATA, "generate_data.py"), "--fresh"],
                capture_output=True, text=True, cwd=DATA
            )
        (st.success if r.returncode == 0 else st.error)(
            "Data regenerated!" if r.returncode == 0 else r.stderr[:200]
        )


# ── PAGE HEADER ───────────────────────────────────────────────────────────────
st.markdown(f'<div class="page-title">SupplyMind AI v3</div>', unsafe_allow_html=True)
st.markdown(
    f'<div class="page-sub">autonomous · {product} · 4 agents · multi-round consensus · bullwhip monitor</div>',
    unsafe_allow_html=True
)

tabs = st.tabs(["▶  Run Analysis", "📈  Sales", "📦  Inventory", "🏭  Suppliers", "🎯  Forecast", "📉  Accuracy", "🕑  History"])


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — RUN
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[0]:
    bc, ic = st.columns([2, 5])
    with bc:
        run = st.button("▶  Run AI Analysis", type="primary", use_container_width=True)
    with ic:
        st.markdown(
            '<div style="padding-top:9px;font-size:12px;color:#334155">'
            'Runs all 4 agents → consensus → bullwhip check → writes to memory</div>',
            unsafe_allow_html=True
        )

    if run:
        prog = st.progress(0, text="Initialising...")
        try:
            from llm.orchestrator import run_supply_chain
            prog.progress(15, text="DemandAgent — GradientBoosting forecast...")
            time.sleep(0.05)
            prog.progress(40, text="InventoryAgent — EOQ + RandomForest...")
            time.sleep(0.05)
            prog.progress(65, text="SupplierAgent — on_time_prob scoring...")
            time.sleep(0.05)
            prog.progress(85, text="FeedbackAgent — reliability + bullwhip...")
            time.sleep(0.05)
            result = run_supply_chain(product)
            prog.progress(100, text="Done!")
            time.sleep(0.25)
            prog.empty()
            st.session_state[f"r_{product}"] = result
        except Exception as e:
            prog.empty()
            st.error(f"Run failed: {e}")
            import traceback; st.code(traceback.format_exc())
            result = None

    result = st.session_state.get(f"r_{product}")

    if result:
        d   = result.get("demand",    {})
        inv = result.get("inventory", {})
        sup = result.get("supplier",  {})
        fb  = result.get("feedback",  {})
        bull_on    = result.get("bullwhip_detected", False)
        bull_ratio = float(result.get("bullwhip_ratio", 0))
        c_rounds   = result.get("consensus_rounds", 0)

        # run bar
        st.markdown(
            f'<div class="run-bar">'
            f'<span>✓ Done in <b>{result.get("elapsed_seconds","?")}s</b></span>'
            f'<span>Consensus <b>{c_rounds} round{"s" if c_rounds!=1 else ""}</b></span>'
            f'<span>Disagreements <b>{len(result.get("disagreements",[]))}</b></span>'
            f'<span>Bullwhip <b>{"⚠ Detected" if bull_on else "✓ Normal"}</b></span>'
            f'</div>', unsafe_allow_html=True
        )

        # ── KPIs ─────────────────────────────────────────────────────────────
        st.markdown('<div class="sh">Key Metrics</div>', unsafe_allow_html=True)
        k1,k2,k3,k4,k5 = st.columns(5)

        trend = d.get("trend", 0)
        tc    = "#10b981" if trend >= 0 else "#ef4444"
        k1.markdown(
            f'<div class="kpi"><div class="kpi-ico">📊</div>'
            f'<div class="kpi-lbl">Predicted Demand</div>'
            f'<div class="kpi-val">{d.get("demand","?"):,}</div>'
            f'<div class="kpi-foot">units &nbsp;<span style="color:{tc}">{"↑" if trend>=0 else "↓"} {abs(round(trend,0)):.0f}</span></div>'
            f'</div>', unsafe_allow_html=True
        )

        action = inv.get("action","?")
        k2.markdown(
            f'<div class="kpi"><div class="kpi-ico">📦</div>'
            f'<div class="kpi-lbl">Inventory Action</div>'
            f'<div style="margin:8px 0">{act_badge(action)}</div>'
            f'<div class="kpi-val" style="font-size:26px">{inv.get("reorder_qty",0):,}</div>'
            f'<div class="kpi-foot">units &nbsp;·&nbsp; EOQ {inv.get("eoq_qty","?")}</div>'
            f'</div>', unsafe_allow_html=True
        )

        otp = round(float(sup.get("on_time_prob",0))*100, 0)
        k3.markdown(
            f'<div class="kpi"><div class="kpi-ico">🏭</div>'
            f'<div class="kpi-lbl">Selected Supplier</div>'
            f'<div class="kpi-val" style="font-size:20px">{str(sup.get("supplier","?")).title()}</div>'
            f'<div class="kpi-foot">₹{int(sup.get("cost_per_100",0)):,}/100 &nbsp;·&nbsp; {otp:.0f}% on-time</div>'
            f'</div>', unsafe_allow_html=True
        )

        rec  = fb.get("recommendation","?")
        rc   = {"APPROVE_SUPPLIER":"#10b981","WARN_SUPPLIER":"#f59e0b","REJECT_SUPPLIER":"#ef4444"}.get(rec,"#818cf8")
        k4.markdown(
            f'<div class="kpi"><div class="kpi-ico">🔍</div>'
            f'<div class="kpi-lbl">Feedback</div>'
            f'<div style="margin:8px 0">{rec_badge(rec)}</div>'
            f'<div class="kpi-foot" style="color:{rc}">reliability → <b>{fb.get("new_reliability",0):.3f}</b></div>'
            f'</div>', unsafe_allow_html=True
        )

        rs  = d.get("risk_score", 0)
        bc2 = "#ef4444" if bull_on else "#10b981"
        k5.markdown(
            f'<div class="kpi"><div class="kpi-ico">⚡</div>'
            f'<div class="kpi-lbl">Risk / Bullwhip</div>'
            f'<div class="kpi-val" style="font-size:22px;color:{risk_col(rs)}">{risk_lbl(rs)}</div>'
            f'<div class="kpi-foot">Risk {int(rs*100)}% &nbsp;·&nbsp; '
            f'<span style="color:{bc2}">{"⚠" if bull_on else "✓"} {bull_ratio}×</span></div>'
            f'</div>', unsafe_allow_html=True
        )

        # ── Risk + Bullwhip ───────────────────────────────────────────────────
        st.markdown('<div class="sh">Risk & Bullwhip Analysis</div>', unsafe_allow_html=True)
        ra1, ra2 = st.columns(2)

        with ra1:
            flags = d.get("flags",[])
            flag_html = "".join([
                f'<span class="badge {"br" if any(x in f for x in ["HIGH","ANOMALY","RISK"]) else "by"}">{f}</span> '
                for f in flags
            ]) or '<span class="badge bg">ALL CLEAR</span>'
            st.markdown(
                f'<div class="kpi" style="padding:20px">'
                f'<div class="kpi-lbl" style="margin-bottom:14px">🎯 Composite Risk Score</div>'
                f'{gauge_html(rs, f"{risk_lbl(rs)} RISK", risk_col(rs), 320)}'
                f'<div style="margin-top:13px;display:flex;gap:7px;flex-wrap:wrap">{flag_html}</div>'
                f'<div style="margin-top:12px;font-size:11.5px;color:#334155;line-height:1.6">'
                f'{d.get("reasoning","")[:240]}</div>'
                f'</div>', unsafe_allow_html=True
            )

        with ra2:
            bc3  = "#ef4444" if bull_on else "#10b981"
            bfill= min(320, int(320 * bull_ratio / 3.0))
            st.markdown(
                f'<div class="kpi" style="padding:20px">'
                f'<div class="kpi-lbl" style="margin-bottom:14px">📈 Bullwhip Index</div>'
                f'<div style="display:flex;align-items:baseline;gap:10px;margin-bottom:14px">'
                f'<span style="font-family:Syne,sans-serif;font-size:44px;font-weight:800;color:{bc3}">{bull_ratio}×</span>'
                f'<span style="color:#334155;font-size:12px">amplification ratio</span></div>'
                f'<div style="width:320px;height:6px;background:rgba(255,255,255,0.05);border-radius:4px;margin-bottom:9px">'
                f'<div style="width:{bfill}px;height:6px;background:{bc3};border-radius:4px"></div></div>'
                f'<div style="font-size:11px;color:{bc3};font-family:Space Mono,monospace;font-weight:700;letter-spacing:0.04em">'
                f'{"⚠ AMPLIFIED — over-ordering detected" if bull_on else "✓ NORMAL — orders proportional to demand"}</div>'
                + (f'<div class="bull" style="margin-top:13px">'
                   f'<b>⚠ Bullwhip Amplification</b><br>'
                   f'Reorder ({inv.get("reorder_qty","?"):,}) is {bull_ratio}× demand ({d.get("demand","?"):,}). '
                   f'Reduce safety buffer or smooth order cadence.</div>' if bull_on else "")
                + f'</div>', unsafe_allow_html=True
            )

        # ── Agent Cards ───────────────────────────────────────────────────────
        st.markdown('<div class="sh">Agent Decisions</div>', unsafe_allow_html=True)
        a1,a2,a3,a4 = st.columns(4)

        with a1:
            st.markdown(
                f'<div class="acard">'
                f'<div class="aname">📊 DemandAgent</div>'
                f'<div class="arow"><span class="ak">FORECAST</span>'
                f'<span class="av" style="font-size:20px;font-weight:800;color:#818cf8">{d.get("demand","?"):,}</span></div>'
                f'<div class="arow"><span class="ak">GBM BASELINE</span>'
                f'<span class="av">{d.get("ml_baseline","?"):,}</span></div>'
                f'<div class="arow"><span class="ak">ADJUSTMENT</span>'
                f'<span class="av" style="color:#f59e0b;font-size:11px">{d.get("adjustment","none") or "none"}</span></div>'
                f'<div class="arow"><span class="ak">ANOMALY</span>'
                f'<span class="av">{"⚠ Yes" if d.get("anomaly") else "✓ No"}</span></div>'
                f'<div style="margin-top:11px">{gauge_html(d.get("confidence",0),"CONFIDENCE","#818cf8",180)}</div>'
                f'<div class="areason">{d.get("reasoning","")[:200]}</div>'
                f'</div>', unsafe_allow_html=True
            )

        with a2:
            st.markdown(
                f'<div class="acard">'
                f'<div class="aname">📦 InventoryAgent</div>'
                f'<div style="margin-bottom:9px">{act_badge(inv.get("action","?"))}</div>'
                f'<div class="arow"><span class="ak">REORDER QTY</span>'
                f'<span class="av" style="font-size:18px;font-weight:800;color:#818cf8">{inv.get("reorder_qty",0):,}</span></div>'
                f'<div class="arow"><span class="ak">EOQ ANCHOR</span>'
                f'<span class="av">{inv.get("eoq_qty","?"):,}</span></div>'
                f'<div class="arow"><span class="ak">RF BASELINE</span>'
                f'<span class="av">{inv.get("ml_baseline","?")}</span></div>'
                f'<div class="arow"><span class="ak">LEAD TIME EST</span>'
                f'<span class="av">{inv.get("estimated_lead_time","?")}d</span></div>'
                f'<div style="margin-top:11px">{gauge_html(inv.get("confidence",0),"CONFIDENCE","#818cf8",180)}</div>'
                f'<div class="areason">{inv.get("reasoning","")[:200]}</div>'
                f'</div>', unsafe_allow_html=True
            )

        with a3:
            alts = sup.get("alternatives",[])
            st.markdown(
                f'<div class="acard">'
                f'<div class="aname">🏭 SupplierAgent</div>'
                f'<div class="arow"><span class="ak">SELECTED</span>'
                f'<span class="av" style="font-size:15px;font-weight:800;color:#818cf8">{str(sup.get("supplier","?")).title()}</span></div>'
                f'<div class="arow"><span class="ak">STRATEGY</span>'
                f'<span class="av" style="font-size:11px">{sup.get("strategy","?").replace("_"," ")}</span></div>'
                f'<div class="arow"><span class="ak">COST/100</span>'
                f'<span class="av">₹{int(sup.get("cost_per_100",0)):,}</span></div>'
                f'<div class="arow"><span class="ak">DELIVERY</span>'
                f'<span class="av">{sup.get("delivery_time","?")}d</span></div>'
                f'<div class="arow"><span class="ak">ON-TIME PROB</span>'
                f'<span class="av" style="color:#10b981">{otp:.0f}%</span></div>'
                f'<div style="margin-top:11px">{gauge_html(sup.get("confidence",0),"CONFIDENCE","#818cf8",180)}</div>'
                + (f'<div style="margin-top:9px;font-size:11px;color:#1e293b">'
                   + "".join([f'<div style="padding:2px 0">↳ {a}</div>' for a in alts[:2]])
                   + '</div>' if alts else "")
                + f'</div>', unsafe_allow_html=True
            )

        with a4:
            bull_w = fb.get("bullwhip_warning", False)
            st.markdown(
                f'<div class="acard">'
                f'<div class="aname">🔍 FeedbackAgent</div>'
                f'<div style="margin-bottom:9px">{rec_badge(rec)}</div>'
                f'<div class="arow"><span class="ak">RELIABILITY</span>'
                f'<span class="av" style="font-size:18px;font-weight:800;color:{rc}">{fb.get("new_reliability",0):.3f}</span></div>'
                f'<div class="arow"><span class="ak">BULLWHIP WARN</span>'
                f'<span class="av" style="color:{"#ef4444" if bull_w else "#10b981"}">{"⚠ Yes" if bull_w else "✓ No"}</span></div>'
                f'<div style="margin-top:11px">{gauge_html(fb.get("confidence",0),"CONFIDENCE","#818cf8",180)}</div>'
                + (f'<div class="bull" style="margin-top:10px;font-size:11px">{fb.get("bullwhip_note","")}</div>'
                   if bull_w and fb.get("bullwhip_note") else "")
                + f'<div class="areason">{fb.get("reasoning","")[:200]}</div>'
                f'</div>', unsafe_allow_html=True
            )

        # ── Negotiation ───────────────────────────────────────────────────────
        neg_log  = result.get("negotiation_log",[])
        disagree = result.get("disagreements",[])

        if neg_log or disagree:
            st.markdown('<div class="sh">Consensus & Negotiation</div>', unsafe_allow_html=True)
            nc1, nc2 = st.columns([3, 2])
            with nc1:
                if neg_log:
                    for e in neg_log:
                        st.markdown(
                            f'<div class="neg">'
                            f'<div class="neg-m">ROUND {e.get("round","?")} · [{e.get("from","?")}] → [{e.get("to","?")}]</div>'
                            f'<div class="neg-t">{e.get("message","")[:230]}</div>'
                            f'<div class="neg-o">→ {e.get("outcome","?")}</div>'
                            f'</div>', unsafe_allow_html=True
                        )
                else:
                    st.markdown(
                        '<div style="color:#334155;font-size:13px;padding:14px">'
                        '✓ All agents agreed on first round.</div>',
                        unsafe_allow_html=True
                    )
            with nc2:
                if disagree:
                    for i, t in enumerate(disagree, 1):
                        st.markdown(
                            f'<div style="background:rgba(99,102,241,0.06);border-left:3px solid #4f46e5;'
                            f'padding:9px 13px;border-radius:0 8px 8px 0;font-size:12px;'
                            f'color:#818cf8;margin:6px 0">{i}. {t}</div>',
                            unsafe_allow_html=True
                        )
    else:
        st.markdown(
            '<div style="text-align:center;padding:80px 0">'
            '<div style="font-size:52px;margin-bottom:16px;opacity:0.3">🏭</div>'
            '<div style="font-family:Syne,sans-serif;font-size:18px;font-weight:700;color:#1e293b">'
            'Ready to run</div>'
            '<div style="color:#334155;font-size:13px;margin-top:6px">'
            'Click <b style="color:#818cf8">Run AI Analysis</b> above</div>'
            '</div>', unsafe_allow_html=True
        )


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — SALES
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[1]:
    fname = f"sales_{product.replace(' ','_').lower()}.csv"
    df    = safe_read(fname)
    if df.empty:
        st.warning("No data. Run: python data/generate_data.py")
    else:
        s1,s2,s3,s4 = st.columns(4)
        for col, lbl, val in [
            (s1,"Avg Weekly Sales",f"{df['sales'].mean():.0f}"),
            (s2,"Peak Sales",f"{df['sales'].max():,}"),
            (s3,"Min Sales",f"{df['sales'].min():,}"),
            (s4,"Holiday Weeks",f"{(df['holiday_days']>0).sum() if 'holiday_days' in df.columns else '?'}"),
        ]:
            col.markdown(
                f'<div class="kpi" style="padding:16px">'
                f'<div class="kpi-lbl">{lbl}</div>'
                f'<div class="kpi-val" style="font-size:26px">{val}</div>'
                f'</div>', unsafe_allow_html=True
            )

        st.markdown('<div class="sh">Weekly Sales Trend</div>', unsafe_allow_html=True)
        try:
            import plotly.graph_objects as go
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df["week"], y=df["sales"], mode="lines", name="Sales",
                line=dict(color="rgba(99,102,241,0.5)",width=1.2),
                fill="tozeroy", fillcolor="rgba(79,70,229,0.05)",
            ))
            fig.add_trace(go.Scatter(
                x=df["week"], y=df["rolling_avg_12wk"], mode="lines", name="12wk avg",
                line=dict(color="#10b981",width=2),
            ))
            fig.add_trace(go.Scatter(
                x=df["week"], y=df["rolling_avg_4wk"], mode="lines", name="4wk avg",
                line=dict(color="#f59e0b",width=1.5,dash="dot"),
            ))
            fig.update_layout(
                height=320, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#475569",family="DM Sans",size=11),
                xaxis=dict(gridcolor="rgba(255,255,255,0.04)",title="Week",color="#334155"),
                yaxis=dict(gridcolor="rgba(255,255,255,0.04)",title="Units",color="#334155"),
                legend=dict(orientation="h",yanchor="bottom",y=1.02,bgcolor="rgba(0,0,0,0)"),
                margin=dict(l=6,r=6,t=6,b=6), hovermode="x unified",
            )
            st.plotly_chart(fig, use_container_width=True)
        except ImportError:
            st.line_chart(df.set_index("week")[["sales","rolling_avg_12wk","rolling_avg_4wk"]])

        with st.expander("📋 Raw data (last 20 weeks)"):
            st.dataframe(df.tail(20), use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — INVENTORY
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[2]:
    inv_df = safe_read("inventory.csv")
    if inv_df.empty:
        st.warning("No inventory data.")
    else:
        st.markdown('<div class="sh">Current Stock Snapshot</div>', unsafe_allow_html=True)
        cols = st.columns(4)
        for i, (_, row) in enumerate(inv_df.iterrows()):
            stk  = int(row["current_stock"])
            lvl  = int(row.get("reorder_level", 100))
            pend = int(row.get("pending_reorder", 0))
            sc   = int(row.get("stockout_count", 0))
            rat  = stk / max(lvl, 1)
            c    = "#10b981" if rat > 1.5 else "#f59e0b" if rat > 1.0 else "#ef4444"
            st_lbl = "OK" if rat > 1.5 else "LOW" if rat > 1.0 else "CRITICAL"
            cols[i % 4].markdown(
                f'<div class="kpi" style="padding:14px;margin-bottom:10px">'
                f'<div class="kpi-lbl">{row["product"]}</div>'
                f'<div class="kpi-val" style="font-size:22px;color:{c}">{stk:,}</div>'
                f'{gauge_html(min(1.0, rat / 2.5), f"reorder@{lvl:,}", c, 140)}'
                f'<div style="display:flex;gap:8px;margin-top:8px;flex-wrap:wrap">'
                f'<span class="badge {"bg" if st_lbl=="OK" else "by" if st_lbl=="LOW" else "br"}">{st_lbl}</span>'
                f'{"<span class=\"badge by\">⏳ On Order: " + str(pend) + "</span>" if pend > 0 else ""}'
                f'{"<span class=\"badge br\">⚠ " + str(sc) + " stockouts</span>" if sc > 0 else ""}'
                f'</div>'
                f'</div>', unsafe_allow_html=True
            )

        # ── Inventory Movement Log ──────────────────────────────────────────
        st.markdown('<div class="sh">Inventory Movement Log</div>', unsafe_allow_html=True)
        try:
            from inventory_log import get_product_log, get_all_log
            all_logs = get_product_log(product)

            if not all_logs:
                st.markdown(
                    '<div style="background:rgba(12,15,28,0.7);border:1px dashed rgba(99,102,241,0.15);'
                    'border-radius:14px;padding:44px;text-align:center">'
                    '<div style="font-size:36px;opacity:0.2;margin-bottom:12px">📦</div>'
                    '<div style="font-family:Syne,sans-serif;font-size:16px;font-weight:700;color:#1e293b">'
                    f'No movement history for {product} yet</div>'
                    '<div style="color:#1e293b;font-size:12px;margin-top:8px">'
                    'Run the agents — every time stock changes, it is logged here permanently.</div>'
                    '</div>', unsafe_allow_html=True
                )
            else:
                # Summary stats
                total_demand  = sum(e["demand_used"]  for e in all_logs)
                total_reorder = sum(e["reorder_qty"]  for e in all_logs)
                stockouts     = sum(1 for e in all_logs if e.get("stockout"))
                latest        = all_logs[-1]

                s1, s2, s3, s4 = st.columns(4)
                for col, lbl, val, sc2 in [
                    (s1, "Weeks Logged",    str(len(all_logs)),        "#818cf8"),
                    (s2, "Total Demand",    f"{total_demand:,}",       "#10b981"),
                    (s3, "Total Reordered", f"{total_reorder:,}",      "#f59e0b"),
                    (s4, "Stockout Events", str(stockouts),            "#ef4444" if stockouts else "#334155"),
                ]:
                    col.markdown(
                        f'<div class="kpi" style="padding:14px">'
                        f'<div class="kpi-lbl">{lbl}</div>'
                        f'<div class="kpi-val" style="font-size:22px;color:{sc2}">{val}</div>'
                        f'</div>', unsafe_allow_html=True
                    )

                # Stock chart over time
                try:
                    import plotly.graph_objects as go
                    weeks_l  = [e["week"]      for e in all_logs]
                    old_stks = [e["old_stock"] for e in all_logs]
                    new_stks = [e["new_stock"] for e in all_logs]
                    reorders = [e["reorder_qty"] for e in all_logs]
                    so_weeks = [e["week"] for e in all_logs if e.get("stockout")]
                    so_stks  = [0] * len(so_weeks)

                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=weeks_l, y=old_stks, name="Stock Before",
                        line=dict(color="#818cf8", width=2), mode="lines+markers",
                        marker=dict(size=5),
                    ))
                    fig.add_trace(go.Scatter(
                        x=weeks_l, y=new_stks, name="Stock After",
                        line=dict(color="#10b981", width=2), mode="lines+markers",
                        marker=dict(size=5),
                    ))
                    fig.add_trace(go.Bar(
                        x=weeks_l, y=reorders, name="Reorder Qty",
                        marker_color="rgba(245,158,11,0.25)",
                        yaxis="y2",
                    ))
                    if so_weeks:
                        fig.add_trace(go.Scatter(
                            x=so_weeks, y=so_stks, name="⚠ Stockout",
                            mode="markers", marker=dict(color="#ef4444", size=12, symbol="x"),
                        ))
                    reorder_lvl = int(inv_df[inv_df["product"].str.lower() == product.lower()]["reorder_level"].values[0]) if not inv_df.empty else 300
                    fig.add_hline(y=reorder_lvl, line_color="rgba(239,68,68,0.35)",
                                  line_dash="dot", annotation_text=f"Reorder @ {reorder_lvl:,}")
                    fig.update_layout(
                        height=300, paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#475569", family="DM Sans", size=11),
                        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                                    bgcolor="rgba(0,0,0,0)"),
                        margin=dict(l=6, r=6, t=10, b=6),
                        yaxis=dict(gridcolor="rgba(255,255,255,0.04)", color="#334155",
                                   title="Stock Units"),
                        yaxis2=dict(overlaying="y", side="right", color="#f59e0b",
                                    title="Reorder Qty", showgrid=False),
                        xaxis=dict(gridcolor="rgba(255,255,255,0.04)", color="#334155",
                                   title="Week"),
                    )
                    st.plotly_chart(fig, use_container_width=True)
                except ImportError:
                    st.line_chart(pd.DataFrame(
                        {"Stock Before": old_stks, "Stock After": new_stks},
                        index=weeks_l
                    ))

                # Full movement table
                st.markdown('<div class="sh">Week-by-Week Detail</div>', unsafe_allow_html=True)
                ldf = pd.DataFrame(all_logs)[[
                    "week","logged_at","old_stock","demand_used","new_stock",
                    "reorder_qty","eoq_qty","action","supplier","stockout","confidence"
                ]].copy()
                ldf.columns = ["Week","Logged At","Stock Before","Demand","Stock After",
                               "Reorder Qty","EOQ","Action","Supplier","Stockout","Confidence"]
                ldf["Stockout"]     = ldf["Stockout"].apply(lambda x: "🚨 YES" if x else "—")
                ldf["Confidence"]   = ldf["Confidence"].apply(lambda x: f"{x:.0%}")
                ldf["Stock Before"] = ldf["Stock Before"].apply(lambda x: f"{int(x):,}")
                ldf["Stock After"]  = ldf["Stock After"].apply(lambda x: f"{int(x):,}")
                ldf["Reorder Qty"]  = ldf["Reorder Qty"].apply(lambda x: f"{int(x):,}")
                ldf["Supplier"]     = ldf["Supplier"].apply(lambda x: str(x).title() if x else "—")
                st.dataframe(ldf, use_container_width=True, hide_index=True)

        except ImportError as e:
            st.error(f"inventory_log not found: {e}")
        except Exception as e:
            st.error(f"Inventory log error: {e}")
            import traceback; st.code(traceback.format_exc())

        st.markdown('<div class="sh">Full Inventory Table</div>', unsafe_allow_html=True)
        st.dataframe(inv_df, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 — SUPPLIERS
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[3]:
    sup_df  = safe_read("suppliers.csv")
    perf_df = safe_read("performance.csv")
    if sup_df.empty:
        st.warning("No supplier data.")
    else:
        st.markdown('<div class="sh">Supplier Leaderboard</div>', unsafe_allow_html=True)
        for _, row in sup_df.sort_values("reliability",ascending=False).iterrows():
            rel   = float(row["reliability"])
            rc2   = "#10b981" if rel>0.88 else "#f59e0b" if rel>0.70 else "#ef4444"
            tc    = {"Premium":"bb","Balanced":"bg","Budget":"by","Risky":"br"}.get(row.get("tier",""),"bb")
            st.markdown(
                f'<div class="sup-card">'
                f'<div style="display:flex;justify-content:space-between;align-items:flex-start">'
                f'<div>'
                f'<div style="font-family:Syne,sans-serif;font-size:15px;font-weight:700;color:#e2e8f0;margin-bottom:7px">'
                f'{row["supplier"]} &nbsp;<span class="badge {tc}">{row.get("tier","")}</span></div>'
                f'<div style="display:flex;gap:22px;flex-wrap:wrap;font-size:12px;color:#334155">'
                f'<span>Cost <b style="color:#94a3b8">₹{int(row["cost_per_100"]):,}</b></span>'
                f'<span>Delivery <b style="color:#94a3b8">{int(row["delivery_time"])}d</b></span>'
                f'<span>Quality <b style="color:#94a3b8">{float(row["quality_score"]):.0%}</b></span>'
                f'<span>Orders <b style="color:#94a3b8">{int(row.get("total_orders",0))}</b></span>'
                f'<span>Consec.Fail <b style="color:{"#ef4444" if int(row.get("consecutive_failures",0))>1 else "#94a3b8"}">'
                f'{int(row.get("consecutive_failures",0))}</b></span>'
                f'</div></div>'
                f'<div style="text-align:right">'
                f'<div style="font-family:Syne,sans-serif;font-size:30px;font-weight:800;color:{rc2}">{rel:.0%}</div>'
                f'<div style="font-size:9px;color:#1e293b;font-family:Space Mono,monospace;letter-spacing:0.1em">RELIABILITY</div>'
                f'</div></div>'
                f'<div style="margin-top:12px">{gauge_html(rel,"reliability",rc2,360)}</div>'
                f'</div>', unsafe_allow_html=True
            )

        if not perf_df.empty:
            st.markdown('<div class="sh">Delivery Delay Distribution</div>', unsafe_allow_html=True)
            try:
                import plotly.express as px
                fig = px.box(perf_df, x="supplier", y="delivery_delay_days",
                             color="supplier", template="plotly_dark",
                             color_discrete_sequence=["#818cf8","#10b981","#f59e0b","#ef4444"])
                fig.update_layout(
                    height=280, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#475569",size=11), showlegend=False,
                    margin=dict(l=6,r=6,t=6,b=6),
                    xaxis=dict(gridcolor="rgba(255,255,255,0.04)"),
                    yaxis=dict(gridcolor="rgba(255,255,255,0.04)",title="Delay (days)"),
                )
                st.plotly_chart(fig, use_container_width=True)
            except ImportError:
                grp = perf_df.groupby("supplier")["delivery_delay_days"].mean().reset_index()
                st.bar_chart(grp.set_index("supplier"))


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 5 — ROLLING FORECAST
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[4]:
    try:
        from forecast_tracker import (
            product_entries, next_week, save_prediction,
            log_actual, accuracy_summary, week_date,
        )
        tracker_entries = product_entries(product)
        pending = [e for e in tracker_entries if e.get("actual_sales") is None]
        logged  = [e for e in tracker_entries if e.get("actual_sales") is not None]
        next_wk = next_week(product)
        sdf     = safe_read(f"sales_{product.replace(' ','_').lower()}.csv")

        st.markdown('<div class="sh">Rolling Forecast Loop</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div style="background:rgba(12,15,28,0.8);border:1px solid rgba(99,102,241,0.14);'
            f'border-radius:12px;padding:16px 20px;margin-bottom:18px;font-size:12.5px;'
            f'color:#475569;line-height:2">'
            f'<b style="color:#94a3b8">How it works:</b> '
            f'When you run the agents, a prediction is saved for <b style="color:#94a3b8">Week {next_wk}</b>. '
            f'You then enter the <b style="color:#94a3b8">actual sales</b> that happened — the system analyses '
            f'the gap and why, then <b style="color:#94a3b8">appends the real row to the CSV</b> '
            f'(all 11 features) so the next run trains on real data. The model gets smarter every week.</div>',
            unsafe_allow_html=True
        )

        if not pending:
            st.markdown(
                f'<div style="background:rgba(12,15,28,0.7);border:1px dashed rgba(99,102,241,0.18);'
                f'border-radius:16px;padding:50px;text-align:center">'
                f'<div style="font-size:40px;margin-bottom:14px;opacity:0.3">🔭</div>'
                f'<div style="font-family:Syne,sans-serif;font-size:17px;font-weight:700;color:#1e293b">'
                f'No pending prediction for {product}</div>'
                f'<div style="color:#1e293b;font-size:13px;margin-top:8px">'
                f'Run the agents first — a prediction for <b style="color:#475569">Week {next_wk} '
                f'({week_date(next_wk)})</b> will appear here.</div>'
                f'</div>', unsafe_allow_html=True
            )
        else:
            for entry in pending:
                wk_n  = entry["week"]
                wk_d  = entry["date"]
                pred  = entry["predicted_demand"]
                act   = entry.get("reorder_action","—")
                sup_s = str(entry.get("supplier","—")).title()
                conf  = int((entry.get("demand_confidence",0) or 0) * 100)
                risk  = float(entry.get("risk_score",0) or 0)
                eoq   = entry.get("eoq_qty",0)
                bull  = entry.get("bullwhip_detected", False)

                st.markdown(
                    f'<div class="kpi" style="padding:24px;margin-bottom:16px">'
                    f'<div style="font-family:Syne,sans-serif;font-size:18px;font-weight:800;'
                    f'color:#e2e8f0;margin-bottom:4px">Week {wk_n} Prediction</div>'
                    f'<div style="font-family:Space Mono,monospace;font-size:10px;color:#334155;'
                    f'letter-spacing:0.1em;margin-bottom:20px">{wk_d.upper()}</div>'
                    f'<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:14px">'
                    f'<div style="background:rgba(0,0,0,0.3);border:1px solid rgba(99,102,241,0.1);'
                    f'border-radius:10px;padding:14px;text-align:center">'
                    f'<div style="font-family:Space Mono,monospace;font-size:9px;color:#334155;'
                    f'letter-spacing:0.14em;text-transform:uppercase;margin-bottom:8px">Predicted Demand</div>'
                    f'<div style="font-family:Syne,sans-serif;font-size:32px;font-weight:800;color:#818cf8">{pred:,}</div>'
                    f'<div style="font-size:11px;color:#334155">units</div></div>'
                    f'<div style="background:rgba(0,0,0,0.3);border:1px solid rgba(99,102,241,0.1);'
                    f'border-radius:10px;padding:14px;text-align:center">'
                    f'<div style="font-family:Space Mono,monospace;font-size:9px;color:#334155;'
                    f'letter-spacing:0.14em;text-transform:uppercase;margin-bottom:8px">Reorder Decision</div>'
                    f'<div style="font-family:Syne,sans-serif;font-size:16px;font-weight:700;color:#e2e8f0">{act}</div>'
                    f'<div style="font-size:11px;color:#334155">EOQ = {eoq:,}</div></div>'
                    f'<div style="background:rgba(0,0,0,0.3);border:1px solid rgba(99,102,241,0.1);'
                    f'border-radius:10px;padding:14px;text-align:center">'
                    f'<div style="font-family:Space Mono,monospace;font-size:9px;color:#334155;'
                    f'letter-spacing:0.14em;text-transform:uppercase;margin-bottom:8px">Selected Supplier</div>'
                    f'<div style="font-family:Syne,sans-serif;font-size:16px;font-weight:700;color:#e2e8f0">{sup_s}</div>'
                    f'<div style="font-size:11px;color:{"#ef4444" if bull else "#334155"}">{"⚠ Bullwhip" if bull else "✓ Normal flow"}</div></div>'
                    f'<div style="background:rgba(0,0,0,0.3);border:1px solid rgba(99,102,241,0.1);'
                    f'border-radius:10px;padding:14px;text-align:center">'
                    f'<div style="font-family:Space Mono,monospace;font-size:9px;color:#334155;'
                    f'letter-spacing:0.14em;text-transform:uppercase;margin-bottom:8px">Confidence</div>'
                    f'<div style="font-family:Syne,sans-serif;font-size:32px;font-weight:800;'
                    f'color:{"#10b981" if conf>75 else "#f59e0b" if conf>50 else "#ef4444"}">{conf}%</div>'
                    f'<div style="font-size:11px;color:#334155">Risk {int(risk*100)}%</div></div>'
                    f'</div></div>', unsafe_allow_html=True
                )

                st.markdown('<div class="sh">Log Actual Sales for This Week</div>', unsafe_allow_html=True)
                st.markdown(
                    '<div style="font-size:12px;color:#334155;margin-bottom:14px">'
                    'Enter what actually happened. This row is appended to the CSV with all 11 features — '
                    'next prediction trains on this real data.</div>', unsafe_allow_html=True
                )

                with st.form(key=f"log_{wk_n}_{product}"):
                    r1a, r1b, r1c = st.columns(3)
                    actual_sales = r1a.number_input(
                        "Actual Sales (units)", min_value=0, value=int(pred), step=10)
                    last_price = float(round(sdf["price"].iloc[-1], 2)) if not sdf.empty else 100.0
                    actual_price = r1b.number_input(
                        "Actual Bulk Price (₹)", min_value=0.0, value=last_price, step=0.5, format="%.2f")
                    actual_hdays = r1c.number_input(
                        "Holiday Days (0–5)", min_value=0, max_value=5, value=1)

                    r2a, r2b, r2c = st.columns(3)
                    actual_promo = r2a.selectbox(
                        "Promotion this week?", [0, 1], format_func=lambda x: "Yes (1)" if x else "No (0)")
                    last_temp = float(round(sdf["temperature"].iloc[-1], 1)) if not sdf.empty else 32.0
                    actual_temp = r2b.number_input(
                        "Avg Temperature (°C)", min_value=10.0, max_value=50.0,
                        value=last_temp, step=0.5)
                    last_fuel = float(round(sdf["fuel_price"].iloc[-1], 2)) if not sdf.empty else 90.0
                    actual_fuel = r2c.number_input(
                        "Fuel Price (₹/L)", min_value=70.0, max_value=120.0,
                        value=last_fuel, step=0.5)

                    submitted = st.form_submit_button(
                        "✅  Log Actual & Analyse Gap", use_container_width=True)

                if submitted:
                    res     = log_actual(product, wk_n, int(actual_sales), float(actual_price),
                                         int(actual_hdays), int(actual_promo),
                                         float(actual_temp), float(actual_fuel))
                    gap     = res["gap_pct"]
                    gap_abs = abs(gap)
                    gc      = "#10b981" if gap_abs <= 5 else "#f59e0b" if gap_abs <= 15 else "#ef4444"

                    st.success(f"✅ Week {wk_n} logged! Row appended to {product} CSV. Next run forecasts Week {wk_n+1}.")
                    st.markdown(
                        f'<div class="kpi" style="padding:22px;margin-top:12px">'
                        f'<div style="font-family:Syne,sans-serif;font-size:15px;font-weight:700;'
                        f'color:#e2e8f0;margin-bottom:16px">Forecast Accuracy — Week {wk_n}</div>'
                        f'<div style="display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-bottom:16px">'
                        f'<div style="background:rgba(0,0,0,0.3);border:1px solid rgba(99,102,241,0.1);'
                        f'border-radius:10px;padding:14px;text-align:center">'
                        f'<div style="font-family:Space Mono,monospace;font-size:9px;color:#334155;'
                        f'letter-spacing:0.14em;text-transform:uppercase;margin-bottom:6px">Predicted</div>'
                        f'<div style="font-family:Syne,sans-serif;font-size:28px;font-weight:800;color:#818cf8">'
                        f'{res["predicted"]:,}</div></div>'
                        f'<div style="background:rgba(0,0,0,0.3);border:1px solid rgba(99,102,241,0.1);'
                        f'border-radius:10px;padding:14px;text-align:center">'
                        f'<div style="font-family:Space Mono,monospace;font-size:9px;color:#334155;'
                        f'letter-spacing:0.14em;text-transform:uppercase;margin-bottom:6px">Actual</div>'
                        f'<div style="font-family:Syne,sans-serif;font-size:28px;font-weight:800;color:#10b981">'
                        f'{int(actual_sales):,}</div></div>'
                        f'<div style="background:rgba(0,0,0,0.3);border:1px solid rgba(99,102,241,0.1);'
                        f'border-radius:10px;padding:14px;text-align:center">'
                        f'<div style="font-family:Space Mono,monospace;font-size:9px;color:#334155;'
                        f'letter-spacing:0.14em;text-transform:uppercase;margin-bottom:6px">Gap</div>'
                        f'<div style="font-family:Syne,sans-serif;font-size:28px;font-weight:800;color:{gc}">'
                        f'{gap:+.1f}%</div></div>'
                        f'</div>'
                        f'<div style="background:rgba(0,0,0,0.25);border:1px solid rgba(99,102,241,0.1);'
                        f'border-left:3px solid #4f46e5;border-radius:0 10px 10px 0;'
                        f'padding:14px 16px;font-size:12.5px;color:#64748b;line-height:1.8">'
                        f'{res["analysis"]}</div>'
                        f'</div>', unsafe_allow_html=True
                    )
                    st.rerun()

        # Past logged weeks table
        if logged:
            st.markdown('<div class="sh">Past Logged Weeks</div>', unsafe_allow_html=True)
            ldf = pd.DataFrame(logged)[[
                "week","date","predicted_demand","actual_sales","gap_pct","analysis"
            ]].copy()
            ldf.columns = ["Week","Date","Predicted","Actual","Gap %","Analysis"]
            ldf["Gap %"] = ldf["Gap %"].apply(lambda x: f"{x:+.1f}%")
            ldf["Predicted"] = ldf["Predicted"].apply(lambda x: f"{int(x):,}")
            ldf["Actual"]    = ldf["Actual"].apply(lambda x: f"{int(x):,}")
            st.dataframe(ldf, use_container_width=True, hide_index=True)

    except ImportError as e:
        st.error(f"forecast_tracker not found: {e}")
    except Exception as e:
        st.error(f"Forecast tab error: {e}")
        import traceback; st.code(traceback.format_exc())


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 6 — ACCURACY TRACKER
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[5]:
    try:
        from forecast_tracker import accuracy_summary, product_entries
        all_entries = product_entries(product)
        logged6     = [e for e in all_entries if e.get("actual_sales") is not None]

        st.markdown('<div class="sh">Forecast Accuracy Over Time</div>', unsafe_allow_html=True)

        if not logged6:
            st.markdown(
                '<div style="background:rgba(12,15,28,0.7);border:1px dashed rgba(99,102,241,0.15);'
                'border-radius:16px;padding:60px;text-align:center">'
                '<div style="font-size:40px;margin-bottom:14px;opacity:0.25">📉</div>'
                '<div style="font-family:Syne,sans-serif;font-size:17px;font-weight:700;color:#1e293b">'
                'No accuracy data yet</div>'
                '<div style="color:#1e293b;font-size:13px;margin-top:8px;line-height:2">'
                'Run agents → Log actual sales in the Forecast tab<br>'
                'Charts and statistics will appear here automatically</div>'
                '</div>', unsafe_allow_html=True
            )
        else:
            acc = accuracy_summary(product)

            a1, a2, a3, a4 = st.columns(4)
            for col, lbl, val, sc in [
                (a1, "Weeks Logged",   str(acc.get("total_logged", 0)),              "#818cf8"),
                (a2, "Avg Abs Error",  f"{acc.get('avg_abs_error', 0):.1f}%",        "#f59e0b"),
                (a3, "Within 5%",      f"{acc.get('within_5pct',0)} / {acc.get('total_logged',0)}", "#10b981"),
                (a4, "Within 10%",     f"{acc.get('within_10pct',0)} / {acc.get('total_logged',0)}", "#6ee7b7"),
            ]:
                col.markdown(
                    f'<div class="kpi" style="padding:16px">'
                    f'<div class="kpi-lbl">{lbl}</div>'
                    f'<div class="kpi-val" style="font-size:26px;color:{sc}">{val}</div>'
                    f'</div>', unsafe_allow_html=True
                )

            weeks6  = [e["week"]             for e in logged6]
            preds6  = [e["predicted_demand"] for e in logged6]
            acts6   = [e["actual_sales"]     for e in logged6]
            gaps6   = [e["gap_pct"]          for e in logged6]

            try:
                import plotly.graph_objects as go
                from plotly.subplots import make_subplots

                fig = make_subplots(rows=1, cols=2,
                    subplot_titles=["Predicted vs Actual", "Gap % per Week"])

                fig.add_trace(go.Scatter(
                    x=weeks6, y=preds6, name="Predicted",
                    line=dict(color="#818cf8", width=2), mode="lines+markers",
                    marker=dict(size=6),
                ), row=1, col=1)
                fig.add_trace(go.Scatter(
                    x=weeks6, y=acts6, name="Actual",
                    line=dict(color="#10b981", width=2), mode="lines+markers",
                    marker=dict(size=6),
                ), row=1, col=1)
                fig.add_trace(go.Scatter(
                    x=weeks6, y=preds6, fill=None, mode="lines",
                    line=dict(color="rgba(0,0,0,0)"), showlegend=False,
                ), row=1, col=1)
                fig.add_trace(go.Scatter(
                    x=weeks6, y=acts6, fill="tonexty",
                    fillcolor="rgba(239,68,68,0.06)", mode="lines",
                    line=dict(color="rgba(0,0,0,0)"), showlegend=False,
                ), row=1, col=1)

                bar_cols = ["#10b981" if abs(g) <= 5 else "#f59e0b" if abs(g) <= 15 else "#ef4444"
                            for g in gaps6]
                fig.add_trace(go.Bar(
                    x=weeks6, y=gaps6, name="Gap %",
                    marker_color=bar_cols, showlegend=False,
                ), row=1, col=2)
                fig.add_hline(y=0,  line_color="rgba(255,255,255,0.08)", row=1, col=2)
                fig.add_hline(y=5,  line_color="rgba(16,185,129,0.3)",  line_dash="dot", row=1, col=2)
                fig.add_hline(y=-5, line_color="rgba(16,185,129,0.3)",  line_dash="dot", row=1, col=2)

                fig.update_layout(
                    height=340, paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#475569", family="DM Sans", size=11),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02,
                                bgcolor="rgba(0,0,0,0)"),
                    margin=dict(l=6, r=6, t=28, b=6),
                )
                for r in [1]:
                    for c in [1, 2]:
                        fig.update_xaxes(gridcolor="rgba(255,255,255,0.04)",
                                         color="#334155", row=r, col=c)
                        fig.update_yaxes(gridcolor="rgba(255,255,255,0.04)",
                                         color="#334155", row=r, col=c)
                st.plotly_chart(fig, use_container_width=True)

            except ImportError:
                st.line_chart(
                    pd.DataFrame({"Predicted": preds6, "Actual": acts6}, index=weeks6)
                )

            # Best / worst callout
            best  = acc.get("best_week",  {})
            worst = acc.get("worst_week", {})
            if best and worst:
                bc, wc = st.columns(2)
                bc.markdown(
                    f'<div class="kpi" style="padding:16px;border-color:rgba(16,185,129,0.25)">'
                    f'<div class="kpi-lbl">🏆 Best Forecast</div>'
                    f'<div style="font-family:Syne,sans-serif;font-size:20px;font-weight:700;'
                    f'color:#10b981">Week {best.get("week","?")} — {abs(best.get("gap_pct",0)):.1f}% off</div>'
                    f'<div style="font-size:12px;color:#334155;margin-top:4px">'
                    f'Predicted {best.get("predicted_demand","?"):,} · Actual {best.get("actual_sales","?"):,}'
                    f'</div></div>', unsafe_allow_html=True
                )
                wc.markdown(
                    f'<div class="kpi" style="padding:16px;border-color:rgba(239,68,68,0.2)">'
                    f'<div class="kpi-lbl">📌 Worst Forecast</div>'
                    f'<div style="font-family:Syne,sans-serif;font-size:20px;font-weight:700;'
                    f'color:#ef4444">Week {worst.get("week","?")} — {abs(worst.get("gap_pct",0)):.1f}% off</div>'
                    f'<div style="font-size:12px;color:#334155;margin-top:4px">'
                    f'Predicted {worst.get("predicted_demand","?"):,} · Actual {worst.get("actual_sales","?"):,}'
                    f'</div></div>', unsafe_allow_html=True
                )

    except ImportError as e:
        st.error(f"forecast_tracker not found: {e}")
    except Exception as e:
        st.error(f"Accuracy tab error: {e}")
        import traceback; st.code(traceback.format_exc())


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 7 — HISTORY
# ═══════════════════════════════════════════════════════════════════════════════
with tabs[6]:
    st.markdown('<div class="sh">Memory Store — Past Runs</div>', unsafe_allow_html=True)
    try:
        from llm.memory import query, stats as mem_stats
        s = mem_stats()
        st.markdown(
            f'<div style="font-size:12.5px;color:#334155;margin-bottom:16px">'
            f'<b style="color:#818cf8">{s["total_runs"]}</b> runs in '
            f'<b style="color:#818cf8">{s["backend"]}</b></div>',
            unsafe_allow_html=True
        )
        if s["total_runs"] > 0:
            recent = query(f"{product} demand", n=10, product=product)
            if not recent:
                recent = query(product, n=10)
            for i, r in enumerate(recent, 1):
                m  = r.get("metadata",{})
                ac = m.get("reorder_action","?")
                rc3= m.get("recommendation","?")
                with st.expander(
                    f"Run {i} · {m.get('product','?')} · "
                    f"{m.get('timestamp','')[:16]} · demand={m.get('demand','?')} · {ac}"
                ):
                    h1,h2,h3,h4 = st.columns(4)
                    h1.metric("Demand",   m.get("demand","?"))
                    h2.metric("Action",   ac)
                    h3.metric("Supplier", m.get("supplier","?"))
                    h4.metric("Feedback", rc3)
                    st.markdown(
                        f'<div style="background:rgba(10,12,22,0.8);border-radius:8px;'
                        f'padding:12px;font-size:11.5px;color:#334155;margin-top:8px;line-height:1.6">'
                        f'{r.get("text","")[:360]}</div>', unsafe_allow_html=True
                    )
        else:
            st.info("No runs yet. Run the analysis to build history.")
    except Exception as e:
        st.error(f"Memory error: {e}")
