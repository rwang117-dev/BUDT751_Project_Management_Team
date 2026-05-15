"""
ProjectShield – IT Project Risk Intelligence Platform
Powered by real software project data from medium-sized IT companies.
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import requests
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ──────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="ProjectShield | IT Risk Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&family=JetBrains+Mono:wght@400;600&display=swap');
:root {
  --bg:        #0d0f14;
  --surface:   #151820;
  --surface2:  #1c2030;
  --border:    #252a3a;
  --accent:    #4f8ef7;
  --accent2:   #7c3aed;
  --high:      #ef4444;
  --medium:    #eab308;
  --low:       #22c55e;
  --text:      #e2e8f0;
  --muted:     #64748b;
  --font-head: 'DM Serif Display', serif;
  --font-body: 'DM Sans', sans-serif;
  --font-mono: 'JetBrains Mono', monospace;
}
html, body, [class*="css"] {
  background-color: var(--bg) !important;
  color: var(--text) !important;
  font-family: var(--font-body) !important;
}
.stApp { background: var(--bg); }
[data-testid="stSidebar"] {
  background: var(--surface) !important;
  border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] * { color: var(--text) !important; }
h1, h2, h3 { font-family: var(--font-head) !important; }
.stButton > button {
  background: linear-gradient(135deg, var(--accent), var(--accent2)) !important;
  color: white !important;
  border: none !important;
  border-radius: 8px !important;
  font-family: var(--font-body) !important;
  font-weight: 600 !important;
  padding: 0.6rem 1.6rem !important;
  transition: transform 0.15s, box-shadow 0.15s !important;
}
.stButton > button:hover {
  transform: translateY(-2px) !important;
  box-shadow: 0 8px 25px rgba(79,142,247,0.35) !important;
}
[data-testid="stMetric"] {
  background: var(--surface2) !important;
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
  padding: 1rem !important;
}
.stTabs [data-baseweb="tab-list"] {
  background: var(--surface) !important;
  border-radius: 10px !important;
}
.stTabs [data-baseweb="tab"] {
  color: var(--muted) !important;
  font-family: var(--font-body) !important;
  font-weight: 500 !important;
}
.stTabs [aria-selected="true"] {
  color: var(--accent) !important;
  border-bottom: 2px solid var(--accent) !important;
}
.stDataFrame { border-radius: 10px !important; }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# CONSTANTS
# ──────────────────────────────────────────────
BASE      = Path(__file__).parent
DATA_FILE = BASE / "Software_Projects_Data_from_Medium-Sized_IT_Companies.csv"

DOMAIN_MAP  = {1: "E-Commerce", 2: "Healthcare", 3: "Education", 4: "Finance"}
RISK_MAP    = {1: "Low", 2: "Medium", 3: "High"}
RISK_COLORS = {"High": "#ef4444", "Medium": "#eab308", "Low": "#22c55e"}
RISK_ICONS  = {"High": "🔴", "Medium": "🟡", "Low": "🟢"}
RISK_DESC   = {
    "High":   "Significant risk exposure. This project shows patterns consistent with delays and budget overruns. Immediate mitigation action is recommended.",
    "Medium": "Moderate risk profile. Some warning indicators are present. Apply targeted controls and increase monitoring frequency.",
    "Low":    "Well-controlled project. Risk indicators are favourable. Maintain current governance and capture lessons learned.",
}

# ──────────────────────────────────────────────
# LOAD & TRAIN MODEL
# ──────────────────────────────────────────────
@st.cache_resource
def load_model():
    df = pd.read_csv(DATA_FILE)
    df.columns = [c.lstrip('\ufeff') for c in df.columns]

    feature_cols = ["Domain", "Mobile", "Desktop", "Web", "IoT",
                    "Date_Difference", "Expected Team Size", "Expected Budget"]
    X = df[feature_cols]
    y = df["Risk"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    clf = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
    clf.fit(X_train, y_train)

    y_pred    = clf.predict(X_test)
    acc       = accuracy_score(y_test, y_pred)
    report    = classification_report(y_test, y_pred, output_dict=True)
    cm        = confusion_matrix(y_test, y_pred, labels=[1, 2, 3])
    fi        = dict(zip(feature_cols, clf.feature_importances_))
    fi_sorted = dict(sorted(fi.items(), key=lambda x: -x[1]))

    return clf, acc, report, cm, fi_sorted, len(df)

clf, model_acc, report, cm, fi, n_total = load_model()

FEATURE_LABELS = {
    "Date_Difference":    "Schedule Variance (days)",
    "Expected Budget":    "Expected Budget (USD)",
    "Expected Team Size": "Team Size",
    "Domain":             "Industry Domain",
    "Mobile":             "Mobile Platform",
    "Web":                "Web Platform",
    "Desktop":            "Desktop Platform",
    "IoT":                "IoT Component",
}

def predict(domain, mobile, desktop, web, iot, date_diff, team_size, budget):
    row = pd.DataFrame([{
        "Domain": domain, "Mobile": mobile, "Desktop": desktop,
        "Web": web, "IoT": iot, "Date_Difference": date_diff,
        "Expected Team Size": team_size, "Expected Budget": budget
    }])
    pred_num   = clf.predict(row)[0]
    proba      = clf.predict_proba(row)[0]
    pred_label = RISK_MAP[pred_num]
    proba_dict = {RISK_MAP[clf.classes_[i]]: round(float(p) * 100, 1)
                  for i, p in enumerate(proba)}
    return pred_label, proba_dict

def call_claude(messages, system_prompt, api_key):
    """Call OpenAI API with user-supplied key."""
    try:
        openai_messages = [{"role": "system", "content": system_prompt}]
        for m in messages:
            openai_messages.append({"role": m["role"], "content": m["content"]})

        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            json={
                "model": "gpt-4o-mini",
                "max_tokens": 1024,
                "temperature": 0.7,
                "messages": openai_messages,
            },
            timeout=30,
        )
        data = resp.json()
        if resp.status_code != 200:
            err = data.get("error", {}).get("message", "Unknown error")
            return f"⚠️ API error ({resp.status_code}): {err}"
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError):
            return "No response received. Please try again."
    except requests.exceptions.Timeout:
        return "⚠️ Request timed out. Please try again."
    except Exception as e:
        return f"⚠️ Error: {str(e)}"

# ──────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:1.5rem 0 1rem;'>
      <div style='font-size:2.5rem;'>🛡️</div>
      <div style='font-family:var(--font-head);font-size:1.4rem;color:#e2e8f0;'>ProjectShield</div>
      <div style='font-size:0.72rem;color:#64748b;letter-spacing:0.15em;text-transform:uppercase;'>IT Risk Intelligence</div>
    </div>
    <hr style='border-color:#252a3a;margin:0.5rem 0 1.5rem;'>
    """, unsafe_allow_html=True)

    NAV_OPTIONS = [
        "🏠  Home",
        "🔮  Risk Predictor",
        "📊  Model Insights",
        "📋  Batch Analysis",
        "🤖  AI PM Assistant",
    ]
    if "nav_radio" not in st.session_state:
        st.session_state["nav_radio"] = NAV_OPTIONS[0]
    st.radio("Navigation", NAV_OPTIONS, key="nav_radio", label_visibility="collapsed")

    st.markdown(f"""
    <hr style='border-color:#252a3a;margin:1.5rem 0;'>
    <div style='font-size:0.75rem;color:#64748b;text-align:center;'>
      <div>Model Accuracy</div>
      <div style='font-size:1.5rem;color:#4f8ef7;font-family:var(--font-mono);font-weight:700;'>{model_acc*100:.1f}%</div>
      <div style='margin-top:0.2rem;'>3-Class · {n_total} real IT projects</div>
      <div>Random Forest · 200 trees</div>
    </div>
    <hr style='border-color:#252a3a;margin:1.5rem 0;'>
    """, unsafe_allow_html=True)

    st.markdown("<div style='font-size:0.75rem;color:#64748b;text-transform:uppercase;letter-spacing:0.1em;margin-bottom:0.5rem;'>OpenAI API Key</div>", unsafe_allow_html=True)
    api_key_input = st.text_input(
        "API Key",
        type="password",
        placeholder="sk-...",
        label_visibility="collapsed",
        help="Your OpenAI API key from platform.openai.com. Never stored."
    )
    if api_key_input:
        st.session_state["api_key"] = api_key_input
        st.markdown("<div style='color:#22c55e;font-size:0.75rem;margin-top:0.3rem;'>✓ API key set — AI features enabled</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div style='color:#64748b;font-size:0.75rem;margin-top:0.3rem;'>Enter key to enable AI features</div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
# PAGE 1 – HOME
# ══════════════════════════════════════════════════════════
if st.session_state.get("nav_radio", "🏠  Home") == "🏠  Home":

    st.markdown("""
    <div style='background:linear-gradient(135deg,#151820 0%,#0d0f14 50%,#0f1420 100%);
      border:1px solid #252a3a;border-radius:20px;padding:4rem 3rem 3rem;
      margin-bottom:2rem;position:relative;overflow:hidden;'>
      <div style='position:absolute;top:-60px;right:-60px;width:300px;height:300px;
        background:radial-gradient(circle,rgba(79,142,247,0.12) 0%,transparent 70%);border-radius:50%;'></div>
      <div style='position:relative;z-index:1;'>
        <div style='display:inline-block;background:rgba(79,142,247,0.1);border:1px solid rgba(79,142,247,0.3);
          color:#4f8ef7;font-size:0.75rem;font-weight:600;letter-spacing:0.15em;text-transform:uppercase;
          padding:0.35rem 1rem;border-radius:999px;margin-bottom:1.5rem;'>
          IT Projects · Real Data · AI-Powered
        </div>
        <h1 style='font-family:var(--font-head);font-size:clamp(2.2rem,4vw,3.5rem);color:#e2e8f0;
          line-height:1.15;margin:0 0 1rem;'>
          Predict IT Project Risk<br><span style="color:#4f8ef7;">Before It Becomes a Crisis</span>
        </h1>
        <p style='font-size:1.05rem;color:#94a3b8;max-width:600px;line-height:1.75;margin:0;'>
          ProjectShield uses a Random Forest model trained on real software project outcomes from
          medium-sized IT companies to classify project risk — giving project managers the foresight
          to act before deadlines slip and budgets overrun.
        </p>
      </div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    for col, (val, label) in zip([c1, c2, c3, c4], [
        ("861",  "Real IT Projects"),
        (f"{model_acc*100:.0f}%", "Model Accuracy"),
        ("3",    "Risk Tiers"),
        ("4",    "Industry Domains"),
    ]):
        col.markdown(f"""
        <div style='background:var(--surface);border:1px solid var(--border);
          border-radius:12px;padding:1.5rem;text-align:center;'>
          <div style='font-family:var(--font-head);font-size:2rem;color:#4f8ef7;'>{val}</div>
          <div style='font-size:0.8rem;color:#64748b;margin-top:0.25rem;'>{label}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### ✦ Platform Features")
    f1, f2, f3, f4 = st.columns(4)
    for col, (icon, title, desc) in zip([f1, f2, f3, f4], [
        ("🔮", "Risk Predictor",  "Enter your project details and get an instant risk classification with confidence scores."),
        ("📊", "Model Insights",  "Feature importances, confusion matrix, and per-class performance metrics."),
        ("📋", "Batch Analysis",  "Upload a CSV to score your entire project portfolio in one click."),
        ("🤖", "AI PM Assistant", "Chat with an AI project management expert about risk, mitigation, and best practices."),
    ]):
        col.markdown(f"""
        <div style='background:var(--surface);border:1px solid var(--border);
          border-radius:16px;padding:1.75rem;height:100%;'>
          <div style='font-size:2rem;margin-bottom:0.75rem;'>{icon}</div>
          <div style='font-family:var(--font-head);font-size:1.05rem;margin-bottom:0.5rem;color:#e2e8f0;'>{title}</div>
          <div style='font-size:0.85rem;color:#64748b;line-height:1.6;'>{desc}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### ✦ Risk Tier Framework")
    t1, t2, t3 = st.columns(3)
    for col, (label, icon, color, desc) in zip([t1, t2, t3], [
        ("High",   "🔴", "#ef4444", "Significant risk. Patterns indicate high probability of delay or overrun. Act now."),
        ("Medium", "🟡", "#eab308", "Moderate risk. Some warning indicators present. Apply targeted controls."),
        ("Low",    "🟢", "#22c55e", "Well-controlled. Risk indicators are favourable. Maintain governance."),
    ]):
        col.markdown(f"""
        <div style='background:var(--surface);border:1px solid {color}33;
          border-top:3px solid {color};border-radius:12px;padding:1.5rem;'>
          <div style='font-size:1.5rem;margin-bottom:0.5rem;'>{icon}</div>
          <div style='color:{color};font-weight:700;font-size:1rem;margin-bottom:0.5rem;'>{label} Risk</div>
          <div style='font-size:0.85rem;color:#64748b;line-height:1.55;'>{desc}</div>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
# PAGE 2 – RISK PREDICTOR
# ══════════════════════════════════════════════════════════
elif st.session_state.get("nav_radio") == "🔮  Risk Predictor":

    st.markdown("## 🔮 IT Project Risk Predictor")
    st.markdown("<p style='color:#64748b;'>Enter your project details to get an instant risk classification.</p>", unsafe_allow_html=True)
    st.markdown("---")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 📁 Project Details")
        domain_label = st.selectbox("Industry Domain", list(DOMAIN_MAP.values()))
        domain_val   = {v: k for k, v in DOMAIN_MAP.items()}[domain_label]
        budget       = st.number_input("Expected Budget (USD)", 5_000, 200_000, 75_000, step=5_000)
        team_size    = st.slider("Expected Team Size", 1, 30, 10)
        date_diff    = st.slider("Schedule Variance (days — negative = early, positive = late)", -50, 70, 0)

    with c2:
        st.markdown("#### 💻 Platform Type")
        st.markdown("<p style='color:#64748b;font-size:0.85rem;'>Select all platforms this project involves:</p>", unsafe_allow_html=True)
        mobile  = 1 if st.checkbox("📱 Mobile App")  else 0
        desktop = 1 if st.checkbox("🖥️ Desktop App") else 0
        web     = 1 if st.checkbox("🌐 Web App", value=True) else 0
        iot     = 1 if st.checkbox("📡 IoT / Embedded") else 0
        platform_count = mobile + desktop + web + iot
        if platform_count > 1:
            st.info(f"ℹ️ {platform_count} platforms selected — multi-platform projects carry higher integration risk.")

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("🛡️  Analyse Project Risk", use_container_width=True):
        risk_label, proba_dict = predict(domain_val, mobile, desktop, web, iot, date_diff, team_size, budget)
        color = RISK_COLORS[risk_label]
        icon  = RISK_ICONS[risk_label]

        st.markdown(f"""
        <div style='background:linear-gradient(135deg,{color}18,{color}05);
          border:2px solid {color};border-radius:16px;padding:2rem;margin:1.5rem 0;text-align:center;'>
          <div style='font-size:3rem;margin-bottom:0.5rem;'>{icon}</div>
          <div style='font-family:var(--font-head);font-size:2.2rem;color:{color};'>{risk_label} Risk</div>
          <div style='color:#94a3b8;margin-top:0.6rem;max-width:560px;
            margin-left:auto;margin-right:auto;line-height:1.65;font-size:0.95rem;'>{RISK_DESC[risk_label]}</div>
        </div>
        """, unsafe_allow_html=True)

        # Confidence scores
        st.markdown("#### Confidence Breakdown")
        conf_cols = st.columns(3)
        for col, cls in zip(conf_cols, ["High", "Medium", "Low"]):
            pct = proba_dict.get(cls, 0)
            c   = RISK_COLORS[cls]
            col.markdown(f"""
            <div style='background:var(--surface);border:1px solid {c}44;
              border-radius:10px;padding:1rem;text-align:center;'>
              <div style='color:{c};font-size:1.6rem;font-family:var(--font-mono);font-weight:700;'>{pct}%</div>
              <div style='font-size:0.8rem;color:#64748b;margin-top:0.2rem;'>{cls} Risk</div>
              <div style='background:{c}33;height:5px;border-radius:3px;margin-top:0.6rem;'>
                <div style='background:{c};width:{pct}%;height:100%;border-radius:3px;'></div>
              </div>
            </div>
            """, unsafe_allow_html=True)

        # Key factors
        st.markdown("<br>#### Key Risk Factors", unsafe_allow_html=True)
        factors = []
        if date_diff > 20:
            factors.append(("⚠️ Schedule Overrun", f"Project is projected {date_diff} days late — strong High risk indicator.", "#ef4444"))
        elif date_diff < -5:
            factors.append(("✅ Ahead of Schedule", f"Running {abs(date_diff)} days early — positive risk signal.", "#22c55e"))
        else:
            factors.append(("📅 On Schedule", "Project is tracking close to the planned end date.", "#eab308"))
        if team_size > 15:
            factors.append(("👥 Large Team", f"Team of {team_size} introduces coordination and communication overhead.", "#f97316"))
        elif team_size < 5:
            factors.append(("👥 Small Team", f"Team of {team_size} may face capacity constraints on larger deliverables.", "#eab308"))
        if platform_count > 2:
            factors.append(("💻 Multi-Platform", f"{platform_count} platforms significantly increases integration complexity.", "#ef4444"))
        if budget < 20000:
            factors.append(("💰 Low Budget", f"${budget:,} may be insufficient for scope, increasing delivery risk.", "#ef4444"))
        elif budget > 120000:
            factors.append(("💰 Large Budget", f"${budget:,} indicates high-complexity scope with greater stakeholder scrutiny.", "#f97316"))

        for title, text, fc in factors:
            st.markdown(f"""
            <div style='background:var(--surface);border-left:3px solid {fc};
              border-radius:0 10px 10px 0;padding:0.9rem 1.2rem;margin-bottom:0.6rem;'>
              <div style='color:{fc};font-weight:600;margin-bottom:0.2rem;font-size:0.9rem;'>{title}</div>
              <div style='color:#94a3b8;font-size:0.85rem;line-height:1.5;'>{text}</div>
            </div>
            """, unsafe_allow_html=True)

        # AI recommendations
        st.markdown("<br>#### 💡 AI-Generated Mitigation Recommendations", unsafe_allow_html=True)
        api_key = st.session_state.get("api_key", "")
        if not api_key:
            st.warning("Enter your OpenAI API key in the sidebar to unlock personalised AI recommendations.")
        else:
            with st.spinner("Generating recommendations..."):
                sys_prompt = """You are a senior IT project management consultant.
Given a project risk classification and its attributes, provide exactly 5 specific, actionable
mitigation recommendations. Be practical and tailored to the exact values provided.
Format strictly as a numbered list: 1. 2. 3. 4. 5. Keep each to 2-3 sentences."""

                user_msg = f"""IT Project Risk Assessment:
- Risk Level: {risk_label}
- Domain: {domain_label}
- Budget: ${budget:,}
- Team Size: {team_size}
- Schedule Variance: {date_diff} days ({'late' if date_diff > 0 else 'early' if date_diff < 0 else 'on track'})
- Platforms: {'Mobile ' if mobile else ''}{'Desktop ' if desktop else ''}{'Web ' if web else ''}{'IoT' if iot else ''}

Provide 5 specific mitigation recommendations for this {risk_label} risk IT project."""

                rec = call_claude([{"role": "user", "content": user_msg}], sys_prompt, api_key)
                st.markdown(f"""
                <div style='background:var(--surface);border-left:3px solid #4f8ef7;
                  border-radius:0 12px 12px 0;padding:1.25rem 1.5rem;
                  color:#94a3b8;line-height:1.8;white-space:pre-wrap;font-size:0.9rem;'>{rec}</div>
                """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
# PAGE 3 – MODEL INSIGHTS
# ══════════════════════════════════════════════════════════
elif st.session_state.get("nav_radio") == "📊  Model Insights":

    st.markdown("## 📊 Model Insights")
    st.markdown("<p style='color:#64748b;'>Full transparency into how the model works and what drives predictions.</p>", unsafe_allow_html=True)
    st.markdown("---")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Algorithm",      "Random Forest",           "200 trees")
    k2.metric("Test Accuracy",  f"{model_acc*100:.1f}%",   "3-class · 20% holdout")
    k3.metric("Training Size",  str(int(n_total * 0.8)),   "80% of 861 records")
    k4.metric("Data Source",    "Real IT Companies",        "Medium-sized SMEs")

    st.markdown("<br>", unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["📊 Feature Importance", "🔢 Confusion Matrix", "📈 Per-Class Metrics"])

    with tab1:
        st.markdown("#### What Drives Risk Predictions?")
        st.markdown("<p style='color:#64748b;font-size:0.88rem;'>Feature importance scores from the trained Random Forest model.</p>", unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        max_imp = max(fi.values())
        for feat, imp in fi.items():
            bar_w = int((imp / max_imp) * 100)
            label = FEATURE_LABELS.get(feat, feat)
            pct   = round(imp * 100, 1)
            color = "#4f8ef7" if imp == max_imp else "#7c3aed" if imp > max_imp * 0.5 else "#475569"
            st.markdown(f"""
            <div style='display:flex;align-items:center;gap:1rem;margin-bottom:0.75rem;'>
              <div style='width:210px;font-size:0.85rem;color:#94a3b8;flex-shrink:0;'>{label}</div>
              <div style='flex:1;background:#1c2030;border-radius:4px;height:10px;'>
                <div style='background:{color};width:{bar_w}%;height:100%;border-radius:4px;'></div>
              </div>
              <div style='width:48px;font-size:0.82rem;color:{color};font-family:var(--font-mono);text-align:right;'>{pct}%</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("""
        <div style='background:var(--surface);border:1px solid var(--border);
          border-radius:12px;padding:1.25rem 1.5rem;color:#94a3b8;font-size:0.88rem;line-height:1.7;'>
          <b style='color:#e2e8f0;'>Key insight:</b> Schedule Variance and Budget are the dominant predictors,
          consistent with real-world project management research — projects already running late or facing
          budget pressure are statistically far more likely to be High risk. Platform type contributes
          moderate signal, reflecting the added complexity of multi-platform delivery.
        </div>
        """, unsafe_allow_html=True)

    with tab2:
        st.markdown("#### Confusion Matrix")
        st.markdown("<p style='color:#64748b;font-size:0.88rem;'>Rows = Actual. Columns = Predicted. Diagonal = correct predictions.</p>", unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

        labels = ["Low", "Medium", "High"]
        total_per_row = cm.sum(axis=1)
        html = "<table style='border-collapse:collapse;'>"
        html += "<tr><th style='padding:0.6rem;color:#64748b;font-size:0.8rem;'></th>"
        for l in labels:
            html += f"<th style='padding:0.75rem 1rem;color:#4f8ef7;font-size:0.82rem;text-align:center;'>Pred: {l}</th>"
        html += "</tr>"
        for i, row_label in enumerate(labels):
            html += f"<tr><td style='padding:0.6rem 1rem;color:#94a3b8;font-size:0.82rem;font-weight:600;white-space:nowrap;'>Actual: {row_label}</td>"
            for j, val in enumerate(cm[i]):
                is_diag = i == j
                bg      = "#4f8ef722" if is_diag else "#1c2030"
                color   = "#4f8ef7"   if is_diag else "#64748b"
                pct     = round(val / total_per_row[i] * 100) if total_per_row[i] > 0 else 0
                html   += f"<td style='padding:0.9rem 1rem;background:{bg};border:1px solid #252a3a;text-align:center;'>"
                html   += f"<div style='color:{color};font-family:var(--font-mono);font-size:1.15rem;font-weight:700;'>{val}</div>"
                html   += f"<div style='color:#475569;font-size:0.72rem;'>{pct}%</div></td>"
            html += "</tr>"
        html += "</table>"
        st.markdown(html, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("""
        <div style='background:var(--surface);border:1px solid var(--border);
          border-radius:12px;padding:1.25rem 1.5rem;color:#94a3b8;font-size:0.88rem;line-height:1.7;'>
          <b style='color:#e2e8f0;'>Interpretation:</b> The model performs best on High and Low risk classes.
          Medium risk projects are the hardest to classify correctly — a known limitation in multi-class
          risk models where boundary cases are ambiguous. In a business context, misclassifying High as
          Medium is the most costly error as it delays mitigation. Class weighting was applied during
          training to partially address this asymmetry.
        </div>
        """, unsafe_allow_html=True)

    with tab3:
        st.markdown("#### Per-Class Performance Metrics")
        st.markdown("<br>", unsafe_allow_html=True)
        class_map = {"1": "Low", "2": "Medium", "3": "High"}
        rows = []
        for key, name in class_map.items():
            if key in report:
                r = report[key]
                rows.append({
                    "Risk Class": name,
                    "Precision":  f"{r['precision']*100:.1f}%",
                    "Recall":     f"{r['recall']*100:.1f}%",
                    "F1-Score":   f"{r['f1-score']*100:.1f}%",
                    "Support":    int(r['support']),
                })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"""
        <div style='display:grid;grid-template-columns:repeat(3,1fr);gap:1rem;'>
          <div style='background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:1rem;text-align:center;'>
            <div style='font-size:0.72rem;color:#64748b;text-transform:uppercase;margin-bottom:0.3rem;'>Overall Accuracy</div>
            <div style='font-size:1.6rem;color:#4f8ef7;font-family:var(--font-mono);font-weight:700;'>{model_acc*100:.1f}%</div>
          </div>
          <div style='background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:1rem;text-align:center;'>
            <div style='font-size:0.72rem;color:#64748b;text-transform:uppercase;margin-bottom:0.3rem;'>Random Baseline</div>
            <div style='font-size:1.6rem;color:#64748b;font-family:var(--font-mono);font-weight:700;'>33.3%</div>
          </div>
          <div style='background:var(--surface);border:1px solid #22c55e44;border-radius:12px;padding:1rem;text-align:center;'>
            <div style='font-size:0.72rem;color:#64748b;text-transform:uppercase;margin-bottom:0.3rem;'>Uplift vs Baseline</div>
            <div style='font-size:1.1rem;color:#22c55e;font-family:var(--font-mono);font-weight:700;margin-top:0.25rem;'>+{(model_acc-0.333)*100:.1f}pp</div>
          </div>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
# PAGE 4 – BATCH ANALYSIS
# ══════════════════════════════════════════════════════════
elif st.session_state.get("nav_radio") == "📋  Batch Analysis":

    st.markdown("## 📋 Batch Project Risk Analysis")
    st.markdown("<p style='color:#64748b;'>Score your entire IT project portfolio in one upload.</p>", unsafe_allow_html=True)
    st.markdown("---")

    st.info("📌 Upload a CSV with these columns: Domain, Mobile, Desktop, Web, IoT, Date_Difference, Expected Team Size, Expected Budget")
    st.markdown("""
    <div style='background:var(--surface);border:1px solid var(--border);border-radius:10px;
      padding:1rem 1.25rem;margin:0.5rem 0 1rem;font-size:0.85rem;color:#94a3b8;line-height:1.7;'>
      <b style='color:#e2e8f0;'>Column guide:</b><br>
      • <b>Domain:</b> 1=E-Commerce, 2=Healthcare, 3=Education, 4=Finance<br>
      • <b>Mobile / Desktop / Web / IoT:</b> 1 = yes, 0 = no<br>
      • <b>Date_Difference:</b> Days late (positive) or early (negative) vs planned end date<br>
      • <b>Expected Team Size:</b> Number of team members<br>
      • <b>Expected Budget:</b> Budget in USD
    </div>
    """, unsafe_allow_html=True)

    st.download_button(
        label="⬇️ Download CSV Template",
        data=pd.DataFrame(columns=["Domain","Mobile","Desktop","Web","IoT",
                                    "Date_Difference","Expected Team Size","Expected Budget"]).to_csv(index=False),
        file_name="projectshield_template.csv",
        mime="text/csv",
    )

    st.markdown("<br>", unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload your portfolio CSV", type=["csv"])

    if uploaded:
        try:
            batch_df = pd.read_csv(uploaded)
            batch_df.columns = [c.lstrip('\ufeff') for c in batch_df.columns]
            st.success(f"✅ Loaded {len(batch_df)} projects")
            with st.expander("Preview data"):
                st.dataframe(batch_df.head(10), use_container_width=True)

            if st.button("🛡️  Run Batch Analysis", use_container_width=True):
                results, probas = [], []
                for _, row in batch_df.iterrows():
                    rl, pb = predict(
                        int(row.get("Domain", 1)), int(row.get("Mobile", 0)),
                        int(row.get("Desktop", 0)), int(row.get("Web", 1)),
                        int(row.get("IoT", 0)),    float(row.get("Date_Difference", 0)),
                        int(row.get("Expected Team Size", 10)), float(row.get("Expected Budget", 75000)),
                    )
                    results.append(rl)
                    probas.append(pb)

                batch_df["Predicted_Risk"] = results
                summary = pd.Series(results).value_counts()

                st.markdown("### Portfolio Summary")
                scols = st.columns(3)
                for col, tier in zip(scols, ["High", "Medium", "Low"]):
                    count = summary.get(tier, 0)
                    pct   = count / len(batch_df) * 100
                    c     = RISK_COLORS[tier]
                    col.markdown(f"""
                    <div style='background:var(--surface);border:1px solid {c}44;
                      border-top:3px solid {c};border-radius:10px;padding:1rem;text-align:center;'>
                      <div style='color:{c};font-size:2rem;font-family:var(--font-mono);font-weight:700;'>{count}</div>
                      <div style='color:{c};font-size:0.85rem;font-weight:600;'>{tier} Risk</div>
                      <div style='color:#64748b;font-size:0.75rem;'>{pct:.1f}% of portfolio</div>
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown("<br>#### Projects by Risk Tier", unsafe_allow_html=True)
                for tier in ["High", "Medium", "Low"]:
                    tier_rows = [(i+1, r, p) for i, (r, p) in enumerate(zip(results, probas)) if r == tier]
                    if not tier_rows:
                        continue
                    c    = RISK_COLORS[tier]
                    icon = RISK_ICONS[tier]
                    st.markdown(f"<div style='border-left:3px solid {c};padding:0.4rem 0.75rem;"
                                f"margin:1rem 0 0.4rem;font-weight:600;color:{c};'>"
                                f"{icon} {tier} Risk — {len(tier_rows)} project(s)</div>",
                                unsafe_allow_html=True)
                    tdf = pd.DataFrame([{
                        "Project #": f"Project {r[0]:03d}",
                        "Predicted Risk": r[1],
                        "High %": r[2].get("High", 0),
                        "Medium %": r[2].get("Medium", 0),
                        "Low %": r[2].get("Low", 0),
                    } for r in tier_rows])
                    st.dataframe(tdf, use_container_width=True, hide_index=True)

                for cls in ["High", "Medium", "Low"]:
                    batch_df[f"P_{cls}"] = [p.get(cls, 0) for p in probas]
                st.download_button("⬇️ Download Results CSV", batch_df.to_csv(index=False),
                                   "projectshield_results.csv", "text/csv")
        except Exception as e:
            st.error(f"Error: {e}")

    else:
        st.markdown("#### 🔍 Demo — Sample Portfolio")
        st.markdown("<p style='color:#64748b;'>No file uploaded. Showing predictions on 8 sample projects from the real dataset.</p>", unsafe_allow_html=True)
        demo_df = pd.read_csv(DATA_FILE)
        demo_df.columns = [c.lstrip('\ufeff') for c in demo_df.columns]
        sample = demo_df.sample(8, random_state=7).reset_index(drop=True)
        preds  = []
        for _, row in sample.iterrows():
            rl, _ = predict(int(row["Domain"]), int(row["Mobile"]), int(row["Desktop"]),
                            int(row["Web"]), int(row["IoT"]), float(row["Date_Difference"]),
                            int(row["Expected Team Size"]), float(row["Expected Budget"]))
            preds.append(rl)
        actual = [RISK_MAP[r] for r in sample["Risk"]]
        disp   = pd.DataFrame({
            "Project":         [f"PROJ_{i+1:03d}" for i in range(8)],
            "Domain":          [DOMAIN_MAP[d] for d in sample["Domain"]],
            "Budget":          [f"${b:,.0f}" for b in sample["Expected Budget"]],
            "Schedule (days)": sample["Date_Difference"].tolist(),
            "Actual Risk":     actual,
            "Predicted Risk":  preds,
            "Match":           ["✅" if a == p else "❌" for a, p in zip(actual, preds)],
        })
        st.dataframe(
            disp.style.map(lambda v: f"color:{RISK_COLORS.get(v,'#64748b')};font-weight:700;",
                           subset=["Actual Risk", "Predicted Risk"]),
            use_container_width=True, hide_index=True
        )


# ══════════════════════════════════════════════════════════
# PAGE 5 – AI PM ASSISTANT
# ══════════════════════════════════════════════════════════
elif st.session_state.get("nav_radio") == "🤖  AI PM Assistant":

    st.markdown("## 🤖 AI Project Management Assistant")
    st.markdown("<p style='color:#64748b;'>Ask anything about IT project risk, mitigation strategies, PM frameworks, or best practices.</p>", unsafe_allow_html=True)
    st.markdown("---")

    api_key = st.session_state.get("api_key", "")

    if not api_key:
        st.warning("⚠️ Enter your OpenAI API key in the sidebar to use the AI Assistant.")
        st.markdown("""
        <div style='background:var(--surface);border:1px solid var(--border);border-radius:12px;
          padding:1.5rem;color:#94a3b8;font-size:0.88rem;line-height:1.8;margin-top:1rem;'>
          <b style='color:#e2e8f0;'>How to get an OpenAI API key:</b><br>
          1. Go to <b style='color:#4f8ef7;'>platform.openai.com</b><br>
          2. Sign in or create an account<br>
          3. Click your profile → <b>API Keys</b><br>
          4. Click <b>Create new secret key</b>, copy it, and paste it into the sidebar field<br>
          <span style="color:#22c55e;">✓ New accounts include free credits to get started</span>
        </div>
        """, unsafe_allow_html=True)
    else:
        SYSTEM_PROMPT = """You are an expert AI project management consultant specialising in IT and software projects.
You have deep expertise in:
- Project risk management frameworks: PMI PMBOK, PRINCE2, Agile/Scrum
- IT project delivery risks: schedule variance, budget overruns, team capacity, platform complexity
- Risk identification, assessment, mitigation, escalation, and communication strategies
- The ProjectShield model which classifies IT projects as High, Medium, or Low risk based on
  schedule variance, budget, team size, industry domain, and platform type

Give practical, specific, actionable advice grounded in established PM frameworks.
Use bullet points where helpful. Be concise but thorough. No filler or generic statements."""

        # Suggested prompts
        st.markdown("#### 💡 Try Asking...")
        s1, s2, s3 = st.columns(3)
        suggestions = [
            "What are the top warning signs an IT project is heading for High risk?",
            "How do I handle scope creep on a web development project?",
            "What's the best way to structure a risk register for an Agile team?",
            "How should I communicate High risk status to executive stakeholders?",
            "What does schedule variance tell me about overall project health?",
            "How can a small team reduce delivery risk on a multi-platform project?",
        ]
        for i, col in enumerate([s1, s2, s3]):
            for j in range(2):
                idx = i * 2 + j
                if col.button(suggestions[idx], key=f"sug_{idx}", use_container_width=True):
                    st.session_state["pm_prefill"] = suggestions[idx]

        st.markdown("<br>", unsafe_allow_html=True)

        # Init chat history
        if "pm_chat_history" not in st.session_state:
            st.session_state["pm_chat_history"] = []

        # Render chat history
        for msg in st.session_state["pm_chat_history"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        # Input
        prefill    = st.session_state.pop("pm_prefill", None)
        user_input = st.chat_input("Ask your PM question...")
        if prefill and not user_input:
            user_input = prefill

        if user_input:
            st.session_state["pm_chat_history"].append({"role": "user", "content": user_input})
            with st.chat_message("user"):
                st.markdown(user_input)

            api_messages = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state["pm_chat_history"]
            ]

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    response = call_claude(api_messages, SYSTEM_PROMPT, api_key)
                st.markdown(response)

            st.session_state["pm_chat_history"].append({"role": "assistant", "content": response})

        # Clear button
        if st.session_state.get("pm_chat_history"):
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("🗑️ Clear Conversation"):
                st.session_state["pm_chat_history"] = []
                st.rerun()
