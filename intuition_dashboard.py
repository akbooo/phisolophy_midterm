import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.cluster import KMeans

# ── PAGE CONFIG ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Intuition & Cognition Study",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── PINK PALETTE ───────────────────────────────────────────────────────────────
ROSE      = "#FF6B9D"
BLUSH     = "#FF8FAD"
PETAL     = "#FFB3CA"
CREAM     = "#FFF0F5"
MAUVE     = "#C9607A"
PLUM      = "#8B2252"
LILAC     = "#D4A5C5"
SOFT_BG   = "#FDF4F7"
CARD_BG   = "#FFF5F8"
TEXT_DARK = "#4A1530"
TEXT_MID  = "#7A3050"

# ── GLOBAL CSS ─────────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;600;700&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] {{
    font-family: 'DM Sans', sans-serif;
    background-color: {SOFT_BG};
    color: {TEXT_DARK};
}}

/* Sidebar */
section[data-testid="stSidebar"] {{
    background: linear-gradient(160deg, {PLUM} 0%, {MAUVE} 60%, {BLUSH} 100%);
}}
section[data-testid="stSidebar"] * {{
    color: white !important;
}}
section[data-testid="stSidebar"] .stRadio label {{
    font-size: 0.95rem;
    padding: 4px 0;
}}

/* Main area */
.main .block-container {{
    padding-top: 2rem;
    background: {SOFT_BG};
}}

/* Hero header */
.hero-title {{
    font-family: 'Playfair Display', serif;
    font-size: 3rem;
    font-weight: 700;
    background: linear-gradient(135deg, {PLUM}, {ROSE}, {LILAC});
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.15;
    margin-bottom: 0.3rem;
}}
.hero-sub {{
    font-size: 1rem;
    color: {TEXT_MID};
    font-weight: 300;
    letter-spacing: 0.03em;
    margin-bottom: 1.5rem;
}}

/* Section headers */
.section-title {{
    font-family: 'Playfair Display', serif;
    font-size: 1.65rem;
    font-weight: 600;
    color: {PLUM};
    border-left: 4px solid {ROSE};
    padding-left: 0.75rem;
    margin: 2rem 0 1rem 0;
}}

/* Metric cards */
.metric-card {{
    background: {CARD_BG};
    border: 1px solid {PETAL};
    border-radius: 16px;
    padding: 1.2rem 1.5rem;
    box-shadow: 0 2px 12px rgba(255,107,157,0.08);
    transition: transform 0.2s;
}}
.metric-card:hover {{ transform: translateY(-2px); }}
.metric-num {{
    font-family: 'Playfair Display', serif;
    font-size: 2.4rem;
    font-weight: 700;
    color: {ROSE};
    line-height: 1;
}}
.metric-label {{
    font-size: 0.78rem;
    color: {TEXT_MID};
    text-transform: uppercase;
    letter-spacing: 0.07em;
    margin-top: 0.2rem;
}}

/* Insight box */
.insight-box {{
    background: linear-gradient(135deg, {CREAM}, #fff);
    border-left: 4px solid {ROSE};
    border-radius: 0 12px 12px 0;
    padding: 1rem 1.3rem;
    margin: 1rem 0;
    font-size: 0.93rem;
    color: {TEXT_DARK};
    box-shadow: 0 1px 8px rgba(255,107,157,0.07);
}}
.insight-icon {{ font-size: 1.2rem; margin-right: 0.4rem; }}

/* Divider */
.pink-divider {{
    height: 2px;
    background: linear-gradient(90deg, {ROSE}, transparent);
    border: none;
    margin: 1.5rem 0;
}}

/* Cluster badge */
.cluster-badge {{
    display: inline-block;
    background: linear-gradient(135deg, {ROSE}, {MAUVE});
    color: white;
    border-radius: 20px;
    padding: 4px 14px;
    font-size: 0.8rem;
    font-weight: 500;
    margin: 2px;
}}

/* Plotly chart background */
.js-plotly-plot .plotly .bg {{
    fill: transparent !important;
}}
</style>
""", unsafe_allow_html=True)

# ── LOAD DATA ──────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv(
        "response.csv"
    )
    df.columns = [
        "Timestamp", "Gender", "TrustIntuition", "StressChoice",
        "WrongFeelings", "MistrustAction", "ConfidenceScore",
        "QuickDecision", "LogicVsIntuition", "PostDecisionFeeling",
        "IntuitionSource", "IntuitionContexts"
    ]
    df["Gender"] = df["Gender"].map({"Женский": "Female", "Мужской": "Male"})
    df["TrustIntuition"] = df["TrustIntuition"].map({"Да": "Yes", "Иногда": "Sometimes", "Нет": "No"})
    df["StressChoice"]    = df["StressChoice"].map({"Логика": "Logic", "Интуиция": "Intuition", "Случай": "Chance"})
    df["WrongFeelings"]   = df["WrongFeelings"].map({"Иногда": "Sometimes", "Да, часто": "Often", "Нет": "Never"})
    df["MistrustAction"]  = df["MistrustAction"].map({
        "Доверюсь интуиции": "Follow intuition",
        "Попытаюсь найти доказательства": "Look for evidence",
        "Проигнорирую чувство": "Ignore the feeling"
    })
    df["QuickDecision"] = df["QuickDecision"].map({
        "Зависит от ситуации": "Depends",
        "Уверены в нём": "Feel confident",
        "Сомневаетесь": "Doubt it"
    })
    df["LogicVsIntuition"] = df["LogicVsIntuition"].map({
        "Зависит от ситуации": "Depends",
        "Логику": "Logic",
        "Интуицию": "Intuition"
    })
    df["PostDecisionFeeling"] = df["PostDecisionFeeling"].map({
        "Смешанные чувства": "Mixed feelings",
        "Уверенность": "Confidence",
        "Сомнение": "Doubt"
    })
    df["IntuitionSource"] = df["IntuitionSource"].map({
        "Подсознание": "Subconscious",
        "Опыт": "Experience",
        "Не знаю": "Don't know",
        "Эмоции": "Emotions"
    })
    ctx_map = {
        "Люди (доверие/недоверие)": "People (trust)",
        "Рискованные решения": "Risky decisions",
        "Учёба / экзамены": "Study / exams",
        "Творчество": "Creativity"
    }
    def translate_contexts(val):
        if pd.isna(val): return val
        parts = [p.strip() for p in val.split(",")]
        return ", ".join(ctx_map.get(p, p) for p in parts)
    df["IntuitionContexts"] = df["IntuitionContexts"].apply(translate_contexts)
    return df

df = load_data()
dff=df.copy()  # filtered version for exploration (if needed)

# ── PLOTLY THEME ───────────────────────────────────────────────────────────────
PINK_SEQ  = [CREAM, PETAL, BLUSH, ROSE, MAUVE, PLUM]
PINK_CAT  = [ROSE, MAUVE, LILAC, BLUSH, PLUM, "#E8A0B8"]
CHART_BG  = "rgba(0,0,0,0)"
FONT_CFG  = dict(family="DM Sans", color=TEXT_DARK)

def base_layout(title="", height=380):
    return dict(
        title=dict(text=title, font=dict(family="Playfair Display", size=18, color=PLUM)),
        paper_bgcolor=CHART_BG, plot_bgcolor=CHART_BG,
        font=FONT_CFG, height=height,
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(bgcolor="rgba(255,255,255,0.6)", bordercolor=PETAL, borderwidth=1),
    )

def pink_bar(series, title="", horizontal=False, height=350):
    vc = series.value_counts()
    fig = go.Figure()
    if horizontal:
        fig.add_trace(go.Bar(
            y=vc.index, x=vc.values, orientation="h",
            marker=dict(color=PINK_CAT[:len(vc)], line=dict(color="white", width=1.5)),
            text=vc.values, textposition="outside",
        ))
        fig.update_layout(yaxis=dict(categoryorder="total ascending", gridcolor="rgba(0,0,0,0.04)"),
                          xaxis=dict(gridcolor="rgba(0,0,0,0.04)"), **base_layout(title, height))
    else:
        fig.add_trace(go.Bar(
            x=vc.index, y=vc.values,
            marker=dict(color=PINK_CAT[:len(vc)], line=dict(color="white", width=1.5)),
            text=vc.values, textposition="outside",
        ))
        fig.update_layout(xaxis=dict(gridcolor="rgba(0,0,0,0)"),
                          yaxis=dict(gridcolor="rgba(0,0,0,0.04)"), **base_layout(title, height))
    return fig

def pink_pie(series, title="", height=350):
    vc = series.value_counts()
    fig = go.Figure(go.Pie(
        labels=vc.index, values=vc.values,
        marker=dict(colors=PINK_CAT[:len(vc)], line=dict(color="white", width=2)),
        hole=0.45, textinfo="label+percent", textfont_size=13,
    ))
    fig.update_layout(**base_layout(title, height))
    return fig

# ══════════════════════════════════════════════════════════════════════════════
# SECTIONS
# ══════════════════════════════════════════════════════════════════════════════

st.markdown('<div class="hero-title">Intuition, Cognition & Creativity</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Survey study · 98 respondents · Spring 2026</div>', unsafe_allow_html=True)
st.markdown('<hr class="pink-divider">', unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
metrics = [
    (f"{len(dff)}", "Respondents"),
    (f"{round((dff.TrustIntuition=='Yes').mean()*100)}%", "Trust their intuition"),
    (f"{round(dff.ConfidenceScore.mean(), 1)}/5", "Avg. confidence score"),
    (f"{round((dff.WrongFeelings=='Often').mean()*100)}%", "Often wrong about feelings"),
]
for col, (num, label) in zip([c1, c2, c3, c4], metrics):
    col.markdown(f'<div class="metric-card"><div class="metric-num">{num}</div><div class="metric-label">{label}</div></div>', unsafe_allow_html=True)

st.markdown('<br>', unsafe_allow_html=True)
col1, col2 = st.columns(2)
with col1:
    st.plotly_chart(pink_pie(dff["TrustIntuition"], "Do you trust your intuition?"), use_container_width=True)
with col2:
    conf = dff["ConfidenceScore"].value_counts().sort_index()
    fig = go.Figure(go.Bar(
        x=conf.index.astype(str), y=conf.values,
        marker=dict(color=PINK_SEQ[1:], line=dict(color="white", width=2)),
        text=conf.values, textposition="outside",
    ))
    fig.update_layout(xaxis_title="Score (1–5)", **base_layout("Confidence in own intuition (1–5)"))
    st.plotly_chart(fig, use_container_width=True)

st.markdown('<div class="insight-box"><span class="insight-icon">💡</span><b>Key finding:</b> 62% of respondents say they fully trust their intuition — yet 91% admit their gut feelings have led them astray at least sometimes.</div>', unsafe_allow_html=True)

col3, col4 = st.columns(2)
with col3:
    st.plotly_chart(pink_bar(dff["WrongFeelings"], "How often was your gut feeling wrong?"), use_container_width=True)
with col4:
    st.plotly_chart(pink_pie(dff["QuickDecision"], "After a quick decision, you usually…"), use_container_width=True)

st.markdown('<div class="section-title">⚡ Behavior Under Stress</div>', unsafe_allow_html=True)
st.markdown('*"You have 5 seconds to decide in a stressful situation - what do you rely on?"*')

col1, col2 = st.columns([1.2, 1])
with col1:
    st.plotly_chart(pink_pie(dff["StressChoice"], "Stress decision strategy"), use_container_width=True)
with col2:
    # Stress choice vs trust
    ct = pd.crosstab(dff["StressChoice"], dff["TrustIntuition"])
    fig = go.Figure()
    for i, col in enumerate(ct.columns):
        fig.add_trace(go.Bar(name=col, x=ct.index, y=ct[col], marker_color=PINK_CAT[i]))
    fig.update_layout(barmode="stack", **base_layout("Stress choice vs. trust in intuition"))
    st.plotly_chart(fig, use_container_width=True)

st.markdown('<div class="insight-box"><span class="insight-icon">⚡</span>Even though 62% say they trust intuition, under acute stress the distribution evens out: Logic (38%), Intuition (36%), Chance (27%). True reliance patterns emerge under pressure.</div>', unsafe_allow_html=True)


st.markdown('<div class="section-title">⚖️ The Logic–Intuition Conflict</div>', unsafe_allow_html=True)
st.markdown("*When logic and intuition disagree — which do people choose?*")

st.plotly_chart(pink_pie(dff["LogicVsIntuition"], "Logic vs Intuition — choice"), use_container_width=True)

st.markdown('<div class="section-title">👥 Gender Differences</div>', unsafe_allow_html=True)

def gender_grouped(col, title):
    ct = pd.crosstab(dff["Gender"], dff[col], normalize="index").round(3) * 100
    fig = go.Figure()
    for i, c in enumerate(ct.columns):
        fig.add_trace(go.Bar(name=c, x=ct.index, y=ct[c], marker_color=PINK_CAT[i],
                                text=ct[c].apply(lambda v: f"{v:.0f}%"), textposition="inside"))
    fig.update_layout(barmode="stack", yaxis_title="%", **base_layout(title, 320))
    return fig

col1, col2 = st.columns(2)
with col1:
    st.plotly_chart(gender_grouped("TrustIntuition", "Trust in intuition by gender"), use_container_width=True)
with col2:
    st.plotly_chart(gender_grouped("StressChoice", "Stress strategy by gender"), use_container_width=True)

st.plotly_chart(gender_grouped("LogicVsIntuition", "Logic vs Intuition by gender"), use_container_width=True)

st.markdown('<div class="section-title">🧬 Where Does Intuition Come From?</div>', unsafe_allow_html=True)
st.markdown("*A window into how people philosophically understand their gut feelings.*")
st.plotly_chart(pink_pie(dff["IntuitionSource"], "Perceived source of intuition"), use_container_width=True)

st.markdown('<div class="section-title">🎯 Where Intuition Is Used</div>', unsafe_allow_html=True)
st.markdown("*Multi-select: respondents could choose several domains.*")

cats = ["People (trust)", "Risky decisions", "Study / exams", "Creativity"]
cat_counts = {c: dff["IntuitionContexts"].str.contains(c, na=False).sum() for c in cats}
cat_df = pd.DataFrame({"Context": list(cat_counts.keys()), "Count": list(cat_counts.values())})
cat_df = cat_df.sort_values("Count", ascending=True)

fig = go.Figure(go.Bar(
    x=cat_df["Count"], y=cat_df["Context"], orientation="h",
    marker=dict(color=[ROSE, MAUVE, LILAC, BLUSH], line=dict(color="white", width=2)),
    text=cat_df["Count"], textposition="outside",
))
fig.update_layout(xaxis=dict(gridcolor="rgba(0,0,0,0.04)"),
                    **base_layout("Intuition use by domain (multi-select)", 340))
st.plotly_chart(fig, use_container_width=True)

st.markdown('<div class="insight-box"><span class="insight-icon">🎯</span><b>Insight:</b> Intuition is most trusted in <b>social situations</b> (judging people & trust), followed closely by <b>risky decisions</b>. It is least commonly used in academic settings — suggesting people feel rational thinking is expected there.</div>', unsafe_allow_html=True)

# Context by gender
st.markdown("#### Domain usage by gender")
rows = []
for g in ["Female", "Male"]:
    sub = dff[dff.Gender == g]
    for c in cats:
        rows.append({"Gender": g, "Context": c, "Count": sub["IntuitionContexts"].str.contains(c, na=False).sum()})
ctx_df = pd.DataFrame(rows)
fig2 = px.bar(ctx_df, x="Context", y="Count", color="Gender",
                barmode="group", color_discrete_sequence=[ROSE, MAUVE])
fig2.update_layout(**base_layout("Domain usage by gender", 360))
st.plotly_chart(fig2, use_container_width=True)

st.markdown('<div class="section-title">🗂️ Personality Clusters</div>', unsafe_allow_html=True)
st.markdown("*K-means clustering on encoded survey responses to find distinct personality types.*")

enc_df = dff[[
    "TrustIntuition", "StressChoice", "WrongFeelings",
    "LogicVsIntuition", "QuickDecision", "PostDecisionFeeling"
]].copy().dropna()

le = LabelEncoder()
enc_matrix = enc_df.apply(lambda col: le.fit_transform(col))

km = KMeans(n_clusters=3, random_state=42, n_init=10)
enc_df = enc_df.copy()
enc_df["Cluster"] = km.fit_predict(enc_matrix)
cluster_names = {0: "🧠 The Rationalist", 1: "💫 The Intuitive", 2: "🔀 The Situational"}
enc_df["Type"] = enc_df["Cluster"].map(cluster_names)

# Sizes
sizes = enc_df["Type"].value_counts()
col1, col2 = st.columns([1, 1.4])
with col1:
    fig = go.Figure(go.Pie(
        labels=sizes.index, values=sizes.values,
        marker=dict(colors=[PLUM, ROSE, LILAC], line=dict(color="white", width=3)),
        hole=0.5, textinfo="label+percent", textfont_size=13,
    ))
    fig.update_layout(**base_layout("Cluster distribution", 300))
    st.plotly_chart(fig, use_container_width=True)
with col2:
    # Profile per cluster
    profile = enc_df.groupby("Type")[["TrustIntuition", "StressChoice", "LogicVsIntuition", "QuickDecision"]].agg(
        lambda x: x.mode()[0])
    st.markdown("**Most common answers per cluster:**")
    st.dataframe(profile.style.set_properties(**{"background-color": CREAM, "color": TEXT_DARK}),
                    use_container_width=True)

st.markdown('<div class="insight-box"><span class="insight-icon">🗂️</span><b>3 distinct types emerged:</b> <b>The Rationalist</b> — prefers logic, doubts quick decisions; <b>The Intuitive</b> — trusts gut feelings even after errors; <b>The Situational</b> — adapts strategy to context (the majority).</div>', unsafe_allow_html=True)

# Trait breakdown per cluster
trait_col = st.selectbox("Explore a trait across clusters:", [
    "TrustIntuition", "StressChoice", "WrongFeelings",
    "LogicVsIntuition", "PostDecisionFeeling"
])
ct = pd.crosstab(enc_df["Type"], enc_df[trait_col], normalize="index").round(3) * 100
fig2 = go.Figure()
for i, c in enumerate(ct.columns):
    fig2.add_trace(go.Bar(name=c, x=ct.index, y=ct[c], marker_color=PINK_CAT[i],
                            text=ct[c].apply(lambda v: f"{v:.0f}%"), textposition="inside"))
fig2.update_layout(barmode="stack", yaxis_title="%",
                    **base_layout(f"Cluster × {trait_col}", 380))
st.plotly_chart(fig2, use_container_width=True)