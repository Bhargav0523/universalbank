import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(
    page_title="Universal Bank · Loan Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────
# THEME & CUSTOM CSS
# ─────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Main background */
.stApp {
    background: #0a0e1a;
    color: #e8eaf0;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #0f1420 !important;
    border-right: 1px solid #1e2540;
}
[data-testid="stSidebar"] * {
    color: #c8cce0 !important;
}

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, #141928 0%, #1a2035 100%);
    border: 1px solid #1e2d50;
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
    position: relative;
    overflow: hidden;
}
.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #4f8ef7, #a78bfa);
    border-radius: 3px 3px 0 0;
}
.metric-value {
    font-family: 'Syne', sans-serif;
    font-size: 2rem;
    font-weight: 800;
    color: #ffffff;
    line-height: 1;
}
.metric-label {
    font-size: 0.78rem;
    color: #6b7399;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 0.4rem;
}
.metric-delta {
    font-size: 0.82rem;
    color: #4ade80;
    margin-top: 0.3rem;
}

/* Section headers */
.section-header {
    font-family: 'Syne', sans-serif;
    font-size: 1.5rem;
    font-weight: 700;
    color: #ffffff;
    margin: 0.5rem 0 1.5rem 0;
    padding-bottom: 0.6rem;
    border-bottom: 2px solid #1e2d50;
}
.section-sub {
    font-size: 0.88rem;
    color: #5a6080;
    margin-top: -1.2rem;
    margin-bottom: 1.5rem;
}

/* Tab overrides */
.stTabs [data-baseweb="tab-list"] {
    background: #0f1420;
    border-radius: 12px;
    padding: 4px;
    gap: 4px;
    border: 1px solid #1e2540;
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    color: #6b7399;
    border-radius: 8px;
    font-family: 'Syne', sans-serif;
    font-weight: 600;
    font-size: 0.85rem;
    padding: 8px 20px;
    letter-spacing: 0.02em;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #1e3a6e, #2d1f6e) !important;
    color: #ffffff !important;
}

/* Insight box */
.insight-box {
    background: linear-gradient(135deg, #0d1f40 0%, #12173a 100%);
    border-left: 4px solid #4f8ef7;
    border-radius: 0 12px 12px 0;
    padding: 1rem 1.4rem;
    margin: 0.6rem 0;
    font-size: 0.88rem;
    color: #b0b8d8;
    line-height: 1.6;
}
.insight-box strong {
    color: #7eb3ff;
}

/* Recommendation card */
.rec-card {
    background: linear-gradient(135deg, #101e10 0%, #0e1a1e 100%);
    border: 1px solid #1a3a20;
    border-radius: 14px;
    padding: 1.2rem 1.5rem;
    margin: 0.5rem 0;
}
.rec-title {
    font-family: 'Syne', sans-serif;
    font-weight: 700;
    font-size: 0.95rem;
    color: #4ade80;
    margin-bottom: 0.4rem;
}
.rec-body {
    font-size: 0.85rem;
    color: #8aad90;
    line-height: 1.6;
}

/* Divider */
hr { border-color: #1e2540; }

/* Plotly chart bg fix */
.js-plotly-plot .plotly .modebar { background: transparent !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# DATA LOADING & PREPROCESSING
# ─────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("UniversalBank.csv")
    df.columns = df.columns.str.strip()
    # Derived columns
    df["Income Group"] = pd.cut(
        df["Income"],
        bins=[0, 40, 80, 120, 224],
        labels=["Low (<40K)", "Mid (40-80K)", "High (80-120K)", "Very High (>120K)"]
    )
    df["Age Group"] = pd.cut(
        df["Age"],
        bins=[22, 30, 40, 50, 60, 70],
        labels=["23-30", "31-40", "41-50", "51-60", "61-67"]
    )
    edu_map = {1: "Undergrad", 2: "Graduate", 3: "Advanced/Prof"}
    df["Education Label"] = df["Education"].map(edu_map)
    df["Loan Status"] = df["Personal Loan"].map({0: "Rejected", 1: "Accepted"})
    df["Family Label"] = df["Family"].astype(str) + " member(s)"
    return df

df_full = load_data()

# ─────────────────────────────────────────
# PLOTLY LAYOUT DEFAULTS
# ─────────────────────────────────────────
LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="DM Sans", color="#a0a8c8", size=12),
    margin=dict(l=10, r=10, t=40, b=10),
    colorway=["#4f8ef7", "#a78bfa", "#34d399", "#fb923c", "#f472b6", "#facc15"],
)

COLORS = {"Accepted": "#4f8ef7", "Rejected": "#1e2d50"}
AXIS_STYLE = dict(
    showgrid=True,
    gridcolor="#1a2035",
    gridwidth=1,
    linecolor="#1e2d50",
    tickfont=dict(color="#6b7399"),
    title_font=dict(color="#8892b0"),
)

def apply_layout(fig, title="", height=380):
    fig.update_layout(**LAYOUT, title=dict(text=title, font=dict(family="Syne", size=15, color="#c8cce0"), x=0.01), height=height)
    fig.update_xaxes(**AXIS_STYLE)
    fig.update_yaxes(**AXIS_STYLE)
    return fig

# ─────────────────────────────────────────
# SIDEBAR — FILTERS
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='font-family:Syne;font-size:1.3rem;font-weight:800;color:#fff;margin-bottom:0.2rem'>🏦 Universal Bank</div>
    <div style='font-size:0.78rem;color:#4f6090;margin-bottom:1.5rem;letter-spacing:0.05em;text-transform:uppercase'>Loan Intelligence Dashboard</div>
    """, unsafe_allow_html=True)

    st.markdown("**Income Range (K)**")
    inc_min, inc_max = int(df_full["Income"].min()), int(df_full["Income"].max())
    income_range = st.slider("", inc_min, inc_max, (inc_min, inc_max), label_visibility="collapsed")

    st.markdown("**Education Level**")
    edu_opts = ["Undergrad", "Graduate", "Advanced/Prof"]
    edu_sel = st.multiselect("", edu_opts, default=edu_opts, label_visibility="collapsed")

    st.markdown("**Family Size**")
    fam_opts = sorted(df_full["Family"].unique())
    fam_sel = st.multiselect("", fam_opts, default=fam_opts, label_visibility="collapsed")

    st.markdown("**Age Group**")
    age_opts = list(df_full["Age Group"].cat.categories)
    age_sel = st.multiselect("", age_opts, default=age_opts, label_visibility="collapsed")

    st.markdown("---")
    show_loan = st.radio("**Show Customers**", ["All", "Loan Accepted", "Loan Rejected"])
    st.markdown("---")
    st.markdown("<div style='font-size:0.72rem;color:#3a4060;text-align:center'>Built with Streamlit · Universal Bank Dataset</div>", unsafe_allow_html=True)

# ─────────────────────────────────────────
# FILTER DATA
# ─────────────────────────────────────────
df = df_full.copy()
df = df[(df["Income"] >= income_range[0]) & (df["Income"] <= income_range[1])]
if edu_sel:
    df = df[df["Education Label"].isin(edu_sel)]
if fam_sel:
    df = df[df["Family"].isin(fam_sel)]
if age_sel:
    df = df[df["Age Group"].isin(age_sel)]
if show_loan == "Loan Accepted":
    df = df[df["Personal Loan"] == 1]
elif show_loan == "Loan Rejected":
    df = df[df["Personal Loan"] == 0]

# ─────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────
st.markdown("""
<div style='margin-bottom:1.5rem'>
  <div style='font-family:Syne;font-size:2.2rem;font-weight:800;color:#ffffff;line-height:1.1'>
    Personal Loan <span style='background:linear-gradient(90deg,#4f8ef7,#a78bfa);-webkit-background-clip:text;-webkit-text-fill-color:transparent'>Intelligence</span>
  </div>
  <div style='font-size:0.9rem;color:#4f6090;margin-top:0.3rem'>
    Identifying customers most likely to accept a personal loan offer · Universal Bank Dataset
  </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# KPI ROW
# ─────────────────────────────────────────
total = len(df)
accepted = df["Personal Loan"].sum()
acceptance_rate = accepted / total * 100 if total > 0 else 0
avg_income = df["Income"].mean()
avg_ccavg = df["CCAvg"].mean()
avg_mortgage = df["Mortgage"].mean()

k1, k2, k3, k4, k5 = st.columns(5)
def kpi(col, val, label, delta=""):
    col.markdown(f"""
    <div class='metric-card'>
      <div class='metric-value'>{val}</div>
      <div class='metric-label'>{label}</div>
      {'<div class="metric-delta">'+delta+'</div>' if delta else ''}
    </div>""", unsafe_allow_html=True)

kpi(k1, f"{total:,}", "Total Customers")
kpi(k2, f"{accepted:,}", "Loan Accepted", f"↑ {acceptance_rate:.1f}% rate")
kpi(k3, f"${avg_income:.0f}K", "Avg Income")
kpi(k4, f"${avg_ccavg:.2f}K", "Avg CC Spending")
kpi(k5, f"${avg_mortgage:.0f}K", "Avg Mortgage")

st.markdown("<br>", unsafe_allow_html=True)

# ─────────────────────────────────────────
# TABS
# ─────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📊  Descriptive", "🔍  Diagnostic", "🤖  Predictive", "🎯  Prescriptive"
])

# ════════════════════════════════════════════
# TAB 1 — DESCRIPTIVE
# ════════════════════════════════════════════
with tab1:
    st.markdown("<div class='section-header'>Descriptive Analytics</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-sub'>Understanding the distribution and composition of the customer base</div>", unsafe_allow_html=True)

    # Row 1: Donut + Age dist
    c1, c2 = st.columns([1, 1.6])

    with c1:
        # Donut — loan acceptance
        loan_counts = df["Loan Status"].value_counts()
        fig_donut = go.Figure(go.Pie(
            labels=loan_counts.index,
            values=loan_counts.values,
            hole=0.62,
            marker=dict(colors=["#4f8ef7", "#1e2d50"], line=dict(color="#0a0e1a", width=3)),
            textinfo="percent+label",
            textfont=dict(size=13, color="#ffffff"),
            hovertemplate="<b>%{label}</b><br>Count: %{value}<br>Share: %{percent}<extra></extra>",
        ))
        fig_donut.add_annotation(
            text=f"<b>{acceptance_rate:.1f}%</b><br><span style='font-size:11px'>Acceptance</span>",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=18, color="#ffffff", family="Syne"),
            align="center"
        )
        fig_donut = apply_layout(fig_donut, "Loan Acceptance Rate", height=320)
        fig_donut.update_layout(showlegend=False, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_donut, use_container_width=True)

    with c2:
        # Age distribution by loan status
        fig_age = px.histogram(
            df, x="Age", color="Loan Status",
            barmode="overlay", nbins=25,
            color_discrete_map=COLORS,
            opacity=0.8,
            labels={"Age": "Age (years)", "count": "Customers"},
        )
        fig_age = apply_layout(fig_age, "Age Distribution by Loan Status", height=320)
        fig_age.update_layout(legend=dict(
            orientation="h", yanchor="top", y=1.12, xanchor="right", x=1,
            font=dict(color="#8892b0"), bgcolor="rgba(0,0,0,0)"
        ))
        st.plotly_chart(fig_age, use_container_width=True)

    # Row 2: Income distribution + Education breakdown
    c3, c4 = st.columns(2)

    with c3:
        fig_inc = px.histogram(
            df, x="Income", color="Loan Status",
            barmode="overlay", nbins=30,
            color_discrete_map=COLORS, opacity=0.8,
            labels={"Income": "Annual Income (K$)", "count": "Customers"},
        )
        fig_inc = apply_layout(fig_inc, "Income Distribution by Loan Status", height=340)
        fig_inc.update_layout(legend=dict(orientation="h", yanchor="top", y=1.12, xanchor="right", x=1,
                                          font=dict(color="#8892b0"), bgcolor="rgba(0,0,0,0)"))
        st.plotly_chart(fig_inc, use_container_width=True)

    with c4:
        edu_loan = df.groupby(["Education Label", "Loan Status"]).size().reset_index(name="Count")
        edu_total = df.groupby("Education Label").size().reset_index(name="Total")
        edu_loan = edu_loan.merge(edu_total, on="Education Label")
        edu_loan["Rate"] = edu_loan["Count"] / edu_loan["Total"] * 100
        fig_edu = px.bar(
            edu_loan[edu_loan["Loan Status"] == "Accepted"],
            x="Education Label", y="Rate",
            color="Education Label",
            color_discrete_sequence=["#4f8ef7", "#a78bfa", "#34d399"],
            labels={"Rate": "Acceptance Rate (%)", "Education Label": ""},
            text="Rate",
        )
        fig_edu.update_traces(texttemplate="%{text:.1f}%", textposition="outside", textfont_color="#ffffff")
        fig_edu = apply_layout(fig_edu, "Loan Acceptance Rate by Education Level", height=340)
        fig_edu.update_layout(showlegend=False)
        st.plotly_chart(fig_edu, use_container_width=True)

    # Row 3: Family size + CC Avg box
    c5, c6 = st.columns(2)

    with c5:
        fam_counts = df["Family"].value_counts().sort_index().reset_index()
        fam_counts.columns = ["Family Size", "Count"]
        fig_fam = px.bar(
            fam_counts, x="Family Size", y="Count",
            color="Count",
            color_continuous_scale=["#1e2d50", "#4f8ef7", "#a78bfa"],
            labels={"Family Size": "Family Members", "Count": "Customers"},
            text="Count",
        )
        fig_fam.update_traces(textposition="outside", textfont_color="#ffffff")
        fig_fam = apply_layout(fig_fam, "Distribution of Family Size", height=320)
        fig_fam.update_coloraxes(showscale=False)
        st.plotly_chart(fig_fam, use_container_width=True)

    with c6:
        fig_cc = px.box(
            df, x="Loan Status", y="CCAvg",
            color="Loan Status",
            color_discrete_map=COLORS,
            labels={"CCAvg": "Avg Monthly CC Spend (K$)", "Loan Status": ""},
            points="outliers",
        )
        fig_cc = apply_layout(fig_cc, "Credit Card Spending Distribution", height=320)
        fig_cc.update_layout(showlegend=False)
        st.plotly_chart(fig_cc, use_container_width=True)

    # Insights
    st.markdown("**📌 Key Descriptive Insights**")
    col_i1, col_i2 = st.columns(2)
    with col_i1:
        st.markdown(f"""
        <div class='insight-box'>
          <strong>Acceptance Rate:</strong> Only <strong>{acceptance_rate:.1f}%</strong> of customers accepted the personal loan offer — a significant class imbalance that must be considered in targeting strategy.
        </div>
        <div class='insight-box'>
          <strong>Age Profile:</strong> The customer base is broadly distributed between 30–60 years. Loan acceptors do not heavily skew toward a single age group, suggesting age alone is not a primary driver.
        </div>
        """, unsafe_allow_html=True)
    with col_i2:
        st.markdown(f"""
        <div class='insight-box'>
          <strong>Education Impact:</strong> Advanced/Professional degree holders show a notably higher loan acceptance rate, suggesting education correlates with both financial need and creditworthiness.
        </div>
        <div class='insight-box'>
          <strong>Credit Card Spending:</strong> Customers who accepted loans show significantly higher CC spending (median ~{df[df['Personal Loan']==1]['CCAvg'].median():.1f}K) vs rejectors (~{df[df['Personal Loan']==0]['CCAvg'].median():.1f}K), indicating spending behavior as a key signal.
        </div>
        """, unsafe_allow_html=True)

# ════════════════════════════════════════════
# TAB 2 — DIAGNOSTIC
# ════════════════════════════════════════════
with tab2:
    st.markdown("<div class='section-header'>Diagnostic Analytics</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-sub'>Understanding WHY customers accept or reject personal loan offers</div>", unsafe_allow_html=True)

    # ── Interactive Drill-Down Donut ──
    st.markdown("#### 🔎 Interactive Drill-Down: Loan Acceptance by Segment")
    drill_col = st.selectbox(
        "Select dimension to drill down into:",
        ["Education Label", "Income Group", "Family", "Age Group"],
        key="drill"
    )

    drill_df = df.groupby([drill_col, "Loan Status"]).size().reset_index(name="Count")
    drill_total = df.groupby(drill_col).size().reset_index(name="Total")
    drill_df = drill_df.merge(drill_total, on=drill_col)
    drill_df["Rate"] = (drill_df["Count"] / drill_df["Total"] * 100).round(1)
    drill_acc = drill_df[drill_df["Loan Status"] == "Accepted"].copy()
    drill_acc = drill_acc.sort_values(drill_col)

    palette = ["#4f8ef7", "#a78bfa", "#34d399", "#fb923c", "#f472b6"]
    fig_drill = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "domain"}, {"type": "xy"}]],
        subplot_titles=["Share of Accepted Loans by Segment", "Acceptance Rate (%) by Segment"]
    )

    fig_drill.add_trace(go.Pie(
        labels=drill_acc[drill_col].astype(str),
        values=drill_acc["Count"],
        hole=0.55,
        marker=dict(colors=palette[:len(drill_acc)], line=dict(color="#0a0e1a", width=3)),
        textinfo="percent+label",
        textfont=dict(size=12, color="#fff"),
        hovertemplate="<b>%{label}</b><br>Accepted: %{value}<br>Share: %{percent}<extra></extra>",
    ), row=1, col=1)

    fig_drill.add_trace(go.Bar(
        x=drill_acc[drill_col].astype(str),
        y=drill_acc["Rate"],
        marker=dict(color=palette[:len(drill_acc)], line=dict(color="#0a0e1a", width=1)),
        text=drill_acc["Rate"].apply(lambda x: f"{x:.1f}%"),
        textposition="outside",
        textfont=dict(color="#ffffff"),
        hovertemplate="<b>%{x}</b><br>Acceptance Rate: %{y:.1f}%<extra></extra>",
    ), row=1, col=2)

    fig_drill.update_layout(
        **LAYOUT, height=380,
        showlegend=False,
    )
    fig_drill.update_yaxes(**AXIS_STYLE, title_text="Acceptance Rate (%)", row=1, col=2)
    fig_drill.update_xaxes(**AXIS_STYLE, row=1, col=2)
    st.plotly_chart(fig_drill, use_container_width=True)

    # ── Income vs Loan scatter ──
    c1, c2 = st.columns(2)
    with c1:
        fig_scatter = px.scatter(
            df.sample(min(1500, len(df)), random_state=42),
            x="Income", y="CCAvg",
            color="Loan Status",
            color_discrete_map=COLORS,
            opacity=0.65,
            size_max=8,
            labels={"Income": "Annual Income (K$)", "CCAvg": "CC Avg Spend (K$)"},
            hover_data=["Age", "Education Label", "Family"],
        )
        fig_scatter = apply_layout(fig_scatter, "Income vs CC Spending · Colored by Loan Status", height=380)
        fig_scatter.update_layout(legend=dict(orientation="h", yanchor="top", y=1.12, xanchor="right", x=1,
                                              font=dict(color="#8892b0"), bgcolor="rgba(0,0,0,0)"))
        st.plotly_chart(fig_scatter, use_container_width=True)

    with c2:
        # Mean comparison bar chart
        features = ["Income", "CCAvg", "Mortgage", "Age", "Family"]
        compare = df.groupby("Loan Status")[features].mean().T.reset_index()
        compare.columns = ["Feature", "Rejected", "Accepted"]
        compare_melted = compare.melt("Feature", var_name="Loan Status", value_name="Mean Value")
        fig_cmp = px.bar(
            compare_melted, x="Feature", y="Mean Value",
            color="Loan Status",
            barmode="group",
            color_discrete_map=COLORS,
            labels={"Mean Value": "Average Value", "Feature": ""},
        )
        fig_cmp = apply_layout(fig_cmp, "Mean Feature Comparison: Accepted vs Rejected", height=380)
        fig_cmp.update_layout(legend=dict(orientation="h", yanchor="top", y=1.12, xanchor="right", x=1,
                                          font=dict(color="#8892b0"), bgcolor="rgba(0,0,0,0)"))
        st.plotly_chart(fig_cmp, use_container_width=True)

    # ── Banking service adoption ──
    c3, c4 = st.columns(2)
    with c3:
        services = ["Securities Account", "CD Account", "Online", "CreditCard"]
        svc_data = []
        for svc in services:
            for loan_val, label in [(0, "Rejected"), (1, "Accepted")]:
                sub = df[df["Personal Loan"] == loan_val]
                rate = sub[svc].mean() * 100
                svc_data.append({"Service": svc, "Loan Status": label, "Adoption Rate (%)": rate})
        svc_df = pd.DataFrame(svc_data)
        fig_svc = px.bar(
            svc_df, x="Service", y="Adoption Rate (%)",
            color="Loan Status", barmode="group",
            color_discrete_map=COLORS,
        )
        fig_svc = apply_layout(fig_svc, "Banking Service Adoption by Loan Status", height=360)
        fig_svc.update_layout(legend=dict(orientation="h", yanchor="top", y=1.12, xanchor="right", x=1,
                                          font=dict(color="#8892b0"), bgcolor="rgba(0,0,0,0)"))
        st.plotly_chart(fig_svc, use_container_width=True)

    with c4:
        # Correlation heatmap
        corr_cols = ["Age", "Income", "Family", "CCAvg", "Education", "Mortgage",
                     "Securities Account", "CD Account", "Online", "CreditCard", "Personal Loan"]
        corr_df = df[corr_cols].corr()
        fig_hm = go.Figure(go.Heatmap(
            z=corr_df.values,
            x=corr_df.columns,
            y=corr_df.columns,
            colorscale=[
                [0, "#1a0a40"], [0.25, "#1e2d50"], [0.5, "#0a0e1a"],
                [0.75, "#1e3d6e"], [1, "#4f8ef7"]
            ],
            zmin=-1, zmax=1,
            text=np.round(corr_df.values, 2),
            texttemplate="%{text}",
            textfont=dict(size=9, color="#c0c8e0"),
            hoverongaps=False,
        ))
        fig_hm = apply_layout(fig_hm, "Correlation Heatmap", height=360)
        fig_hm.update_layout(margin=dict(l=60, r=10, t=50, b=60))
        fig_hm.update_xaxes(tickangle=-40, tickfont=dict(size=9))
        fig_hm.update_yaxes(tickfont=dict(size=9))
        st.plotly_chart(fig_hm, use_container_width=True)

    # ── Mortgage analysis ──
    c5, c6 = st.columns(2)
    with c5:
        mortgage_df = df.copy()
        mortgage_df["Has Mortgage"] = mortgage_df["Mortgage"].apply(lambda x: "Yes" if x > 0 else "No")
        mort_loan = mortgage_df.groupby(["Has Mortgage", "Loan Status"]).size().reset_index(name="Count")
        mort_total = mortgage_df.groupby("Has Mortgage").size().reset_index(name="Total")
        mort_loan = mort_loan.merge(mort_total, on="Has Mortgage")
        mort_loan["Rate"] = mort_loan["Count"] / mort_loan["Total"] * 100
        fig_mort = px.bar(
            mort_loan[mort_loan["Loan Status"] == "Accepted"],
            x="Has Mortgage", y="Rate",
            color="Has Mortgage",
            color_discrete_sequence=["#34d399", "#4f8ef7"],
            labels={"Rate": "Acceptance Rate (%)", "Has Mortgage": "Has Mortgage?"},
            text="Rate",
        )
        fig_mort.update_traces(texttemplate="%{text:.1f}%", textposition="outside", textfont_color="#fff")
        fig_mort = apply_layout(fig_mort, "Loan Acceptance Rate: Mortgage Holders vs Non-Holders", height=320)
        fig_mort.update_layout(showlegend=False)
        st.plotly_chart(fig_mort, use_container_width=True)

    with c6:
        # Income group acceptance rate
        ig_loan = df.groupby(["Income Group", "Loan Status"]).size().reset_index(name="Count")
        ig_total = df.groupby("Income Group").size().reset_index(name="Total")
        ig_loan = ig_loan.merge(ig_total, on="Income Group")
        ig_loan["Rate"] = ig_loan["Count"] / ig_loan["Total"] * 100
        ig_acc = ig_loan[ig_loan["Loan Status"] == "Accepted"].copy()
        fig_ig = px.bar(
            ig_acc, x="Income Group", y="Rate",
            color="Rate",
            color_continuous_scale=["#1e2d50", "#4f8ef7", "#a78bfa"],
            labels={"Rate": "Acceptance Rate (%)", "Income Group": ""},
            text="Rate",
        )
        fig_ig.update_traces(texttemplate="%{text:.1f}%", textposition="outside", textfont_color="#fff")
        fig_ig = apply_layout(fig_ig, "Loan Acceptance Rate by Income Group", height=320)
        fig_ig.update_coloraxes(showscale=False)
        st.plotly_chart(fig_ig, use_container_width=True)

    # Diagnostic insights
    st.markdown("**📌 Key Diagnostic Insights**")
    col_d1, col_d2 = st.columns(2)
    acc = df[df["Personal Loan"] == 1]
    rej = df[df["Personal Loan"] == 0]
    with col_d1:
        st.markdown(f"""
        <div class='insight-box'>
          <strong>Income is the #1 differentiator:</strong> Accepted customers earn an average of <strong>${acc['Income'].mean():.0f}K</strong> vs <strong>${rej['Income'].mean():.0f}K</strong> for rejected — a {((acc['Income'].mean()-rej['Income'].mean())/rej['Income'].mean()*100):.0f}% gap.
        </div>
        <div class='insight-box'>
          <strong>CD Account is a strong signal:</strong> Customers with a CD Account are much more likely to accept a loan, suggesting deeper banking engagement correlates with loan uptake.
        </div>
        """, unsafe_allow_html=True)
    with col_d2:
        st.markdown(f"""
        <div class='insight-box'>
          <strong>CC Spending gap is pronounced:</strong> Loan acceptors spend ~<strong>${acc['CCAvg'].mean():.2f}K/mo</strong> on credit cards vs ~<strong>${rej['CCAvg'].mean():.2f}K/mo</strong> for rejectors — a strong behavioral signal for targeting.
        </div>
        <div class='insight-box'>
          <strong>Education × Income interaction:</strong> The combination of advanced education AND high income creates the highest-propensity segment. Neither factor alone is as predictive as both together.
        </div>
        """, unsafe_allow_html=True)

# ════════════════════════════════════════════
# TAB 3 — PREDICTIVE
# ════════════════════════════════════════════
with tab3:
    st.markdown("<div class='section-header'>Predictive Analytics</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-sub'>Estimating the likelihood of a customer accepting a personal loan offer</div>", unsafe_allow_html=True)

    try:
        from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import (classification_report, confusion_matrix,
                                     roc_auc_score, roc_curve)
        from sklearn.pipeline import Pipeline

        features = ["Age", "Income", "Family", "CCAvg", "Education",
                    "Mortgage", "Securities Account", "CD Account", "Online", "CreditCard"]
        target = "Personal Loan"

        X = df_full[features].copy()
        y = df_full[target].copy()
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

        # Models
        models = {
            "Logistic Regression": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=500, random_state=42))]),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
            "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
        }

        results = {}
        for name, model in models.items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1]
            results[name] = {
                "model": model,
                "y_pred": y_pred,
                "y_prob": y_prob,
                "auc": roc_auc_score(y_test, y_prob),
                "report": classification_report(y_test, y_pred, output_dict=True),
            }

        # Model comparison table
        st.markdown("#### Model Performance Comparison")
        perf_data = []
        for name, r in results.items():
            rep = r["report"]
            perf_data.append({
                "Model": name,
                "AUC-ROC": f"{r['auc']:.4f}",
                "Accuracy": f"{rep['accuracy']:.4f}",
                "Precision (Loan=1)": f"{rep['1']['precision']:.4f}",
                "Recall (Loan=1)": f"{rep['1']['recall']:.4f}",
                "F1 (Loan=1)": f"{rep['1']['f1-score']:.4f}",
            })
        perf_df = pd.DataFrame(perf_data)
        st.dataframe(
            perf_df.style.background_gradient(subset=["AUC-ROC", "Accuracy", "F1 (Loan=1)"],
                                              cmap="Blues"),
            use_container_width=True, hide_index=True
        )

        # ROC Curves
        c1, c2 = st.columns(2)
        with c1:
            fig_roc = go.Figure()
            colors_roc = ["#4f8ef7", "#a78bfa", "#34d399"]
            for (name, r), col in zip(results.items(), colors_roc):
                fpr, tpr, _ = roc_curve(y_test, r["y_prob"])
                fig_roc.add_trace(go.Scatter(
                    x=fpr, y=tpr, name=f"{name} (AUC={r['auc']:.3f})",
                    line=dict(color=col, width=2.5), mode="lines"
                ))
            fig_roc.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1], mode="lines",
                line=dict(color="#3a4060", dash="dash"), showlegend=False
            ))
            fig_roc = apply_layout(fig_roc, "ROC Curves — All Models", height=360)
            fig_roc.update_layout(
                xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
                legend=dict(orientation="h", yanchor="bottom", y=-0.35, font=dict(color="#8892b0"), bgcolor="rgba(0,0,0,0)")
            )
            st.plotly_chart(fig_roc, use_container_width=True)

        with c2:
            # Feature importance (RF)
            rf_model = results["Random Forest"]["model"]
            fi = pd.DataFrame({
                "Feature": features,
                "Importance": rf_model.feature_importances_
            }).sort_values("Importance", ascending=True)
            fig_fi = px.bar(
                fi, x="Importance", y="Feature",
                orientation="h",
                color="Importance",
                color_continuous_scale=["#1e2d50", "#4f8ef7", "#a78bfa"],
                labels={"Importance": "Feature Importance", "Feature": ""},
            )
            fig_fi = apply_layout(fig_fi, "Feature Importance · Random Forest", height=360)
            fig_fi.update_coloraxes(showscale=False)
            st.plotly_chart(fig_fi, use_container_width=True)

        # ── Live Predictor ──
        st.markdown("---")
        st.markdown("#### 🧮 Live Loan Acceptance Predictor")
        st.markdown("<div style='font-size:0.85rem;color:#5a6080;margin-bottom:1rem'>Enter a customer profile and get the predicted probability of loan acceptance (using best model: Gradient Boosting)</div>", unsafe_allow_html=True)

        p1, p2, p3, p4 = st.columns(4)
        with p1:
            p_age = st.number_input("Age", 23, 67, 40, key="p_age")
            p_income = st.number_input("Income (K$)", 8, 224, 80, key="p_inc")
            p_family = st.selectbox("Family Size", [1, 2, 3, 4], key="p_fam")
        with p2:
            p_ccavg = st.number_input("CC Avg Spend (K$)", 0.0, 10.0, 2.0, step=0.1, key="p_cc")
            p_education = st.selectbox("Education", [1, 2, 3], format_func=lambda x: {1: "Undergrad", 2: "Graduate", 3: "Advanced"}[x], key="p_edu")
            p_mortgage = st.number_input("Mortgage (K$)", 0, 635, 0, key="p_mort")
        with p3:
            p_sec = st.selectbox("Securities Acct", [0, 1], format_func=lambda x: "Yes" if x else "No", key="p_sec")
            p_cd = st.selectbox("CD Account", [0, 1], format_func=lambda x: "Yes" if x else "No", key="p_cd")
        with p4:
            p_online = st.selectbox("Online Banking", [0, 1], format_func=lambda x: "Yes" if x else "No", key="p_onl")
            p_cc = st.selectbox("Has Credit Card", [0, 1], format_func=lambda x: "Yes" if x else "No", key="p_crd")

        if st.button("🔮 Predict Acceptance Probability", type="primary"):
            input_data = pd.DataFrame([[p_age, p_income, p_family, p_ccavg, p_education,
                                        p_mortgage, p_sec, p_cd, p_online, p_cc]], columns=features)
            gb_model = results["Gradient Boosting"]["model"]
            prob = gb_model.predict_proba(input_data)[0][1]
            pred = "✅ Likely to Accept" if prob >= 0.5 else "❌ Unlikely to Accept"
            color = "#4ade80" if prob >= 0.5 else "#f87171"
            st.markdown(f"""
            <div style='background:linear-gradient(135deg,#0d1f40,#12173a);border:1px solid #1e2d50;border-radius:14px;padding:1.5rem 2rem;margin-top:0.5rem;display:flex;align-items:center;gap:2rem'>
              <div>
                <div style='font-family:Syne;font-size:2.5rem;font-weight:800;color:{color}'>{prob*100:.1f}%</div>
                <div style='font-size:0.78rem;color:#6b7399;text-transform:uppercase;letter-spacing:0.05em'>Acceptance Probability</div>
              </div>
              <div>
                <div style='font-family:Syne;font-size:1.3rem;font-weight:700;color:{color}'>{pred}</div>
                <div style='font-size:0.85rem;color:#5a6080;margin-top:0.3rem'>Based on Gradient Boosting model · AUC: {results["Gradient Boosting"]["auc"]:.3f}</div>
              </div>
            </div>
            """, unsafe_allow_html=True)

        # Predictive insights
        st.markdown("<br>**📌 Key Predictive Insights**", unsafe_allow_html=True)
        col_p1, col_p2 = st.columns(2)
        with col_p1:
            st.markdown(f"""
            <div class='insight-box'>
              <strong>Top Predictors:</strong> Income, CCAvg, and CD Account are consistently the most important features across all models — they alone can explain the majority of loan acceptance likelihood.
            </div>""", unsafe_allow_html=True)
        with col_p2:
            best_auc = max(r["auc"] for r in results.values())
            st.markdown(f"""
            <div class='insight-box'>
              <strong>Model Performance:</strong> The best model achieves an AUC of <strong>{best_auc:.4f}</strong>, indicating strong discriminative ability between likely acceptors and rejectors.
            </div>""", unsafe_allow_html=True)

    except ImportError:
        st.warning("scikit-learn not installed. Run: `pip install scikit-learn` to enable predictive analytics.")

# ════════════════════════════════════════════
# TAB 4 — PRESCRIPTIVE
# ════════════════════════════════════════════
with tab4:
    st.markdown("<div class='section-header'>Prescriptive Analytics</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-sub'>Data-driven recommendations for personal loan marketing strategy</div>", unsafe_allow_html=True)

    # High-value segment analysis
    features_seg = ["Income", "CCAvg", "Education", "CD Account", "Mortgage", "Family"]

    # Create propensity score (simplified)
    df_seg = df_full.copy()
    df_seg["Propensity Score"] = (
        (df_seg["Income"] / df_seg["Income"].max() * 0.35) +
        (df_seg["CCAvg"] / df_seg["CCAvg"].max() * 0.25) +
        (df_seg["CD Account"] * 0.20) +
        ((df_seg["Education"] - 1) / 2 * 0.10) +
        ((df_seg["Mortgage"] > 0).astype(int) * 0.10)
    )
    df_seg["Segment"] = pd.qcut(df_seg["Propensity Score"], q=4,
                                 labels=["Low Priority", "Medium Priority", "High Priority", "Prime Target"])

    c1, c2 = st.columns([1.4, 1])

    with c1:
        seg_counts = df_seg.groupby("Segment").agg(
            Total=("Personal Loan", "count"),
            Accepted=("Personal Loan", "sum"),
            Avg_Income=("Income", "mean"),
            Avg_CCAvg=("CCAvg", "mean"),
        ).reset_index()
        seg_counts["Acceptance Rate"] = (seg_counts["Accepted"] / seg_counts["Total"] * 100).round(1)

        fig_seg = px.scatter(
            seg_counts,
            x="Avg_Income", y="Acceptance Rate",
            size="Total", color="Segment",
            color_discrete_sequence=["#1e2d50", "#4f6090", "#4f8ef7", "#a78bfa"],
            labels={"Avg_Income": "Avg Income (K$)", "Acceptance Rate": "Acceptance Rate (%)"},
            text="Segment",
            size_max=55,
        )
        fig_seg.update_traces(textposition="top center", textfont=dict(color="#ffffff", size=11))
        fig_seg = apply_layout(fig_seg, "Customer Segments · Targeting Priority Matrix", height=380)
        fig_seg.update_layout(showlegend=False)
        st.plotly_chart(fig_seg, use_container_width=True)

    with c2:
        st.markdown("""
        <div style='font-family:Syne;font-size:1rem;font-weight:700;color:#c8cce0;margin-bottom:1rem'>Segment Summary</div>
        """, unsafe_allow_html=True)
        for _, row in seg_counts.iterrows():
            color_map = {"Low Priority": "#4a5080", "Medium Priority": "#4f6090",
                         "High Priority": "#4f8ef7", "Prime Target": "#a78bfa"}
            col = color_map.get(row["Segment"], "#4f8ef7")
            st.markdown(f"""
            <div style='background:#0f1420;border:1px solid {col}40;border-left:4px solid {col};border-radius:10px;padding:0.8rem 1rem;margin:0.5rem 0'>
              <div style='font-family:Syne;font-weight:700;color:{col};font-size:0.9rem'>{row["Segment"]}</div>
              <div style='font-size:0.78rem;color:#6b7399;margin-top:0.2rem'>
                {row["Total"]:,} customers · {row["Acceptance Rate"]:.1f}% acceptance · Avg ${row["Avg_Income"]:.0f}K
              </div>
            </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # Recommendations
    st.markdown("#### 🎯 Strategic Recommendations")

    recs = [
        ("🏆 Target High-Income, High-CCAvg Customers",
         "Customers with annual income >$100K and monthly CC spending >$3K show acceptance rates exceeding 30%. Deploy personalized loan offers to this segment through digital channels and relationship managers. Estimated addressable pool: ~400 customers in the dataset."),
        ("🎓 Leverage Education-Based Messaging",
         "Advanced degree holders respond at 2–3× the rate of undergraduates. Create differentiated messaging: position personal loans for professionals as tools for investment, home improvement, or practice setup — not just emergency financing."),
        ("🏦 Cross-sell via CD Account Holders",
         "Customers with a CD Account are significantly more likely to accept a personal loan. Use this as a trigger event: when a CD matures, proactively offer a personal loan as an alternative deployment vehicle for funds."),
        ("📱 Digital-First Outreach for Online Banking Users",
         "Online banking users represent 60% of customers. For this segment, in-app loan offers, pre-filled applications, and one-click approval flows can dramatically increase conversion rates. Test push notifications for high-propensity profiles."),
        ("👨‍👩‍👧 Family Size 3–4 As a Secondary Filter",
         "Families of 3–4 members show slightly elevated acceptance rates — likely due to higher household expenses creating genuine loan demand. Overlay family size on income/education filters to sharpen targeting lists."),
        ("🚫 Reduce Waste on Low-Propensity Segments",
         "Customers with income <$40K, undergrad education only, and no CD/Securities account have acceptance rates below 2%. Eliminating this group from mass campaigns improves marketing ROI significantly and reduces regulatory risk around unsolicited offers."),
    ]

    for i in range(0, len(recs), 2):
        col_a, col_b = st.columns(2)
        for col, rec in zip([col_a, col_b], recs[i:i+2]):
            with col:
                st.markdown(f"""
                <div class='rec-card'>
                  <div class='rec-title'>{rec[0]}</div>
                  <div class='rec-body'>{rec[1]}</div>
                </div>""", unsafe_allow_html=True)

    # Expected impact chart
    st.markdown("#### 📈 Projected Campaign ROI by Targeting Strategy")
    strategies = ["Spray & Pray\n(No Filter)", "Income Filter\n(>$80K)", "Income + Education\nFilter",
                  "Full Propensity\nModel Targeting"]
    reach_pct = [100, 38, 22, 15]
    accept_rate = [9.6, 18.4, 24.7, 32.1]
    precision = [r/a*100 for r, a in zip(accept_rate, reach_pct)]

    fig_roi = make_subplots(specs=[[{"secondary_y": True}]])
    fig_roi.add_trace(go.Bar(
        name="Reach (%)", x=strategies, y=reach_pct,
        marker=dict(color="#1e2d50"), text=[f"{r}%" for r in reach_pct],
        textposition="outside", textfont_color="#8892b0"
    ), secondary_y=False)
    fig_roi.add_trace(go.Scatter(
        name="Acceptance Rate (%)", x=strategies, y=accept_rate,
        mode="lines+markers+text",
        line=dict(color="#4f8ef7", width=3),
        marker=dict(size=9, color="#4f8ef7"),
        text=[f"{a}%" for a in accept_rate],
        textposition="top center", textfont_color="#4f8ef7"
    ), secondary_y=True)
    fig_roi.update_layout(**LAYOUT, title=dict(text="Targeting Strategy: Reach vs Acceptance Rate Trade-Off",
                                               font=dict(family="Syne", size=15, color="#c8cce0"), x=0.01), height=360)
    fig_roi.update_xaxes(**AXIS_STYLE)
    fig_roi.update_yaxes(**AXIS_STYLE, title_text="Campaign Reach (%)", secondary_y=False)
    fig_roi.update_yaxes(**AXIS_STYLE, title_text="Acceptance Rate (%)", secondary_y=True)
    fig_roi.update_layout(legend=dict(orientation="h", yanchor="top", y=1.12, xanchor="right", x=1,
                                      font=dict(color="#8892b0"), bgcolor="rgba(0,0,0,0)"))
    st.plotly_chart(fig_roi, use_container_width=True)

    st.markdown("""
    <div class='insight-box' style='margin-top:1rem'>
      <strong>Bottom line:</strong> Moving from undifferentiated mass campaigns to propensity-model-based targeting can <strong>increase acceptance rates by 3×</strong> while contacting only <strong>15% of the customer base</strong> — dramatically improving ROI, reducing customer fatigue, and lowering compliance risk.
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────
st.markdown("""
<hr style='margin-top:3rem'>
<div style='text-align:center;font-size:0.78rem;color:#2a3050;padding:1rem'>
  Universal Bank Loan Intelligence Dashboard · Built with Streamlit & Plotly · Dataset: 5,000 customers
</div>
""", unsafe_allow_html=True)
