from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from scipy.sparse import hstack


# =========================================================
# 1. PAGE SETUP & CONSTANTS
# =========================================================

st.set_page_config(
    page_title="ComplaintIQ | Customer Complaint Intelligence",
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "complaint_classifier.pkl"
DATA_PATH = BASE_DIR / "Clean_complaint_data.csv"

URGENCY_LABELS = {
    "P1": "P1 · Critical",
    "P2": "P2 · High",
    "P3": "P3 · Standard",
}

URGENCY_COLORS = ["#E11D48", "#6D4AFF", "#A78BFA"]

LOGO_ICON_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40" width="40" height="40">
  <defs>
    <linearGradient id="ciqGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#6D4AFF"/>
      <stop offset="100%" stop-color="#A78BFA"/>
    </linearGradient>
  </defs>
  <rect width="40" height="40" rx="11" fill="url(#ciqGrad)"/>
  <path d="M10 13.5C10 11.57 11.57 10 13.5 10H26.5C28.43 10 30 11.57 30 13.5V22.5C30 24.43 28.43 26 26.5 26H17.5L12 30.5V26H13.5C11.57 26 10 24.43 10 22.5V13.5Z" fill="white" fill-opacity="0.18"/>
  <path d="M14 20.5L17.5 17L20.5 19.5L26 14" stroke="#FFFFFF" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" fill="none"/>
  <circle cx="26" cy="14" r="2.1" fill="#22B8CF" stroke="#FFFFFF" stroke-width="1.2"/>
</svg>
""".strip()

st.logo(LOGO_ICON_SVG, size="large")


# =========================================================
# 2. COLOR PALETTE & CLEAN LAYOUT STYLING
# =========================================================

PAGE_THEMES = {
    "Dashboard & Insights": {
        "bg": "radial-gradient(circle at 4% 0%, rgba(167,139,250,0.16), transparent 25%), #F7F5FF",
        "header": "rgba(247, 245, 255, 0.88)",
        "sidebar": "linear-gradient(180deg, #24143B 0%, #30204B 55%, #1D1231 100%)",
        "hero": "linear-gradient(115deg, #6D4AFF 0%, #8B6BFA 52%, #B58AF7 100%)",
        "accent": "#6D4AFF",
        "card_bg": "#FFFFFF",
        "card_border": "#E9E3F5",
        "text": "#211A2C",
        "muted": "#625B6E",
    },
    "Classify Complaint": {
        "bg": "#F4F4F6",
        "header": "rgba(244, 244, 246, 0.92)",
        "sidebar": "linear-gradient(180deg, #24143B 0%, #30204B 55%, #1D1231 100%)",
        "hero": "linear-gradient(115deg, #7650C8 0%, #8B6BD1 55%, #B39AE6 100%)",
        "accent": "#7650C8",
        "card_bg": "#FFFFFF",
        "card_border": "#DEDEE4",
        "text": "#24232B",
        "muted": "#5E5A67",
    },
    "Dataset Insights": {
        "bg": "radial-gradient(circle at 95% 0%, rgba(112,84,216,0.08), transparent 24%), #F5F5FA",
        "header": "rgba(245, 245, 250, 0.92)",
        "sidebar": "linear-gradient(180deg, #29234F 0%, #211C42 100%)",
        "hero": "linear-gradient(115deg, #332A68 0%, #5945A6 55%, #8069D2 100%)",
        "accent": "#5945A6",
        "card_bg": "#FFFFFF",
        "card_border": "#E4E1F0",
        "text": "#29283A",
        "muted": "#66647A",
    },
    "Model Details": {
        "bg": "radial-gradient(circle at 88% 0%, rgba(130,116,245,0.10), transparent 25%), #171827",
        "header": "rgba(23, 24, 39, 0.94)",
        "sidebar": "linear-gradient(180deg, #11121F 0%, #191A2B 100%)",
        "hero": "linear-gradient(115deg, #24263D 0%, #303253 58%, #41416F 100%)",
        "accent": "#8274F5",
        "card_bg": "#242638",
        "card_border": "#373A55",
        "text": "#F2F2FA",
        "muted": "#B9BBD0",
    },
}


def apply_page_style(page_name: str) -> None:
    """Apply the preserved purple/lavender palette for the active page."""
    t = PAGE_THEMES[page_name]
    is_dark = page_name == "Model Details"
    input_bg = "#202235" if is_dark else "#FFFFFF"
    sec_btn_bg = "#EDE9FE" if is_dark else "#FFFFFF"
    df_filter = "filter: invert(.88) hue-rotate(180deg);" if is_dark else ""

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
        html, body, [class*="css"] {{ font-family: 'DM Sans', sans-serif; }}

        .stApp {{ background: {t['bg']} !important; color: {t['text']} !important; }}
        [data-testid="stHeader"] {{ background: {t['header']} !important; }}
        .block-container {{ max-width: 1260px; padding-top: 3.4rem; padding-bottom: 2.5rem; }}

        h1, h2, h3, h4 {{ color: {t['text']} !important; letter-spacing: -0.025em; }}
        p, label, .stMarkdown, [data-testid="stCaptionContainer"] {{ color: {t['muted']}; }}

        /* Sidebar */
        [data-testid="stSidebar"] {{
            background: {t['sidebar']} !important;
            border-right: 1px solid rgba(196, 181, 253, 0.20) !important;
        }}
        [data-testid="stSidebar"] * {{ color: #F7F3FF; }}
        [data-testid="stSidebar"] [data-testid="stRadio"] label {{
            border-radius: 10px;
            padding: 8px 12px;
            border: 1px solid transparent;
        }}
        [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {{
            background: rgba(167, 139, 250, 0.14);
        }}
        [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {{
            background: rgba(109, 74, 255, 0.34);
            border-color: rgba(167, 139, 250, 0.55);
        }}
        [data-testid="stSidebar"] div[data-baseweb="select"] > div {{
            background: rgba(255, 255, 255, 0.10) !important;
            border: 1px solid rgba(196, 181, 253, 0.30) !important;
            border-radius: 10px !important;
        }}
        [data-testid="stSidebar"] div[data-baseweb="select"] * {{ color: #F7F3FF !important; }}

        .sidebar-brand {{ display: flex; align-items: center; gap: 12px; padding: 4px 0 12px 0; }}
        .sidebar-brand-title {{ font-size: 1.38rem; font-weight: 800; color: #FFFFFF !important; line-height: 1.1; }}
        .sidebar-brand-sub {{ font-size: 0.70rem; font-weight: 700; color: #C4B5FD !important; letter-spacing: 0.1em; }}
        .sidebar-card {{
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(196, 181, 253, 0.22);
            border-radius: 13px;
            padding: 12px 14px;
            margin: 8px 0;
        }}
        .sidebar-card-meta {{ font-size: 0.78rem; color: #D8CEFA !important; margin-top: 5px; line-height: 1.45; }}

        /* Hero & Cards */
        .hero {{
            padding: 26px 32px;
            border-radius: 22px;
            background: {t['hero']} !important;
            box-shadow: 0 14px 32px rgba(55, 43, 105, 0.16);
            margin-bottom: 22px;
        }}
        .hero-kicker {{ color: #F1ECFF; font-size: 0.76rem; font-weight: 800; letter-spacing: 0.15em; }}
        .hero h1 {{ color: #FFFFFF !important; font-size: clamp(1.85rem, 3.6vw, 2.7rem); margin: 6px 0 8px 0; font-weight: 800; }}
        .hero p {{ color: #F7F3FF !important; font-size: 0.98rem; margin: 0; max-width: 740px; }}

        [data-testid="stMetric"] {{
            background: {t['card_bg']} !important;
            border: 1px solid {t['card_border']} !important;
            border-radius: 16px;
            padding: 14px 18px;
            box-shadow: 0 6px 20px rgba(45, 27, 77, 0.05);
        }}
        [data-testid="stMetricLabel"] {{ color: {t['muted']} !important; }}
        [data-testid="stMetricValue"] {{ color: {t['text']} !important; }}

        /* Inputs & Buttons */
        .stTextArea textarea, .stTextInput input, div[data-baseweb="select"] > div {{
            background: {input_bg} !important;
            color: {t['text']} !important;
            border: 1px solid {t['card_border']} !important;
            border-radius: 12px !important;
        }}
        div[data-baseweb="select"] * {{ color: {t['text']} !important; }}
        [data-baseweb="popover"], [data-baseweb="menu"] {{ background: {input_bg} !important; }}

        .stButton button[data-testid="stBaseButton-secondary"] {{
            background: {sec_btn_bg} !important;
            color: #111111 !important;
            border: 1px solid #CFC4EC !important;
            border-radius: 11px;
            font-weight: 700;
        }}
        .stButton button[data-testid="stBaseButton-secondary"] * {{ color: #111111 !important; }}
        .stButton button[data-testid="stBaseButton-secondary"]:hover {{
            background: #EFEAFE !important;
            border-color: {t['accent']} !important;
        }}
        .stButton button[data-testid="stBaseButton-primary"], .stFormSubmitButton button {{
            background: {t['accent']} !important;
            color: #FFFFFF !important;
            border: 0;
            border-radius: 11px;
            font-weight: 800;
        }}
        .stButton button[data-testid="stBaseButton-primary"] *, .stFormSubmitButton button * {{ color: #FFFFFF !important; }}

        .result-banner {{
            background: linear-gradient(110deg, #EEE9FF 0%, #F7F1FF 100%);
            border: 1px solid #D9CDFB;
            border-radius: 16px;
            padding: 18px 22px;
            margin: 10px 0 16px 0;
        }}
        .result-label {{ color: #6D4AFF; font-size: 0.74rem; font-weight: 800; letter-spacing: 0.12em; }}
        .result-category {{ color: #24143B; font-size: 1.6rem; font-weight: 800; margin-top: 4px; }}
        [data-testid="stDataFrame"] {{ border: 1px solid {t['card_border']} !important; border-radius: 12px; {df_filter} }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# 3. LOAD MODEL & DATASET
# =========================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    return None


try:
    artifacts = load_model()
    model = artifacts["model"]
    tfidf = artifacts["tfidf"]
    encoder = artifacts["encoder"]
except Exception as error:
    st.error("Could not load 'complaint_classifier.pkl'. Keep it in the same folder as app.py.")
    st.exception(error)
    st.stop()

df = load_data()
language_options = list(encoder.categories_[0])
channel_options = list(encoder.categories_[1])


# =========================================================
# 4. HELPER FUNCTIONS
# =========================================================

def readable_channel(value: str) -> str:
    return "Unknown" if value == "Unknown" else value.replace("_", " ").title()


def readable_urgency(value: str) -> str:
    return URGENCY_LABELS.get(value, value)


def predict_complaint(text: str, language: str, channel: str):
    row = pd.DataFrame({"text": [text], "language": [language], "channel": [channel]})
    features = hstack([tfidf.transform(row["text"]), encoder.transform(row[["language", "channel"]])])
    prediction = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]

    scores = pd.DataFrame(
        {
            "Category": model.classes_,
            "Confidence (%)": (probabilities * 100).round(2),
        }
    ).sort_values("Confidence (%)", ascending=False).reset_index(drop=True)
    return prediction, scores


def draw_bar_chart(
    data_df: pd.DataFrame,
    label_col: str,
    value_col: str,
    *,
    bar_color: str = "#6D4AFF",
    height: int | None = None,
    key: str,
    selectable: bool = False,
    alt: str,
):
    chart_height = height or max(240, 52 + 28 * len(data_df))
    tooltip_cols = [value_col, "Share"] if "Share" in data_df.columns else [value_col]
    series = {
        "type": "bar",
        "encode": {"x": value_col, "y": label_col, "tooltip": tooltip_cols},
        "itemStyle": {"color": bar_color},
        "label": {"show": True, "position": "right", "formatter": "{@[1]}"},
    }
    if selectable:
        series["selectedMode"] = "single"

    return st.echarts_chart(
        {
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "grid": {"containLabel": True, "left": 10, "right": 48, "top": 12, "bottom": 18},
            "dataset": {"source": data_df},
            "xAxis": {"type": "value"},
            "yAxis": {"type": "category", "inverse": True},
            "series": [series],
        },
        height=chart_height,
        key=key,
        on_select="rerun" if selectable else "ignore",
        alt=alt,
    )


def draw_donut_chart(
    data_df: pd.DataFrame,
    name_col: str,
    value_col: str,
    *,
    colors: list[str],
    height: int = 300,
    key: str,
    alt: str,
):
    return st.echarts_chart(
        {
            "color": colors,
            "tooltip": {"trigger": "item", "formatter": "{b}: {c} ({d}%)"},
            "legend": {"bottom": 0, "icon": "circle"},
            "dataset": {"source": data_df},
            "series": [
                {
                    "type": "pie",
                    "radius": ["45%", "72%"],
                    "center": ["50%", "44%"],
                    "itemStyle": {"borderRadius": 6, "borderColor": "#FFFFFF", "borderWidth": 2},
                    "label": {"formatter": "{b}\n{d}%"},
                    "encode": {"itemName": name_col, "value": value_col},
                }
            ],
        },
        height=height,
        key=key,
        alt=alt,
    )


# =========================================================
# 5. SIDEBAR NAVIGATION & QUICK SECTOR PEEK
# =========================================================

with st.sidebar:
    st.markdown(
        f"""
        <div class="sidebar-brand">
            <div style="flex-shrink:0;">{LOGO_ICON_SVG}</div>
            <div>
                <div class="sidebar-brand-title">ComplaintIQ</div>
                <div class="sidebar-brand-sub">COMPLAINT INTELLIGENCE</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "WORKSPACE",
        ["Dashboard & Insights", "Classify Complaint", "Model Details"],
        key="workspace_page",
    )

    st.markdown(
        f"""
        <div class="sidebar-card">
            <div style="font-size:0.86rem;font-weight:700;color:#FFFFFF;">
                ● Classifier Active · 92.9% Acc.
            </div>
            <div class="sidebar-card-meta">
                {len(model.classes_)} categories{f" · {len(df):,} records" if df is not None else ""}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if df is not None:
        peek_domain = st.selectbox(
            "Quick sector snapshot",
            options=sorted(df["domain"].unique()),
            key="sidebar_domain_peek",
        )
        dom_slice = df[df["domain"] == peek_domain]
        st.markdown(
            f"""
            <div class="sidebar-card">
                <div style="font-size:0.84rem;font-weight:700;color:#FFFFFF;">{peek_domain}</div>
                <div class="sidebar-card-meta">
                    <b>{len(dom_slice):,}</b> complaints ({len(dom_slice) / len(df) * 100:.1f}%)<br>
                    Critical (P1): <b>{(dom_slice['urgency'] == 'P1').mean() * 100:.1f}%</b><br>
                    Top issue: <b>{dom_slice['category'].value_counts().index[0]}</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

apply_page_style(page)


# =========================================================
# 6. SHARED HERO HEADER
# =========================================================

st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">COMPLAINTIQ · NLP CLASSIFICATION & ANALYTICS</div>
        <h1>Customer Complaint Intelligence</h1>
        <p>
            Classify English and Hinglish customer complaints into 53 categories and explore
            dataset trends across service sectors.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 7. PAGE 2 — CLASSIFY COMPLAINT
# =========================================================

if page == "Classify Complaint":
    st.header("Analyze a customer complaint", icon=":material/auto_awesome:")

    samples = {
        "Banking fraud": (
            "An unauthorized UPI transaction of Rs 18,500 happened from my account last night without any OTP.",
            "English",
            "email",
        ),
        "Health insurance": (
            "Mera cashless health claim hospital ne reject kar diya jabki policy active hai. Surgery kal hai.",
            "Hinglish",
            "tweet",
        ),
        "Telecom broadband": (
            "My fiber broadband has been down for 4 days and support keeps closing my ticket.",
            "English",
            "app_review",
        ),
    }

    st.session_state.setdefault("classify_text", "")
    st.session_state.setdefault("classify_language", language_options[0])
    st.session_state.setdefault("classify_channel", channel_options[0])

    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown("**Quick sample complaints:**")
        for label, (s_text, s_lang, s_chan) in samples.items():
            if st.button(label, key=f"sample_{label}"):
                st.session_state["classify_text"] = s_text
                if s_lang in language_options:
                    st.session_state["classify_language"] = s_lang
                if s_chan in channel_options:
                    st.session_state["classify_channel"] = s_chan

    with st.form("classify_form"):
        complaint_text = st.text_area(
            "Complaint description",
            key="classify_text",
            placeholder="Example: Money was deducted from my bank account, but the ATM did not dispense cash...",
            height=150,
        )
        col1, col2 = st.columns(2)
        with col1:
            language = st.selectbox("Complaint language", options=language_options, key="classify_language")
        with col2:
            channel = st.selectbox(
                "Complaint channel",
                options=channel_options,
                key="classify_channel",
                format_func=readable_channel,
            )
        submitted = st.form_submit_button("Analyze complaint", type="primary", icon=":material/auto_awesome:", width="stretch")

    if submitted:
        if not complaint_text.strip():
            st.warning("Please enter a complaint before submitting.", icon=":material/warning:")
        else:
            prediction, scores_df = predict_complaint(complaint_text.strip(), language, channel)
            top_conf = float(scores_df.loc[0, "Confidence (%)"])
            st.session_state["last_prediction"] = {
                "category": prediction,
                "confidence": top_conf,
                "language": language,
                "channel": channel,
                "top5": scores_df.head(5),
            }
            history = st.session_state.setdefault("prediction_history", [])
            history.insert(0, {"Complaint": complaint_text.strip(), "Predicted Category": prediction, "Confidence (%)": top_conf})
            st.session_state["prediction_history"] = history[:15]

    if "last_prediction" in st.session_state:
        last = st.session_state["last_prediction"]
        st.markdown(
            f"""
            <div class="result-banner">
                <div class="result-label">PREDICTED COMPLAINT CATEGORY</div>
                <div class="result-category">{last['category']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Model Confidence", f"{last['confidence']:.2f}%")
        m2.metric("Language", last["language"])
        m3.metric("Channel", readable_channel(last["channel"]))

        with st.container(border=True):
            st.subheader("Top 5 category predictions", icon=":material/leaderboard:")
            top5 = last["top5"].copy()
            top5["Share"] = top5["Confidence (%)"].astype(str) + "%"
            draw_bar_chart(
                top5,
                "Category",
                "Confidence (%)",
                bar_color="#7650C8",
                height=240,
                key="classify_top5_bar",
                alt="Top 5 predicted complaint categories by confidence score",
            )

    if st.session_state.get("prediction_history"):
        with st.container(border=True):
            st.subheader("Recent prediction history", icon=":material/history:")
            st.dataframe(
                pd.DataFrame(st.session_state["prediction_history"]),
                width="stretch",
                hide_index=True,
                alt="Recent predictions in this session",
            )
            if st.button("Clear history", icon=":material/delete:"):
                st.session_state["prediction_history"] = []
                st.rerun()


# =========================================================
# 8. PAGE 1 — DASHBOARD & INSIGHTS
# =========================================================

elif page == "Dashboard & Insights":
    st.header("Dashboard & Dataset Insights", icon=":material/dashboard:")

    if df is None:
        st.warning("Place Clean_complaint_data.csv in the same folder as app.py.")
    else:
        # OVERVIEW SUMMARY — combined with the dataset exploration page.
        st.subheader("Project Overview", icon=":material/insights:")
        summary1, summary2, summary3, summary4 = st.columns(4)
        summary1.metric("Cleaned Complaints", f"{len(df):,}")
        summary2.metric("Target Categories", len(model.classes_))
        summary3.metric("Service Domains", df["domain"].nunique())
        summary4.metric("Model Test Accuracy", "92.9%")

        with st.container(border=True):
            st.subheader("Complaint volume by service domain", icon=":material/bar_chart:")
            overview_domain_df = (
                df["domain"].value_counts()
                .rename_axis("Domain")
                .reset_index(name="Complaints")
            )
            overview_domain_df["Share"] = (
                overview_domain_df["Complaints"] / len(df) * 100
            ).round(1).astype(str) + "%"
            draw_bar_chart(
                overview_domain_df,
                "Domain",
                "Complaints",
                bar_color="#8B6BFA",
                height=280,
                key="overview_domain_bar",
                alt="Complaint counts across all service domains",
            )

        with st.expander("Project workflow and prediction pipeline"):
            workflow_col, pipeline_col = st.columns(2, gap="large")
            with workflow_col:
                st.markdown(
                    "**Project workflow**\\n"
                    "1. **Data cleaning** — cleaned and prepared complaint records.\\n"
                    "2. **Model training** — trained Logistic Regression using text, language and channel.\\n"
                    "3. **Dashboard** — explores trends and classifies new complaints."
                )
            with pipeline_col:
                st.markdown(
                    "**Prediction pipeline**\\n"
                    "Complaint text + language + channel\\n\\n"
                    "↓ TF-IDF + One-Hot Encoding\\n\\n"
                    "↓ Balanced Logistic Regression\\n\\n"
                    "↓ Predicted category and confidence scores"
                )

        st.divider()
        st.subheader("Explore dataset in detail", icon=":material/travel_explore:")

        all_domains = sorted(df["domain"].unique())
        all_urgencies = ["P1", "P2", "P3"]
        all_languages = ["All"] + sorted(df["language"].unique())

        def reset_filters() -> None:
            st.session_state["insights_domains"] = all_domains
            st.session_state["insights_urgencies"] = all_urgencies
            st.session_state["insights_language"] = "All"

        with st.container(border=True):
            f_head, f_btn = st.columns([4, 1], vertical_alignment="center")
            f_head.markdown("**Filter dataset**")
            f_btn.button("Reset filters", icon=":material/restart_alt:", on_click=reset_filters, width="stretch")

            f1, f2, f3 = st.columns([1.4, 1.1, 0.9])
            with f1:
                sel_domains = st.multiselect("Service domain", options=all_domains, default=all_domains, key="insights_domains")
            with f2:
                sel_urgencies = st.pills(
                    "Urgency level",
                    options=all_urgencies,
                    default=all_urgencies,
                    selection_mode="multi",
                    format_func=readable_urgency,
                    key="insights_urgencies",
                )
            with f3:
                sel_lang = st.segmented_control("Language", options=all_languages, default="All", required=True, key="insights_language")

        filtered = df[df["domain"].isin(sel_domains) & df["urgency"].isin(sel_urgencies)]
        if sel_lang != "All":
            filtered = filtered[filtered["language"] == sel_lang]

        if filtered.empty:
            st.info("No complaints match the current filters. Select at least one domain and urgency.")
        else:
            total = len(filtered)
            dom_counts = filtered["domain"].value_counts()

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Matching Complaints", f"{total:,}")
            k2.metric("Largest Sector", dom_counts.index[0])
            k3.metric("Critical (P1) Share", f"{(filtered['urgency'] == 'P1').mean() * 100:.1f}%")
            k4.metric("Hinglish Share", f"{(filtered['language'] == 'Hinglish').mean() * 100:.1f}%")

            st.write("")
            col_a, col_b = st.columns(2, gap="large")

            with col_a:
                with st.container(border=True):
                    st.subheader("1. Complaints by domain", icon=":material/domain:")
                    dom_df = dom_counts.rename_axis("Domain").reset_index(name="Complaints")
                    dom_df["Share"] = (dom_df["Complaints"] / total * 100).round(1).astype(str) + "%"
                    draw_bar_chart(dom_df, "Domain", "Complaints", bar_color="#5945A6", height=300, key="ins_dom", alt="Complaints per domain")
                    st.caption(f"**{dom_counts.index[0]}** leads with **{dom_counts.iloc[0] / total * 100:.1f}%** of matching records.")

            with col_b:
                with st.container(border=True):
                    st.subheader("2. Urgency breakdown", icon=":material/priority_high:")
                    urg_counts = filtered["urgency"].value_counts().reindex(["P1", "P2", "P3"], fill_value=0)
                    urg_df = pd.DataFrame({"Urgency": [readable_urgency(u) for u in urg_counts.index], "Complaints": urg_counts.values})
                    urg_df = urg_df[urg_df["Complaints"] > 0]
                    draw_donut_chart(urg_df, "Urgency", "Complaints", colors=URGENCY_COLORS, height=300, key="ins_urg", alt="Urgency breakdown")
                    st.caption("P1 = Critical · P2 = High · P3 = Standard priority.")

            with st.container(border=True):
                m_head, m_tog = st.columns([3, 1], vertical_alignment="center")
                m_head.subheader("3. Urgency mix within each sector", icon=":material/stacked_bar_chart:")
                mix_mode = m_tog.segmented_control("Mode", ["Share (%)", "Volume"], default="Share (%)", required=True, key="ins_mix_mode", label_visibility="collapsed")

                cross = pd.crosstab(filtered["domain"], filtered["urgency"]).reindex(columns=["P1", "P2", "P3"], fill_value=0)
                cross = cross.loc[cross.sum(axis=1).sort_values(ascending=False).index]
                plot_cross = cross.div(cross.sum(axis=1), axis=0).reset_index() if mix_mode == "Share (%)" else cross.reset_index()
                plot_cross = plot_cross.rename(columns={"domain": "Domain", "P1": "P1 · Critical", "P2": "P2 · High", "P3": "P3 · Standard"})

                st.echarts_chart(
                    {
                        "color": URGENCY_COLORS,
                        "legend": {"top": 0},
                        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}, "valueFormatter": "percent" if mix_mode == "Share (%)" else "localized"},
                        # Extra bottom space keeps the rotated names visible.
                        "grid": {"containLabel": True, "left": 12, "right": 18, "top": 40, "bottom": 42},
                        "dataset": {"source": plot_cross},
                        # Show every service-domain name on the horizontal axis.
                        # interval=0 prevents ECharts from hiding alternate labels.
                        # A small rotation gives longer names enough room.
                        "xAxis": {
                            "type": "category",
                            "axisLabel": {
                                "interval": 0,
                                "rotate": 20,
                                "hideOverlap": False,
                                "fontSize": 11,
                                "margin": 12,
                            },
                            "axisTick": {"alignWithLabel": True},
                        },
                        "yAxis": {"type": "value", "max": 1, "axisLabel": {"formatter": "percent"}} if mix_mode == "Share (%)" else {"type": "value"},
                        "series": [{"type": "bar", "name": name, "stack": "u", "encode": {"x": "Domain", "y": name}} for name in ["P1 · Critical", "P2 · High", "P3 · Standard"]],
                    },
                    height=310,
                    key="ins_dom_urg",
                    alt="Urgency mix across each service domain",
                )

            col_c, col_d = st.columns(2, gap="large")
            with col_c:
                with st.container(border=True):
                    st.subheader("4. Language distribution", icon=":material/translate:")
                    lang_df = filtered["language"].value_counts().rename_axis("Language").reset_index(name="Complaints")
                    draw_donut_chart(lang_df, "Language", "Complaints", colors=["#6D4AFF", "#22B8CF"], height=300, key="ins_lang", alt="Language split")

            with col_d:
                with st.container(border=True):
                    ch_head, ch_ctrl = st.columns([1.4, 1], vertical_alignment="center")
                    ch_head.subheader("5. Top channels", icon=":material/forum:")
                    max_ch = min(15, filtered["channel"].nunique())
                    top_ch_n = ch_ctrl.slider("Channels", 3, max_ch, min(8, max_ch), key="ins_ch_n") if max_ch > 3 else max_ch

                    ch_df = filtered["channel"].value_counts().head(top_ch_n).rename_axis("Channel").reset_index(name="Complaints")
                    ch_df["Channel"] = ch_df["Channel"].map(readable_channel)
                    ch_df["Share"] = (ch_df["Complaints"] / total * 100).round(1).astype(str) + "%"
                    draw_bar_chart(ch_df, "Channel", "Complaints", bar_color="#8069D2", height=300, key="ins_ch", alt="Top submission channels")

            with st.container(border=True):
                cat_head, cat_ctrl = st.columns([2.2, 1], vertical_alignment="center")
                cat_head.subheader("6. Top categories & sample complaints", icon=":material/category:")
                max_cat = min(20, filtered["category"].nunique())
                top_cat_n = cat_ctrl.slider("Categories", 5, max_cat, min(10, max_cat), key="ins_cat_n") if max_cat > 5 else max_cat

                cat_df = filtered["category"].value_counts().head(top_cat_n).rename_axis("Category").reset_index(name="Complaints")
                cat_df["Share"] = (cat_df["Complaints"] / total * 100).round(1).astype(str) + "%"
                cat_event = draw_bar_chart(cat_df, "Category", "Complaints", bar_color="#6D4AFF", height=max(280, 56 + 28 * len(cat_df)), key="ins_cat", selectable=True, alt="Top complaint categories; click a bar for examples")

                clicked_cat = None
                if cat_event and cat_event.selection and cat_event.selection.selected:
                    idx_list = cat_event.selection.selected[0].get("data_indices", [])
                    if idx_list and idx_list[0] < len(cat_df):
                        clicked_cat = str(cat_df.iloc[idx_list[0]]["Category"])

                cat_list = cat_df["Category"].tolist()
                chosen_cat = st.selectbox("Inspect samples for category", cat_list, index=cat_list.index(clicked_cat) if clicked_cat in cat_list else 0, key="ins_sample_cat")

                # A quick profile of the category selected above. These values are
                # calculated only from the currently filtered dataset.
                category_rows = filtered[filtered["category"] == chosen_cat]

                def most_common_value(series: pd.Series, formatter=None) -> str:
                    values = series.dropna().astype(str)
                    if values.empty:
                        return "Not available"
                    most_common = values.value_counts().index[0]
                    return formatter(most_common) if formatter else most_common

                st.markdown("#### Selected category snapshot")
                with st.container(border=True):
                    info1, info2, info3, info4 = st.columns(4)
                    info1.metric("Total complaints", f"{len(category_rows):,}")
                    info2.metric("Most common urgency", most_common_value(category_rows["urgency"], readable_urgency))
                    info3.metric("Most common channel", most_common_value(category_rows["channel"], readable_channel))
                    info4.metric("Most common language", most_common_value(category_rows["language"]))

                st.caption("The category snapshot updates when you choose a different category or change the dataset filters.")

                for i, row in enumerate(category_rows.head(3).itertuples(), start=1):
                    snippet = row.text if len(row.text) <= 240 else row.text[:240].rstrip() + "..."
                    st.markdown(f"**Example {i}** · {readable_urgency(row.urgency)} · {row.language} · {readable_channel(row.channel)}")
                    st.caption(snippet)

            preview = st.expander("Preview filtered dataset (first 50 rows)", icon=":material/table_view:", on_change="rerun", key="ins_preview")
            if preview.open:
                with preview:
                    st.dataframe(filtered.head(50), width="stretch", hide_index=True, alt="First 50 rows of filtered complaint data")


# =========================================================
# 9. PAGE 3 — MODEL DETAILS
# =========================================================

elif page == "Model Details":
    st.header("Model & pipeline details", icon=":material/psychology:")

    m1, m2, m3 = st.columns(3)
    m1.metric("Classifier", "Logistic Regression")
    m2.metric("TF-IDF Vocabulary", f"{len(tfidf.vocabulary_):,} terms")
    m3.metric("Test Accuracy", "92.9%")

    st.write("")
    left, right = st.columns(2, gap="large")

    with left:
        st.subheader("Input features", icon=":material/tune:")
        feature_df = pd.DataFrame(
            {
                "Feature": ["Complaint text", "Language", "Channel"],
                "Processing": ["TF-IDF (5,000 terms)", "One-Hot Encoding", "One-Hot Encoding"],
            }
        )
        st.dataframe(feature_df, width="stretch", hide_index=True, alt="Model input features and encoding")

    with right:
        st.subheader("Training setup", icon=":material/code:")
        st.code(
            'TfidfVectorizer(max_features=5000)\n'
            'OneHotEncoder(handle_unknown="ignore")\n'
            'LogisticRegression(max_iter=1000, class_weight="balanced")',
            language="python",
        )

    st.subheader("All 53 supported categories", icon=":material/list_alt:")
    search = st.text_input("Filter categories", placeholder="Type a keyword like Banking, Insurance, or Refund...", key="model_cat_search")
    filtered_classes = [c for c in model.classes_ if search.strip().lower() in c.lower()]
    st.dataframe(pd.DataFrame({"Complaint category": filtered_classes}), width="stretch", hide_index=True, alt="Supported complaint categories")
