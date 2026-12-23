import streamlit as st
import pandas as pd
import joblib
import sklearn
from scipy.sparse import hstack
from pathlib import Path


# =========================================================
# 1. PAGE CONFIGURATION & BRAND LOGO
# =========================================================

st.set_page_config(
    page_title="ComplaintIQ | Customer Complaint Intelligence",
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean custom SVG logos for ComplaintIQ (purple + lavender palette)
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

LOGO_SIDEBAR_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 215 44" width="215" height="44">
  <defs>
    <linearGradient id="ciqSidebarGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#6D4AFF"/>
      <stop offset="100%" stop-color="#A78BFA"/>
    </linearGradient>
  </defs>
  <rect x="2" y="2" width="40" height="40" rx="11" fill="url(#ciqSidebarGrad)"/>
  <path d="M12 15.5C12 13.57 13.57 12 15.5 12H28.5C30.43 12 32 13.57 32 15.5V24.5C32 26.43 30.43 28 28.5 28H19.5L14 32.5V28H15.5C13.57 28 12 26.43 12 24.5V15.5Z" fill="white" fill-opacity="0.18"/>
  <path d="M16 22.5L19.5 19L22.5 21.5L28 16" stroke="#FFFFFF" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" fill="none"/>
  <circle cx="28" cy="16" r="2.1" fill="#22B8CF" stroke="#FFFFFF" stroke-width="1.2"/>
  <text x="52" y="22" font-family="DM Sans, Inter, sans-serif" font-size="19" font-weight="800" fill="#FFFFFF" letter-spacing="-0.4">ComplaintIQ</text>
  <text x="52" y="35" font-family="DM Sans, Inter, sans-serif" font-size="8.5" font-weight="700" fill="#C4B5FD" letter-spacing="1.4">COMPLAINT INTELLIGENCE</text>
</svg>
""".strip()

st.logo(LOGO_SIDEBAR_SVG, size="large", icon_image=LOGO_ICON_SVG)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "complaint_classifier.pkl"
DATA_PATH = BASE_DIR / "Clean_complaint_data.csv"

URGENCY_LABELS = {
    "P1": "P1 · Critical",
    "P2": "P2 · High",
    "P3": "P3 · Standard",
}

PALETTE = ["#6D4AFF", "#A78BFA", "#22B8CF", "#8B5CF6", "#C4B5FD", "#4F388D"]
URGENCY_COLORS = ["#E11D48", "#6D4AFF", "#A78BFA"]


# =========================================================
# 2. PURPLE + LAVENDER LIGHT DESIGN (KEEP COLOR PALETTE)
# =========================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    :root {
        --deep-purple: #24143B;
        --primary-purple: #6D4AFF;
        --lavender: #A78BFA;
        --page-bg: #F7F5FF;
        --card-bg: #FFFFFF;
        --main-text: #211A2C;
        --muted-text: #6F687B;
        --border: #E9E3F5;
        --cyan: #22B8CF;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 4% 0%, rgba(167, 139, 250, 0.16), transparent 25%),
            radial-gradient(circle at 96% 8%, rgba(34, 184, 207, 0.08), transparent 22%),
            #F7F5FF;
        color: var(--main-text);
    }

    [data-testid="stHeader"] {
        background: rgba(247, 245, 255, 0.82);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #24143B 0%, #30204B 55%, #1D1231 100%);
        border-right: 1px solid rgba(196, 181, 253, 0.18);
    }

    [data-testid="stSidebar"] * {
        color: #F7F3FF;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        border-radius: 10px;
    }

    .block-container {
        max-width: 1280px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3, h4 {
        color: #211A2C !important;
        letter-spacing: -0.035em;
    }

    p, label, .stMarkdown, [data-testid="stCaptionContainer"] {
        color: #625B6E;
    }

    .hero {
        padding: 28px 34px;
        border-radius: 25px;
        background: linear-gradient(115deg, #6D4AFF 0%, #8B6BFA 52%, #B58AF7 100%);
        box-shadow: 0 16px 38px rgba(109, 74, 255, 0.18);
        border: 1px solid rgba(255,255,255,0.65);
        margin-bottom: 24px;
    }

    .hero-kicker {
        color: #F1ECFF;
        font-size: 0.78rem;
        font-weight: 800;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        margin-bottom: 9px;
    }

    .hero h1 {
        color: white !important;
        font-size: clamp(2rem, 4vw, 3rem);
        line-height: 1.08;
        margin: 0;
        font-weight: 800;
    }

    .hero p {
        color: #F7F3FF;
        font-size: 1rem;
        margin: 12px 0 0 0;
        max-width: 780px;
    }

    .section-eyebrow {
        color: #7655D9;
        font-size: 0.75rem;
        font-weight: 800;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        margin-bottom: 5px;
    }

    .glass-card {
        background: #FFFFFF;
        border: 1px solid #E9E3F5;
        border-radius: 19px;
        padding: 20px 22px;
        box-shadow: 0 8px 24px rgba(45, 27, 77, 0.055);
        min-height: 125px;
    }

    .glass-card .card-label {
        color: #716981;
        font-size: 0.82rem;
        font-weight: 600;
    }

    .glass-card .card-value {
        color: #24143B;
        font-size: 1.85rem;
        font-weight: 800;
        margin-top: 8px;
        line-height: 1.15;
    }

    .glass-card .card-note {
        color: #8A8296;
        font-size: 0.76rem;
        margin-top: 6px;
    }

    .mini-panel {
        background: #FFFFFF;
        border: 1px solid #E9E3F5;
        border-radius: 17px;
        padding: 18px 20px;
        box-shadow: 0 8px 24px rgba(45, 27, 77, 0.045);
    }

    .stTextArea textarea, .stTextInput input {
        background: #FFFFFF !important;
        color: #211A2C !important;
        border: 1px solid #DCD3EF !important;
        border-radius: 13px !important;
    }

    .stTextArea textarea::placeholder {
        color: #9A92A7 !important;
    }

    div[data-baseweb="select"] > div {
        background: #FFFFFF;
        border: 1px solid #DCD3EF;
        border-radius: 12px;
        color: #211A2C;
    }

    div[data-baseweb="select"] * {
        color: #211A2C !important;
    }

    [data-baseweb="popover"], [data-baseweb="menu"] {
        background: #FFFFFF !important;
    }

    .stButton button, .stFormSubmitButton button {
        background: linear-gradient(100deg, #6D4AFF 0%, #8B6BFA 100%);
        color: white;
        border: 0;
        border-radius: 12px;
        padding: 0.68rem 1.2rem;
        font-weight: 800;
        box-shadow: 0 7px 18px rgba(109, 74, 255, 0.18);
        transition: all 0.2s ease;
    }

    .stButton button:hover, .stFormSubmitButton button:hover {
        border: 1px solid #B8A5FF;
        transform: translateY(-1px);
        color: white;
        background: linear-gradient(100deg, #5C3DE0 0%, #7959EA 100%);
    }

    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E9E3F5;
        border-radius: 16px;
        padding: 15px 18px;
        box-shadow: 0 6px 20px rgba(45, 27, 77, 0.045);
    }

    [data-testid="stMetricLabel"] {
        color: #716981 !important;
    }

    [data-testid="stMetricValue"] {
        color: #24143B !important;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #E9E3F5;
        border-radius: 14px;
        overflow: hidden;
    }

    hr {
        border-color: #E9E3F5;
    }

    .result-banner {
        background: linear-gradient(110deg, #EEE9FF 0%, #F7F1FF 100%);
        border: 1px solid #D9CDFB;
        border-radius: 20px;
        padding: 22px 24px;
        margin: 12px 0 18px 0;
    }

    .result-label {
        color: #7655D9;
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        font-weight: 800;
    }

    .result-category {
        color: #24143B;
        font-size: clamp(1.25rem, 2.3vw, 2rem);
        font-weight: 800;
        margin-top: 7px;
    }

    .footer {
        color: #8A8296;
        font-size: 0.78rem;
        text-align: center;
        padding-top: 24px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 3. LOAD MODEL AND DATASET
# =========================================================

@st.cache_resource
def load_artifacts():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_dataset():
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    return None


try:
    artifacts = load_artifacts()
    model = artifacts["model"]
    tfidf = artifacts["tfidf"]
    encoder = artifacts["encoder"]
except Exception as error:
    st.error(
        "The model could not be loaded. Check that "
        "'complaint_classifier.pkl' is in the same folder as dash.py."
    )
    st.exception(error)
    st.stop()

df = load_dataset()

# The saved encoder expects the original language and channel values.
language_options = list(encoder.categories_[0])
channel_options = list(encoder.categories_[1])


# =========================================================
# 4. HELPER FUNCTIONS
# =========================================================

def readable_channel(value: str) -> str:
    if value == "Unknown":
        return "Unknown"
    return value.replace("_", " ").title()


def readable_urgency(value: str) -> str:
    return URGENCY_LABELS.get(value, value)


def predict_complaint(text: str, language: str, channel: str):
    input_data = pd.DataFrame(
        {
            "text": [text],
            "language": [language],
            "channel": [channel],
        }
    )

    text_features = tfidf.transform(input_data["text"])
    category_features = encoder.transform(input_data[["language", "channel"]])
    final_features = hstack([text_features, category_features])

    predicted_category = model.predict(final_features)[0]
    probabilities = model.predict_proba(final_features)[0]

    results = (
        pd.DataFrame(
            {
                "Category": model.classes_,
                "Probability": probabilities,
            }
        )
        .sort_values(by="Probability", ascending=False)
        .reset_index(drop=True)
    )

    return predicted_category, results


def metric_card(label: str, value: str | int, note: str) -> None:
    st.markdown(
        f"""
        <div class="glass-card">
            <div class="card-label">{label}</div>
            <div class="card-value">{value}</div>
            <div class="card-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def make_horizontal_bar_chart(
    data_df: pd.DataFrame,
    label_col: str,
    value_col: str,
    *,
    bar_color: str = "#6D4AFF",
    height: int | None = None,
    key: str | None = None,
    selectable: bool = False,
    alt: str,
):
    """Render an interactive ECharts horizontal bar chart sorted top-to-bottom."""
    chart_height = height or max(260, 56 + 28 * len(data_df))
    series_spec = {
        "type": "bar",
        "encode": {"x": value_col, "y": label_col, "tooltip": [value_col, "Share"]},
        "itemStyle": {"color": bar_color},
        "label": {"show": True, "position": "right", "formatter": "{@[1]}"},
    }
    if selectable:
        series_spec["selectedMode"] = "single"

    spec = {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": {"containLabel": True, "left": 10, "right": 48, "top": 12, "bottom": 20},
        "dataset": {"source": data_df},
        "xAxis": {"type": "value"},
        "yAxis": {"type": "category", "inverse": True},
        "series": [series_spec],
    }

    return st.echarts_chart(
        spec,
        height=chart_height,
        key=key,
        on_select="rerun" if selectable else "ignore",
        alt=alt,
    )


def make_donut_chart(
    data_df: pd.DataFrame,
    name_col: str,
    value_col: str,
    *,
    colors: list[str],
    height: int = 330,
    key: str | None = None,
    alt: str,
):
    """Render an interactive ECharts donut chart with hover percentages."""
    spec = {
        "color": colors,
        "tooltip": {"trigger": "item", "formatter": "{b}: {c} ({d}%)"},
        "legend": {"bottom": 0, "icon": "circle"},
        "dataset": {"source": data_df},
        "series": [
            {
                "type": "pie",
                "radius": ["46%", "72%"],
                "center": ["50%", "44%"],
                "itemStyle": {"borderRadius": 6, "borderColor": "#FFFFFF", "borderWidth": 2},
                "label": {"formatter": "{b}\n{d}%"},
                "encode": {"itemName": name_col, "value": value_col},
            }
        ],
    }
    return st.echarts_chart(spec, height=height, key=key, alt=alt)


# =========================================================
# 5. SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:
    page = st.radio(
        "WORKSPACE",
        [
            "Overview",
            "Classify Complaint",
            "Dataset Insights",
            "Model Details",
        ],
        key="workspace_page",
        label_visibility="visible",
    )

    st.divider()

    st.markdown("**MODEL STATUS**")
    st.success("Classifier loaded", icon=":material/check_circle:")

    st.caption("TF-IDF + Balanced Logistic Regression")
    st.caption(f"{len(model.classes_)} complaint categories")
    if df is not None:
        st.caption(f"{len(df):,} training & evaluation records")


# =========================================================
# 5A. PAGE-SPECIFIC COLOUR PALETTES (PRESERVED)
# =========================================================

if page == "Classify Complaint":
    st.markdown(
        """
    <style>
    .stApp {
        background: #F4F4F6 !important;
        color: #24232B !important;
    }
    [data-testid="stHeader"] {
        background: rgba(244,244,246,.92) !important;
    }
    .hero {
        background: linear-gradient(115deg,#7650C8 0%,#8B6BD1 55%,#B39AE6 100%) !important;
    }
    .section-eyebrow, .result-label {
        color: #7650C8 !important;
    }
    .glass-card, .mini-panel, [data-testid="stMetric"] {
        background-color: #FFFFFF !important;
        border-color: #DEDEE4 !important;
    }
    .glass-card .card-value, [data-testid="stMetricValue"] {
        color: #282631 !important;
    }
    .stTextArea textarea, .stTextInput input,
    div[data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        color: #24232B !important;
        border-color: #CFCBD8 !important;
    }
    .stButton button, .stFormSubmitButton button {
        background: #7650C8 !important;
        color: #FFFFFF !important;
    }
    .stButton button:hover, .stFormSubmitButton button:hover {
        background: #6240AD !important;
    }
    .result-banner {
        background: linear-gradient(110deg,#EEE9F8,#F7F5FA) !important;
        border-color: #D8CBEF !important;
    }
    .result-category {
        color: #282631 !important;
    }
    h1, h2, h3, h4 {
        color: #282631 !important;
    }
    p, label, .stMarkdown, [data-testid="stCaptionContainer"] {
        color: #5E5A67;
    }
    hr {
        border-color: #DEDEE4 !important;
    }
    </style>
    """,
        unsafe_allow_html=True,
    )

elif page == "Dataset Insights":
    st.markdown(
        """
    <style>
    .stApp {
        background:
          radial-gradient(circle at 95% 0%,rgba(112,84,216,.08),transparent 24%),
          #F5F5FA !important;
        color: #29283A !important;
    }
    [data-testid="stHeader"] { background: rgba(245,245,250,.92) !important; }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg,#29234F 0%,#211C42 100%) !important;
        border-right: 1px solid rgba(112,84,216,.25) !important;
    }
    [data-testid="stSidebar"] * { color: #F6F4FF !important; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        border-radius: 10px;
        padding: 7px 10px;
    }
    .hero {
        background: linear-gradient(115deg,#332A68 0%,#5945A6 55%,#8069D2 100%) !important;
        box-shadow: 0 14px 32px rgba(55,43,105,.14) !important;
    }
    .section-eyebrow { color: #7054D8 !important; }
    .glass-card, .mini-panel, [data-testid="stMetric"] {
        background: #FFFFFF !important;
        border: 1px solid #E4E1F0 !important;
        box-shadow: 0 7px 22px rgba(42,35,79,.055) !important;
    }
    .glass-card .card-value, [data-testid="stMetricValue"] { color: #29234F !important; }
    h1,h2,h3,h4 { color: #29283A !important; }
    p,label,.stMarkdown,[data-testid="stCaptionContainer"] { color: #66647A; }
    div[data-baseweb="select"] > div, .stTextInput input {
        background: #FFFFFF !important;
        color: #29283A !important;
        border-color: #DCD8EC !important;
    }
    .stButton button, .stFormSubmitButton button {
        background: linear-gradient(100deg,#5945A6,#8069D2) !important;
    }
    hr { border-color: #E4E1F0 !important; }
    [data-testid="stDataFrame"] { border: 1px solid #E4E1F0 !important; }
    </style>
    """,
        unsafe_allow_html=True,
    )

elif page == "Model Details":
    st.markdown(
        """
    <style>
    .stApp {
        background:
          radial-gradient(circle at 88% 0%,rgba(130,116,245,.10),transparent 25%),
          #171827 !important;
        color: #F2F2FA !important;
    }
    [data-testid="stHeader"] { background: rgba(23,24,39,.94) !important; }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg,#11121F 0%,#191A2B 100%) !important;
        border-right: 1px solid #303249 !important;
    }
    [data-testid="stSidebar"] * { color: #F2F2FA !important; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        border-radius: 10px;
        padding: 7px 10px;
    }
    .hero {
        background: linear-gradient(115deg,#24263D 0%,#303253 58%,#41416F 100%) !important;
        border: 1px solid #454766 !important;
        box-shadow: 0 16px 38px rgba(0,0,0,.24) !important;
    }
    .section-eyebrow { color: #A69BFF !important; }
    h1,h2,h3,h4 { color: #F2F2FA !important; }
    p,label,.stMarkdown,[data-testid="stCaptionContainer"] { color: #B9BBD0 !important; }
    .glass-card, .mini-panel, [data-testid="stMetric"] {
        background: #242638 !important;
        border: 1px solid #373A55 !important;
        box-shadow: 0 8px 24px rgba(0,0,0,.18) !important;
    }
    .glass-card .card-label, [data-testid="stMetricLabel"] { color: #B9BBD0 !important; }
    .glass-card .card-value, [data-testid="stMetricValue"] { color: #F4F3FF !important; }
    .glass-card .card-note { color: #9699B4 !important; }
    .stTextArea textarea, .stTextInput input,
    div[data-baseweb="select"] > div {
        background: #202235 !important;
        color: #F2F2FA !important;
        border: 1px solid #454965 !important;
    }
    div[data-baseweb="select"] * { color: #F2F2FA !important; }
    [data-baseweb="popover"], [data-baseweb="menu"] { background: #242638 !important; }
    .stButton button, .stFormSubmitButton button {
        background: linear-gradient(100deg,#6559D9,#8274F5) !important;
        color: white !important;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid #373A55 !important;
        filter: invert(.88) hue-rotate(180deg);
    }
    pre, code { background: #202235 !important; color: #D9D6FF !important; }
    hr { border-color: #373A55 !important; }
    .footer { color: #8589A5 !important; }
    </style>
    """,
        unsafe_allow_html=True,
    )


# =========================================================
# 6. SHARED HERO HEADER
# =========================================================

st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">COMPLAINTIQ · NLP CLASSIFICATION & ANALYTICS</div>
        <h1>Customer Complaint<br>Intelligence</h1>
        <p>
            Automatically route English and Hinglish customer complaints into 53 support
            categories, explore dataset trends across service sectors, and inspect model behavior.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 7. OVERVIEW PAGE
# =========================================================

if page == "Overview":

    st.markdown('<div class="section-eyebrow">PROJECT OVERVIEW</div>', unsafe_allow_html=True)
    st.header("Complaint intelligence at a glance")
    st.write(
        "ComplaintIQ turns raw, unstructured support messages into structured routing "
        "categories so teams can triage urgent issues faster."
    )

    if df is not None:
        total_records = len(df)
        total_categories = df["category"].nunique()
        total_domains = df["domain"].nunique()
        total_languages = df["language"].nunique()
    else:
        total_records = "—"
        total_categories = len(model.classes_)
        total_domains = "—"
        total_languages = len(language_options)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        metric_card(
            "DATASET RECORDS",
            f"{total_records:,}" if isinstance(total_records, int) else total_records,
            "Cleaned multilingual complaints",
        )
    with col2:
        metric_card(
            "COMPLAINT CATEGORIES",
            total_categories,
            "Target classes predicted by the model",
        )
    with col3:
        metric_card(
            "SERVICE DOMAINS",
            total_domains,
            f"Covered across {total_languages} languages",
        )
    with col4:
        metric_card(
            "MODEL TEST ACCURACY",
            "92.9%",
            "Balanced Logistic Regression evaluation",
        )

    st.write("")
    left, right = st.columns([1.15, 0.85], gap="large")

    with left:
        st.subheader("How ComplaintIQ works", icon=":material/auto_awesome:")
        st.markdown(
            """
            <div class="mini-panel">
                <h4 style="color:#4F388D;margin-top:0;">From raw feedback to routing decision</h4>
                <p><b>01 · Collect context:</b> Takes the complaint message along with its language and submission channel.</p>
                <p><b>02 · Extract text signals:</b> Converts complaint wording into weighted TF-IDF scores across 5,000 key terms.</p>
                <p><b>03 · Encode metadata:</b> Adds one-hot indicators for language (English or Hinglish) and channel.</p>
                <p><b>04 · Classify issue:</b> Scores all 53 categories using a class-balanced Logistic Regression model.</p>
                <p style="margin-bottom:0;"><b>05 · Explain confidence:</b> Returns the top predicted category and ranked probabilities for review.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        st.subheader("Model pipeline", icon=":material/account_tree:")
        st.markdown(
            """
            <div class="mini-panel">
                <div style="text-align:center;padding:8px;">
                    <b style="color:#29234F;font-size:1rem;">1. Customer Complaint Input</b>
                    <div style="color:#81778F;font-size:0.82rem;">Message text + Language + Channel</div>
                </div>
                <div style="text-align:center;color:#A78BFA;font-size:1.3rem;">↓</div>
                <div style="text-align:center;padding:10px;background:#F3F0FC;border-radius:12px;">
                    <b style="color:#4F388D;">2. Feature Engineering</b>
                    <div style="color:#716981;font-size:0.82rem;">TF-IDF Vectorizer + One-Hot Encoder</div>
                </div>
                <div style="text-align:center;color:#A78BFA;font-size:1.3rem;">↓</div>
                <div style="text-align:center;padding:10px;background:#F3F0FC;border-radius:12px;">
                    <b style="color:#4F388D;">3. Balanced Logistic Regression</b>
                    <div style="color:#716981;font-size:0.82rem;">Multi-class probability scoring (53 classes)</div>
                </div>
                <div style="text-align:center;color:#A78BFA;font-size:1.3rem;">↓</div>
                <div style="text-align:center;padding:10px;background:linear-gradient(100deg,#6D4AFF,#A78BFA);border-radius:12px;">
                    <b style="color:white;">4. Predicted Category & Top-5 Confidence</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if df is not None:
        st.write("")
        st.subheader("Complaint volume by service domain", icon=":material/bar_chart:")
        domain_counts = (
            df["domain"]
            .value_counts()
            .rename_axis("Domain")
            .reset_index(name="Complaints")
        )
        domain_counts["Share"] = (
            (domain_counts["Complaints"] / len(df) * 100).round(1).astype(str) + "%"
        )
        make_horizontal_bar_chart(
            domain_counts,
            "Domain",
            "Complaints",
            bar_color="#8B6BFA",
            height=290,
            key="overview_domain_chart",
            alt="Complaint volume by domain, highest in Government and Banking",
        )
        top_dom = domain_counts.iloc[0]
        second_dom = domain_counts.iloc[1]
        st.caption(
            f"**Takeaway:** {top_dom['Domain']} ({top_dom['Complaints']:,}) and "
            f"{second_dom['Domain']} ({second_dom['Complaints']:,}) together generate "
            f"over half of all recorded complaints. Open **Dataset Insights** in the "
            "sidebar to explore urgency levels, channels, and specific categories."
        )

    st.info(
        "Use **Classify Complaint** in the sidebar to test live predictions, or open "
        "**Dataset Insights** for interactive data exploration.",
        icon=":material/explore:",
    )


# =========================================================
# 8. CLASSIFY COMPLAINT PAGE
# =========================================================

elif page == "Classify Complaint":

    SAMPLE_COMPLAINTS = {
        "Banking fraud": {
            "text": (
                "An unauthorized UPI transaction of Rs 18,500 happened from my account "
                "last night without any OTP. Please block my account and refund the money."
            ),
            "language": "English",
            "channel": "email",
        },
        "Health insurance claim": {
            "text": (
                "Mera cashless health claim hospital ne reject kar diya jabki policy active hai. "
                "Surgery kal hai, please urgent help karein."
            ),
            "language": "Hinglish",
            "channel": "tweet",
        },
        "Telecom broadband": {
            "text": (
                "My fiber broadband connection has been down for 4 days in a row. "
                "Customer care keeps closing my ticket without sending a technician."
            ),
            "language": "English",
            "channel": "app_review",
        },
    }

    st.session_state.setdefault("classify_text", "")
    st.session_state.setdefault("classify_language", language_options[0])
    st.session_state.setdefault("classify_channel", channel_options[0])

    st.markdown('<div class="section-eyebrow">LIVE CLASSIFICATION</div>', unsafe_allow_html=True)
    st.header("Analyze a customer complaint")
    st.write(
        "Enter a customer message and select its language and channel. "
        "The classifier predicts the most likely complaint category and shows its top 5 confidence scores."
    )

    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown("**Quick sample complaints:**")
        for sample_name, sample_data in SAMPLE_COMPLAINTS.items():
            if st.button(sample_name, key=f"sample_{sample_name}"):
                st.session_state["classify_text"] = sample_data["text"]
                if sample_data["language"] in language_options:
                    st.session_state["classify_language"] = sample_data["language"]
                if sample_data["channel"] in channel_options:
                    st.session_state["classify_channel"] = sample_data["channel"]

    with st.form("complaint_prediction_form"):

        complaint_text = st.text_area(
            "Complaint description",
            key="classify_text",
            placeholder=(
                "Example: Money was deducted from my bank account, "
                "but the ATM did not dispense cash..."
            ),
            height=160,
        )

        col1, col2 = st.columns(2)

        with col1:
            language = st.selectbox(
                "Complaint language",
                options=language_options,
                key="classify_language",
            )

        with col2:
            channel = st.selectbox(
                "Complaint channel",
                options=channel_options,
                key="classify_channel",
                format_func=readable_channel,
            )

        submitted = st.form_submit_button(
            "Analyze complaint",
            icon=":material/auto_awesome:",
            width="stretch",
        )

    if submitted:
        if not complaint_text.strip():
            st.warning("Please enter a complaint description before submitting.", icon=":material/warning:")
        else:
            with st.spinner("Analyzing complaint text and metadata..."):
                try:
                    prediction, result_df = predict_complaint(
                        complaint_text.strip(),
                        language,
                        channel,
                    )

                    top_probability = float(result_df.loc[0, "Probability"])

                    st.session_state["last_prediction"] = {
                        "text": complaint_text.strip(),
                        "language": language,
                        "channel": channel,
                        "category": prediction,
                        "probability": top_probability,
                    }

                    if "prediction_history" not in st.session_state:
                        st.session_state["prediction_history"] = []

                    st.session_state["prediction_history"].insert(
                        0,
                        {
                            "Complaint": complaint_text.strip(),
                            "Predicted Category": prediction,
                            "Confidence (%)": round(top_probability * 100, 2),
                        },
                    )
                    st.session_state["prediction_history"] = st.session_state["prediction_history"][:20]

                except Exception as error:
                    st.error("Prediction could not be completed.")
                    st.exception(error)

    if "last_prediction" in st.session_state:
        last = st.session_state["last_prediction"]

        st.markdown('<div class="section-eyebrow">MODEL RESULT</div>', unsafe_allow_html=True)
        st.subheader("Classification result")

        st.markdown(
            f"""
            <div class="result-banner">
                <div class="result-label">PREDICTED COMPLAINT CATEGORY</div>
                <div class="result-category">{last["category"]}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        result_col1, result_col2, result_col3 = st.columns(3)
        with result_col1:
            st.metric("Model confidence", f'{last["probability"] * 100:.2f}%')
        with result_col2:
            st.metric("Language", last["language"])
        with result_col3:
            st.metric("Channel", readable_channel(last["channel"]))

        st.caption(
            "Confidence reflects how strongly the model favors the top category over the "
            "remaining 52 classes. When the top two scores are close, human review is recommended."
        )

        st.subheader("Top 5 category predictions", icon=":material/leaderboard:")

        _, result_df = predict_complaint(
            last["text"],
            last["language"],
            last["channel"],
        )

        top_results = result_df.head(5).copy()
        top_results["Confidence (%)"] = (top_results["Probability"] * 100).round(2)
        top_results["Share"] = top_results["Confidence (%)"].astype(str) + "%"
        chart_results = top_results[["Category", "Confidence (%)", "Share"]]

        make_horizontal_bar_chart(
            chart_results,
            "Category",
            "Confidence (%)",
            bar_color="#7650C8",
            height=250,
            key="classify_top5_chart",
            alt="Top 5 predicted complaint categories by confidence score",
        )

        st.dataframe(
            top_results[["Category", "Confidence (%)"]],
            width="stretch",
            hide_index=True,
            alt="Top 5 predicted complaint categories and confidence percentages",
        )

    if st.session_state.get("prediction_history"):
        st.subheader("Recent prediction history", icon=":material/history:")
        history_df = pd.DataFrame(st.session_state["prediction_history"])
        st.dataframe(
            history_df,
            width="stretch",
            hide_index=True,
            alt="History of recent complaint classifications in this session",
        )

        if st.button("Clear prediction history", icon=":material/delete:"):
            st.session_state["prediction_history"] = []
            st.rerun()


# =========================================================
# 9. DATASET INSIGHTS PAGE (INTERACTIVE & EASY TO EXPLAIN)
# =========================================================

elif page == "Dataset Insights":

    st.markdown('<div class="section-eyebrow">DATA EXPLORATION</div>', unsafe_allow_html=True)
    st.header("Explore the complaint dataset")
    st.write(
        "Use the filters below to slice the dataset by service domain, urgency, and language. "
        "Hover over any chart for exact counts and percentages, click legend items to toggle series, "
        "or click a category bar to read real complaint examples."
    )

    if df is None:
        st.warning(
            "Dataset file not found. Place Clean_complaint_data.csv "
            "in the same folder as dash.py to enable these charts.",
            icon=":material/warning:",
        )
    else:
        all_domains = sorted(df["domain"].unique().tolist())
        all_urgencies = ["P1", "P2", "P3"]
        all_languages = ["All"] + sorted(df["language"].unique().tolist())

        def reset_insight_filters() -> None:
            st.session_state["insights_domains"] = all_domains
            st.session_state["insights_urgencies"] = all_urgencies
            st.session_state["insights_language"] = "All"

        # --- Interactive Filter Toolbar ---
        with st.container(border=True):
            filter_head, filter_reset = st.columns([4, 1], vertical_alignment="center")
            with filter_head:
                st.markdown("**Filter dataset**")
            with filter_reset:
                st.button(
                    "Reset filters",
                    icon=":material/restart_alt:",
                    on_click=reset_insight_filters,
                    width="stretch",
                )

            f_col1, f_col2, f_col3 = st.columns([1.4, 1.1, 0.9])
            with f_col1:
                selected_domains = st.multiselect(
                    "Service domain",
                    options=all_domains,
                    default=all_domains,
                    key="insights_domains",
                    placeholder="Select one or more domains",
                )
            with f_col2:
                selected_urgencies = st.pills(
                    "Urgency level",
                    options=all_urgencies,
                    default=all_urgencies,
                    selection_mode="multi",
                    format_func=readable_urgency,
                    key="insights_urgencies",
                )
            with f_col3:
                selected_language = st.segmented_control(
                    "Language",
                    options=all_languages,
                    default="All",
                    required=True,
                    key="insights_language",
                )

        # Apply filters safely (empty multi-select shows empty notice cleanly)
        active_domains = selected_domains if selected_domains else []
        active_urgencies = selected_urgencies if selected_urgencies else []

        filtered_df = df[
            df["domain"].isin(active_domains) & df["urgency"].isin(active_urgencies)
        ]
        if selected_language != "All":
            filtered_df = filtered_df[filtered_df["language"] == selected_language]

        total_filtered = len(filtered_df)
        share_of_total = (total_filtered / len(df) * 100) if len(df) else 0.0
        st.caption(
            f"Showing **{total_filtered:,}** of **{len(df):,}** complaints "
            f"(**{share_of_total:.1f}%** of full dataset)."
        )

        if filtered_df.empty:
            st.info(
                "No complaints match the current filter combination. "
                "Select at least one domain and one urgency level, or click **Reset filters**.",
                icon=":material/filter_alt_off:",
            )
        else:
            # --- KPI Summary Row ---
            top_domain_series = filtered_df["domain"].value_counts()
            top_domain_name = top_domain_series.index[0]
            top_domain_pct = top_domain_series.iloc[0] / total_filtered * 100

            p1_count = int((filtered_df["urgency"] == "P1").sum())
            p1_pct = p1_count / total_filtered * 100

            hinglish_count = int((filtered_df["language"] == "Hinglish").sum())
            hinglish_pct = hinglish_count / total_filtered * 100

            col1, col2, col3, col4 = st.columns(4)
            with col1:
                metric_card(
                    "MATCHING COMPLAINTS",
                    f"{total_filtered:,}",
                    f"{share_of_total:.1f}% of dataset · {filtered_df['category'].nunique()} categories",
                )
            with col2:
                metric_card(
                    "LARGEST SECTOR",
                    top_domain_name,
                    f"{top_domain_series.iloc[0]:,} records ({top_domain_pct:.1f}%)",
                )
            with col3:
                metric_card(
                    "CRITICAL (P1) CASES",
                    f"{p1_pct:.1f}%",
                    f"{p1_count:,} immediate-attention complaints",
                )
            with col4:
                metric_card(
                    "HINGLISH SHARE",
                    f"{hinglish_pct:.1f}%",
                    f"{hinglish_count:,} Hinglish · {total_filtered - hinglish_count:,} English",
                )

            st.write("")

            # --- Row 1: Domain Volume & Urgency Donut ---
            first, second = st.columns(2, gap="large")

            with first:
                with st.container(border=True):
                    st.subheader("1. Complaints by service domain", icon=":material/domain:")
                    domain_data = (
                        filtered_df["domain"]
                        .value_counts()
                        .rename_axis("Domain")
                        .reset_index(name="Complaints")
                    )
                    domain_data["Share"] = (
                        (domain_data["Complaints"] / total_filtered * 100)
                        .round(1)
                        .astype(str)
                        + "%"
                    )
                    make_horizontal_bar_chart(
                        domain_data,
                        "Domain",
                        "Complaints",
                        bar_color="#5945A6",
                        height=310,
                        key="insights_domain_bar",
                        alt="Complaint volume by service domain",
                    )
                    st.caption(
                        f"**What this shows:** Complaint volume across service sectors. "
                        f"**{top_domain_name}** leads with **{top_domain_pct:.1f}%** of matching records."
                    )

            with second:
                with st.container(border=True):
                    st.subheader("2. Urgency breakdown", icon=":material/priority_high:")
                    urgency_counts = (
                        filtered_df["urgency"]
                        .value_counts()
                        .reindex(["P1", "P2", "P3"], fill_value=0)
                    )
                    urgency_data = pd.DataFrame(
                        {
                            "Urgency": [readable_urgency(u) for u in urgency_counts.index],
                            "Complaints": urgency_counts.values,
                        }
                    )
                    urgency_data = urgency_data[urgency_data["Complaints"] > 0]
                    make_donut_chart(
                        urgency_data,
                        "Urgency",
                        "Complaints",
                        colors=URGENCY_COLORS,
                        height=310,
                        key="insights_urgency_donut",
                        alt="Share of complaints by urgency priority P1, P2, and P3",
                    )
                    st.caption(
                        "**What this shows:** **P1 · Critical** requires immediate action (e.g., fraud, "
                        "emergency health claims), **P2 · High** needs prompt follow-up, and **P3 · Standard** "
                        "covers routine service requests."
                    )

            st.write("")

            # --- Row 2: Domain x Urgency Mix (Interactive Volume vs % Toggle) ---
            with st.container(border=True):
                mix_head, mix_toggle = st.columns([3, 1], vertical_alignment="center")
                with mix_head:
                    st.subheader("3. Which sectors have the highest urgency?", icon=":material/stacked_bar_chart:")
                with mix_toggle:
                    mix_mode = st.segmented_control(
                        "Display mode",
                        options=["Share (%)", "Volume (count)"],
                        default="Share (%)",
                        required=True,
                        key="insights_mix_mode",
                        label_visibility="collapsed",
                    )

                cross = pd.crosstab(filtered_df["domain"], filtered_df["urgency"])
                for u in ["P1", "P2", "P3"]:
                    if u not in cross.columns:
                        cross[u] = 0
                cross = cross[["P1", "P2", "P3"]]
                cross = cross.loc[cross.sum(axis=1).sort_values(ascending=False).index]

                if mix_mode == "Share (%)":
                    plot_cross = cross.div(cross.sum(axis=1), axis=0).reset_index()
                    y_axis_cfg = {"type": "value", "max": 1, "axisLabel": {"formatter": "percent"}}
                    tooltip_fmt = "percent"
                else:
                    plot_cross = cross.reset_index()
                    y_axis_cfg = {"type": "value"}
                    tooltip_fmt = "localized"

                plot_cross = plot_cross.rename(
                    columns={
                        "domain": "Domain",
                        "P1": "P1 · Critical",
                        "P2": "P2 · High",
                        "P3": "P3 · Standard",
                    }
                )

                urgency_series_names = ["P1 · Critical", "P2 · High", "P3 · Standard"]
                st.echarts_chart(
                    {
                        "color": URGENCY_COLORS,
                        "legend": {"top": 0},
                        "tooltip": {
                            "trigger": "axis",
                            "axisPointer": {"type": "shadow"},
                            "valueFormatter": tooltip_fmt,
                        },
                        "grid": {"containLabel": True, "left": 12, "right": 18, "top": 40, "bottom": 16},
                        "dataset": {"source": plot_cross},
                        "xAxis": {"type": "category"},
                        "yAxis": y_axis_cfg,
                        "series": [
                            {
                                "type": "bar",
                                "name": col_name,
                                "stack": "urgency",
                                "encode": {"x": "Domain", "y": col_name},
                            }
                            for col_name in urgency_series_names
                        ],
                    },
                    height=330,
                    key="insights_domain_urgency_chart",
                    alt="Urgency level mix across each service domain",
                )

                p1_shares = (cross["P1"] / cross.sum(axis=1) * 100).sort_values(ascending=False)
                most_urgent_domain = p1_shares.index[0]
                most_urgent_pct = p1_shares.iloc[0]
                st.caption(
                    f"**What this shows:** Compare urgency across sectors by switching between "
                    f"**Share (%)** and **Volume (count)**, or click legend items to isolate a priority level. "
                    f"**{most_urgent_domain}** has the highest share of P1 · Critical complaints "
                    f"(**{most_urgent_pct:.1f}%**)."
                )

            st.write("")

            # --- Row 3: Language Split & Top Submission Channels ---
            first, second = st.columns(2, gap="large")

            with first:
                with st.container(border=True):
                    st.subheader("4. Language distribution", icon=":material/translate:")
                    language_data = (
                        filtered_df["language"]
                        .value_counts()
                        .rename_axis("Language")
                        .reset_index(name="Complaints")
                    )
                    make_donut_chart(
                        language_data,
                        "Language",
                        "Complaints",
                        colors=["#6D4AFF", "#22B8CF"],
                        height=320,
                        key="insights_language_donut",
                        alt="Language distribution between Hinglish and English complaints",
                    )
                    st.caption(
                        "**What this shows:** Many customers write in **Hinglish** (Hindi words typed "
                        "in the English alphabet alongside English). Supporting both languages ensures "
                        "real-world support messages are classified accurately."
                    )

            with second:
                with st.container(border=True):
                    ch_head, ch_slider = st.columns([1.4, 1], vertical_alignment="center")
                    with ch_head:
                        st.subheader("5. Top submission channels", icon=":material/forum:")
                    with ch_slider:
                        max_channels = min(15, filtered_df["channel"].nunique())
                        if max_channels > 3:
                            top_n_channels = st.slider(
                                "Channels to display",
                                min_value=3,
                                max_value=max_channels,
                                value=min(8, max_channels),
                                key="insights_top_channels",
                            )
                        else:
                            top_n_channels = max_channels

                    channel_data = (
                        filtered_df["channel"]
                        .value_counts()
                        .head(top_n_channels)
                        .rename_axis("Channel")
                        .reset_index(name="Complaints")
                    )
                    channel_data["Channel"] = channel_data["Channel"].map(readable_channel)
                    channel_data["Share"] = (
                        (channel_data["Complaints"] / total_filtered * 100)
                        .round(1)
                        .astype(str)
                        + "%"
                    )
                    make_horizontal_bar_chart(
                        channel_data,
                        "Channel",
                        "Complaints",
                        bar_color="#8069D2",
                        height=320,
                        key="insights_channel_bar",
                        alt="Most common complaint submission channels",
                    )
                    top_ch = channel_data.iloc[0]
                    st.caption(
                        f"**What this shows:** Where customers submit complaints. "
                        f"**{top_ch['Channel']}** is the top channel here with **{top_ch['Complaints']:,}** "
                        f"messages ({top_ch['Share']})."
                    )

            st.write("")

            # --- Row 4: Top Categories + Click-to-Inspect Sample Complaints ---
            with st.container(border=True):
                cat_head, cat_slider = st.columns([2.2, 1], vertical_alignment="center")
                with cat_head:
                    st.subheader("6. Top complaint categories & real examples", icon=":material/category:")
                with cat_slider:
                    max_cats = min(20, filtered_df["category"].nunique())
                    if max_cats > 5:
                        top_n_cats = st.slider(
                            "Top categories to show",
                            min_value=5,
                            max_value=max_cats,
                            value=min(10, max_cats),
                            key="insights_top_categories",
                        )
                    else:
                        top_n_cats = max_cats

                category_data = (
                    filtered_df["category"]
                    .value_counts()
                    .head(top_n_cats)
                    .rename_axis("Category")
                    .reset_index(name="Complaints")
                )
                category_data["Share"] = (
                    (category_data["Complaints"] / total_filtered * 100)
                    .round(1)
                    .astype(str)
                    + "%"
                )

                cat_event = make_horizontal_bar_chart(
                    category_data,
                    "Category",
                    "Complaints",
                    bar_color="#6D4AFF",
                    height=max(300, 60 + 28 * len(category_data)),
                    key="insights_category_bar",
                    selectable=True,
                    alt="Top complaint categories ranked by volume; click a bar to view samples",
                )

                st.caption(
                    "**Interactive tip:** Hover any bar for exact volume and percentage, or "
                    "**click a bar** (or pick from the dropdown below) to read real sample complaints from that category."
                )

                selected_cat = None
                if cat_event and cat_event.selection and cat_event.selection.selected:
                    indices = cat_event.selection.selected[0].get("data_indices", [])
                    if indices and indices[0] < len(category_data):
                        selected_cat = str(category_data.iloc[indices[0]]["Category"])

                cat_options = category_data["Category"].tolist()
                chosen_cat = st.selectbox(
                    "Inspect sample complaints for category",
                    options=cat_options,
                    index=cat_options.index(selected_cat) if selected_cat in cat_options else 0,
                    key="insights_sample_category",
                )

                sample_rows = filtered_df[filtered_df["category"] == chosen_cat].head(3)
                for idx, row in enumerate(sample_rows.itertuples(), start=1):
                    snippet = row.text if len(row.text) <= 280 else row.text[:280].rstrip() + "..."
                    st.markdown(
                        f"**Example {idx}** · {readable_urgency(row.urgency)} · "
                        f"{row.language} · {readable_channel(row.channel)}"
                    )
                    st.caption(snippet)

            st.write("")

            # --- Row 5: Dataset Preview & Column Guide ---
            preview_exp = st.expander(
                "Preview filtered dataset & column guide",
                icon=":material/table_view:",
                on_change="rerun",
                key="insights_preview_expander",
            )
            if preview_exp.open:
                with preview_exp:
                    guide_df = pd.DataFrame(
                        {
                            "Column": ["id", "text", "category", "domain", "urgency", "language", "channel"],
                            "Meaning": [
                                "Unique complaint identifier",
                                "Customer complaint message body",
                                "Specific issue label (53 classes total)",
                                "High-level industry sector (6 domains)",
                                "Priority tier: P1 (Critical), P2 (High), P3 (Standard)",
                                "Message language (English or Hinglish)",
                                "Where the complaint was submitted (email, tweet, app review, etc.)",
                            ],
                        }
                    )
                    st.table(
                        guide_df,
                        hide_index=True,
                        alt="Column descriptions for the cleaned complaint dataset",
                    )
                    st.dataframe(
                        filtered_df.head(100),
                        width="stretch",
                        hide_index=True,
                        alt="Sample of up to 100 filtered customer complaint records",
                    )


# =========================================================
# 10. MODEL DETAILS PAGE
# =========================================================

elif page == "Model Details":

    st.markdown('<div class="section-eyebrow">MODEL TRANSPARENCY</div>', unsafe_allow_html=True)
    st.header("Understand the machine learning model")
    st.write(
        "ComplaintIQ pairs classical NLP feature extraction with a balanced linear classifier "
        "so predictions remain fast, interpretable, and reliable across all 53 categories."
    )

    st.markdown(
        """
        <div class="mini-panel">
            <h3 style="color:#C4B5FD !important;margin-top:0;">Classification algorithm</h3>
            <div style="font-size:1.5rem;font-weight:800;color:#F4F3FF;">
                Balanced Logistic Regression
            </div>
            <p style="margin-bottom:0;">
                Multi-class text and metadata classifier using balanced class weights so rarer
                complaint types receive fair attention during training.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    col1, col2, col3 = st.columns(3)
    col1.metric("Target classes", len(model.classes_))
    col2.metric("TF-IDF vocabulary", f"{len(tfidf.vocabulary_):,} terms")
    col3.metric("Max solver iterations", model.max_iter)

    st.subheader("Input features & preprocessing", icon=":material/tune:")
    feature_df = pd.DataFrame(
        {
            "Feature": ["Complaint text", "Language", "Channel"],
            "Processing": [
                "TF-IDF vectorization (up to 5,000 features)",
                "One-Hot Encoding",
                "One-Hot Encoding",
            ],
            "Why it helps": [
                "Highlights distinctive issue keywords while down-weighting common filler words",
                "Captures English vs. Hinglish phrasing patterns",
                "Accounts for tone and structure differences (e.g., tweets vs. formal letters)",
            ],
        }
    )
    st.dataframe(
        feature_df,
        width="stretch",
        hide_index=True,
        alt="Model input features, transformations, and purpose",
    )

    st.subheader("Training configuration", icon=":material/code:")
    st.code(
        """TfidfVectorizer(max_features=5000)

OneHotEncoder(handle_unknown="ignore")

LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)""",
        language="python",
    )

    st.subheader("Model evaluation", icon=":material/verified:")
    st.metric("Test-set accuracy", "92.9%")
    st.caption(
        "Reported from the held-out test split in the training notebook. "
        "Always check the top-5 confidence scores when two categories are close."
    )

    st.subheader("All 53 supported complaint categories", icon=":material/list_alt:")
    search_cat = st.text_input(
        "Filter categories",
        placeholder="Type a keyword like Banking, Insurance, Fraud, or Refund...",
        key="model_cat_search",
    )
    all_classes = list(model.classes_)
    if search_cat.strip():
        filtered_classes = [c for c in all_classes if search_cat.strip().lower() in c.lower()]
    else:
        filtered_classes = all_classes

    classes_df = pd.DataFrame({"Complaint category": filtered_classes})
    st.dataframe(
        classes_df,
        width="stretch",
        hide_index=True,
        alt="Supported complaint categories predicted by the model",
    )

    st.subheader("Environment details", icon=":material/memory:")
    st.write("Active scikit-learn version:", sklearn.__version__)
    st.caption(
        "The saved classifier artifact (complaint_classifier.pkl) was trained and serialized "
        "with scikit-learn 1.9.1, matching the current environment."
    )


# =========================================================
# 11. FOOTER
# =========================================================

st.markdown(
    """
    <div class="footer">
        ComplaintIQ · Customer Complaint Intelligence · Built with Python, Streamlit & Scikit-learn
    </div>
    """,
    unsafe_allow_html=True,
)
