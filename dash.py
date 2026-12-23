from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from scipy.sparse import hstack


# Step 1: Page setup
st.set_page_config(
    page_title="ComplaintIQ | Customer Complaint Dashboard",
    page_icon=":material/analytics:",
    layout="wide",
)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "complaint_classifier.pkl"
DATA_PATH = BASE_DIR / "Clean_complaint_data.csv"

URGENCY_NAMES = {
    "P1": "P1 · Critical",
    "P2": "P2 · High",
    "P3": "P3 · Standard",
}


# Step 2: Load the saved model and cleaned dataset (cached for speed)
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    return None


artifacts = load_model()
model = artifacts["model"]
tfidf = artifacts["tfidf"]
encoder = artifacts["encoder"]
df = load_data()

languages = list(encoder.categories_[0])
channels = list(encoder.categories_[1])


# Step 3: Small, reusable helper functions
def format_channel(name: str) -> str:
    return "Unknown" if name == "Unknown" else name.replace("_", " ").title()


def predict_category(text: str, language: str, channel: str):
    row = pd.DataFrame({"text": [text], "language": [language], "channel": [channel]})
    text_vec = tfidf.transform(row["text"])
    meta_vec = encoder.transform(row[["language", "channel"]])
    features = hstack([text_vec, meta_vec])

    predicted = model.predict(features)[0]
    probs = model.predict_proba(features)[0]

    scores = pd.DataFrame({"Category": model.classes_, "Confidence (%)": (probs * 100).round(2)})
    scores = scores.sort_values("Confidence (%)", ascending=False).reset_index(drop=True)
    return predicted, scores


def draw_bar_chart(data: pd.DataFrame, label_col: str, value_col: str, *, key: str, alt: str):
    """Draw a simple interactive horizontal bar chart."""
    height = max(240, 50 + 28 * len(data))
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "grid": {"containLabel": True, "left": 10, "right": 45, "top": 10, "bottom": 20},
            "dataset": {"source": data},
            "xAxis": {"type": "value"},
            "yAxis": {"type": "category", "inverse": True},
            "series": [
                {
                    "type": "bar",
                    "encode": {"x": value_col, "y": label_col},
                    "label": {"show": True, "position": "right"},
                }
            ],
        },
        height=height,
        key=key,
        alt=alt,
    )


def draw_donut_chart(data: pd.DataFrame, name_col: str, value_col: str, *, key: str, alt: str):
    """Draw a simple interactive donut chart."""
    st.echarts_chart(
        {
            "tooltip": {"trigger": "item", "formatter": "{b}: {c} ({d}%)"},
            "legend": {"bottom": 0},
            "dataset": {"source": data},
            "series": [
                {
                    "type": "pie",
                    "radius": ["45%", "72%"],
                    "center": ["50%", "44%"],
                    "label": {"formatter": "{b}: {d}%"},
                    "encode": {"itemName": name_col, "value": value_col},
                }
            ],
        },
        height=310,
        key=key,
        alt=alt,
    )


# Step 4: Sidebar navigation
with st.sidebar:
    st.markdown("## :material/analytics: ComplaintIQ")
    st.caption("Customer Complaint Classification")

    page = st.radio(
        "Workspace",
        ["Overview", "Classify Complaint", "Dataset Insights", "Model & Data Info"],
        key="workspace_page",
    )

    st.divider()
    st.success("Model loaded (92.9% accuracy)", icon=":material/check_circle:")
    st.caption(f"{len(model.classes_)} categories · {len(df):,} records" if df is not None else f"{len(model.classes_)} categories")


# Step 5: Main page header
st.title("Customer Complaint Intelligence")
st.caption("Classify English and Hinglish support complaints and explore dataset insights.")


# =========================================================
# PAGE 1: OVERVIEW
# =========================================================
if page == "Overview":
    st.header("Project overview", icon=":material/dashboard:")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cleaned complaints", f"{len(df):,}" if df is not None else "—", border=True)
    c2.metric("Categories", len(model.classes_), border=True)
    c3.metric("Service domains", df["domain"].nunique() if df is not None else "—", border=True)
    c4.metric("Test accuracy", "92.9%", border=True)

    with st.container(border=True):
        st.subheader("How the project works")
        st.markdown(
            "1. **Data cleaning (`data.ipynb`)**: Cleaned 30,900 raw rows into 29,848 records across 6 domains.\n"
            "2. **Model training (`model_train.ipynb`)**: Trained a balanced Logistic Regression model using TF-IDF text features + language and channel.\n"
            "3. **Live dashboard (`dash.py`)**: Predicts complaint categories in real time and visualizes dataset patterns."
        )

    if df is not None:
        with st.container(border=True):
            st.subheader("Complaints by domain")
            domain_df = df["domain"].value_counts().rename_axis("Domain").reset_index(name="Complaints")
            draw_bar_chart(
                domain_df,
                "Domain",
                "Complaints",
                key="overview_domain_bar",
                alt="Complaint counts across the 6 service domains",
            )


# =========================================================
# PAGE 2: CLASSIFY COMPLAINT
# =========================================================
elif page == "Classify Complaint":
    st.header("Classify a complaint", icon=":material/auto_awesome:")

    samples = {
        "Banking fraud": (
            "An unauthorized UPI transaction of Rs 18,500 happened from my account without any OTP.",
            "English",
            "email",
        ),
        "Health insurance": (
            "Mera cashless health claim reject kar diya jabki policy active hai. Surgery kal hai.",
            "Hinglish",
            "tweet",
        ),
        "Broadband issue": (
            "My fiber internet has been down for 4 days and support keeps closing my ticket.",
            "English",
            "app_review",
        ),
    }

    st.session_state.setdefault("input_text", "")
    st.session_state.setdefault("input_lang", languages[0])
    st.session_state.setdefault("input_channel", channels[0])

    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown("**Try a sample:**")
        for label, (s_text, s_lang, s_chan) in samples.items():
            if st.button(label, key=f"btn_{label}"):
                st.session_state["input_text"] = s_text
                if s_lang in languages:
                    st.session_state["input_lang"] = s_lang
                if s_chan in channels:
                    st.session_state["input_channel"] = s_chan

    with st.form("classify_form"):
        text_input = st.text_area(
            "Complaint text",
            key="input_text",
            placeholder="Type or paste a customer complaint here...",
            height=150,
        )
        col1, col2 = st.columns(2)
        with col1:
            lang_input = st.selectbox("Language", options=languages, key="input_lang")
        with col2:
            chan_input = st.selectbox("Channel", options=channels, key="input_channel", format_func=format_channel)

        submitted = st.form_submit_button("Predict category", type="primary", width="stretch")

    if submitted:
        if not text_input.strip():
            st.warning("Please enter a complaint first.")
        else:
            category, top_scores = predict_category(text_input.strip(), lang_input, chan_input)
            st.session_state["last_result"] = (category, top_scores)

    if "last_result" in st.session_state:
        category, top_scores = st.session_state["last_result"]
        top_conf = float(top_scores.loc[0, "Confidence (%)"])

        st.success(f"**Predicted category:** {category} ({top_conf:.1f}% confidence)")

        with st.container(border=True):
            st.subheader("Top 5 predictions")
            top5 = top_scores.head(5)
            draw_bar_chart(
                top5,
                "Category",
                "Confidence (%)",
                key="classify_top5_bar",
                alt="Top 5 predicted categories and confidence percentages",
            )


# =========================================================
# PAGE 3: DATASET INSIGHTS
# =========================================================
elif page == "Dataset Insights":
    st.header("Dataset insights", icon=":material/bar_chart:")

    if df is None:
        st.warning("Clean_complaint_data.csv was not found in the project folder.")
    else:
        # Simple interactive filters
        with st.container(border=True):
            f1, f2, f3 = st.columns([1.4, 1.1, 0.9])
            with f1:
                sel_domains = st.multiselect(
                    "Filter by domain",
                    options=sorted(df["domain"].unique()),
                    default=sorted(df["domain"].unique()),
                    key="filter_domains",
                )
            with f2:
                sel_urgencies = st.pills(
                    "Filter by urgency",
                    options=["P1", "P2", "P3"],
                    default=["P1", "P2", "P3"],
                    selection_mode="multi",
                    format_func=lambda u: URGENCY_NAMES[u],
                    key="filter_urgencies",
                )
            with f3:
                sel_lang = st.segmented_control(
                    "Language",
                    options=["All"] + sorted(df["language"].unique()),
                    default="All",
                    required=True,
                    key="filter_lang",
                )

        filtered = df[df["domain"].isin(sel_domains) & df["urgency"].isin(sel_urgencies)]
        if sel_lang != "All":
            filtered = filtered[filtered["language"] == sel_lang]

        if filtered.empty:
            st.info("No records match your selected filters. Select at least one domain and urgency.")
        else:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Matching records", f"{len(filtered):,}", border=True)
            k2.metric("Top domain", filtered["domain"].value_counts().index[0], border=True)
            k3.metric("P1 critical share", f"{(filtered['urgency'] == 'P1').mean() * 100:.1f}%", border=True)
            k4.metric("Hinglish share", f"{(filtered['language'] == 'Hinglish').mean() * 100:.1f}%", border=True)

            left, right = st.columns(2)
            with left:
                with st.container(border=True):
                    st.subheader("Complaints by domain")
                    dom_df = filtered["domain"].value_counts().rename_axis("Domain").reset_index(name="Complaints")
                    draw_bar_chart(dom_df, "Domain", "Complaints", key="insights_dom", alt="Complaints per domain")
                    st.caption("Hover over any bar to inspect exact counts.")

            with right:
                with st.container(border=True):
                    st.subheader("Urgency breakdown")
                    urg_df = (
                        filtered["urgency"]
                        .map(URGENCY_NAMES)
                        .value_counts()
                        .rename_axis("Urgency")
                        .reset_index(name="Complaints")
                    )
                    draw_donut_chart(urg_df, "Urgency", "Complaints", key="insights_urg", alt="Complaints by urgency tier")
                    st.caption("P1 = Critical, P2 = High, P3 = Standard priority.")

            left2, right2 = st.columns(2)
            with left2:
                with st.container(border=True):
                    st.subheader("Language split")
                    lang_df = filtered["language"].value_counts().rename_axis("Language").reset_index(name="Complaints")
                    draw_donut_chart(lang_df, "Language", "Complaints", key="insights_lang", alt="Hinglish vs English complaints")

            with right2:
                with st.container(border=True):
                    st.subheader("Top 10 categories")
                    cat_df = filtered["category"].value_counts().head(10).rename_axis("Category").reset_index(name="Complaints")
                    draw_bar_chart(cat_df, "Category", "Complaints", key="insights_cat", alt="Top 10 complaint categories")

            preview = st.expander("Preview filtered dataset", on_change="rerun", key="preview_data")
            if preview.open:
                with preview:
                    st.dataframe(
                        filtered.head(50),
                        width="stretch",
                        hide_index=True,
                        alt="First 50 rows of the filtered complaint dataset",
                    )


# =========================================================
# PAGE 4: MODEL & DATA INFO
# =========================================================
elif page == "Model & Data Info":
    st.header("Model & dataset summary", icon=":material/info:")

    c1, c2, c3 = st.columns(3)
    c1.metric("Algorithm", "Logistic Regression", border=True)
    c2.metric("TF-IDF vocabulary", f"{len(tfidf.vocabulary_):,} words", border=True)
    c3.metric("Test accuracy", "92.9%", border=True)

    with st.container(border=True):
        st.subheader("Pipeline summary")
        summary_df = pd.DataFrame(
            {
                "Step": ["Text features", "Metadata features", "Classifier"],
                "Method": [
                    "TfidfVectorizer(max_features=5000)",
                    "OneHotEncoder(handle_unknown='ignore')",
                    "LogisticRegression(max_iter=1000, class_weight='balanced')",
                ],
                "Role": [
                    "Turns complaint text into word weights",
                    "Encodes language and channel",
                    "Predicts 1 of 53 complaint categories",
                ],
            }
        )
        st.table(summary_df, hide_index=True, alt="Model pipeline steps and configuration")

    with st.container(border=True):
        st.subheader("All 53 categories")
        search = st.text_input("Search categories", placeholder="Type a keyword (e.g. Banking, Refund)...", key="cat_search")
        classes = [c for c in model.classes_ if search.strip().lower() in c.lower()]
        st.dataframe(
            pd.DataFrame({"Category": classes}),
            width="stretch",
            hide_index=True,
            alt="List of complaint categories supported by the classifier",
        )
