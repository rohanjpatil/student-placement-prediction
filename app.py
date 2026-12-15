from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

# ---------------------------------------------------------------------
# Gluco? No — this project predicts student placement.
# Files expected beside app.py:
#   student_placement_classification.csv
#   placement_model.pkl (optional; app trains the notebook's pipeline if absent)
# ---------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "student_placement_classification.csv"
MODEL_FILE = ROOT / "placement_model.pkl"

TARGET = "Placed"
RAW_FEATURES = [
    "Age", "Degree", "CGPA", "Aptitude_Score", "Communication_Score",
    "Technical_Score", "Internships", "Projects", "Certifications",
    "Attendance_Percentage", "Placement_Training",
]

st.set_page_config(
    page_title="Pathway | Student Placement Intelligence",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------- Styling ------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: #f4f7fb; }
    [data-testid="stHeader"] { background: rgba(244,247,251,.9); }
    [data-testid="stSidebar"] { background: #12213a; }
    [data-testid="stSidebar"] * { color: #edf4ff !important; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #c3d0e4 !important; }
    .hero {
        padding: 2.15rem 2.35rem; border-radius: 25px; color: white;
        background: linear-gradient(118deg, #142541 0%, #24567b 58%, #1aa88c 125%);
        box-shadow: 0 16px 36px rgba(24,54,86,.14); margin-bottom: 1.35rem;
    }
    .hero h1 { font-family: 'Manrope',sans-serif; color: white; font-size: 2.35rem; line-height: 1.15; margin: .35rem 0 .65rem; }
    .hero p { color: #dceafa; font-size: 1rem; margin: 0; max-width: 780px; }
    .eyebrow { color: #9be7d5; font-size: .72rem; font-weight: 800; letter-spacing: .17em; text-transform: uppercase; }
    .section-heading { font-family: 'Manrope',sans-serif; font-size: 1.25rem; font-weight: 800; color: #172b49; margin: .25rem 0 .7rem; }
    .panel { background: white; border: 1px solid #e5ebf3; border-radius: 18px; padding: 1.15rem 1.25rem; box-shadow: 0 5px 18px rgba(24,45,75,.045); }
    .subtle { color: #6b7b91; font-size: .88rem; }
    .outcome { background: white; border: 1px solid #e5ebf3; border-radius: 20px; padding: 1.35rem; box-shadow: 0 8px 24px rgba(24,45,75,.06); }
    .outcome-yes { border-left: 6px solid #1ca889; }
    .outcome-no { border-left: 6px solid #e1a04c; }
    .outcome-kicker { color: #687990; font-size: .78rem; font-weight: 800; letter-spacing: .1em; text-transform: uppercase; }
    .outcome-value { font-family: 'Manrope',sans-serif; font-size: 1.8rem; font-weight: 800; color: #172b49; margin: .25rem 0; }
    div[data-testid="stMetric"] { background: white; border: 1px solid #e5ebf3; padding: 1rem 1.1rem; border-radius: 16px; box-shadow: 0 4px 14px rgba(24,45,75,.035); }
    .stButton > button { min-height: 3rem; border: 0; border-radius: 12px; font-weight: 800; color: white; background: linear-gradient(90deg,#169c86,#247c98); }
    .stButton > button:hover { color: white; border: 0; filter: brightness(1.06); }
    .footnote { color: #77869a; font-size: .78rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------- Data and model ---------------------------
@st.cache_data(show_spinner=False)
def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Could not find {DATA_FILE.name}. Add the CSV to the same GitHub repository as app.py."
        )
    frame = pd.read_csv(DATA_FILE)
    missing = [c for c in RAW_FEATURES + [TARGET] if c not in frame.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if frame[RAW_FEATURES + [TARGET]].isna().any().any():
        raise ValueError("The dataset contains missing values in required columns.")
    return frame


def make_model():
    # Mirrors the notebook: one-hot encode Degree and Placement_Training
    # with drop_first=True, then scale the resulting numeric feature matrix.
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression()),
    ])


@st.cache_resource(show_spinner="Loading the placement model…")
def load_model_and_metrics():
    data = load_data()
    X_raw = data[RAW_FEATURES].copy()
    y = data[TARGET].astype(int)
    X = pd.get_dummies(
        X_raw, columns=["Degree", "Placement_Training"],
        drop_first=True, dtype=int
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, test_size=0.2, random_state=42
    )

    if MODEL_FILE.exists():
        model = joblib.load(MODEL_FILE)
        # Notebook pipeline expects the same one-hot encoded columns.
        # The saved pipeline accepts a DataFrame with these exact columns.
        model_source = "Saved notebook pipeline"
    else:
        model = make_model()
        model.fit(X_train, y_train)
        model_source = "Trained from the project dataset (notebook-compatible fallback)"

    predictions = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "source": model_source,
    }
    return model, list(X.columns), metrics


def prepare_input(values, model_columns):
    raw = pd.DataFrame([values], columns=RAW_FEATURES)
    encoded = pd.get_dummies(
        raw, columns=["Degree", "Placement_Training"],
        drop_first=True, dtype=int
    )
    # Ensure the model sees exactly the training-time columns and order.
    return encoded.reindex(columns=model_columns, fill_value=0)


def safe_probability(model, sample):
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(sample)[0]
        classes = list(model.classes_)
        return float(probs[classes.index(1)]) if 1 in classes else None
    return None


try:
    data = load_data()
    model, model_columns, metrics = load_model_and_metrics()
except Exception as exc:
    st.error(f"**Application setup issue:** {exc}")
    st.info(
        "Check that the CSV and (if provided) placement_model.pkl are in the same "
        "GitHub repository folder as app.py, and that requirements.txt is installed."
    )
    st.stop()

# ------------------------------ Sidebar -----------------------------
with st.sidebar:
    st.markdown("## 🎓 PATHWAY")
    st.caption("STUDENT PLACEMENT INTELLIGENCE")
    st.markdown("---")
    page = st.radio(
        "NAVIGATION",
        ["Placement Predictor", "Dataset Insights", "About the Model"],
        label_visibility="visible",
    )
    st.markdown("---")
    st.markdown("### Project snapshot")
    st.metric("Student records", f"{len(data):,}")
    st.metric("Input variables", len(RAW_FEATURES))
    st.markdown(
        '<p class="footnote">An educational machine-learning demonstration. '
        'Predictions are estimates, not guarantees.</p>',
        unsafe_allow_html=True,
    )

# ------------------------------- Header -----------------------------
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">CAREER READINESS • MACHINE LEARNING</div>
      <h1>Turn student potential<br>into placement insights.</h1>
      <p>Explore the factors associated with placement outcomes and estimate a
      student's predicted placement status using the project's Logistic Regression model.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# -------------------------- Predictor page --------------------------
if page == "Placement Predictor":
    left, right = st.columns([1.12, .88], gap="large")
    with left:
        st.markdown('<div class="section-heading">Build a student profile</div>', unsafe_allow_html=True)
        st.markdown(
            '<p class="subtle">Enter the student\'s academic background, skills and preparation details.</p>',
            unsafe_allow_html=True,
        )
        with st.form("placement_profile"):
            c1, c2 = st.columns(2)
            with c1:
                age = st.slider("Age", 20, 25, 22, help="Age range available in the supplied dataset.")
                degree = st.selectbox("Degree", sorted(data["Degree"].unique()))
                cgpa = st.slider("CGPA", 4.0, 10.0, 7.0, .01)
                aptitude = st.slider("Aptitude score", 5, 100, 65)
                communication = st.slider("Communication score", 13, 100, 65)
                technical = st.slider("Technical score", 9, 100, 65)
            with c2:
                internships = st.slider("Internships", 0, 5, 1)
                projects = st.slider("Projects", 0, 10, 3)
                certifications = st.slider("Certifications", 0, 8, 2)
                attendance = st.slider("Attendance (%)", 50.6, 100.0, 80.0, .1)
                training = st.selectbox("Placement training", ["Yes", "No"])
            submitted = st.form_submit_button("✨  Predict placement outcome", use_container_width=True)

    with right:
        st.markdown('<div class="section-heading">What this tool evaluates</div>', unsafe_allow_html=True)
        st.markdown(
            """
            <div class="panel">
              <p><b>📚 Academic profile</b><br><span class="subtle">Degree, CGPA and attendance.</span></p>
              <p><b>🧠 Core skills</b><br><span class="subtle">Aptitude, communication and technical scores.</span></p>
              <p><b>🛠️ Practical experience</b><br><span class="subtle">Internships, projects and certifications.</span></p>
              <p><b>🚀 Career preparation</b><br><span class="subtle">Participation in placement training.</span></p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("")
        st.markdown(
            '<div class="panel"><b>How to read the result</b><p class="subtle">The model returns a binary prediction: Placed or Not Placed. '
            'When available, the probability is the model-estimated likelihood for the Placed class—not a guarantee or a calibrated career forecast.</p></div>',
            unsafe_allow_html=True,
        )

    if submitted:
        values = {
            "Age": age, "Degree": degree, "CGPA": cgpa,
            "Aptitude_Score": aptitude, "Communication_Score": communication,
            "Technical_Score": technical, "Internships": internships,
            "Projects": projects, "Certifications": certifications,
            "Attendance_Percentage": attendance, "Placement_Training": training,
        }
        sample = prepare_input(values, model_columns)
        prediction = int(model.predict(sample)[0])
        probability = safe_probability(model, sample)

        st.markdown("---")
        st.markdown('<div class="section-heading">Your prediction</div>', unsafe_allow_html=True)
        result_col, prob_col = st.columns([1, 1])
        with result_col:
            if prediction == 1:
                st.markdown(
                    '<div class="outcome outcome-yes"><div class="outcome-kicker">Predicted outcome</div>'
                    '<div class="outcome-value">🎉 Placed</div><div class="subtle">The model predicts the positive placement class for this profile.</div></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="outcome outcome-no"><div class="outcome-kicker">Predicted outcome</div>'
                    '<div class="outcome-value">📈 Not Placed</div><div class="subtle">The model predicts the negative placement class for this profile.</div></div>',
                    unsafe_allow_html=True,
                )
        with prob_col:
            if probability is not None:
                st.metric("Estimated probability of placement", f"{probability:.1%}")
                st.progress(probability)
                st.caption("Model probability for class 1 (Placed).")
            else:
                st.info("This model does not expose class probabilities.")
        st.markdown("#### Submitted profile")
        profile_df = pd.DataFrame(
            [{"Attribute": k.replace("_", " "), "Value": v} for k, v in values.items()]
        )
        st.dataframe(profile_df, use_container_width=True, hide_index=True)
        st.caption("This prediction is for educational exploration only and should not be used for consequential decisions.")

# ---------------------------- Insights page -------------------------
elif page == "Dataset Insights":
    st.markdown('<div class="section-heading">Explore the project dataset</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="subtle">A quick descriptive view of the supplied 5,000-student dataset. '
        'These charts describe this dataset and do not establish causation.</p>',
        unsafe_allow_html=True,
    )
    placed_count = int((data[TARGET] == 1).sum())
    not_placed_count = int((data[TARGET] == 0).sum())
    a, b, c = st.columns(3)
    a.metric("Total students", f"{len(data):,}")
    b.metric("Placed in dataset", f"{placed_count:,}", f"{placed_count / len(data):.1%}")
    c.metric("Not placed in dataset", f"{not_placed_count:,}", f"{not_placed_count / len(data):.1%}")

    chart1, chart2 = st.columns(2, gap="large")
    with chart1:
        counts = data[TARGET].map({0: "Not Placed", 1: "Placed"}).value_counts().rename_axis("Outcome").reset_index(name="Students")
        fig = px.pie(counts, names="Outcome", values="Students", hole=.62,
                     title="Placement outcome distribution",
                     color="Outcome", color_discrete_map={"Placed": "#19a889", "Not Placed": "#e3a04d"})
        fig.update_layout(legend_title_text="", margin=dict(t=55,b=10,l=10,r=10), paper_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True)
    with chart2:
        fig = px.histogram(data, x="CGPA", color=data[TARGET].map({0:"Not Placed",1:"Placed"}),
                           barmode="overlay", opacity=.72, nbins=24,
                           color_discrete_map={"Placed":"#19a889","Not Placed":"#e3a04d"},
                           title="CGPA distribution by placement outcome")
        fig.update_layout(legend_title_text="", margin=dict(t=55,b=10,l=10,r=10), paper_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True)

    chart3, chart4 = st.columns(2, gap="large")
    with chart3:
        degree_rates = data.groupby("Degree", as_index=False)[TARGET].mean()
        degree_rates["Placement rate"] = degree_rates[TARGET] * 100
        fig = px.bar(degree_rates, x="Degree", y="Placement rate", text_auto=".1f",
                     title="Placement rate by degree", color="Placement rate",
                     color_continuous_scale=["#b8d9e8","#168f84"])
        fig.update_layout(coloraxis_showscale=False, yaxis_title="Students placed (%)",
                          margin=dict(t=55,b=10,l=10,r=10), paper_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True)
    with chart4:
        skill_cols = ["Aptitude_Score", "Communication_Score", "Technical_Score"]
        skill_data = data.groupby(TARGET)[skill_cols].mean().T.reset_index()
        skill_data.columns = ["Skill", "Not Placed", "Placed"]
        skill_long = skill_data.melt("Skill", var_name="Outcome", value_name="Average score")
        fig = px.bar(skill_long, x="Skill", y="Average score", color="Outcome", barmode="group",
                     title="Average skill scores by outcome",
                     color_discrete_map={"Placed":"#19a889","Not Placed":"#e3a04d"})
        fig.update_layout(margin=dict(t=55,b=10,l=10,r=10), paper_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("Preview dataset"):
        st.dataframe(data.head(25), use_container_width=True, hide_index=True)

# ------------------------------ Model page --------------------------
else:
    st.markdown('<div class="section-heading">Inside the machine-learning workflow</div>', unsafe_allow_html=True)
    st.markdown(
        "The notebook compares K-Nearest Neighbors, Support Vector Machine, Decision Tree and Logistic Regression. "
        "The final saved artifact is a Logistic Regression pipeline."
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{metrics['accuracy']:.1%}")
    m2.metric("Precision", f"{metrics['precision']:.1%}")
    m3.metric("Recall", f"{metrics['recall']:.1%}")
    m4.metric("F1 score", f"{metrics['f1']:.1%}")
    st.caption(f"Evaluation uses a stratified 80/20 split (random_state=42). Model source: {metrics['source']}.")
    st.markdown("#### Workflow")
    steps = [
        ("01", "Load", "Read the student placement CSV."),
        ("02", "Encode", "One-hot encode Degree and Placement_Training with drop_first=True."),
        ("03", "Split", "Use a stratified 80/20 train-test split with random_state=42."),
        ("04", "Scale", "Standardize the encoded features using StandardScaler."),
        ("05", "Train", "Fit Logistic Regression and evaluate on the held-out test split."),
    ]
    for number, title, detail in steps:
        st.markdown(
            f'<div class="panel" style="margin:.55rem 0;display:flex;gap:1rem;align-items:center;">'
            f'<div style="font-weight:800;color:#159b86;font-size:1.15rem;">{number}</div>'
            f'<div><b>{title}</b><div class="subtle">{detail}</div></div></div>',
            unsafe_allow_html=True,
        )
    st.warning(
        "The dataset contains synthetic or illustrative records unless independently verified otherwise. "
        "The model is a learning project, not a validated hiring or admissions assessment."
    )

# -------------------------------- Footer -----------------------------
st.markdown("---")
st.markdown(
    '<p class="footnote">PATHWAY • Student Placement Prediction • Built with Streamlit and scikit-learn</p>',
    unsafe_allow_html=True,
)
