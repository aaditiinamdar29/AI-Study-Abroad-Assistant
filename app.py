"""
AI Study Abroad Assistant
=========================
Run with:  streamlit run app.py
 
Required files in the same directory:
  - universities.xlsx
  - admission_predictor.pkl
  - .streamlit/secrets.toml  →  [general]  GEMINI_API_KEY = "GEMINI_API_KEY"

Database:
  - study_abroad.db is auto-created in the same directory on first run.
  - Tables: student_profiles, chat_history, recommendations
"""
 
import time
import sqlite3
import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pypdf import PdfReader
from google import genai
from datetime import datetime
 
st.set_page_config(
    page_title="AI Study Abroad Assistant",
    page_icon="🎓",
    layout="wide",
)

st.markdown(
    """
    <style>
    [data-testid="stAppDeployButton"] {display: none !important;}
    </style>
    """,
    unsafe_allow_html=True,
)
 
try:
    gemini_api_key = st.secrets["GEMINI_API_KEY"]
except (KeyError, FileNotFoundError):
    st.error(
        "⚠️ Gemini API key not found.  "
        "Add `GEMINI_API_KEY = 'GEMINI_API_KEY'` to `.streamlit/secrets.toml`."
    )
    st.stop()
 
client = genai.Client(api_key=gemini_api_key)


# ─────────────────────────────────────────────
#  DATABASE SETUP
# ─────────────────────────────────────────────

DB_PATH = "study_abroad.db"

def get_db():
    """Return a DB connection with row_factory set."""
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create tables if they don't exist."""
    conn = get_db()
    c = conn.cursor()

    # Student profiles
    c.execute("""
        CREATE TABLE IF NOT EXISTS student_profiles (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            name        TEXT    NOT NULL,
            cgpa        REAL,
            ielts       REAL,
            gre         INTEGER,
            research    INTEGER,
            work_exp    REAL,
            country     TEXT,
            budget      INTEGER,
            saved_at    TEXT    NOT NULL
        )
    """)

    # Chat history
    c.execute("""
        CREATE TABLE IF NOT EXISTS chat_history (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            profile_id  INTEGER,
            role        TEXT    NOT NULL,
            content     TEXT    NOT NULL,
            created_at  TEXT    NOT NULL,
            FOREIGN KEY (profile_id) REFERENCES student_profiles(id)
        )
    """)

    # Recommendations
    c.execute("""
        CREATE TABLE IF NOT EXISTS recommendations (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            profile_id  INTEGER,
            filters     TEXT    NOT NULL,
            results     TEXT    NOT NULL,
            saved_at    TEXT    NOT NULL,
            FOREIGN KEY (profile_id) REFERENCES student_profiles(id)
        )
    """)

    conn.commit()
    conn.close()


def save_profile(name, cgpa, ielts, gre, research, work_exp, country, budget) -> int:
    """Insert or update the profile for this session; return the row id."""
    conn = get_db()
    c = conn.cursor()
    c.execute("""
        INSERT INTO student_profiles
            (name, cgpa, ielts, gre, research, work_exp, country, budget, saved_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (name, cgpa, ielts, gre, research, work_exp, country, budget,
          datetime.now().isoformat()))
    conn.commit()
    row_id = c.lastrowid
    conn.close()
    return row_id


def load_profiles() -> list[dict]:
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM student_profiles ORDER BY saved_at DESC LIMIT 20"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def save_chat_message(profile_id: int | None, role: str, content: str):
    conn = get_db()
    conn.execute("""
        INSERT INTO chat_history (profile_id, role, content, created_at)
        VALUES (?, ?, ?, ?)
    """, (profile_id, role, content, datetime.now().isoformat()))
    conn.commit()
    conn.close()


def load_chat_history(profile_id: int | None) -> list[dict]:
    """Load chat messages for a given profile_id (or all if None)."""
    conn = get_db()
    if profile_id:
        rows = conn.execute(
            "SELECT role, content FROM chat_history WHERE profile_id = ? ORDER BY id",
            (profile_id,)
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT role, content FROM chat_history ORDER BY id"
        ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def save_recommendations(profile_id: int | None, filters: dict, results_df: pd.DataFrame):
    conn = get_db()
    conn.execute("""
        INSERT INTO recommendations (profile_id, filters, results, saved_at)
        VALUES (?, ?, ?, ?)
    """, (
        profile_id,
        json.dumps(filters),
        results_df.to_json(orient="records"),
        datetime.now().isoformat(),
    ))
    conn.commit()
    conn.close()


def load_past_recommendations(profile_id: int | None) -> list[dict]:
    conn = get_db()
    if profile_id:
        rows = conn.execute(
            "SELECT * FROM recommendations WHERE profile_id = ? ORDER BY saved_at DESC LIMIT 10",
            (profile_id,)
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM recommendations ORDER BY saved_at DESC LIMIT 10"
        ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# Initialise DB once per session
init_db()


# ─────────────────────────────────────────────
#  DATA & MODEL
# ─────────────────────────────────────────────

@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_excel("universities.xlsx")
    df.columns = df.columns.str.strip()
    return df
 
@st.cache_resource
def load_model():
    return joblib.load("admission_predictor.pkl")
 
try:
    raw_df = load_data()
except Exception as e:
    st.error(f"❌ Could not load universities.xlsx: {e}")
    st.stop()
 
try:
    model = load_model()
except Exception as e:
    st.error(f"❌ Could not load admission_predictor.pkl: {e}")
    st.stop()
 
TUITION_COL = "Tuition Fees(INR)"
LIVING_COL  = "Living Cost (INR)"
REQUIRED_COLS = [
    "University", "Country", "QS Ranking",
    "Min CGPA", "IELTS", TUITION_COL, LIVING_COL, "Acceptance Level",
]
 
missing = [c for c in REQUIRED_COLS if c not in raw_df.columns]
if missing:
    st.error(f"Missing columns in Excel: {missing}")
    st.stop()


# ─────────────────────────────────────────────
#  SESSION STATE
# ─────────────────────────────────────────────

defaults = {
    "chat_history":       [],
    "recommendations":    None,
    "admission_result":   None,
    "sop_result":         None,
    "resume_result":      None,
    "ats_score":          0,
    "profile_id":         None,   # DB row id of the saved profile
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val


# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────

def compute_profile_score(cgpa, ielts, research, work_exp):
    return min(100.0, cgpa * 5 + ielts * 5 + research * 2 + work_exp * 2)
 
def categorize_university(row, cgpa):
    min_cgpa = row["Min CGPA"]
    if cgpa >= min_cgpa + 1:
        return "🟢 Safe"
    elif cgpa >= min_cgpa:
        return "🟡 Target"
    else:
        return "🔴 Dream"
 
def build_filtered_df(cgpa, ielts, country, budget):
    df = raw_df.copy()
    df["Total Cost (INR)"] = df[TUITION_COL] + df[LIVING_COL]
    df["Category"] = df.apply(lambda r: categorize_university(r, cgpa), axis=1)
    if country != "All":
        df = df[df["Country"] == country]
    if ielts > 0:
        df = df[df["IELTS"] <= ielts]
    df = df[df["Total Cost (INR)"] <= budget]
    return df
 
def gemini_generate(prompt, retries=3):
    for attempt in range(retries):
        try:
            resp = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
            )
            return resp.text
        except Exception as e:
            if "503" in str(e) and attempt < retries - 1:
                time.sleep(5)
            else:
                raise e
    return None
 
def extract_pdf_text(uploaded_file, char_limit=10_000):
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        chunk = page.extract_text()
        if chunk:
            text += chunk
    return text[:char_limit]
 
def extract_ats_score(text):
    import re
    match = re.search(r"ATS\s+Score[^\d]*(\d{1,3})", text, re.IGNORECASE)
    if match:
        return min(int(match.group(1)), 100)
    return 0


# ─────────────────────────────────────────────
#  SIDEBAR — Student Profile
# ─────────────────────────────────────────────

st.sidebar.header("🎒 Student Profile")
 
name = st.sidebar.text_input("Your Name", placeholder="e.g. Rahul Sharma")
 
valid_input = True
 
cgpa_input = st.sidebar.text_input("CGPA (0 – 10)", placeholder="e.g. 8.5")
cgpa = 0.0
if cgpa_input:
    try:
        cgpa = float(cgpa_input)
        if not (0 <= cgpa <= 10):
            st.sidebar.warning("⚠️ CGPA must be between 0 and 10")
            valid_input = False
    except ValueError:
        st.sidebar.warning("⚠️ Enter a valid number for CGPA")
        valid_input = False
 
ielts_input = st.sidebar.text_input("IELTS Band (0 – 9)", placeholder="e.g. 7.0")
ielts = 0.0
if ielts_input:
    try:
        ielts = float(ielts_input)
        if not (0 <= ielts <= 9):
            st.sidebar.warning("⚠️ IELTS must be between 0 and 9")
            valid_input = False
    except ValueError:
        st.sidebar.warning("⚠️ Enter a valid number for IELTS")
        valid_input = False
 
gre_input = st.sidebar.text_input("GRE Score (0 – 340)", placeholder="e.g. 315")
gre = 0
if gre_input:
    try:
        gre = int(gre_input)
        if not (0 <= gre <= 340):
            st.sidebar.warning("⚠️ GRE must be between 0 and 340")
            valid_input = False
    except ValueError:
        st.sidebar.warning("⚠️ Enter a valid integer for GRE")
        valid_input = False
 
research_papers = st.sidebar.number_input(
    "Research Papers", min_value=0, max_value=20, value=0
)
work_experience = st.sidebar.number_input(
    "Work Experience (years)", min_value=0.0, max_value=20.0,
    value=0.0, step=0.5
)
country = st.sidebar.selectbox(
    "Preferred Country",
    ["All"] + sorted(raw_df["Country"].dropna().unique().tolist()),
)
budget = st.sidebar.number_input(
    "Maximum Total Budget (INR)", min_value=0,
    value=3_000_000, step=50_000,
)
 
profile_score = compute_profile_score(cgpa, ielts, research_papers, work_experience)
st.sidebar.markdown("---")
st.sidebar.subheader("🏆 Profile Strength")
st.sidebar.progress(int(profile_score))
st.sidebar.metric("Overall Score", f"{profile_score:.0f} / 100")
if profile_score >= 80:
    st.sidebar.success("🟢 Strong Profile")
elif profile_score >= 60:
    st.sidebar.warning("🟡 Competitive Profile")
elif profile_score > 0:
    st.sidebar.error("🔴 Needs Improvement")

# ── Save Profile button ──────────────────────
st.sidebar.markdown("---")
if st.sidebar.button("💾 Save Profile to DB"):
    if not name:
        st.sidebar.warning("Enter your name before saving.")
    elif not valid_input:
        st.sidebar.warning("Fix invalid inputs first.")
    else:
        pid = save_profile(name, cgpa, ielts, gre,
                           research_papers, work_experience, country, budget)
        st.session_state["profile_id"] = pid
        # Load any existing chat from DB for this profile
        st.session_state["chat_history"] = load_chat_history(pid)
        st.sidebar.success(f"✅ Profile saved! (ID {pid})")

# ── Load Previous Profile ────────────────────
st.sidebar.markdown("---")
st.sidebar.subheader("📂 Load Previous Profile")
past_profiles = load_profiles()
if past_profiles:
    profile_options = {
        f"{p['name']} — {p['saved_at'][:16]} (ID {p['id']})": p
        for p in past_profiles
    }
    selected_label = st.sidebar.selectbox(
        "Select a saved profile", ["— Select —"] + list(profile_options.keys())
    )
    if selected_label != "— Select —" and st.sidebar.button("📥 Load Selected Profile"):
        p = profile_options[selected_label]
        st.session_state["profile_id"] = p["id"]
        st.session_state["chat_history"] = load_chat_history(p["id"])
        st.sidebar.success(f"Loaded profile for {p['name']} (ID {p['id']})")
        st.rerun()
else:
    st.sidebar.caption("No saved profiles yet.")


# ─────────────────────────────────────────────
#  MAIN HEADER
# ─────────────────────────────────────────────

st.markdown(
    """
    <div style='text-align:center; padding:10px 0 20px 0'>
        <h1>🎓 AI Study Abroad Assistant</h1>
        <p style='font-size:1.1rem; color:gray'>
            University recommendations · Admission prediction · SOP & Resume analysis · AI chatbot
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)
 
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🏫 University Recommender",
    "📊 Admission Predictor",
    "📝 SOP Evaluator",
    "📄 Resume Analyzer",
    "🤖 AI Chatbot",
    "🗄️ Saved Data",
])


# ─────────────────────────────────────────────
#  TAB 1 — University Recommender
# ─────────────────────────────────────────────

with tab1:
    st.header("🏫 University Recommender")
 
    if not valid_input:
        st.warning("⚠️ Fix the invalid inputs in the sidebar first.")
    else:
        if st.button("🎯 Find Universities", key="btn_recommend"):
            filtered = build_filtered_df(cgpa, ielts, country, budget)
            st.session_state["recommendations"] = filtered

            # Auto-save to DB
            filters_meta = {
                "cgpa": cgpa, "ielts": ielts,
                "country": country, "budget": budget,
            }
            save_recommendations(
                st.session_state["profile_id"], filters_meta, filtered
            )
            st.toast("📦 Recommendations saved to database!", icon="✅")
 
        result = st.session_state["recommendations"]
 
        if result is not None:
            greeting = f"Hello {name}! " if name else ""
            st.success(f"{greeting}Found **{len(result)}** matching universities.")
 
            if result.empty:
                st.info("Try relaxing your budget, IELTS, or country filter.")
            else:
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Total Found",   len(result))
                m2.metric("Best QS Rank",  int(result["QS Ranking"].min()))
                m3.metric("Avg Total Cost",
                          f"₹{int(result['Total Cost (INR)'].mean()):,}")
                m4.metric("Safe Schools",
                          int((result["Category"] == "🟢 Safe").sum()))
 
                cat_counts = result["Category"].value_counts().reset_index()
                cat_counts.columns = ["Category", "Count"]
                fig_cat = px.pie(
                    cat_counts, names="Category", values="Count",
                    title="Safe / Target / Dream Breakdown",
                    color_discrete_map={
                        "🟢 Safe": "#2ecc71",
                        "🟡 Target": "#f1c40f",
                        "🔴 Dream": "#e74c3c",
                    },
                )
                col_chart, col_table = st.columns([1, 2])
                with col_chart:
                    st.plotly_chart(fig_cat, use_container_width=True)
 
                country_cost = (
                    result.groupby("Country")["Total Cost (INR)"]
                    .mean()
                    .reset_index()
                    .sort_values("Total Cost (INR)")
                )
                fig_cost = px.bar(
                    country_cost, x="Country", y="Total Cost (INR)",
                    title="Average Total Cost by Country",
                    text_auto=".2s",
                )
                st.plotly_chart(fig_cost, use_container_width=True)
 
                display_cols = [
                    "University", "Country", "QS Ranking", "Min CGPA",
                    "IELTS", TUITION_COL, LIVING_COL,
                    "Total Cost (INR)", "Category", "Acceptance Level",
                ]
                st.dataframe(
                    result[display_cols].sort_values("QS Ranking"),
                    use_container_width=True,
                    hide_index=True,
                )
 
                csv = result[display_cols].to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️ Download Results as CSV",
                    data=csv,
                    file_name="recommended_universities.csv",
                    mime="text/csv",
                )


# ─────────────────────────────────────────────
#  TAB 2 — Admission Predictor
# ─────────────────────────────────────────────

with tab2:
    st.header("📊 Admission Probability Predictor")
 
    if not valid_input:
        st.warning("⚠️ Fix the invalid inputs in the sidebar first.")
    elif not (cgpa or ielts or gre):
        st.info("Enter your CGPA, IELTS, and GRE in the sidebar, then click Predict.")
    else:
        if st.button("🔮 Predict Admission Probability", key="btn_predict"):
            features = np.array([[cgpa, ielts, gre, research_papers, work_experience]])
            probability = float(model.predict(features)[0])
            top50  = max(10, probability - 35)
            top100 = max(20, probability - 15)
            top300 = min(95, probability + 10)
            st.session_state["admission_result"] = {
                "probability": probability,
                "top50":  top50,
                "top100": top100,
                "top300": top300,
            }
 
        res = st.session_state["admission_result"]
        if res:
            probability = res["probability"]
 
            col_gauge, col_info = st.columns([1, 1])
 
            with col_gauge:
                gauge_fig = go.Figure(go.Indicator(
                    mode="gauge+number+delta",
                    value=probability,
                    title={"text": "🎯 Admission Probability (%)"},
                    delta={"reference": 60},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar":  {"color": "#3498db", "thickness": 0.3},
                        "steps": [
                            {"range": [0,  60], "color": "#fadbd8"},
                            {"range": [60, 80], "color": "#fdebd0"},
                            {"range": [80, 100],"color": "#d5f5e3"},
                        ],
                        "threshold": {
                            "line": {"color": "green", "width": 4},
                            "thickness": 0.75,
                            "value": 80,
                        },
                    },
                ))
                st.plotly_chart(gauge_fig, use_container_width=True)
 
            with col_info:
                st.subheader("Your Inputs")
                st.write(f"- **CGPA:** {cgpa}")
                st.write(f"- **IELTS:** {ielts}")
                st.write(f"- **GRE:** {gre}")
                st.write(f"- **Research Papers:** {research_papers}")
                st.write(f"- **Work Experience:** {work_experience} yrs")
                st.markdown("---")
                if probability >= 80:
                    st.success("🟢 High Chance of Admission")
                elif probability >= 60:
                    st.warning("🟡 Moderate Chance of Admission")
                else:
                    st.error("🔴 Competitive — consider strengthening your profile")
 
            tier_df = pd.DataFrame({
                "Tier": ["Top 50", "Top 100", "Top 300"],
                "Probability (%)": [res["top50"], res["top100"], res["top300"]],
            })
            tier_fig = px.bar(
                tier_df, x="Tier", y="Probability (%)",
                text="Probability (%)",
                title="🏆 Estimated Acceptance by University Tier",
                color="Tier",
                color_discrete_sequence=["#e74c3c", "#f39c12", "#2ecc71"],
            )
            tier_fig.update_traces(texttemplate="%{text:.0f}%", textposition="outside")
            tier_fig.update_layout(yaxis_range=[0, 105], showlegend=False)
            st.plotly_chart(tier_fig, use_container_width=True)
 
            categories = ["CGPA (×10)", "IELTS (×10)", "GRE (÷3.4)", "Research", "Work Exp"]
            values = [
                cgpa * 10,
                ielts * 10,
                gre / 3.4,
                research_papers * 5,
                work_experience * 5,
            ]
            radar_fig = go.Figure(go.Scatterpolar(
                r=values + [values[0]],
                theta=categories + [categories[0]],
                fill="toself",
                line_color="#3498db",
            ))
            radar_fig.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                title="Profile Radar Chart",
            )
            st.plotly_chart(radar_fig, use_container_width=True)


# ─────────────────────────────────────────────
#  TAB 3 — SOP Evaluator
# ─────────────────────────────────────────────

with tab3:
    st.header("📝 AI SOP Evaluator")
    st.write("Upload your Statement of Purpose and get detailed AI feedback.")
 
    uploaded_sop = st.file_uploader(
        "Upload SOP (PDF)", type=["pdf"], key="sop_upload"
    )
 
    if uploaded_sop and st.button("🔍 Evaluate SOP", key="btn_sop"):
        with st.spinner("Reading and analysing your SOP…"):
            try:
                sop_text = extract_pdf_text(uploaded_sop)
                st.caption(f"Extracted {len(sop_text):,} characters from PDF.")
 
                prompt = f"""
You are an expert Study Abroad Admission Consultant.
 
Analyze the following Statement of Purpose and provide a structured evaluation.
 
Return your response in this exact format:
 
## Scores
| Criterion                        | Score (/ 10) |
|----------------------------------|:------------:|
| Grammar & Language               |              |
| Structure & Flow                 |              |
| Clarity of Goals                 |              |
| Technical / Academic Depth       |              |
| Overall Admission Impact         |              |
 
## Strengths
(bullet points)
 
## Weaknesses
(bullet points)
 
## Specific Improvements
(numbered list)
 
## Final Verdict
(2–3 sentence summary with overall recommendation)
 
---
SOP TEXT:
{sop_text}
"""
                result = gemini_generate(prompt)
                if result:
                    st.session_state["sop_result"] = result
                else:
                    st.warning("Gemini did not return a response. Please try again.")
            except Exception as e:
                st.error(f"Error: {e}")
 
    if st.session_state["sop_result"]:
        st.success("✅ SOP Evaluation Complete")
        st.markdown(st.session_state["sop_result"])
        st.download_button(
            "⬇️ Download SOP Feedback",
            data=st.session_state["sop_result"],
            file_name="sop_feedback.md",
            mime="text/markdown",
        )


# ─────────────────────────────────────────────
#  TAB 4 — Resume Analyzer
# ─────────────────────────────────────────────

with tab4:
    st.header("📄 AI Resume Analyzer")
    st.write("Upload your resume and get ATS score, keyword gaps, and study-abroad readiness.")
 
    uploaded_resume = st.file_uploader(
        "Upload Resume (PDF)", type=["pdf"], key="resume_upload"
    )
 
    if uploaded_resume and st.button("🔍 Analyze Resume", key="btn_resume"):
        with st.spinner("Reading and analysing your resume…"):
            try:
                resume_text = extract_pdf_text(uploaded_resume, char_limit=12_000)
 
                prompt = f"""
You are an expert Resume Reviewer and ATS Specialist focusing on study-abroad applications.
 
Analyze the following resume and return your response in this exact format:
 
## ATS Score
ATS Score: XX/100
 
## Missing Skills
(bullet points)
 
## Keyword Optimization
(bullet points of suggested keywords to add)
 
## Strengths
(bullet points)
 
## Weaknesses
(bullet points)
 
## Improvement Suggestions
(numbered list)
 
## Study Abroad Readiness
(paragraph)
 
## Research Profile Assessment
(paragraph)
 
## Work Experience Assessment
(paragraph)
 
## Final Verdict
(2–3 sentence summary)
 
---
RESUME TEXT:
{resume_text}
"""
                result = gemini_generate(prompt)
                if result:
                    st.session_state["resume_result"] = result
                    st.session_state["ats_score"]     = extract_ats_score(result)
                else:
                    st.warning("Gemini did not return a response. Please try again.")
            except Exception as e:
                st.error(f"Error: {e}")
 
    if st.session_state["resume_result"]:
        st.success("✅ Resume Analysis Complete")
 
        ats = st.session_state["ats_score"]
        ats_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=ats,
            title={"text": "ATS Score"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#2ecc71" if ats >= 70 else "#e67e22" if ats >= 50 else "#e74c3c"},
                "steps": [
                    {"range": [0,  50], "color": "#fadbd8"},
                    {"range": [50, 70], "color": "#fdebd0"},
                    {"range": [70, 100],"color": "#d5f5e3"},
                ],
            },
        ))
        st.plotly_chart(ats_gauge, use_container_width=True)
 
        st.markdown(st.session_state["resume_result"])
        st.download_button(
            "⬇️ Download Resume Feedback",
            data=st.session_state["resume_result"],
            file_name="resume_feedback.md",
            mime="text/markdown",
        )


# ─────────────────────────────────────────────
#  TAB 5 — AI Chatbot
# ─────────────────────────────────────────────

with tab5:
    st.header("🤖 AI Study Abroad Chatbot")
    st.write("Ask anything about universities, visas, scholarships, SOPs, and more.")

    pid = st.session_state["profile_id"]
    if pid:
        st.caption(f"💾 Chat linked to Profile ID {pid} — messages auto-saved.")
    else:
        st.caption("ℹ️ Save your profile in the sidebar to persist chat history.")
 
    for msg in st.session_state["chat_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
 
    user_input = st.chat_input("Ask your question…")
 
    if user_input:
        st.session_state["chat_history"].append(
            {"role": "user", "content": user_input}
        )
        save_chat_message(pid, "user", user_input)

        with st.chat_message("user"):
            st.markdown(user_input)
 
        profile_ctx = (
            f"Student profile — CGPA: {cgpa}, IELTS: {ielts}, GRE: {gre}, "
            f"Research papers: {research_papers}, Work experience: {work_experience} yrs, "
            f"Preferred country: {country}, Budget: ₹{budget:,}"
        )
        system_prompt = (
            "You are an expert Study Abroad Consultant helping Indian students. "
            "Give clear, concise, actionable advice. "
            f"Context about the student: {profile_ctx}"
        )
        full_prompt = f"{system_prompt}\n\nStudent question: {user_input}"
 
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                try:
                    reply = gemini_generate(full_prompt)
                    if reply:
                        st.markdown(reply)
                        st.session_state["chat_history"].append(
                            {"role": "assistant", "content": reply}
                        )
                        save_chat_message(pid, "assistant", reply)
                    else:
                        st.warning("No response from Gemini. Please try again.")
                except Exception as e:
                    st.error(f"Error: {e}")
 
    if st.session_state["chat_history"] and st.button("🗑️ Clear Chat", key="clear_chat"):
        st.session_state["chat_history"] = []
        st.rerun()


# ─────────────────────────────────────────────
#  TAB 6 — Saved Data Viewer
# ─────────────────────────────────────────────

with tab6:
    st.header("🗄️ Saved Data")

    subtab_profiles, subtab_recs, subtab_chat = st.tabs([
        "👤 Profiles", "🏫 Recommendations", "💬 Chat History"
    ])

    with subtab_profiles:
        st.subheader("Saved Student Profiles")
        profiles = load_profiles()
        if profiles:
            st.dataframe(pd.DataFrame(profiles), use_container_width=True, hide_index=True)
        else:
            st.info("No profiles saved yet.")

    with subtab_recs:
        st.subheader("Past University Recommendations")
        recs = load_past_recommendations(None)
        if recs:
            for rec in recs:
                filters = json.loads(rec["filters"])
                df_rec  = pd.read_json(rec["results"], orient="records")
                with st.expander(
                    f"📅 {rec['saved_at'][:16]}  |  "
                    f"Profile ID {rec['profile_id']}  |  "
                    f"Country: {filters.get('country','—')}  |  "
                    f"Budget: ₹{filters.get('budget', 0):,}  |  "
                    f"{len(df_rec)} universities"
                ):
                    st.dataframe(df_rec, use_container_width=True, hide_index=True)
        else:
            st.info("No recommendations saved yet.")

    with subtab_chat:
        st.subheader("Saved Chat Messages")
        all_chats = load_chat_history(None)
        if all_chats:
            for msg in all_chats:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])
        else:
            st.info("No chat history saved yet.")


# ─────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────

st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:gray; font-size:0.85rem'>"
    "AI Study Abroad Assistant · Powered by Google Gemini & Streamlit · SQLite DB"
    "</div>",
    unsafe_allow_html=True,
)