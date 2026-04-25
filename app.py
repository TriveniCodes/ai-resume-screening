import streamlit as st
import PyPDF2
import docx
import re
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------
# PAGE CONFIG
# -----------------------
st.set_page_config(page_title="AI Resume Screening", layout="wide")

# -----------------------
# 🎨 PREMIUM CSS
# -----------------------
st.markdown("""
<style>

body {
    background-color: #f5f6fa;
}

/* CENTER CONTENT */
.block-container {
    max-width: 1100px;
    margin: auto;
}

/* NAVBAR */
.navbar {
    background: linear-gradient(90deg, #1f1c2c, #928dab);
    padding: 15px 30px;
    border-radius: 12px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    color: white;
    margin-bottom: 20px;
}

/* HERO */
.hero {
    background: linear-gradient(120deg, #1f1c2c, #928dab);
    padding: 60px;
    border-radius: 20px;
    color: white;
    text-align: center;
    margin-bottom: 30px;
}

/* GLASS CARDS */
.card {
    background: rgba(255, 255, 255, 0.6);
    backdrop-filter: blur(10px);
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    box-shadow: 0px 8px 20px rgba(0,0,0,0.1);
    transition: 0.3s;
}
.card:hover {
    transform: translateY(-8px);
}

/* BUTTON */
.stButton>button {
    background: linear-gradient(90deg, #667eea, #764ba2);
    color: white;
    border-radius: 8px;
    height: 45px;
}

/* SIDEBAR */
[data-testid="stSidebar"] {
    background: #1e1e2f;
}
[data-testid="stSidebar"] * {
    color: white !important;
}

</style>
""", unsafe_allow_html=True)

# -----------------------
# NAVBAR
# -----------------------
st.markdown("""
<div class="navbar">
    <h2>AI Resume Screening</h2>
    <div>
        <span style="margin-right:20px;">Home</span>
        <span style="margin-right:20px;">Services</span>
        <span style="margin-right:20px;">Analyze</span>
        <span>About</span>
    </div>
</div>
""", unsafe_allow_html=True)

# -----------------------
# SIDEBAR
# -----------------------
page = st.sidebar.radio("Navigation", ["Home", "Analyze Resume", "About"])

# -----------------------
# CLEAN TEXT
# -----------------------
def clean_text(text):
    return re.sub(r'[^a-zA-Z0-9\s]', '', text.lower())

# -----------------------
# HOME PAGE
# -----------------------
if page == "Home":

    st.markdown("""
    <div class="hero">
        <h1>Smart AI Resume Screening</h1>
        <p>Transform Hiring with Artificial Intelligence 🚀</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## 🚀 Our Services")

    col1, col2, col3 = st.columns(3, gap="large")

    with col1:
        st.markdown("""
        <div class='card'>
            <h3>📄 Resume Parsing</h3>
            <p>Extract resume data instantly</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class='card'>
            <h3>📊 Smart Matching</h3>
            <p>AI based job matching</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class='card'>
            <h3>📈 Analytics</h3>
            <p>Visual insights dashboard</p>
        </div>
        """, unsafe_allow_html=True)

# -----------------------
# ANALYZE PAGE
# -----------------------
elif page == "Analyze Resume":

    st.title("📤 Resume Analyzer")

    file = st.file_uploader("Upload Resume", type=["pdf","docx"])
    jd = st.text_area("Enter Job Description")

    text = ""

    # Extract Resume Text
    if file:
        if file.type == "application/pdf":
            reader = PyPDF2.PdfReader(file)
            for p in reader.pages:
                if p.extract_text():
                    text += p.extract_text()
        else:
            doc = docx.Document(file)
            for para in doc.paragraphs:
                text += para.text

        st.text_area("Preview", text[:500])

    if st.button("Analyze"):

        if not file or jd == "":
            st.warning("Upload file & enter JD")

        else:
            resume = clean_text(text)
            jd_clean = clean_text(jd)

            # TF-IDF Similarity
            vec = TfidfVectorizer(stop_words="english")
            v = vec.fit_transform([resume, jd_clean])

            score = cosine_similarity(v[0:1], v[1:2])[0][0]*100

            # Skills
            skills = [
                "python","java","sql","machine learning","html","css",
                "aws","data analysis","pandas","numpy","deep learning"
            ]

            matched = [s for s in skills if s in resume and s in jd_clean]
            missing = [s for s in skills if s in jd_clean and s not in resume]

            score += len(matched)*3
            score = min(score,100)

            # RESULT
            st.subheader("📊 Result")

            c1, c2, c3 = st.columns(3)
            c1.metric("Score", f"{round(score,2)}%")
            c2.metric("Matched", len(matched))
            c3.metric("Missing", len(missing))

            st.progress(int(score))

            if score >= 50:
                st.success("✅ Recommended")
            else:
                st.error("❌ Not Recommended")

            # SKILL GAP
            st.subheader("🧠 Skill Gap Analysis")

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("### ✅ Matched Skills")
                st.success(", ".join(matched) if matched else "None")

            with col2:
                st.markdown("### ❌ Missing Skills")
                st.error(", ".join(missing) if missing else "None")

            if missing:
                st.markdown("### 💡 Suggestions")
                for skill in missing:
                    st.write(f"👉 Learn **{skill}**")

            # DATA
            df = pd.DataFrame({
                "Skill": matched + missing,
                "Status": ["Matched"]*len(matched) + ["Missing"]*len(missing)
            })

            # SMALL CHARTS
            st.subheader("📊 Analytics")

            col1, col2 = st.columns(2)

            with col1:
                fig, ax = plt.subplots(figsize=(4,3))
                df["Status"].value_counts().plot(kind="bar", ax=ax)
                ax.set_title("Bar Chart")
                st.pyplot(fig)

            with col2:
                fig2, ax2 = plt.subplots(figsize=(4,3))
                df["Status"].value_counts().plot(kind="pie", autopct='%1.1f%%', ax=ax2)
                ax2.set_ylabel("")
                st.pyplot(fig2)

# -----------------------
# ABOUT
# -----------------------
elif page == "About":

    st.title("About")

    st.write("""
    AI Resume Screening System
    
    🔹 Built using Streamlit  
    🔹 Uses Machine Learning (TF-IDF)  
    🔹 Helps automate hiring  
    """)

# -----------------------
# FOOTER
# -----------------------
st.markdown("---")
st.caption("Developed by Triveni")