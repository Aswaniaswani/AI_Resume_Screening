import re
from pathlib import Path

import pandas as pd
import streamlit as st
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="AI Resume Screening", page_icon="📄", layout="wide")

SKILLS = [
    "python", "java", "javascript", "react", "react.js", "django",
    "flask", "fastapi", "html", "css", "bootstrap", "sql", "mysql",
    "postgresql", "mongodb", "machine learning", "deep learning",
    "artificial intelligence", "data analysis", "pandas", "numpy",
    "scikit-learn", "tensorflow", "pytorch", "nlp", "power bi",
    "excel", "git", "github", "rest api", "aws", "azure", "docker",
    "c", "c++", "communication", "problem solving"
]

EDUCATION_TERMS = [
    "b.tech", "b.e", "bachelor of technology", "bachelor of engineering",
    "bca", "b.sc", "bachelor of science", "mca", "m.sc",
    "master of science", "mba", "m.tech", "diploma", "12th", "10th"
]

EXPERIENCE_TERMS = [
    "intern", "internship", "year", "years", "experience",
    "developer", "engineer", "project", "worked", "employment"
]


def extract_text(uploaded_file):
    """Read text from an uploaded PDF or TXT file."""
    filename = uploaded_file.name.lower()
    if filename.endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        pages = []
        for page in reader.pages:
            pages.append(page.extract_text() or "")
        return "\n".join(pages)
    return uploaded_file.getvalue().decode("utf-8", errors="ignore")


def extract_skills(text):
    """Find known skills mentioned in the resume text."""
    normalized = text.lower()
    found = []
    for skill in SKILLS:
        pattern = r"(?<![a-z0-9])" + re.escape(skill) + r"(?![a-z0-9])"
        if re.search(pattern, normalized):
            found.append(skill.title() if skill not in {"react.js", "rest api"} else skill.upper())
    return sorted(set(found))


def extract_education(text):
    """Find education keywords as a simple rule-based estimate."""
    normalized = text.lower()
    found = [term.upper() if term in {"bca", "mca", "mba"} else term.title()
             for term in EDUCATION_TERMS if term in normalized]
    return sorted(set(found))


def extract_experience(text):
    """Return a short excerpt around experience-related words."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    matches = []
    for line in lines:
        if any(term in line.lower() for term in EXPERIENCE_TERMS):
            matches.append(line)
    return " | ".join(matches[:3]) if matches else "Not clearly identified"


def candidate_name(filename, text):
    """Use the first non-empty line as a simple name estimate, otherwise filename."""
    for line in text.splitlines():
        clean = line.strip()
        if clean and len(clean) <= 60 and not clean.lower().startswith(("email", "phone", "mobile")):
            return clean
    return Path(filename).stem.replace("_", " ").title()


def score_resumes(job_description, resume_texts):
    """Calculate cosine similarity between the job description and each resume."""
    documents = [job_description] + resume_texts
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(documents)
    scores = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
    return scores


st.title("📄 AI Resume Screening & Ranking System")
st.caption("Upload resumes, compare them with a job description, and review candidate matches.")

# with st.sidebar:
#     st.header("About this project")
#     st.write("This internship project uses text extraction, keyword-based information extraction, TF-IDF and cosine similarity.")
#     st.info("The score is a text-similarity estimate, not a hiring decision. Always review resumes manually.")

st.subheader("1. Enter the job description")
job_description = st.text_area(
    "Job description",
    height=170,
    placeholder="Example: We are looking for a Python Developer with knowledge of Python, Django, SQL, REST API and problem-solving skills."
)

st.subheader("2. Upload candidate resumes")
uploaded_files = st.file_uploader(
    "Choose PDF or TXT resume files",
    type=["pdf", "txt"],
    accept_multiple_files=True
)

if st.button("Screen Resumes", type="primary", use_container_width=True):
    if not job_description.strip():
        st.error("Please enter a job description.")
    elif not uploaded_files:
        st.error("Please upload at least one PDF or TXT resume.")
    else:
        candidates = []
        errors = []

        for file in uploaded_files:
            try:
                text = extract_text(file)
                if not text.strip():
                    errors.append(f"{file.name}: No readable text found.")
                    continue
                candidates.append({
                    "filename": file.name,
                    "name": candidate_name(file.name, text),
                    "text": text,
                    "skills": extract_skills(text),
                    "education": extract_education(text),
                    "experience": extract_experience(text)
                })
            except Exception as exc:
                errors.append(f"{file.name}: {exc}")

        if errors:
            for error in errors:
                st.warning(error)

        if candidates:
            scores = score_resumes(job_description, [item["text"] for item in candidates])
            for candidate, score in zip(candidates, scores):
                candidate["score"] = round(float(score) * 100, 2)
                candidate["skills_text"] = ", ".join(candidate["skills"]) or "Not identified"

            ranked = sorted(candidates, key=lambda item: item["score"], reverse=True)
            st.session_state["ranked_candidates"] = ranked
            st.session_state["job_description"] = job_description

if "ranked_candidates" in st.session_state:
    ranked = st.session_state["ranked_candidates"]
    st.divider()
    st.subheader("3. Candidate ranking")
    table_data = []
    for rank, item in enumerate(ranked, start=1):
        table_data.append({
            "Rank": rank,
            "Candidate": item["name"],
            "Match Score (%)": item["score"],
            "Skills Identified": item["skills_text"]
        })
    st.dataframe(pd.DataFrame(table_data), use_container_width=True, hide_index=True)

    csv_data = pd.DataFrame(table_data).to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download ranking report (CSV)",
        data=csv_data,
        file_name="candidate_ranking_report.csv",
        mime="text/csv"
    )

    st.subheader("4. Candidate summary reports")
    for rank, item in enumerate(ranked, start=1):
        with st.expander(f"Rank {rank}: {item['name']} — {item['score']}% match"):
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Text similarity score", f"{item['score']}%")
                st.write("**Skills identified**")
                st.write(", ".join(item["skills"]) if item["skills"] else "No listed skills identified")
            with col2:
                st.write("**Education keywords identified**")
                st.write(", ".join(item["education"]) if item["education"] else "Not identified")
                st.write("**Experience-related text**")
                st.write(item["experience"])
            st.caption(f"Source file: {item['filename']}")
            report = (
                f"Candidate: {item['name']}\n"
                f"Source file: {item['filename']}\n"
                f"Text similarity score: {item['score']}%\n"
                f"Skills: {item['skills_text']}\n"
                f"Education: {', '.join(item['education']) or 'Not identified'}\n"
                f"Experience text: {item['experience']}\n"
            )
            st.download_button(
                "Download this candidate report",
                data=report,
                file_name=f"candidate_{rank}_report.txt",
                mime="text/plain",
                key=f"report_{rank}"
            )

st.divider()
st.caption("Educational prototype for the WeIntern Week 2 Resume Screening AI assignment. Similarity scores may be affected by resume formatting and wording.")
