# AI Resume Screening and Ranking System

A beginner-friendly Streamlit application .

# Features
- Upload multiple PDF and TXT resumes
- Extract readable text from PDF and text files
- Identify skills using a keyword list
- Identify education keywords and experience-related text
- Enter a job description
- Calculate TF-IDF vectors and cosine similarity scores
- Rank candidates by similarity score
- Display candidate summary reports
- Download ranking results as CSV and individual candidate reports

# Technology
- Python 3
- Streamlit
- PyPDF2
- scikit-learn (TF-IDF and cosine similarity)
- Pandas
- Regular expressions

# Setup 
1. Install Python 3.9 .
2. Open the project folder in VS Code.
3. Open the terminal and optionally create a virtual environment.
4. Install dependencies:
  
   pip install -r requirements.txt  

5. Run the application:

   streamlit run app.py
   

6. Open the local address shown in the terminal (usually http://localhost:8501).

# How the scoring works
The app combines the job description and resume text into a TF-IDF feature matrix. TF-IDF gives higher importance to terms that are informative within the documents. Cosine similarity measures the angle-based similarity between the job description vector and each resume vector. The result is multiplied by 100 and displayed as a percentage.

The score is a text-similarity estimate. It is not a probability of being hired and should not be used as the only basis for employment decisions.

# Project files
- app.py : Streamlit user interface and screening logic
- requirements.txt : Required Python packages
- sample_job_description.txt : Sample job description
- sample_resumes : Sample candidate resumes
