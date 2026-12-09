
# 🧭 IT Career Recommender for India

An ML-powered career recommendation and skill-gap analysis system built for the Indian IT job market.

**🚀 Live Demo:** [Try the IT Career Recommender](https://job-recommendation-and-skill-gap-analysis-j3jxywdgclwqj2r9yx9v.streamlit.app/)

**GitHub Repository:** [Job Recommendation and Skill Gap Analysis](https://github.com/goelkushaan-ux/Job-Recommendation-and-Skill-Gap-Analysis)

## 📌 Overview

Choosing the right IT career path can be challenging, especially when job-market requirements keep changing.

This project analyses a user's skills and recommends suitable IT career families based on patterns learned from real Indian IT job listings.

It also identifies missing skills, suggests a learning order, and displays similar job postings to help users understand industry requirements.

Users can provide their skills through:
- PDF resume upload
- Manually pasted resume text
- Manual skill selection

## ✨ Features

- **Resume PDF Upload:** Upload a text-based PDF resume and automatically extract its text using PyPDF.
- **Resume Text Input:** Paste resume content or describe your technical skills manually.
- **Skill Selection:** Select additional skills from the available skill list.
- **Automatic Skill Extraction:** Extract relevant IT skills using a predefined skill vocabulary.
- **Career Recommendations:** Predict the top 3 matching IT career families.
- **Skill Gap Analysis:** Identify skills that are frequently required in similar job listings but are missing from the user's profile.
- **Learning Roadmap:** Suggest a learning order based on skill prerequisites and market demand.
- **Similar Job Listings:** Display real job postings that closely match the user's skills and recommended career family.

> **Note:** Scanned/image-only PDFs are not supported yet because OCR is not implemented. Use a text-based PDF or paste the resume text instead.

## 🧠 Machine Learning Approach

The deployed application uses a skills-based career-family classification model.

### Career Classification

- **Feature Engineering:** Binary skill features extracted from job listings.
- **Model:** Logistic Regression.
- **Input:** User skills extracted from resume text or selected manually.
- **Output:** Top 3 predicted IT career families.
- **Evaluation:** Company-wise train-test split to reduce company-level data leakage.

The model estimates how well a user's skills match patterns associated with different career families in the training data.

### Skill Gap Recommendation

The skill-gap module uses a personalised nearest-neighbour approach.

1. Finds job listings similar to the user's current skill profile.
2. Analyses the skills required by those listings.
3. Identifies frequently requested skills missing from the user's profile.
4. Suggests a learning order using prerequisite relationships and market demand.

## 📊 Model Evaluation

The career classification model was evaluated on a held-out test set using a company-wise 80/20 split.

Listings belonging to the same company were kept within the same split to reduce company-level leakage.

### Career Classification Results

| Metric | Model S (Skills Only) |
|---|---:|
| Top-1 Accuracy | **79.5%** |
| Top-3 Accuracy | **93.9%** |
| Macro-F1 Score | **71.1%** |

**Evaluation Dataset:**
- Total listings: 21,256
- Training listings: 17,799
- Test listings: 3,457
- Career families: 15

### Experimental Model Comparison

A second experimental model, Model D, uses both skills and job descriptions.

| Metric | Model S (Skills Only) | Model D (Skills + Description) |
|---|---:|---:|
| Top-1 Accuracy | 79.5% | 82.3% |
| Top-3 Accuracy | 93.9% | 96.0% |
| Macro-F1 | 71.1% | 74.9% |

Model D performs better in job-posting classification, but the deployed resume-based Streamlit application currently uses Model S because its primary input is a user's skills rather than a complete job description.

### Skill Gap Evaluation

The skill-gap recommender was evaluated by hiding 40% of the skills from held-out job listings and measuring how well the system recovered those hidden skills.

| Recommendation Method | Mean Recall of Hidden Skills | Hit Rate |
|---|---:|---:|
| Personalised Nearest Neighbours (Top 8) | **35.0%** | **60.7%** |
| Career-Family Skill Popularity | 23.8% | 46.4% |
| Global Skill Popularity | 11.0% | 25.9% |

The personalised nearest-neighbour approach outperformed both popularity-based baselines in this offline evaluation.

These results measure hidden-skill recovery, not a human-rated assessment of every recommended skill.

### Human Validation

A sample of 120 job listings was manually reviewed to validate the title-based career-family labelling rules.

- Human agreement: **85.0% (102 out of 120 listings)**.
- This validates the initial title-based labelling process, not the classifier's overall prediction accuracy.

## ⚙️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Classification | Logistic Regression |
| Recommendation | Nearest Neighbours |
| Web Application | Streamlit |
| PDF Processing | PyPDF |
| Data Visualisation | Streamlit Charts |
| Development | Jupyter Notebook, VS Code, Git, GitHub |

## 📁 Project Structure

```text
Job-Recommendation-and-Skill-Gap-Analysis/
│
├── app.py
├── recommender.py
├── career_utils.py
├── career_pipeline.py
├── export_app_data.py
├── adzuna_daily_collect.py
│
├── app_data.pkl
├── requirements.txt
│
├── 01_data_pipeline.ipynb
├── 02_models_and_evaluation.ipynb
│
└── README.md
```

## 🚀 Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/goelkushaan-ux/Job-Recommendation-and-Skill-Gap-Analysis.git

cd Job-Recommendation-and-Skill-Gap-Analysis
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows**
```bash
.venv\Scripts\activate
```

**Linux / macOS**
```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

The application will be available at:

```text
http://localhost:8501
```

## 📂 Data Sources

- Indian Job Market Dataset 2025
- [Adzuna API](https://developer.adzuna.com/) for additional job listings.
- [O*NET Database](https://www.onetcenter.org/database.html) for exploratory career-interest analysis.

The current deployed recommendation system is primarily based on technical skills and job-market patterns. O*NET interest information is not currently used to rank career recommendations.

Some raw datasets and intermediate files are not included in the repository. The Streamlit application uses the compact `app_data.pkl` data artifact.

To use the Adzuna collector, configure the following environment variables:

```text
ADZUNA_APP_ID
ADZUNA_APP_KEY
```

Never commit API keys or other credentials.

## ⚠️ Limitations

- Resume skill extraction depends on the predefined skill vocabulary. Unusual skill names or missing terms may not be detected.
- Scanned PDFs require OCR, which is not currently implemented.
- Career-family recommendations depend on the quality and distribution of the available job-market data.
- Classification performance varies across career families.
- Skill-gap recommendations reflect patterns in available job listings and may not capture every individual's learning needs.
- Match scores are model outputs, not calibrated probabilities of getting a job.
- The system does not currently rank careers using salary expectations, personal interests, location preferences, or years of experience.
- The dataset should not be considered a complete real-time representation of all IT vacancies in India.

## 🔮 Future Improvements

- OCR support for scanned resumes.
- Expand the skill vocabulary and improve skill extraction.
- Add more job-market data and regularly refresh listings.
- Improve career-family classification for weaker classes.
- Add explainability for career recommendations.
- Incorporate salary, experience, location, and candidate preferences.
- Evaluate skill-gap recommendations through human feedback.

## 👨‍💻 Author

**Kushaan Goel**

- GitHub: [goelkushaan-ux](https://github.com/goelkushaan-ux)

---

⭐ If you find this project useful, consider giving it a star!
