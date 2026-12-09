
"""
IT Career Recommender for India - Streamlit prototype.

Run locally:   pip install -r requirements.txt   then   streamlit run app.py
Needs in the same folder: app.py, recommender.py, career_utils.py, career_pipeline.py, app_data.pkl
"""

import io
import pickle
from pathlib import Path

import pandas as pd
import streamlit as st
from pypdf import PdfReader

from recommender import CareerRecommender


st.set_page_config(
    page_title="IT Career Recommender (India)",
    page_icon="🧭",
    layout="wide"
)


@st.cache_resource(show_spinner="Loading job-market data and fitting the model...")
def load():
    d = pickle.load(open(Path(__file__).with_name("app_data.pkl"), "rb"))

    meta = {
        "built_on": d.get("built_on", "unknown"),
        "n_live": d.get("n_live", 0),
        "n_market": d.get("n_market", len(d["market"]))
    }

    return CareerRecommender(
        d["core"],
        d["market"],
        d["vocab"]
    ), d["skill_freq"], meta


rec, skill_options, meta = load()


st.title("🧭 IT Career Recommender for India")

st.caption(
    "Tell us your skills - we suggest IT career families, the skills you are missing for each, "
    "and an order to learn them in."
)

st.caption(
    f"📅 Data last updated: {meta['built_on']} · {meta['n_market']:,} IT job postings "
    f"({meta['n_live']:,} recent postings from Adzuna, rest from a 2025 snapshot)"
)


left, right = st.columns([3, 2])

with left:

    # PDF Resume Upload
    uploaded_pdf = st.file_uploader(
        "Upload your Resume (PDF)",
        type=["pdf"],
        help="Upload a text-based PDF resume."
    )

    pdf_text = ""

    if uploaded_pdf is not None:
        try:
            reader = PdfReader(io.BytesIO(uploaded_pdf.getvalue()))

            if reader.is_encrypted:
                raise ValueError(
                    "PDF is password protected. Please upload an unlocked PDF."
                )

            pdf_text = "\n".join(
                page.extract_text() or ""
                for page in reader.pages
            )

            if pdf_text.strip():
                st.success("Resume uploaded and text extracted!")
                st.caption(f"Pages detected: {len(reader.pages)}")

            else:
                st.warning(
                    "No readable text found. This may be a scanned PDF. "
                    "Please paste your resume text below."
                )

        except Exception as e:
            st.error(f"Unable to read PDF: {e}")

    # Manual Resume Text Input
    text = st.text_area(
        "Or paste your resume text",
        height=170,
        placeholder="Paste your resume here..."
    )

    # Manual Skill Selection
    picked = st.multiselect(
        "...or pick skills from the list",
        options=skill_options
    )

    go = st.button(
        "Recommend careers",
        type="primary"
    )


with right:

    st.info(
        "**How to read the results**\n\n"
        "- *Match* is the model's probability that jobs with your skills belong to that family.\n"
        "- *Lift* compares it with how common the family is: x10 means it fits you ten times more than a random listing.\n"
        "- *Skills to learn* come from the 200 real listings most similar to your profile."
    )


# Career Recommendation
if go:

    # Combine PDF text and manually pasted text
    combined_text = pdf_text + "\n" + text

    # Extract skills and combine with manually selected skills
    skills = list(dict.fromkeys(
        rec.skills_from_text(combined_text) + picked
    ))

    known = rec.known(skills)

    st.subheader("Skills we recognised")

    if not known:
        st.warning(
            "No known skills found. Add a few skills "
            "(e.g. python, sql, java) and try again."
        )
        st.stop()

    st.write(", ".join(f"`{s}`" for s in known))

    if len(known) < 3:
        st.warning(
            "Fewer than 3 skills recognised - the suggestions will be rough. "
            "Add more skills for better results."
        )

    results = rec.recommend(
        skills,
        top_k=3,
        min_prob=0.10
    )

    if not results:
        st.warning(
            "No family reached 10% match. Try adding more skills."
        )
        st.stop()

    # Display Recommendations
    for n, r in enumerate(results, 1):

        st.divider()

        st.subheader(f"#{n}  {r['family']}")

        a, b = st.columns(2)

        a.metric(
            "Match",
            f"{r['prob'] * 100:.0f}%"
        )

        b.metric(
            "Lift vs. a random listing",
            f"x{r['lift']:.1f}"
        )

        st.progress(min(1.0, r["prob"]))

        c1, c2 = st.columns(2)

        with c1:

            st.markdown(
                "**Skills to learn next** (% of similar listings that ask for it)"
            )

            if r["gap"]:

                gap = pd.DataFrame(
                    r["gap"],
                    columns=["skill", "% of similar listings"]
                ).set_index("skill")

                st.bar_chart(gap)

            else:

                st.write(
                    "You already cover the common skills of similar listings."
                )

        with c2:

            if "roadmap" in r:

                st.markdown(
                    "**Suggested learning order** (prerequisites first)"
                )

                st.markdown(
                    "\n".join(
                        f"{i}. {s}"
                        for i, s in enumerate(r["roadmap"], 1)
                    )
                )

        with st.expander(
            f"Real {r['family']} listings closest to your skills"
        ):

            st.dataframe(
                rec.similar_jobs(skills, r["family"]),
                hide_index=True
            )
