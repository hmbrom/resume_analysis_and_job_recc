import os
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import streamlit as st

from LoadResume import LoadResume
from JobRecommendation import JobRecommendation


st.set_page_config(
    page_title="Job Recommendation System",
    layout="centered"
)


@st.cache_resource
def get_recommender():
    return JobRecommendation()


def find_job_dataset():
    """Find the bundled/local job workbook, preferring the enriched version."""
    script_dir = Path(__file__).resolve().parent
    configured_path = os.getenv("JOB_DATA_PATH")

    candidates = []
    if configured_path:
        configured = Path(configured_path).expanduser()
        candidates.extend([configured, script_dir / configured])

    # jobs2 contains populated skills_required and experience_required fields.
    names = [
        "amazon_jobs_completed.xlsx"
        # "jobs2.xlsx",
        # "jobs2(1).xlsx",
        # "jobs.xlsx",
        # "jobs(1).xlsx",
    ]
    for name in names:
        candidates.extend([script_dir / name, Path.cwd() / name])

    seen = set()
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        "Could not find the job dataset. Put jobs.xlsx or jobs2.xlsx "
        "in the same folder as app2.py, or set JOB_DATA_PATH."
    )


def is_missing(value):
    try:
        if pd.api.types.is_scalar(value):
            return bool(pd.isna(value))
        return value is None
    except (TypeError, ValueError):
        return value is None


def display_value(value):
    if is_missing(value):
        return "Not specified"
    return str(value).strip() or "Not specified"


def get_application_url(row):
    for column in ("job_url", "apply_url", "application_url", "link"):
        if column not in row.index:
            continue
        value = row[column]
        if is_missing(value):
            continue
        url = str(value).strip()
        parsed = urlparse(url)
        if parsed.scheme in {"http", "https"} and parsed.netloc:
            return url
    return None


st.title("Job Recommendation System")
st.write("Upload your resume to find jobs that best match your skills and experience.")

resume_file = st.file_uploader(
    "Upload Resume",
    type=["pdf"]
)

number_of_jobs = st.slider(
    "Number of job recommendations",
    min_value=1,
    max_value=20,
    value=5
)

if st.button("Recommend Jobs", type="primary"):
    if resume_file is None:
        st.error("Please upload a resume.")
        st.stop()

    temporary_resume_path = None

    try:
        # Save the uploaded PDF temporarily for the existing LoadResume class.
        with tempfile.NamedTemporaryFile(
            mode="wb",
            suffix=".pdf",
            delete=False
        ) as temporary_file:
            temporary_file.write(resume_file.getvalue())
            temporary_resume_path = temporary_file.name

        resume_loader = LoadResume()
        resume_text = resume_loader.load_resume(temporary_resume_path)

        if not resume_text or not resume_text.strip():
            st.error("No readable text was found in this PDF. Please upload a text-based resume PDF.")
            st.stop()

        dataset_path = find_job_dataset()
        recommender = get_recommender()
        jobs = recommender.load_job_data(str(dataset_path))

        with st.spinner("Analysing your resume and ranking jobs..."):
            recommendations = recommender.recommend_jobs(
                jobs,
                resume_text,
                number_of_jobs
            )

        st.subheader("Recommended Jobs")
        st.caption(f"Dataset: {dataset_path.name} · Showing {len(recommendations)} recommendations")

        if recommendations.empty:
            st.info("No job recommendations were generated.")
        else:
            for index, row in recommendations.iterrows():
                title = display_value(row.get("title"))
                company = display_value(row.get("company"))
                location = display_value(row.get("location"))
                score = float(row.get("final_score", 0.0))
                score = score if pd.notna(score) else 0.0
                application_url = get_application_url(row)

                st.markdown(f"### {index + 1}. {title}")
                st.write(f"**Company:** {company}")
                st.write(f"**Location:** {location}")
                st.write(f"**Match score:** {score:.2%}")

                if application_url:
                    st.link_button("Apply for this job", application_url)
                else:
                    st.warning("No valid application link is available for this job.")

                with st.expander("View job details"):
                    hidden_columns = {
                        "final_score",
                        "skill_score",
                        "semantic_score",
                        "exp_score",
                    }
                    for column, value in row.items():
                        if column in hidden_columns:
                            continue
                        if column in {"job_url", "apply_url", "application_url", "link"}:
                            if application_url:
                                st.markdown(f"**{column}:** {application_url}")
                            continue
                        st.write(f"**{column.replace('_', ' ').title()}:** {display_value(value)}")

                st.markdown("---")

    except FileNotFoundError as error:
        st.error(str(error))
    except Exception as error:
        st.error(f"Could not generate recommendations: {error}")
    finally:
        if temporary_resume_path and os.path.exists(temporary_resume_path):
            os.remove(temporary_resume_path)
