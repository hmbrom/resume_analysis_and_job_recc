import ast
import json
import re

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from ResumeText import ResumeText as rt


class JobRecommendation:

    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def load_job_data(self, path):
        self.df = pd.read_excel(path)
        return self.df

    @staticmethod
    def _is_missing(value):
        """Return True for scalar missing values without failing on lists."""
        if value is None:
            return True
        try:
            missing = pd.isna(value)
            return bool(missing) if isinstance(missing, (bool, np.bool_)) else False
        except (TypeError, ValueError):
            return False

    @classmethod
    def _parse_skills(cls, skills):
        """Accept JSON lists, Python-list strings, comma-separated text, or NaN."""
        if cls._is_missing(skills):
            return []

        if isinstance(skills, (list, tuple, set)):
            values = list(skills)
        elif isinstance(skills, str):
            raw = skills.strip()
            if not raw or raw.lower() in {"nan", "none", "null", "[]"}:
                return []

            parsed = None
            for parser in (json.loads, ast.literal_eval):
                try:
                    parsed = parser(raw)
                    break
                except (ValueError, SyntaxError, json.JSONDecodeError):
                    continue

            if isinstance(parsed, (list, tuple, set)):
                values = list(parsed)
            elif isinstance(parsed, str):
                values = [parsed]
            elif parsed is not None:
                values = [str(parsed)]
            else:
                values = re.split(r"[,;|]", raw)
        else:
            return []

        return [
            str(skill).strip()
            for skill in values
            if not cls._is_missing(skill) and str(skill).strip()
        ]

    @staticmethod
    def _parse_experience(value):
        """Convert numeric or text experience requirements to years."""
        if value is None:
            return None

        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass

        if isinstance(value, (int, float, np.integer, np.floating)):
            number = float(value)
            return number if np.isfinite(number) and number >= 0 else None

        numbers = re.findall(r"\d+(?:\.\d+)?", str(value))
        if not numbers:
            return None

        # For a range such as "1.5 to 2 years", use the upper requirement.
        return max(float(number) for number in numbers)

    def calculate_exp_score(self, resume_exp, required_exp):
        resume_years = self._parse_experience(resume_exp)
        required_years = self._parse_experience(required_exp)

        if required_years is None:
            return 0.0
        if required_years == 0:
            return 1.0
        if resume_years is None:
            return 0.0

        return max(0.0, min(resume_years / required_years, 1.0))

    def calculate_skill_score(self, resume_skills, job_skills):
        resume_skill_set = {
            skill.casefold()
            for skill in self._parse_skills(resume_skills)
        }
        job_skill_set = {
            skill.casefold()
            for skill in self._parse_skills(job_skills)
        }

        if not job_skill_set:
            return 0.0

        matched = resume_skill_set & job_skill_set
        return len(matched) / len(job_skill_set)

    def calculate_semantic_score(self, resume_text, job_texts):
        if not job_texts:
            return np.array([], dtype=float)

        resume_embedding = self.model.encode(
            resume_text,
            normalize_embeddings=True
        )
        job_embeddings = self.model.encode(
            job_texts,
            normalize_embeddings=True
        )

        resume_embedding = np.asarray(resume_embedding, dtype=float).reshape(-1)
        job_embeddings = np.asarray(job_embeddings, dtype=float)

        if job_embeddings.ndim == 1:
            job_embeddings = job_embeddings.reshape(1, -1)

        return job_embeddings @ resume_embedding

    def calculate_final_score(
        self,
        skill_score,
        semantic_score,
        exp_score=0
    ):
        return (
            0.1 * skill_score
            + 0.4 * semantic_score
            + 0.5 * exp_score
        )

    def create_job_text(self, row):
        # Use the descriptive fields available in either supplied workbook.
        # job_url is deliberately excluded so URLs do not affect text similarity.
        fields = [
            "title",
            "company",
            "category",
            "schedule_type",
            "workplace_type",
            "location",
            "country",
            "qualification_required",
            "skills_required",
            "experience_required",
        ]

        parts = []
        for field in fields:
            if field not in row.index:
                continue
            value = row[field]
            if self._is_missing(value):
                continue
            value_text = str(value).strip()
            if value_text and value_text.casefold() not in {"nan", "none", "null"}:
                parts.append(value_text)

        return "\n".join(parts)

    def recommend_jobs(self, df, resume_text, n):
        if not isinstance(df, pd.DataFrame):
            raise TypeError("df must be a pandas DataFrame.")
        if df.empty:
            return df.copy()

        try:
            number_of_jobs = int(n)
        except (TypeError, ValueError):
            raise ValueError("n must be a positive integer.")
        if number_of_jobs < 1:
            raise ValueError("n must be a positive integer.")

        # Work on a copy so the caller's original dataset is not modified.
        result = df.copy()

        # Do not recommend the exact same application URL more than once.
        # Separate openings with different URLs are kept, even when titles match.
        if "job_url" in result.columns:
            normalized_urls = result["job_url"].map(
                lambda value: (
                    str(value).strip().casefold()
                    if not self._is_missing(value) and str(value).strip()
                    else None
                )
            )
            duplicate_url = (
                normalized_urls.notna()
                & normalized_urls.duplicated(keep="first")
            )
            result = result.loc[~duplicate_url].copy()

        if result.empty:
            return result

        resume_parser = rt(resume_text)
        resume_skills = resume_parser.extract_skills()[0]
        resume_exp = resume_parser.extract_experience()

        # Missing skills_required cells (Excel NaN) are treated as unavailable.
        skills_column = (
            result["skills_required"]
            if "skills_required" in result.columns
            else pd.Series([None] * len(result), index=result.index)
        )
        parsed_job_skills = skills_column.apply(self._parse_skills)
        result["skill_score"] = parsed_job_skills.apply(
            lambda skills: self.calculate_skill_score(resume_skills, skills)
        )
        skill_available = parsed_job_skills.apply(bool)

        # Build semantic text from the fields actually present in each row.
        job_texts = result.apply(self.create_job_text, axis=1)
        semantic_available = job_texts.str.strip().ne("")

        raw_semantic_scores = self.calculate_semantic_score(
            resume_text,
            job_texts.tolist()
        )
        raw_semantic_scores = np.asarray(raw_semantic_scores, dtype=float).reshape(-1)

        if len(raw_semantic_scores) != len(result):
            raise ValueError(
                "The semantic model returned a different number of scores "
                "than the number of job records."
            )

        raw_semantic_scores = np.nan_to_num(
            raw_semantic_scores,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )
        # Convert cosine similarity (-1..1) to a bounded score (0..1).
        result["semantic_score"] = np.clip(
            (raw_semantic_scores + 1.0) / 2.0,
            0.0,
            1.0
        )

        # Experience may be numeric or text (for example, "1-2 years").
        experience_column = (
            result["experience_required"]
            if "experience_required" in result.columns
            else pd.Series([None] * len(result), index=result.index)
        )
        parsed_experience = experience_column.apply(self._parse_experience)
        experience_available = parsed_experience.notna()
        result["exp_score"] = experience_column.apply(
            lambda required: self.calculate_exp_score(resume_exp, required)
        )

        # Keep the original weights when all fields exist. When a dataset row
        # has blank skills/experience fields, redistribute only those missing
        # weights across the available signals so the score remains meaningful.
        weights = (
            0.1 * skill_available.astype(float)
            + 0.4 * semantic_available.astype(float)
            + 0.5 * experience_available.astype(float)
        )
        weighted_scores = (
            0.1 * result["skill_score"] * skill_available.astype(float)
            + 0.4 * result["semantic_score"] * semantic_available.astype(float)
            + 0.5 * result["exp_score"] * experience_available.astype(float)
        )

        result["final_score"] = np.where(
            weights > 0,
            weighted_scores / weights,
            0.0
        )
        result["final_score"] = np.nan_to_num(
            result["final_score"].to_numpy(dtype=float),
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

        # Preserve every original dataset column, especially job_url, and add
        # the score columns. Internal calculation columns are not returned.
        score_columns = [
            "final_score",
            "skill_score",
            "semantic_score",
            "exp_score",
        ]
        original_columns = [
            column for column in df.columns
            if column not in score_columns
        ]
        output_columns = original_columns + score_columns

        result = result.sort_values(
            by="final_score",
            ascending=False,
            kind="stable"
        )

        return result[output_columns].head(number_of_jobs).reset_index(drop=True)
