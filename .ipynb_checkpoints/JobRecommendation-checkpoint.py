import pandas as pd
from sentence_transformers import SentenceTransformer
from ResumeText import ResumeText as rt
import json


class JobRecommendation:

    def __init__(self):
        self.model = SentenceTransformer(
            "all-MiniLM-L6-v2"
        )

    def load_job_data(self, path):
        self.df = pd.read_excel(path)
        return self.df

    def calculate_exp_score(self, resume_exp, required_exp):

        if required_exp == 0:
            return 1.0
    
        exp_score = resume_exp / required_exp
    
        return min(exp_score, 1.0)

    def calculate_skill_score(self, resume_skills, job_skills):

            # Convert job skills from Excel string to Python list
        if isinstance(job_skills, str):
            try:
                job_skills = json.loads(job_skills)
            except json.JSONDecodeError:
                return 0.0

        resume_skills = set(resume_skills)
        # Normalize both sets to lowercase
        resume_skills = {
            skill.strip().lower()
            for skill in resume_skills
        }

        # job_skills = set(job_skills)
        job_skills = {
            skill.strip().lower()
            for skill in job_skills
        }

        if not job_skills:
            return 0.0

        matched = resume_skills & job_skills

        return len(matched) / len(job_skills)

        

        

    def calculate_semantic_score(self, resume_text, job_texts):

        # Resume embedding
        resume_embedding = self.model.encode(
            resume_text,
            normalize_embeddings=True
        )

        # Job embeddings
        job_embeddings = self.model.encode(
            job_texts,
            normalize_embeddings=True
        )

        # Cosine similarity
        semantic_scores = job_embeddings @ resume_embedding

        return semantic_scores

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

        return f"""
        {row['title']}
        {row['category']}
        {row['skills_required']}
        {row['experience_required']}
        """

    def recommend_jobs(self, df, resume_text, n):

        resumeParser = rt(resume_text)

        # Extract skills from resume
        resume_skills = resumeParser.extract_skills()[0]
        resume_exp = resumeParser.extract_experience()

        # Calculate skill score
        df["skill_score"] = df[
            "skills_required"
        ].apply(
            lambda x: self.calculate_skill_score(
                resume_skills,
                x
            )
        )

        # Create job text
        df["job_text"] = df.apply(
            self.create_job_text,
            axis=1
        )

        # Calculate semantic score
        df["semantic_score"] = self.calculate_semantic_score(
            resume_text,
            df["job_text"].tolist()
        )

        
        # Convert -1 to 1 into 0 to 1
        df["semantic_score"] = (
            df["semantic_score"] + 1
        ) / 2

        # Calculate semantic score
        df["exp_score"] = df['experience_required'].apply(
            lambda x: self.calculate_exp_score(
                resume_exp,
                x
            )
        )
        
        # Calculate final score
        df["final_score"] = self.calculate_final_score(
            df["skill_score"],
            df["semantic_score"],
            df["exp_score"]
        )

        
        # Sort jobs by recommendation score
        df = df[["title","final_score", "skill_score","skills_required", "semantic_score", "exp_score","experience_required"]].sort_values(
            by="final_score",
            ascending=False
        )

        return df.head(n)