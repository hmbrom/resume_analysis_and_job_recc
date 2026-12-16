from JobRecommendation import JobRecommendation
from LoadResume import LoadResume

resumeLoader = LoadResume()

resume = resumeLoader.load_resume("gopi.pdf")

jr = JobRecommendation()

job_data = jr.load_job_data("amazon.xlsx")

jr.recommend_jobs(job_data, resume, 15)