import json

class Skills:
    def __init__(self, path):
        with open(path, 'r') as f:
            skill_data = json.load(f)
        self.technical_skill_terms = skill_data['technical_skills']
        self.soft_skill_terms = skill_data['soft_skills']