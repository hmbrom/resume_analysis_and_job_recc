import json
import spacy
import pymupdf
from spacy.matcher import PhraseMatcher
from spacy.matcher import Matcher
import re
from Skills import Skills
class Skills:
    def __init__(self, path):
        with open(path, 'r') as f:
            skill_data = json.load(f)
        self.technical_skill_terms = skill_data['technical_skills']
        self.soft_skill_terms = skill_data['soft_skills']


class ResumeText:
    def __init__(self, text:str, skills: Skills=None):
        self.text = text
        if skills==None:
            self.skills = Skills("skill_taxonomy_1000_2000.json")
        else:
            self.skills = skills

        # self.nlp_lg = spacy.load('en_core_web_lg')
        self.nlp_sm = spacy.load('en_core_web_sm')
        # self.nlp_md = spacy.load('en_core_web_md')
        self.nlp = spacy.load('en_core_web_sm')


        with open('software_products_master_with_aliases.json', 'r') as f:
            file = json.load(f)
        products_test = []
        for product in file['products']:
            products_test.append(product['product'])
        self.final_technical = products_test + self.skills.technical_skill_terms

    def extract_skills(self, text=None):
        if text is None:
            text = self.text
        
        #Create a phrase matcher
        matcher = PhraseMatcher(self.nlp.vocab, attr='LOWER')
    
        #Create empty lists
        technical_skills=[]
        soft_skills=[]

        #What to do when pattern matches?
        def collect_technical_skills(matcher, doc, i, matches):
            match_id, start, end = matches[i]
            span = doc[start:end]
    
            technical_skills.append(span.text)
    
        #What to do when pattern matches?
        def collect_soft_skills(matcher, doc, i, matches):
            match_id, start, end = matches[i]
            span = doc[start:end]
    
            soft_skills.append(span.text)

        #initialize the list of phrases to match
        tech_skill_patterns = list(self.nlp.tokenizer.pipe(self.final_technical ))
        soft_skill_patterns = list(self.nlp.tokenizer.pipe(self.skills.soft_skill_terms))
    
        #add patterns to matcher
        matcher.add('TECHNICAL_SKILL', tech_skill_patterns, on_match = collect_technical_skills)
        matcher.add('SOFT_SKILL', soft_skill_patterns, on_match = collect_soft_skills)
    
    
        doc = self.nlp_sm(text) #doc to work with
        matches=matcher(doc) #storing matches in matches variable
        
        #making the list as set to eliminate 
        technical_skills=list(set(technical_skills))
        soft_skills = list(set(soft_skills))
        
        
        return [technical_skills, soft_skills] # 0th index returns technical skills and 1st index returns soft skills


    def extract_technical_skills(self):
        return self.extract_skills()[0]

    def extract_soft_skills(self):
        return self.extract_skills()[1]
    
    def extract_name(self, text):
        pass

    def extract_emails(self, text=None):
        if text==None:
            text=self.text
        doc = self.nlp(text)
    
        email_pattern = r"""
            [A-Za-z0-9._%+-]+
            @
            [A-Za-z0-9.-]+
            \.
            [A-Za-z]{2,}
        """
    
        matches = re.findall(email_pattern, doc.text, re.VERBOSE)
    
        # Remove duplicates while preserving order
        emails = list(dict.fromkeys(matches))
    
        return emails

    def extract_contact_info(self, text=None):

        if text==None:
            text=self.text
    
        doc = self.nlp(text)
    
        # Email
        email_pattern = r"""
            [A-Za-z0-9._%+-]+
            @
            [A-Za-z0-9.-]+
            \.
            [A-Za-z]{2,}
        """
    
        emails = re.findall(
            email_pattern,
            doc.text,
            re.VERBOSE
        )
    
        # Phone
        phone_pattern = r"""
            (?:
                \+?\d{1,3}[\s.-]?
            )?
            (?:\(?\d{2,5}\)?[\s.-]?)?
            \d{3,4}[\s.-]?\d{3,4}
        """
    
        phone_matches = re.findall(
            phone_pattern,
            doc.text,
            re.VERBOSE
        )
    
        phones = []
    
        for phone in phone_matches:
    
            digits = re.sub(r"\D", "", phone)
    
            if 10 <= len(digits) <= 15:
                phones.append(phone.strip())
    
        return {
            "email": list(dict.fromkeys(emails)),
            "phone": list(dict.fromkeys(phones))
        }


        
    
    def extract_phone(self, text=None):
        if text==None:
            text=self.text
        
        doc = self.nlp(text)

        phone_pattern = r"""
            (?:
                \+?\d{1,3}[\s.-]?
            )?
            (?:\(?\d{2,5}\)?[\s.-]?)?
            \d{3,4}[\s.-]?\d{3,4}
        """
    
        matches = re.findall(phone_pattern, doc.text, re.VERBOSE)
    
        # Clean the results
        phones = []
    
        for phone in matches:
            phone = phone.strip()
    
            # Make sure it contains enough digits
            digits = re.sub(r"\D", "", phone)
    
            if 10 <= len(digits) <= 15:
                phones.append(phone)
    
        # Remove duplicates
        return list(dict.fromkeys(phones))

    def extract_education(self, text=None):
        if text==None:
            text=self.text

        education_terms = [
            "B.Tech",
            "B.E",
            "Bachelor of Technology",
            "Bachelor of Engineering",
            "B.Sc",
            "Bachelor of Science",
            "BCA",
            "Bachelor of Computer Applications",
            "M.Tech",
            "M.E",
            "Master of Technology",
            "Master of Engineering",
            "M.Sc",
            "Master of Science",
            "MCA",
            "Master of Computer Applications",
            "MBA",
            "Master of Business Administration",
            "PhD",
            "Ph.D",
            "Doctor of Philosophy",
            "B.A",
            "Bachelor of Arts",
            "M.A",
            "Master of Arts",
            "10th",
            "12th",
            "Higher Secondary",
            "Secondary School"
        ]
        
        patterns = [
            self.nlp.make_doc(term)
            for term in education_terms
        ]
        
        
        
        doc = self.nlp(text)
        matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")
        matcher.add("EDUCATION", patterns)
        matches = matcher(doc)
    
        education = []
    
        for match_id, start, end in matches:
    
            degree = doc[start:end].text
    
            # Take a small context around the degree
            context_start = max(0, start - 5)
            context_end = min(len(doc), end + 10)
    
            context = doc[context_start:context_end].text
    
            education.append({
                "degree": degree,
                "context": context
            })

        return education

    def extract_experience(self, text=None):
        if text==None:
            text=self.text
        exp = []
    
        matcher = Matcher(self.nlp.vocab)
    
        pattern = [[
            {'is_digit': True, 'ENT_TYPE': 'DATE'},
            {'TEXT': '+', 'OP': '?'},
            {
                'ENT_TYPE': 'DATE',
                'TEXT': {'REGEX': '[y,Y]ears?'},
                'POS': 'NOUN'
            }
        ]]
    
        doc = self.nlp(text)
        matcher.add("EXP", pattern)
    
        matches = matcher(doc)
    
        for match_id, start, end in matches:
            match_text = doc[start:end].text
    
            # Extract the number from something like "5 Years"
            number = re.search(r'\d+', match_text)
    
            if number:
                exp.append(int(number.group()))
    
        return max(exp) if exp else 0

    def extract_summary(self, text):
        pass

    def extract_interests(self, text):
        pass