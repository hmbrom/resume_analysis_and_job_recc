import pymupdf

class LoadResume:
    def load_resume(self, path):
        text=''
        
        doc = pymupdf.open(path)
        for page in doc:
            # print(page.get_text())
            text = text + page.get_text()

        return text