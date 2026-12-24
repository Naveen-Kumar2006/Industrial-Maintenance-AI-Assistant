import pymupdf
import re
from collections import Counter

class DocumentCleaner:
    def __init__(self,pdf_path):
        self.pdf_path=pdf_path
    def normalize_text(self,text):
        text=re.sub(r"Page\s+\d+","Page<number>",text)
        return text.strip()
    def detect_headers_footers(self):
        pdf_document=pymupdf.open(self.pdf_path)
        header=[]
        footer=[]
        total_pages=len(pdf_document)
        for page in pdf_document:
            page_height=page.rect.height
            blocks=page.get_text("blocks")
            for block in blocks:
                x0,y0,x1,y1,text,*_=block
                text=text.strip()
                if not text:
                    continue
                normalized_text=self.normalize_text(text)
                if y1<=page_height*0.10:
                    header.append(normalized_text)
                elif y0>=page_height*0.85:
                    footer.append(normalized_text)
        pdf_document.close()
        header_counts=Counter(header)
        footer_counts=Counter(footer)
        minimum_occurences=total_pages*0.50
        repeated_headers={text:count for text,count in header_counts.items() if count>=minimum_occurences }
        repeated_footers={text:count for text,count in footer_counts.items() if count>=minimum_occurences}
        return repeated_headers,repeated_footers