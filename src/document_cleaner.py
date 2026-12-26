import pymupdf
import re
from collections import Counter, defaultdict
from pathlib import Path
from copy import deepcopy

class DocumentCleaner:

    def normalize_text(self, text):
        text = re.sub(r"Page\s+\d+", "Page<number>", text, flags=re.IGNORECASE)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def detect_headers_footers(self, pdf_path):

        pdf_document = pymupdf.open(pdf_path)
        header = []
        footer = []
        total_pages = len(pdf_document)

        for page in pdf_document:
            page_height = page.rect.height
            blocks = page.get_text("blocks")

            for block in blocks:
                x0, y0, x1, y1, text, *_ = block
                text = text.strip()

                if not text:
                    continue

                normalized_text = self.normalize_text(text)

                if y1 <= page_height * 0.10:
                    header.append(normalized_text)

                elif y0 >= page_height * 0.85:
                    footer.append(normalized_text)
        pdf_document.close()

        header_counts = Counter(header)
        footer_counts = Counter(footer)

        minimum_occurrences = total_pages * 0.50

        repeated_headers = {
            text: count
            for text, count in header_counts.items()
            if count >= minimum_occurrences
        }

        repeated_footers = {
            text: count
            for text, count in footer_counts.items()
            if count >= minimum_occurrences
        }

        return repeated_headers, repeated_footers

    def remove_headers_footers(self, documents, headers, footers):
        cleaned_documents = []
        repeated_texts = set(headers.keys()) | set(footers.keys())
        
        for document in documents:
            lines = document.page_content.splitlines()
            cleaned_lines = []

            for line in lines:
                normalized_line = self.normalize_text(line)

                if normalized_line in repeated_texts:
                    continue
                cleaned_lines.append(line)
            cleaned_document = deepcopy(document)
            cleaned_document.page_content = "\n".join(cleaned_lines)
            cleaned_documents.append(cleaned_document)

        return cleaned_documents

    def clean_documents(self, documents):
        grouped_documents = defaultdict(list)
        
        for document in documents:
            source = document.metadata.get("source")

            if not source:
                raise ValueError("Document source metadata is missing")

            grouped_documents[source].append(document)

        cleaned_documents = []

        for source, source_documents in grouped_documents.items():

            print(f"Processing: {Path(source).name}")

            headers, footers = self.detect_headers_footers(source)

            print("Detected headers:", headers)
            print("Detected footers:", footers)

            cleaned = self.remove_headers_footers(
                source_documents,
                headers,
                footers
            )

            cleaned_documents.extend(cleaned)

        return cleaned_documents
