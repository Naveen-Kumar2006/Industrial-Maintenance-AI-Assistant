from pathlib import Path
from src.document_cleaner import DocumentCleaner
BASE_DIR = Path(__file__).resolve().parent.parent

PDF_PATH = (BASE_DIR/"data"/"raw"/"manuals"/"Download Industrial Equipment Maintenance and Troubleshooting Manual (PDF).pdf")
cleaner_object= DocumentCleaner(PDF_PATH)

headers, footers = cleaner_object.detect_headers_footers()

print("Detected Headers:")
print(headers)

print("\nDetected Footers:")
print(footers)