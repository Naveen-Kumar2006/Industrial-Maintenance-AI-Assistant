from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw" / "manuals"
PDF_PATH = DATA_PATH / "ai.pdf"
loader=PyPDFLoader(str(PDF_PATH))
documents=loader.load()
print("Total documents :",len(documents))
text_splitter=RecursiveCharacterTextSplitter(chunk_size=200,chunk_overlap=100)
chunks=text_splitter.split_documents(documents)
print("No of chunks :",len(chunks))
print("first chunk")
print(chunks[0].page_content)
print("meta data:",chunks[0].metadata)