from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
class DataLoader:
    def __init__(self,data_path):
        self.data_path=data_path
    def load_documents(self):
        if self.data_path.exists():
            documents=[]
            pdf_file=list(self.data_path.rglob("*.pdf"))
            if pdf_file:
                print("DOcument path loaded")
            else:
                raise FileNotFoundError("No pdf files is found in the directory")
        else:
            raise FileNotFoundError(f"Directory not found : {self.data_path}")
        for file_path in pdf_file:
            loader=PyPDFLoader(str(file_path))
            loaded_docs=loader.load()
            documents.extend(loaded_docs)
        return documents

    def split_documents(self,documents):
        splitter=RecursiveCharacterTextSplitter(chunk_size=750,chunk_overlap=150)
        chunks=splitter.split_documents(documents)
        return chunks