from langchain_community.vectorstores import FAISS
from src.embedding import Embedding
from pathlib import Path

class VectorStore:
    def __init__(self):
        self.embedding_model_object=Embedding()
        self.index=None

    def add_documents(self,chunks):
        self.index=FAISS.from_documents(documents=chunks,embedding=self.embedding_model_object)
        print("Total documents stored:", self.index.index.ntotal)

    def search(self,query,k=3):
        if self.index is None:
            raise RuntimeError("Vector store has not been initialized. Add documents before searching.")
        retrieved_documents=self.index.similarity_search(query,k=k)
        return retrieved_documents

    def search_with_scores(self, query, k=3):
        if self.index is None:
            raise RuntimeError("Vector store has not been initialized.")

        retrieved_results = self.index.similarity_search_with_score(query,k=k)
        return retrieved_results

    def save(self, directory="vector_store"):
        if self.index is None:
            raise RuntimeError("Vector store has not been initialized. Add documents before saving.")
        self.index.save_local(directory)
        print("Vector store saved successfully.")

    def load(self, directory="vector_store"):
        directory = Path(directory)
        if not (directory / "index.faiss").exists():
            raise FileNotFoundError("Saved FAISS index not found.")
        if not (directory / "index.pkl").exists():
            raise FileNotFoundError("Saved document mapping not found.")

        self.index = FAISS.load_local(str(directory),self.embedding_model_object,allow_dangerous_deserialization=True)

        print("Vector store loaded successfully.")
        print("Total vectors:", self.index.index.ntotal)