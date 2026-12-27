import faiss
import numpy as np
from src.embedding import Embedding
from pathlib import Path
import pickle

class VectorStore:
    def  __init__(self,dimension=384):
        self.index=faiss.IndexFlatL2(dimension)
        self.embedding_model_object=Embedding()
        self.documents=[]

    def add_documents(self,chunks):
        texts=[chunk.page_content for chunk in chunks]
        embeddings=self.embedding_model_object.generate_embeddings(texts)
        embeddings=np.asarray(embeddings,dtype="float32")

        self.index.add(embeddings)
        self.documents.extend(chunks)

        print("Embeddings shape : ",embeddings.shape)
        print("Total vector stored : ",self.index.ntotal)
        print("Total documents mapped :",len(self.documents))

    def search(self, query, k=3):
        query_embeddings = self.embedding_model_object.generate_embeddings([query])

        query_embeddings = np.asarray(query_embeddings,dtype="float32").reshape(1, -1)

        distances, indices = self.index.search(query_embeddings, k)
        retrieved_documents = [
            self.documents[int(index)]
            for index in indices[0]
            if index != -1
        ]
        return retrieved_documents, distances

    def save(self,directory="vector_store"):
        directory=Path(directory)
        directory.mkdir(parents=True,exist_ok=True)
        faiss.write_index(self.index,str(directory/"index.faiss"))
        with open(directory / "documents.pkl", "wb") as file:
            pickle.dump(self.documents, file)

        print("FAISS index and documents saved successfully.")


    def load(self, directory="vector_store"):
        directory = Path(directory)

        index_path = directory / "index.faiss"
        documents_path = directory / "documents.pkl"

        if not index_path.exists() or not documents_path.exists():
            raise FileNotFoundError("Saved vector store files not found.")

        self.index = faiss.read_index(str(index_path))

        with open(documents_path, "rb") as file:
            self.documents = pickle.load(file)

        if self.index.ntotal != len(self.documents):
            raise ValueError("FAISS index and document mapping are inconsistent.")

        print("FAISS index and documents loaded successfully.")
        print("Total vectors:", self.index.ntotal)
        print("Total documents:", len(self.documents))