import faiss
import numpy as np
from src.embedding import Embedding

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