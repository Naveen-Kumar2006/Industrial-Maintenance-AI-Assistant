import faiss
import numpy as np
from src.embedding import Embedding

class VectorStore:
    def __init__(self, dimension=384):
        self.index = faiss.IndexFlatL2(dimension)
        self.embedding_model_object= Embedding()
        self.documents=[]

    def add_documents(self, chunks):
        texts = [chunk.page_content for chunk in chunks]
        embeddings = self.embedding_model_object.generate_embeddings(texts)
        embeddings = np.asarray(embeddings, dtype="float32")
        self.index.add(embeddings)
        self.documents.extend(chunks)
        print("Embeddings shape:", embeddings.shape)
        print("Total vectors stored:", self.index.ntotal)
        print("Toatl documents mapped:",len(self.documents))

    def search(self,query,k=3):
        query_embeddings=self.embedding_model_object.generate_embeddings([query])
        query_embeddings=np.asarray(query_embeddings,dtype="float32")
        distance,indices=self.index.search(query_embeddings,k)
        retrived_documents=[self.documents[int(inx)] for inx in indices[0] if inx!=-1]
        return retrived_documents,distance
