import faiss
import numpy as np
from src.embedding import Embedding

class VectorStore:
    def __init__(self, dimension=384):
        self.index = faiss.IndexFlatL2(dimension)
        self.embedding_model_object= Embedding()

    def add_documents(self, chunks):
        texts = [chunk.page_content for chunk in chunks]
        embeddings = self.embedding_model_object.generate_embeddings(texts)
        embeddings = np.asarray(embeddings, dtype="float32")
        self.index.add(embeddings)
        print("Embeddings shape:", embeddings.shape)
        print("Total vectors stored:", self.index.ntotal)