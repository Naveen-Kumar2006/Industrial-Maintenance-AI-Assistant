from sentence_transformers import SentenceTransformer
from langchain_core.embeddings import Embeddings

class Embedding(Embeddings):
    def __init__(self,model_name="all-MiniLM-L6-v2"):
        self.embedding_model=SentenceTransformer(model_name)

    def embed_documents(self,texts):
        embeddings=self.embedding_model.encode(texts)
        return embeddings.tolist()

    def embed_query(self,text):
        embeddings=self.embedding_model.encode(text)
        return embeddings.tolist()
    