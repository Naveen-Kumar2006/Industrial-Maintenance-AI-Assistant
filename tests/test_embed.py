from sentence_transformers import SentenceTransformer
embedding_model=SentenceTransformer("all-MiniLM-L6-v2")
texts=["The machine motor is overheating.",
    "The motor temperature is increasing.",
    "The weather is very cold today."]
embeddings=embedding_model.encode(texts)
print(embeddings.shape)

from sklearn.metrics.pairwise import cosine_similarity
similarity=cosine_similarity(embeddings)
print(similarity)