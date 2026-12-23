import faiss 
import numpy as np
embeddings = np.array([
    [0.1, 0.2, 0.3],
    [0.4, 0.5, 0.6],
    [0.7, 0.8, 0.9]
], dtype="float32")
index=faiss.IndexFlatL2(3)
print(index.ntotal)
index.add(embeddings)
print(index.ntotal)
