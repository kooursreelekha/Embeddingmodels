from langchain_huggingface import HuggingFaceEmbeddings
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
model=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
documents = [
    "Virat Kohli is an Indian cricketer known for his aggressive batting and leadership.",
    "MS Dhoni is a former Indian captain famous for his calm demeanor and finishing skills.",
    "Sachin Tendulkar, also known as the 'God of Cricket', holds many batting records.",
    "Rohit Sharma is known for his elegant batting and record-breaking double centuries.",
    "Jasprit Bumrah is an Indian fast bowler known for his unorthodox action and yorkers."
]
query="Rohit sharma"
doc_embeddings=model.embed_documents(documents)
query_embedding=model.embed_query(query)
similarity=cosine_similarity([query_embedding],doc_embeddings)[0]
index, score = sorted(list(enumerate(similarity)),key=lambda x:x[1])[-1]
#here we have a tuple of index and score we used lamda x:x[1] so that it sorts using scores
print(query)
print(documents[index])
print("similarity score is:", score)
