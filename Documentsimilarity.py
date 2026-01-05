from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import re
emb= HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

story=" In a small village surrounded by hills, most people depended on farming for their livelihood. One year, the rainfall was very low and the crops failed completely. As a result, many families struggled to earn money and buy food. Some villagers decided to move to nearby cities to find work in factories and construction sites. Life in the city was difficult at first, but they slowly adjusted and started sending money back to their families in the village. Over time, the village became quieter, with fewer young people left behind."
# chunks = [p.strip() for p in story.split("\n") if p.strip()]
chunks = [s.strip() for s in re.split(r'[.!?]', story) if s.strip()]
storyvector= emb.embed_documents(chunks)
topicvector=emb.embed_query("migration")
sims = cosine_similarity([topicvector], storyvector)[0]
best_idx = int(np.argmax(sims))
best_score = sims[best_idx]

print("Similarity scores:", sims)
# print("Best matching chunk:", chunks[best_idx])
print("Similarity:", best_score)

if best_score > 0.4:
    print("✅ Topic is discussed in the story.")
else:
    print("❌ Topic is likely NOT discussed in the story.")