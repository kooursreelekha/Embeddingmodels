from langchain_huggingface import HuggingFaceEmbeddings 
mod=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
query="I am a bot and i am here to assist you"
vector=mod.embed_query(query)
print(str(vector))