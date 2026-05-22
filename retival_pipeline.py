import os
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

# Ensure your .env has GOOGLE_API_KEY=AIza...
load_dotenv(override=True)

persistent_directory = "db/chroma_db"

# 1. Initialize Gemini Embedding Model
# 'models/embedding-001' is the standard embedding model for Gemini
embedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

# 2. Connect to existing ChromaDB
db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model
)

# 3. Search
query = "when google was founded?"
retriever = db.as_retriever(search_kwargs={"k": 5})

# Retrieval
relevant_docs = retriever.invoke(query)

# Display results
print(f"User Query: {query}\n" + "-"*20)
for i, doc in enumerate(relevant_docs, 1):
    # Using .get to safely access metadata
    source = doc.metadata.get('source', 'Unknown')
    print(f"Document {i} (Source: {source}):\n{doc.page_content}\n")