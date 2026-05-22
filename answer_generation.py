import os
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
# 1. Load environment variables
load_dotenv(override=True)

persistent_directory = "db/chroma_db"

# 2. Use the correct, current model for 2026
embedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    

# 3. Load the database
# CRITICAL: If you previously used OpenAI embeddings, you must delete 
# the 'db/chroma_db' folder and re-run your ingestion pipeline with this new model.
db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model
)

# 4. Search
query = "google worth?"
retriever = db.as_retriever(search_kwargs={"k": 5})

relevant_docs = retriever.invoke(query)

if not relevant_docs:
    print("No relevant documents found. Ensure your database is indexed using the same model.")
else:
    # 5. Build context
    combined_input = f"""Based on the following documents, answer this question: {query}

    Documents:
    {chr(10).join([f"- {doc.page_content}" for doc in relevant_docs])}
    """

    # 6. Generate answer
    model = ChatGoogleGenerativeAI(model="gemini-3.5-flash")
    messages = [
        SystemMessage(content="You are a helpful assistant."),
        HumanMessage(content=combined_input),
    ]

    result = model.invoke(messages)
    print("\n--- Generated Response ---")
    print(result.content)