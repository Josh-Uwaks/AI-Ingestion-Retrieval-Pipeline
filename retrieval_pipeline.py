from langchain_chroma import Chroma
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

load_dotenv()

persistent_directory = "db/chroma_db"

embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model,
    collection_metadata={"hnsw:space": "cosine"}
)


query = "what is Femi Otedola best known for?"

retrieval = db.as_retriever(search_kwargs={"k": 3})

relevant_docs = retrieval.invoke(query)

print(f"\nQuery: {query}")

# Display result
print("Context from retrieved documents:")
for i, doc in enumerate(relevant_docs, 1):
    print(f"Document {i}:\n {doc.page_content}\n")