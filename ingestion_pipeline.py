import os
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv


load_dotenv()

def load_documents(wiki_dir="wiki_articles"):
    """load all text files from the docs directory"""
    print(f"Loading documents from {wiki_dir}...")

    if not os.path.exists(wiki_dir):
        raise FileNotFoundError(f"Directory {wiki_dir} does not exist.")
    
    loader = DirectoryLoader(
        path=wiki_dir,
        glob="*.txt",
        loader_cls=TextLoader
    )

    documents = loader.load()

    if len(documents) == 0:
        raise ValueError(f"No documents found in {wiki_dir}.")
    
    for i, doc in enumerate(documents[:2]):
        print(f"\n Document {i + 1}:")
        print(f" Source: {doc.metadata['source']}")
        print(f" Content length: {len(doc.page_content)} characters")
        print(f" Content preview: {doc.page_content[:100]}...")
        print(f" Metadata: {doc.metadata}")

    return documents


def split_documents(documents, chunk_size=1000, chunk_overlap=0):
    """split documents into chunks"""
    print("Splitting documents into chunks...")

    text_splitter = CharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    split_docs = text_splitter.split_documents(documents)

    if split_docs:
        print(f"Split into {len(split_docs)} chunks.")
        for i, chunk in enumerate(split_docs[:5]):
            print(f"\n -- Chunk {i + 1} --")
            print(f" Source: {chunk.metadata['source']}")
            print(f" Length: {len(chunk.page_content)} characters")
            print(f" Content:")
            print(chunk.page_content)
            print("-" * 50)
            
            if len(split_docs) > 5:
                print(f"\n... and {len(split_docs) - 5} more chunks.")


    return split_docs


def create_vector_store(chunks, persist_directory="db/chroma_db"):
    """Create and Persist ChromaDB vector store"""

    print("Creating embeddings and storing in chroma DB")

    embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")


    print("--- Creating vector store ---")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"}
    )
    print("--- Finished creating vector store ---")

    print(f"Vector store created and saved to {persist_directory}")
    return vectorstore

    


def main():
    print("Starting ingestion pipeline...")

    # Load documents
    documents = load_documents(wiki_dir="wiki_articles")

    # Split documents into chunks
    split_docs = split_documents(documents, chunk_size=1000, chunk_overlap=0)

    # Embedding and storing in Vector DB
    vectorstore = create_vector_store(split_docs)

if __name__ == "__main__":
    main()