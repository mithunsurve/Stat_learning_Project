import os
# from langchain_community.vectorstores import Chroma
from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser



# --- CONFIGURATION ---
DB_PATH = "./chroma_db"
COLLECTION_NAME = "islp_rag"
LLM_MODEL = "llama3.2"
EMBEDDING_MODEL = "llama3.2" # Must match ingestion
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2" # Lightweight, high-performance

def setup_retriever():
    print("Loading Vector Store...")
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = Chroma(
        persist_directory=DB_PATH, 
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME
    )
    
    # 1. Dense Retriever (Vector Search)
    # Good for conceptual queries like "Explain bias-variance tradeoff"
    dense_retriever = vectorstore.as_retriever(search_kwargs={"k": 20})

    # 2. Sparse Retriever (BM25)
    # Good for exact matches like "KNeighborsClassifier" or "RSS"
    # Note: We reload docs from vectorstore to build the BM25 index
    print("Building BM25 Index (for exact symbol matching)...")
    docs = vectorstore.get()["documents"] # Raw text list
    metadatas = vectorstore.get()["metadatas"]
    
    # Reconstruct Documents for BM25
    from langchain_core.documents import Document
    doc_objects = [Document(page_content=d, metadata=m) for d, m in zip(docs, metadatas)]
    bm25_retriever = BM25Retriever.from_documents(doc_objects)
    bm25_retriever.k = 20

    # 3. Hybrid Ensemble (Weighted 50/50) 
    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, dense_retriever],
        weights=[0.5, 0.5]
    )

    # 4. Cross-Encoder Reranking 
    # Re-scores the top 20 results to find the absolute best matches
    print("Initializing Cross-Encoder Reranker...")
    model = HuggingFaceCrossEncoder(model_name=RERANKER_MODEL)
    compressor = CrossEncoderReranker(model=model, top_n=5) # Return top 5 "Gold" passages
    
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor, 
        base_retriever=ensemble_retriever
    )
    
    return compression_retriever

def format_docs(docs):
    """
    Formats retrieved docs with explicit Metadata for the LLM.
    Requirement: 'Deterministic location metadata' 
    """
    formatted_chunks = []
    for doc in docs:
        source_info = f"[Chapter {doc.metadata.get('chapter', '?')}, Section {doc.metadata.get('section', '?')}]"
        content = doc.page_content.replace("\n", " ") # Clean up newlines for prompt compactness
        formatted_chunks.append(f"{source_info}: {content}")
    return "\n\n".join(formatted_chunks)

def run_chat_app():
    retriever = setup_retriever()
    
    # 5. Strict Context-First Prompt [cite: 55]
    # Enforces "Context-first generation" and prevents hallucination.
    template = """
    You are a research assistant for the book 'An Introduction to Statistical Learning with Python' (ISLP).
    
    INSTRUCTIONS:
    1. Answer the question using ONLY the context provided below.
    2. Do NOT use outside knowledge. If the answer is not in the context, say "I cannot find this in the ISLP text."
    3. Cite the Chapter and Section for every claim you make.
    4. If providing code, ensure it matches the Python labs in the context exactly.

    CONTEXT:
    {context}

    QUESTION:
    {question}

    ANSWER:
    """
    
    prompt = ChatPromptTemplate.from_template(template)
    llm = ChatOllama(model=LLM_MODEL, temperature=0) # Temp 0 for determinism [cite: 9]

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    print("\n✅ ISLP RAG System Ready! (Type 'exit' to quit)\n")
    
    while True:
        query = input("Ask a question about ISLP: ")
        if query.lower() in ["exit", "quit"]:
            break
            
        print("\nSearching ISLP corpus...\n")
        
        # Stream the response for better UX
        for chunk in rag_chain.stream(query):
            print(chunk, end="", flush=True)
        print("\n" + "-"*50 + "\n")

if __name__ == "__main__":
    run_chat_app()