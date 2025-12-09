import re
import os
from typing import List, Dict, Any
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

# --- CONFIGURATION ---
DATA_DIR = "data"
PDF_FILENAME = "ISLP.pdf"
PDF_PATH = os.path.join(DATA_DIR, PDF_FILENAME)
DB_PATH = "./chroma_db"
COLLECTION_NAME = "islp_rag"

def preprocess_text(text: str) -> str:
    """
    Refines text before chunking to ensure 'Math & Code are isolated'[cite: 34].
    Adds structural markers to help the splitter.
    """
    # 1. Normalize Chapter/Section Headers (Heuristic)
    # Detects patterns like "3.1 Simple Linear Regression" and adds Markdown headers
    text = re.sub(r'\n(\d+\.\d+\s+[A-Z][a-z]+)', r'\n### \1', text)
    
    # 2. Protect LaTeX Equations
    # Ensure display math has clear boundaries for the splitter
    text = text.replace('$$', '\n$$\n')
    
    # 3. Protect Code Blocks (Labs)
    # If the PDF parser stripped fences, this attempts to re-add them around typical code patterns
    # (Note: PDF parsing is messy; manual verification is often needed for perfect code blocks)
    # This is a simple heuristic for Python code indentation
    lines = text.split('\n')
    in_code = False
    processed_lines = []
    
    for line in lines:
        if line.strip().startswith(">>>") or "import " in line or "def " in line:
            if not in_code:
                processed_lines.append("```python")
                in_code = True
        elif in_code and line.strip() == "":
            processed_lines.append("```")
            in_code = False
        processed_lines.append(line)
        
    if in_code: processed_lines.append("```")
    
    return "\n".join(processed_lines)

def enrich_metadata(doc: Document) -> Document:
    """
    Applies the 'Tightened metadata schema'.
    """
    content = doc.page_content
    
    # 1. Content Type Detection
    if "```" in content:
        doc.metadata["content_type"] = "code"
    elif "$$" in content or "\\" in content:
        doc.metadata["content_type"] = "math"
    else:
        doc.metadata["content_type"] = "prose"

    # 2. Hierarchy Extraction (Simple Regex for Chapter/Section)
    # Looks for '### 3.1' pattern we added in preprocessing
    match = re.search(r'### (\d+)\.(\d+)', content)
    if match:
        doc.metadata["chapter"] = int(match.group(1))
        doc.metadata["section"] = int(match.group(2))
    
    # 3. Source Attribution
    doc.metadata["source"] = "ISLP_Book"
    
    return doc

def run_ingestion():
    # Check if PDF file exists
    if not os.path.exists(PDF_PATH):
        print(f"❌ Error: PDF file not found at {PDF_PATH}")
        print(f"   Please ensure '{PDF_FILENAME}' is placed in the '{DATA_DIR}/' directory.")
        print(f"   Expected location: {os.path.abspath(PDF_PATH)}")
        return
    
    print(f"Loading {PDF_PATH}...")
    # 1. Layout-Aware Parsing [cite: 31]
    # PyMuPDF reads the file page-by-page, preserving page numbers automatically.
    loader = PyMuPDFLoader(PDF_PATH)
    raw_docs = loader.load()
    
    print(f"Loaded {len(raw_docs)} pages. Preprocessing...")
    
    # Apply preprocessing to every page
    for doc in raw_docs:
        doc.page_content = preprocess_text(doc.page_content)

    # 2. Hierarchical -> Recursive Chunking [cite: 36]
    # We prioritize splitting by structural headers first, then paragraphs.
    # We strictly avoid splitting INSIDE code blocks (```) or Math ($$).
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=512,  # Target from report [cite: 36]
        chunk_overlap=50,
        separators=[
            "\n### ",       # 1. Section Headers (Hardest boundary)
            "```",          # 2. Code Block boundaries (Protect code)
            "\n$$\n",       # 3. Equation boundaries (Protect math)
            "\n\n",         # 4. Paragraphs
            ". ",           # 5. Sentences
            " ",            # 6. Words
            ""
        ],
        is_separator_regex=False
    )
    
    print("Splitting documents...")
    chunks = text_splitter.split_documents(raw_docs)
    
    # 3. Metadata Enrichment
    print("Enriching metadata...")
    chunks = [enrich_metadata(chunk) for chunk in chunks]
    
    print(f"Generated {len(chunks)} chunks.")
    print(f"Sample Metadata: {chunks[10].metadata}")

    # 4. Indexing (Vector Store)
    print("Indexing to ChromaDB (this may take a while)...")
    embeddings = OllamaEmbeddings(model="llama3.2")
    
    vectorstore = Chroma.from_documents(
        documents=chunks, 
        embedding=embeddings,
        persist_directory=DB_PATH,
        collection_name=COLLECTION_NAME
    )
    print("Ingestion Complete! ✅")

if __name__ == "__main__":
    run_ingestion()