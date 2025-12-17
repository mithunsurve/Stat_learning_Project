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
    # More flexible pattern to catch various formats (preserves full title)
    text = re.sub(r'\n(\d+\.\d+\s+[A-Z][^\n]*)', r'\n### \1', text)
    # Also catch patterns like "Chapter 3" or just "3."
    text = re.sub(r'\n(Chapter\s+\d+)(?:\s|:|\.)', r'\n### \1', text, flags=re.IGNORECASE)
    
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

    # 2. Hierarchy Extraction (Robust Chapter/Section Detection)
    # Try multiple patterns to extract chapter information
    # Validate chapter numbers are reasonable (typically 1-20 for textbooks)
    MAX_REASONABLE_CHAPTER = 20
    
    def is_valid_chapter(chap_num):
        """Validate chapter number is reasonable"""
        return 1 <= chap_num <= MAX_REASONABLE_CHAPTER
    
    # Pattern 1: Markdown header added in preprocessing (### 3.1)
    match = re.search(r'### (\d+)\.(\d+)', content)
    if match:
        chap_num = int(match.group(1))
        if is_valid_chapter(chap_num):
            doc.metadata["chapter"] = chap_num
            doc.metadata["section"] = int(match.group(2))
    else:
        # Pattern 2: Direct section number pattern (3.1 Simple Linear Regression)
        match = re.search(r'(?:^|\n)(\d+)\.(\d+)\s+[A-Z]', content)
        if match:
            chap_num = int(match.group(1))
            if is_valid_chapter(chap_num):
                doc.metadata["chapter"] = chap_num
                doc.metadata["section"] = int(match.group(2))
        else:
            # Pattern 3: Explicit "Chapter X" pattern (more specific)
            match = re.search(r'Chapter\s+(\d+)(?:\s|:|\.|$)', content, re.IGNORECASE)
            if match:
                chap_num = int(match.group(1))
                if is_valid_chapter(chap_num):
                    doc.metadata["chapter"] = chap_num
            else:
                # Pattern 4: Chapter number at start of line (less reliable, validate strictly)
                match = re.search(r'(?:^|\n)(\d+)(?:\.\s+[A-Z][a-z]|:\s+[A-Z])', content)
                if match:
                    chap_num = int(match.group(1))
                    if is_valid_chapter(chap_num):
                        doc.metadata["chapter"] = chap_num
    
    # 3. Source Attribution
    doc.metadata["source"] = "ISLP_Book"
    
    return doc

def propagate_chapter_metadata(chunks: List[Document]) -> List[Document]:
    """
    Propagates chapter metadata to chunks that lost it during splitting.
    Since chunks maintain page numbers, we propagate chapter info forward
    within the same page and across consecutive pages.
    Only propagates valid chapter numbers (1-20).
    """
    MAX_REASONABLE_CHAPTER = 20
    
    def is_valid_chapter(chap):
        """Check if chapter number is valid"""
        return isinstance(chap, int) and 1 <= chap <= MAX_REASONABLE_CHAPTER
    
    current_chapter = None
    current_section = None
    
    # Sort chunks by page number to maintain document order
    # Chunks with same page are already in order from splitting
    sorted_chunks = sorted(enumerate(chunks), key=lambda x: x[1].metadata.get("page", 0))
    
    for original_idx, chunk in sorted_chunks:
        # If this chunk has valid chapter info, update current
        chunk_chap = chunk.metadata.get("chapter")
        if is_valid_chapter(chunk_chap):
            current_chapter = chunk_chap
            current_section = chunk.metadata.get("section")
        # If this chunk doesn't have chapter info but we have a valid current chapter, propagate it
        elif current_chapter is not None and is_valid_chapter(current_chapter):
            chunk.metadata["chapter"] = current_chapter
            if current_section is not None:
                chunk.metadata["section"] = current_section
    
    # Return chunks in original order
    return [chunk for _, chunk in sorted(sorted_chunks, key=lambda x: x[0])]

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
    
    # 4. Propagate chapter metadata to chunks that lost it during splitting
    print("Propagating chapter metadata...")
    chunks = propagate_chapter_metadata(chunks)
    
    print(f"Generated {len(chunks)} chunks.")
    print(f"Sample Metadata: {chunks[10].metadata}")
    # Show statistics about chapter coverage
    chunks_with_chapter = sum(1 for c in chunks if "chapter" in c.metadata and c.metadata["chapter"] != -1)
    print(f"Chunks with chapter metadata: {chunks_with_chapter}/{len(chunks)} ({chunks_with_chapter/len(chunks)*100:.1f}%)")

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