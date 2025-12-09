# ISLP RAG Assistant

A Retrieval-Augmented Generation (RAG) application for querying "An Introduction to Statistical Learning with Python" (ISLP) using LangChain, ChromaDB, and Ollama.

## Features

- **Hybrid Retrieval**: Combines dense vector search and BM25 sparse retrieval for optimal results
- **Cross-Encoder Reranking**: Uses a cross-encoder model to rerank and select the most relevant passages
- **Streamlit UI**: Interactive web interface for asking questions about the ISLP book
- **Context-Aware Answers**: Responses are strictly grounded in the book content with citations
- **Support for Multiple Query Types**: Handles conceptual questions, code snippets, and mathematical formulas

## Prerequisites

1. **Python 3.8+**
2. **Ollama** installed and running with the `llama3.2` model
   - Install Ollama from [https://ollama.ai](https://ollama.ai)
   - Pull the model: `ollama pull llama3.2`
3. **ISLP.pdf** file placed in the `data/` directory

## Installation

1. **Clone the repository** (or navigate to the project directory)

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify Ollama is running**:
   ```bash
   ollama list
   ```
   You should see `llama3.2` in the list. If not, run:
   ```bash
   ollama pull llama3.2
   ```

## Setup

### Step 0: Place the PDF File

Place the `ISLP.pdf` file in the `data/` directory:
```bash
# Create the data directory if it doesn't exist (already created)
# Then copy your PDF file:
cp /path/to/your/ISLP.pdf data/ISLP.pdf
```

### Step 1: Ingest the PDF

Before using the application, you need to process the ISLP PDF and create the vector database:

```bash
python ingestion.py
```

This will:
- Load and parse the ISLP.pdf file
- Split the content into chunks with metadata (chapter, section, page numbers)
- Generate embeddings using Ollama's llama3.2 model
- Store everything in a ChromaDB database at `./chroma_db/`

**Note**: This process may take 10-30 minutes depending on your system. The database will be persisted, so you only need to run this once (unless you want to re-index).

### Step 2: Verify the Database

After ingestion completes, you should see a `chroma_db/` directory created in your project root.

## Running the Application

### Option 1: Streamlit UI (Recommended)

Launch the interactive web interface:

```bash
streamlit run UI.py
```

This will:
- Open a browser window (usually at `http://localhost:8501`)
- Display a chat interface where you can ask questions about ISLP
- Show retrieval sources and allow you to adjust the retrieval depth (k value)

### Option 2: Command-Line Interface

For a terminal-based interface:

```bash
python rag_app.py
```

Type your questions and press Enter. Type `exit` or `quit` to stop.

## Usage Examples

Once the application is running, you can ask questions like:

- **Conceptual**: "What is the bias-variance trade-off?"
- **Code**: "Show me the code for Linear Regression"
- **Mathematical**: "What is the formula for Residual Sum of Squares (RSS)?"
- **Lab-related**: "How do I use KNeighborsClassifier in sklearn?"

The system will:
1. Retrieve relevant passages from the book
2. Display the source locations (Chapter, Section, Page)
3. Generate an answer grounded in the retrieved context
4. Cite the sources in the response

## Evaluation

To evaluate the system's retrieval performance:

```bash
python evaluation.py
```

This runs a set of test queries and reports:
- Hit rate (Recall@5) - whether correct chapters are retrieved
- Keyword matching - whether expected terms appear in results
- Overall success metrics

## Project Structure

```
.
├── UI.py              # Streamlit web interface
├── rag_app.py         # RAG system setup and CLI interface
├── ingestion.py       # PDF processing and database creation
├── evaluation.py      # System evaluation script
├── requirements.txt   # Python dependencies
├── data/              # Data directory
│   └── ISLP.pdf      # Source PDF (place your PDF here)
├── chroma_db/        # Vector database (created after ingestion)
└── README.md         # This file
```

## Configuration

Key settings can be modified in the respective files:

- **`ingestion.py`**: 
  - `DATA_DIR`: Directory containing the PDF (default: "data")
  - `PDF_FILENAME`: Name of the PDF file (default: "ISLP.pdf")
  - `DB_PATH`: Database storage location
  - `chunk_size`: Text chunk size (default: 512)

- **`rag_app.py`**:
  - `LLM_MODEL`: Ollama model name (default: "llama3.2")
  - `EMBEDDING_MODEL`: Embedding model (default: "llama3.2")
  - `RERANKER_MODEL`: Cross-encoder model for reranking

- **`UI.py`**:
  - `k_val`: Number of documents to retrieve (adjustable via slider)

## Troubleshooting

### Ollama Connection Issues
- Ensure Ollama is running: `ollama serve`
- Verify the model is available: `ollama list`
- Check if the model name matches in the code (should be "llama3.2")

### PDF File Not Found
- Ensure `ISLP.pdf` is placed in the `data/` directory
- Check that the filename is exactly `ISLP.pdf` (case-sensitive)
- The ingestion script will show an error message with the expected path if the file is missing

### Database Not Found
- Run `ingestion.py` first to create the database
- Ensure `chroma_db/` directory exists and contains files

### Import Errors
- Activate your virtual environment
- Reinstall dependencies: `pip install -r requirements.txt`

### Memory Issues
- Reduce `chunk_size` in `ingestion.py`
- Reduce `k` value in retrieval settings
- Close other applications to free up RAM

## Technical Details

### Retrieval Pipeline

1. **Dense Retrieval**: Vector similarity search using embeddings
2. **Sparse Retrieval**: BM25 keyword-based search
3. **Ensemble**: Combines both retrievers with weighted scores
4. **Reranking**: Cross-encoder model reranks top candidates
5. **Final Selection**: Top-k passages sent to LLM

### Chunking Strategy

- Hierarchical splitting prioritizing:
  1. Section headers
  2. Code block boundaries
  3. Equation boundaries
  4. Paragraphs
  5. Sentences
- Preserves code and math formulas intact

## License

This project is for educational purposes as part of the Computational Statistics & Data Analysis course.

## Acknowledgments

- Based on "An Introduction to Statistical Learning with Python" (ISLP)
- Built with LangChain, ChromaDB, Ollama, and Streamlit
