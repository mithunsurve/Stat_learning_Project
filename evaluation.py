import pandas as pd
from rag_app import setup_retriever, format_docs
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document
from sentence_transformers import util

# --- CONFIGURATION ---
# We define a small "Gold Set" based on the report's query types:
# 1. Concept (Bias-Variance) [cite: 6]
# 2. Code (Lab retrieval) [cite: 6]
# 3. Math (Formula lookup) [cite: 6]

GOLD_TEST_SET = [
    {
        "id": 1,
        "query": "What is the bias-variance trade-off?",
        "expected_chapter": 2, # Adjust based on actual ISLP content
        "expected_keywords": ["bias", "variance", "error", "irreducible"],
        "type": "Concept"
    },
    {
        "id": 2,
        "query": "Show me the code to fit a Linear Regression model in the lab.",
        "expected_chapter": 3,
        "expected_keywords": ["LinearRegression()", "fit", "sklearn"],
        "type": "Code"
    },
    {
        "id": 3,
        "query": "What is the formula for Residual Sum of Squares (RSS)?",
        "expected_chapter": 3,
        "expected_keywords": ["RSS", "sum", "y_i"],
        "type": "Math"
    }
]

def evaluate_system():
    print("Initializing Retrieval System for Evaluation...")
    retriever = setup_retriever()
    
    results = []
    
    print(f"\nRunning evaluation on {len(GOLD_TEST_SET)} test queries...\n")
    
    for item in GOLD_TEST_SET:
        query = item["query"]
        print(f"Testing: '{query}'")
        
        # 1. Execute Retrieval
        # We retrieve the top 5 chunks (k=5) as per Success Criteria 
        retrieved_docs = retriever.invoke(query)
        
        # 2. Metric: Hit Rate (Recall@5)
        # Did we find a chunk from the correct chapter?
        hit = False
        retrieved_chapters = []
        
        for doc in retrieved_docs:
            # Safely get chapter, default to -1 if missing
            chap = doc.metadata.get("chapter", -1)
            retrieved_chapters.append(chap)
            
            if chap == item["expected_chapter"]:
                hit = True
        
        # 3. Metric: Keyword/Snippet Presence
        # For code/math, do we see the specific symbols we need?
        full_context_text = " ".join([d.page_content for d in retrieved_docs])
        found_keywords = [kw for kw in item["expected_keywords"] if kw.lower() in full_context_text.lower()]
        keyword_score = len(found_keywords) / len(item["expected_keywords"])
        
        # Log Result
        results.append({
            "Query Type": item["type"],
            "Hit (Correct Chapter)": hit,
            "Retrieved Chapters": retrieved_chapters,
            "Keyword Match %": round(keyword_score * 100, 1),
            "Missing Keywords": [kw for kw in item["expected_keywords"] if kw.lower() not in full_context_text.lower()]
        })

    # --- REPORTING ---
    df = pd.DataFrame(results)
    print("\n" + "="*50)
    print("EVALUATION REPORT")
    print("="*50)
    print(df.to_string(index=False))
    
    # Calculate Overall Success metrics
    success_rate = (df["Hit (Correct Chapter)"].sum() / len(df)) * 100
    print("\n" + "-"*50)
    print(f"Overall Retrieval Success Rate (Recall@5): {success_rate:.1f}%")
    print("-"*50)

    if success_rate >= 90:
        print("✅ PASSED: Meets success criteria (>90%) ")
    else:
        print("⚠️  ATTENTION: Tuning required. Check chunking logic or keywords.")

if __name__ == "__main__":
    evaluate_system()