import streamlit as st
from rag_app import setup_retriever, format_docs
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Page configuration
st.set_page_config(
    page_title="ISLP RAG Assistant",
    page_icon="📘",
    layout="centered"
)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Load retriever (cached for performance)
@st.cache_resource
def load_retriever():
    return setup_retriever()

retriever = load_retriever()

# Main UI
st.title("📘 ISLP RAG Assistant")
st.markdown("Ask questions about the Introduction to Statistical Learning with Python book")

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask a question about ISLP..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Searching and generating answer..."):
            # Setup LLM and prompt (matching rag_app.py exactly)
            llm = ChatOllama(model="llama3.2", temperature=0)

            template = """You are a research assistant for the book 'An Introduction to Statistical Learning with Python' (ISLP).
    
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
            
            prompt_template = ChatPromptTemplate.from_template(template)
            
            # Create RAG chain (matching rag_app.py structure)
            # The retriever is integrated into the chain, so it's called with each query
            chain = (
                {"context": retriever | format_docs, "question": RunnablePassthrough()}
                | prompt_template
                | llm
                | StrOutputParser()
            )
            
            # Stream response
            response_placeholder = st.empty()
            full_response = ""
            
            for chunk in chain.stream(prompt):
                full_response += chunk
                response_placeholder.markdown(full_response + "▌")
            
            response_placeholder.markdown(full_response)
    
    # Add assistant response to history
    st.session_state.messages.append({"role": "assistant", "content": full_response})
