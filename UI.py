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
            # Retrieve relevant documents
            docs = retriever.invoke(prompt)
            
            # Setup LLM and prompt
            llm = ChatOllama(model="llama3.2", temperature=0)

            template = """You are a helpful assistant for the ISLP book.
            Answer the question using ONLY the provided context.
            If the answer is not in the context, say so.
            Always cite the Chapter and Section when possible.
            When you write any mathematical formula, express it in LaTeX
            and enclose it in $...$ for inline math or $$...$$ for display math.
            For example, write the residual sum of squares as
            $RSS = \\sum_{{i=1}}^n (y_i - \\hat{{y}}_i)^2$.

            CONTEXT:
            {context}

            QUESTION:
            {question}

            ANSWER:"""
            
            prompt_template = ChatPromptTemplate.from_template(template)
            
            # Create RAG chain
            chain = (
                {"context": lambda x: format_docs(docs), "question": RunnablePassthrough()}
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
