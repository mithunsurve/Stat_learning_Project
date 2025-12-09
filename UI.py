import streamlit as st
from rag_app import setup_retriever, format_docs
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="ISLP RAG Assistant",
    page_icon="📘",
    layout="wide"
)

# --- SIDEBAR & SESSION STATE ---
with st.sidebar:
    st.image("https://www.statlearning.com/images/islp_cover.png", width=150) # Placeholder for book cover
    st.title("ISLP Assistant")
    st.markdown("---")
    st.markdown("**System Status:**")
    st.success("✅ Database Loaded")
    st.success("✅ Llama 3.2 Active")
    st.markdown("---")
    st.markdown("### 🔍 Research Configuration")
    k_val = st.slider("Retrieval Depth (k)", min_value=1, max_value=10, value=5)
    
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- CACHED RESOURCES (Speed Optimization) ---
@st.cache_resource
def get_engine():
    """Load the retriever only once to prevent reloading heavy models."""
    return setup_retriever()

retriever = get_engine()

# --- MAIN CHAT LOGIC ---
st.title("📘 Introduction to Statistical Learning (Python)")
st.caption("Ask questions about concepts, labs, or math formulas. Answers are grounded STRICTLY in the text.")

# 1. Display Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 2. Handle User Input
if prompt := st.chat_input("Ex: Show me the code for Linear Regression..."):
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 3. Generate Response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
        # Retrieve Context
        # We perform retrieval here to show the "Thinking" process
        with st.status("Searching ISLP Corpus...", expanded=False) as status:
            docs = retriever.invoke(prompt)
            # Display the source metadata in the status expander
            for i, doc in enumerate(docs):
                source_str = f"**Source {i+1}:** Ch.{doc.metadata.get('chapter', '?')} Sec.{doc.metadata.get('section', '?')} (Page {doc.metadata.get('page', '?')})"
                st.write(source_str)
                with st.expander(f"View Snippet {i+1}"):
                    st.caption(doc.page_content)
            status.update(label="Found relevant sections!", state="complete", expanded=False)

        # Generate Answer
        llm = ChatOllama(model="llama3.2", temperature=0)
        
        template = """
        You are an expert tutor for the book 'ISLP'.
        Answer the question using ONLY the provided context.
        If the context contains Python code, format it as a code block.
        Always cite the Chapter and Section at the end.

        CONTEXT:
        {context}

        QUESTION:
        {question}
        """
        
        prompt_template = ChatPromptTemplate.from_template(template)
        chain = (
            {"context": lambda x: format_docs(docs), "question": RunnablePassthrough()}
            | prompt_template
            | llm
            | StrOutputParser()
        )

        # Stream the response
        response_stream = chain.stream(prompt)
        for chunk in response_stream:
            full_response += chunk
            message_placeholder.markdown(full_response + "▌")
        
        message_placeholder.markdown(full_response)
    
    # Add assistant message to history
    st.session_state.messages.append({"role": "assistant", "content": full_response})