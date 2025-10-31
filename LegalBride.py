import streamlit as st
import time
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama

# -----------------------------
# Load FAISS retriever
# -----------------------------
@st.cache_resource
def load_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    return retriever

retriever = load_vectorstore()

# -----------------------------
# Load LLM (Llama2 or any other)
# -----------------------------
llm = ChatOllama(model="llama2:7b", temperature=0.1)

# -----------------------------
# Prompt Template
# -----------------------------
template = """
You are LegalBridge — a knowledgeable legal assistant.
Answer the user's legal question based only on the provided context.

Context:
{context}

Question:
{question}

Answer clearly, factually, and professionally:
"""

prompt = PromptTemplate(input_variables=["context", "question"], template=template)

# -----------------------------
# Define RAG Pipeline
# -----------------------------
def rag_answer(question):
    start_time = time.time()
    retrieved_docs = retriever.invoke(question)
    context = "\n\n".join([doc.page_content for doc in retrieved_docs])
    final_prompt = prompt.format(context=context, question=question)
    response = llm.invoke(final_prompt)
    end_time = time.time()
    return response.content, round(end_time - start_time, 2)

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="⚖️ LegalBridge", page_icon="⚖️", layout="wide")

# Title and description
st.title("⚖️ LegalBridge")
st.markdown(
    """
    ### Welcome to **LegalBridge**
    Your trusted AI-powered legal assistant.  
    I can help you find answers from your legal documents using Retrieval-Augmented Generation (RAG).  
    """
)

st.divider()

# Button to ask a query
if "ask_mode" not in st.session_state:
    st.session_state.ask_mode = False

if not st.session_state.ask_mode:
    if st.button("🚀 Ask a Query"):
        st.session_state.ask_mode = True
        st.rerun()

# Once button is pressed, show query input
if st.session_state.ask_mode:
    st.subheader("💬 Enter your legal query below:")
    user_input = st.text_input(
        "Type your question:",
        placeholder="e.g., What is the punishment for first-degree murder?",
        key="query_input"
    )

    if st.button("Get Answer"):
        if user_input.strip():
            with st.spinner("🔍 Retrieving and analyzing information..."):
                answer, duration = rag_answer(user_input)
            st.success("✅ Answer:")
            st.write(answer)
            st.info(f"⏱ Response generated in {duration} seconds.")
        else:
            st.warning("Please enter a question before submitting.")

st.markdown("---")
st.markdown("👩‍⚖️ **LegalBridge** — Powered by LangChain • FAISS • Llama2")