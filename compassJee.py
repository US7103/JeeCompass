import streamlit as st
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import CSVLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

st.set_page_config(page_title="Mentorship QA Chat App")
st.title("💬 Mentorship Q&A Chat App")

# 1️⃣ User enters their Google API Key
api_key = st.text_input("Enter your Google API Key", type="password")
query = st.text_area("Ask a question:")

# 2️⃣ Load CSV and vectorstore once at startup
@st.cache_resource
def load_vectorstore():
    # Load your CSV
    loader = CSVLoader(
        file_path="CleanMentorshipQA.csv",  # your fixed CSV
        encoding='utf-8',
        source_column='student'
    )
    data = loader.load()

    # Create embeddings
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # Build or load FAISS vectorstore
    try:
        vectorstore = FAISS.load_local("mentor_faiss", embeddings, allow_dangerous_deserialization=True)
    except:
        vectorstore = FAISS.from_documents(data, embeddings)
        vectorstore.save_local("mentor_faiss")
    
    return vectorstore, embeddings

vectorstore, embeddings = load_vectorstore()

# 3️⃣ Process query
if st.button("Get Answer"):
    if not api_key or not query:
        st.warning("Please enter API Key and a question.")
    else:
        # Set API Key
        os.environ["GOOGLE_API_KEY"] = api_key

        # Initialize Gemini LLM
        llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash")

        # Similarity search
        docs = vectorstore.similarity_search(query, k=3)
        context = "\n".join([doc.page_content for doc in docs])

        # Ask LLM
        response = llm.invoke(
            f"Answer the question based on the context:\n\nContext:\n{context}\n\nQuestion: {query}"
        )

        st.subheader("Answer:")
        st.write(response.content)
