
import tempfile
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM

# ---------------------------
# Page config
# ---------------------------
st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📄",
    layout="wide"
)

st.title("📄 PDF RAG Chatbot")

# ---------------------------
# Chat history
# ---------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ---------------------------
# Upload PDF
# ---------------------------
uploaded_file = st.file_uploader(
    "Upload PDF",
    type="pdf"
)

if uploaded_file:

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        pdf_path = tmp.name

    # Build vector DB once
    if "vectorstore" not in st.session_state:

        with st.spinner("Processing PDF..."):

            loader = PyPDFLoader(pdf_path)
            documents = loader.load()

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=500,
                chunk_overlap=50
            )

            chunks = splitter.split_documents(documents)

            embedding_model = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )

            vectorstore = FAISS.from_documents(
                chunks,
                embedding_model
            )

            st.session_state.vectorstore = vectorstore

            st.session_state.llm = OllamaLLM(
                model="mistral",
                temperature=0
            )

        st.success("PDF processed successfully!")

# ---------------------------
# Chat input
# ---------------------------
if "vectorstore" in st.session_state:

    question = st.chat_input("Ask something about the PDF")

    if question:

        # show user message
        st.chat_message("user").markdown(question)

        st.session_state.messages.append(
            {
                "role": "user",
                "content": question
            }
        )

        # Retrieve chunks
        docs = st.session_state.vectorstore.similarity_search(
            question,
            k=3
        )

        # Build context
        context = "\n\n".join(
            [doc.page_content for doc in docs]
        )

        prompt = f"""
You are a helpful assistant.

Answer ONLY from the given context.
If the answer is not present, say:
"I could not find the answer in the document."

Context:
{context}

Question:
{question}

Answer:
"""

        with st.spinner("Thinking..."):
            response = st.session_state.llm.invoke(prompt)

        # assistant message
        with st.chat_message("assistant"):
            st.markdown(response)

            # -------- Source Pages --------
            st.divider()
            st.subheader("📌 Source Pages")

            pages = set()

            for doc in docs:
                page = doc.metadata.get("page", 0) + 1
                pages.add(page)

            st.write(sorted(pages))

            # -------- Retrieved Chunks --------
            with st.expander("🔍 Retrieved Chunks"):
                for i, doc in enumerate(docs, start=1):

                    page_num = doc.metadata.get("page", 0) + 1

                    st.markdown(
                        f"### Chunk {i} (Page {page_num})"
                    )

                    st.write(doc.page_content)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": response
            }
        )

