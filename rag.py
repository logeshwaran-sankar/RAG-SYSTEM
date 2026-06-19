from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama

# -------------------------
# Step 1: Load PDF
# -------------------------
loader = PyPDFLoader("Logeshwaran_Resume.pdf")
documents = loader.load()

# -------------------------
# Step 2: Split into chunks
# -------------------------
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = splitter.split_documents(documents)

print(f"Created {len(chunks)} chunks")

# -------------------------
# Step 3: Create embeddings
# -------------------------
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# -------------------------
# Step 4: Create FAISS vector store
# -------------------------
vectorstore = FAISS.from_documents(
    documents=chunks,
    embedding=embedding_model
)

# Save locally
vectorstore.save_local("faiss_index")

print("Vector database created successfully!")

# -------------------------
# Step 5: Load Mistral from Ollama
# -------------------------
llm = Ollama(
    model="mistral",
    temperature=0
)

print("Mistral loaded successfully!")

# -------------------------
# Step 6: Question Answering Loop
# -------------------------
while True:

    query = input("\nAsk a question (type 'exit' to quit): ")

    if query.lower() == "exit":
        break

    # Retrieve top 3 relevant chunks
    docs = vectorstore.similarity_search(query, k=3)

    # Combine retrieved chunks into context
    context = "\n\n".join([doc.page_content for doc in docs])

    # Prompt
    prompt = f"""
You are a helpful assistant.

Answer ONLY using the provided context.
If the answer is not found in the context, say:
"I could not find the answer in the document."

Context:
{context}

Question:
{query}

Answer:
"""

    # Generate response
    response = llm.invoke(prompt)

    print("\nAnswer:")
    print(response)

