# document_pipeline.py

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import JSONLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
import pickle

# -------------------------------
# 1. Load .env and set Gemini API key
# -------------------------------
load_dotenv()
gemini_key = os.getenv("GEMINI_API_KEY")
if not gemini_key:
    raise ValueError("GEMINI_API_KEY not found in .env")
os.environ["GOOGLE_API_KEY"] = gemini_key

# -------------------------------
# 2. Load Swagger/OpenAPI JSON
# -------------------------------
loader = JSONLoader(
    file_path="swagger.json",  # path to your swagger.json
    jq_schema="." , # load full spec
    text_content=False  # allow dicts
)
docs = loader.load()

# -------------------------------
# 3. Split documents into chunks
# -------------------------------
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(docs)

# -------------------------------
# 4. Generate embeddings using Gemini
# -------------------------------
embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

# -------------------------------
# 5. Build FAISS vector store
# -------------------------------
vector_store = FAISS.from_documents(chunks, embeddings)

# 5. Create / Load FAISS vector store
# -------------------------------

# --- Saving ---
faiss_path = "faiss_index"
vector_store.save_local(faiss_path)

print("✅ Vector store is ready to use!")