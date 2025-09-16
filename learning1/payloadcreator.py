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

# Step 5: Reload from disk instead of rebuilding
# --- Loading ---
faiss_path = "faiss_index"
embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
loaded_vectorstore = FAISS.load_local(faiss_path, embeddings, allow_dangerous_deserialization=True)
# -------------------------------
# 6. Set up LLM with Gemini
# -------------------------------
llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro", temperature=0)

# -------------------------------
# 7. Create RetrievalQA chain
# -------------------------------

# Custom prompt to force JSON output
prompt = PromptTemplate(
    input_variables=["question", "context"],
    template="""
You are a helpful assistant. Always return answers in strict JSON format with keys:
- endpoint
- method
- payload

Use the following context to answer the question:
{context}

Query: {question}

JSON Response:
""")
qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=loaded_vectorstore.as_retriever(),
    chain_type="stuff",
    chain_type_kwargs={"prompt": prompt}
)

# -------------------------------
# 8. Run a test query
# -------------------------------
query = "Tell me the API end point and payload for creating Quick signature request with Core Signature API?"
response = qa.invoke(query)

# Access the result safely
if isinstance(response, dict):
    # LangChain v0.2+ returns a dict
    answer = response.get("result") or response.get("output_text") or str(response)
else:
    # Fallback
    answer = str(response)

print(f"Query: {query}\nAnswer: {answer}")
