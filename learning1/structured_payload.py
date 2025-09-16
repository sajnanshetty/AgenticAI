from pydantic import BaseModel, EmailStr, Field, model_validator
from typing import Dict, Any, List
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException
from langchain.prompts import ChatPromptTemplate
import os
from dotenv import load_dotenv
import json
from typing import Optional

# -------------------------------
# 1. Load .env and Gemini API key
# -------------------------------
load_dotenv()
gemini_key = os.getenv("GEMINI_API_KEY")
if not gemini_key:
    raise ValueError("GEMINI_API_KEY not found in .env")
os.environ["GOOGLE_API_KEY"] = gemini_key

# -------------------------------
# 2. Load FAISS VectorStore (if exists)
# -------------------------------
faiss_path = "faiss_index"
embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
loaded_vectorstore = FAISS.load_local(faiss_path, embeddings, allow_dangerous_deserialization=True)

# -------------------------------
# 3. Define Pydantic Schema
# -------------------------------
class Document(BaseModel):
    file_from_url: Optional[str] = None
    file_from_content: Optional[str] = None
    file_from_content_name: Optional[str] = None

    @model_validator(mode="after")
    def check_file_source(self):
        if not (self.file_from_url or self.file_from_content):
            raise ValueError("Either file_from_url or file_from_content must be provided")
        return self


class Signer(BaseModel):
    email: str
    first_name: Optional[str] = None
    last_name: Optional[str] = None


class SignatureRequest(BaseModel):
    signers: List[Signer]
    documents: List[Document]
    subject: str = Field(default="Signature Request")
    message: str = Field(default="Please sign the attached document.")


# -------------------------------
# 4. Set up Parser, Prompt, and Chain
# -------------------------------
parser = PydanticOutputParser(pydantic_object=SignatureRequest)

prompt = ChatPromptTemplate.from_template("""
You are a helpful assistant to create a Signature Request payload.
Follow these rules strictly:

1. NEVER make up or hallucinate values.
2. If a required field is missing, set it to null.
3. Optional fields may be skipped if not provided.
4. Only return valid JSON following the schema.

{format_instructions}

User input:
{user_input}
""")

llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro", temperature=0)
chain = prompt | llm | parser

# -------------------------------
# 5. Helper Functions
# -------------------------------
def extract_name_from_email(email: str):
    """Extract first and last names from email if possible."""
    name_part = email.split("@")[0]
    parts = name_part.replace(".", " ").split()
    first = parts[0].capitalize() if parts else None
    last = parts[1].capitalize() if len(parts) > 1 else None
    return first, last

def fill_missing_fields(partial_data: dict):
    """Only ask for missing required fields."""
    completed = partial_data.copy()

    # Signers
    if not completed.get("signers"):
        email = input("Signer email: ").strip()
        first, last = extract_name_from_email(email)
        completed["signers"] = [{"email": email, "first_name": first, "last_name": last}]

    # Documents
    if not completed.get("documents"):
        url = input("Document URL (or leave blank): ").strip() or None
        content, name = None, None
        if not url:
            content = input("Paste file content (optional): ").strip() or None
            if content:
                name = input("File name for this content: ").strip() or "document.txt"
        completed["documents"] = [{
            "file_from_url": url,
            "file_from_content": content,
            "file_from_content_name": name
        }]

    # Optional fields with defaults
    completed["subject"] = completed.get("subject") or "Default Subject"
    completed["message"] = completed.get("message") or "Default Message"
    completed["redirect_url"] = completed.get("redirect_url") or None

    return completed

def safe_invoke(user_input: str):
    """Try structured parse, then fill missing fields if needed."""
    parsed_data = {}
    try:
        parsed = chain.invoke({
            "user_input": user_input,
            "format_instructions": parser.get_format_instructions(),
        })
        parsed_data = parsed.dict() if isinstance(parsed, SignatureRequest) else parsed
    except OutputParserException as e:
        print("\n⚠️ Parsing failed. Attempting to recover partial data...\n")
        try:
            parsed_data = json.loads(e.llm_output.strip().split("\n")[-1])
        except Exception:
            print("No structured JSON found. Starting fresh.")
            parsed_data = {}

    # Now only ask for missing required fields
    final_data = fill_missing_fields(parsed_data)
    return SignatureRequest(**final_data)

from pydantic import ValidationError

def validate_partial(data: dict):
    """Try to validate, return (ok, result_or_missing_fields)."""
    try:
        return True, SignatureRequest(**data)
    except ValidationError as e:
        missing = []
        for err in e.errors():
            if err["type"] == "value_error":
                # This is triggered by our custom @model_validator
                missing.append("documents[0].file_from_url or documents[0].file_from_content")
            else:
                field = ".".join(str(x) for x in err["loc"])
                missing.append(field)
        return False, missing

followup_prompt = ChatPromptTemplate.from_template("""
You are helping build a Signature Request payload.

The current payload is incomplete.
These fields are still missing: {missing_fields}

Ask the user **one clear question** to get the required info.
""")


# -------------------------------
# 3. Interactive builder
# -------------------------------
def merge_data(accumulated: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Any]:
    """Merge new parsed fields into accumulated data."""
    for k, v in new.items():
        if not v:
            continue
        if isinstance(v, list):
            accumulated.setdefault(k, [])
            accumulated[k].extend([item for item in v if item not in accumulated[k]])
        else:
            accumulated[k] = v
    return accumulated


def interactive_payload_builder(user_input: str, llm, schema: BaseModel):
    accumulated_data = {}
    required_fields = list(schema.model_fields.keys())

    followups = {
        "signers": "Who needs to sign this document? (please provide emails)",
        "documents": "Which document(s) should be signed? (provide file URL or content)"
    }

    while True:
        missing = [f for f in required_fields if not accumulated_data.get(f)]
        if not missing:
            break

        field = missing[0]
        question = followups.get(field, f"Please provide {field}: ")
        user_answer = input(f"🤖 {question}\nYou: ").strip()

        if field == "signers":
            # parse emails manually, no LLM needed
            emails = [e.strip() for e in user_answer.split(",") if "@" in e]
            signers = []
            for email in emails:
                first, last = extract_name_from_email(email)
                signers.append({"email": email, "first_name": first, "last_name": last})
            accumulated_data["signers"] = signers

        elif field == "documents":
            if user_answer.lower().startswith("http"):
                accumulated_data["documents"] = [{"file_from_url": user_answer}]
            else:
                accumulated_data["documents"] = [{"file_from_content": user_answer, "file_from_content_name": "manual.txt"}]

        else:
            # fallback to LLM for complex fields
            response = llm.invoke(
                f"Convert this user request into JSON for {schema.__name__}. User: {user_answer}"
            )
            try:
                parsed = json.loads(response.content)
                accumulated_data = merge_data(accumulated_data, parsed)
            except Exception:
                accumulated_data[field] = user_answer

    return schema(**accumulated_data)


# -------------------------------
# 4. Run
# -------------------------------
if __name__ == "__main__":
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-pro", temperature=0)
    user_input = "Create a request to sign a document. Signer email: test@example.com"
    result = interactive_payload_builder(user_input, llm, SignatureRequest)

    print("\n✅ Final Payload:")
    print(result.model_dump_json(indent=2))