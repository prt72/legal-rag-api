from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from typing import Optional  # NEW

app = FastAPI(title="Legal RAG API")


class QueryRequest(BaseModel):
    question: str
    # NEW: Allows filtering by specific contract
    contract_filter: Optional[str] = None


load_dotenv()
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma(persist_directory="./chroma_db",
                     embedding_function=embedding_model)
llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)

system_prompt = (
    "You are an AI assistant for question-answering tasks. "
    "Use the following pieces of retrieved context to answer the question. "
    "If you don't know the answer, just say that you don't know. "
    "Keep the answer concise and professional."
    "\n\n"
    "{context}"
)
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])

question_answer_chain = create_stuff_documents_chain(llm, prompt)


@app.post("/chat")
async def chat(request: QueryRequest):
    # 1. Setup search kwargs based on filter
    search_kwargs = {"k": 4}
    if request.contract_filter:
        # ChromaDB metadata filter
        search_kwargs["filter"] = {"source": request.contract_filter}

    # 2. Create a custom retriever
    retriever = vectorstore.as_retriever(search_kwargs=search_kwargs)

    # 3. Build the chain dynamically
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
    response = rag_chain.invoke({"input": request.question})

    # 4. Extract passages and filenames
    sources = []
    for doc in response.get("context", []):
        source_path = doc.metadata.get("source", "Unknown")
        filename = source_path.replace('\\', '/').split('/')[-1]

        # NEW: Return the actual text passage!
        sources.append({
            "contract_name": filename,
            "passage_text": doc.page_content
        })

    # Remove duplicates based on the passage text
    unique_sources = []
    seen = set()
    for source in sources:
        if source["passage_text"] not in seen:
            unique_sources.append(source)
            seen.add(source["passage_text"])

    return {
        "question": request.question,
        "answer": response["answer"],
        "citations": unique_sources  # Now returns both filename and text
    }


@app.get("/")
def health_check():
    return {"status": "API is running!"}
