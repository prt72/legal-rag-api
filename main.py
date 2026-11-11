from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# 1. Setup the App
app = FastAPI(title="Fintech RAG API")

# 2. Define the input data format (Pydantic)


class QueryRequest(BaseModel):
    question: str


# 3. Load everything ONCE at startup so it's fast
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
rag_chain = create_retrieval_chain(
    vectorstore.as_retriever(), question_answer_chain)

# 4. Create the API Endpoint


@app.post("/chat")
async def chat(request: QueryRequest):
    response = rag_chain.invoke({"input": request.question})

    # Extract the source filenames from the retrieved chunks
    sources = []
    for doc in response.get("context", []):
        # Get the filename from the metadata
        source = doc.metadata.get("source", "Unknown")
        sources.append(source)

    # Remove duplicates
    unique_sources = list(set(sources))

    return {
        "question": request.question,
        "answer": response["answer"],
        "sources": unique_sources  # <--- NOW YOU HAVE CITATIONS!
    }

# 5. A simple health check endpoint


@app.get("/")
def health_check():
    return {"status": "API is running!"}
