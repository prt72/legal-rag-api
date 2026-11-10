import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# 1. Load your Groq API key
load_dotenv()

# 2. Connect to the Database we just built
print("Connecting to ChromaDB...")
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma(persist_directory="./chroma_db",
                     embedding_function=embedding_model)

# 3. Set up the LLM (Using Llama 3.1 on Groq - it's free and insanely fast)
print("Waking up the LLM...")
llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)

# 4. Create the Prompt (Telling the LLM how to behave)
system_prompt = (
    "You are an AI assistant for question-answering tasks. "
    "Use the following pieces of retrieved context to answer the question. "
    "If you don't know the answer, just say that you don't know. "
    "Keep the answer concise and professional."
    "\n\n"
    "{context}"
)
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{input}"),
    ]
)

# 5. Build the RAG Chain
question_answer_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(
    vectorstore.as_retriever(), question_answer_chain)

# 6. Ask a question!
print("\n--- Testing the RAG System ---")
question = "What are the requirements for crypto exchanges in Malaysia?"
print(f"Question: {question}\n")

response = rag_chain.invoke({"input": question})
print(f"Answer: {response['answer']}")
