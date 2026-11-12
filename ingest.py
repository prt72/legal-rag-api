import os
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()

# 1. Load the 743 Legal Contracts
print("Loading legal contracts...")
# THIS is the line you missed: pointing to full_contract_txt

# Change this block in ingest.py
loader = DirectoryLoader(
    './data/CUAD_v1/full_contract_txt',
    glob="**/*.txt",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"}  # <--- THIS IS THE MAGIC LINE
)

documents = loader.load()[:20]  # ONLY INGEST 20 CONTRACTS FOR RENDER
print(f"Loaded {len(documents)} legal contracts.")

# 2. Chunk the Documents
print("Splitting contracts into chunks...")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    # This tells it to prioritize splitting at sentence ends!
    separators=["\n\n", "\n", ". ", " ", ""]
)
chunks = text_splitter.split_documents(documents)
print(f"Split into {len(chunks)} chunks.")

# 3. Embed and Store
print("Creating embeddings and saving to ChromaDB...")
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="./chroma_db"
)
print("Success! Legal Database created.")
