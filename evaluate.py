import json
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

print("Loading embedding model and database...")
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma(persist_directory="./chroma_db",
                     embedding_function=embedding_model)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

print("Loading CUAD annotations...")
# Make sure this path is correct based on your folder structure!
with open('./data/CUAD_v1/CUAD_v1.json', 'r', encoding='utf-8') as f:
    cuad_data = json.load(f)

hits = 0
total = 0

print("Running evaluation (Recall@4)...")
# We test 50 questions
for contract in cuad_data['data'][:50]:
    for qa in contract['paragraphs'][0]['qas']:
        if qa['is_impossible']:
            continue

        question = qa['question']
        ground_truth_answer = qa['answers'][0]['text'].lower().strip()

        # Retrieve top 4 chunks
        docs = retriever.invoke(question)

        # Check if the answer is inside the retrieved chunks
        found = False
        for doc in docs:
            if ground_truth_answer in doc.page_content.lower():
                found = True
                break

        if found:
            hits += 1
        total += 1

print(f"Total Questions Tested: {total}")
print(f"Hits: {hits}")
print(f"Recall@4 Accuracy: {(hits/total)*100:.2f}%")
