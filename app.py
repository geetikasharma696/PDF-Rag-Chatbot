import os
from dotenv import load_dotenv
from google import genai
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

gemini_client = genai.Client(api_key=api_key)
from pypdf import PdfReader
from pathlib import Path

# Step 1: PDF file location
pdf_path = Path("data/RAG_Practice_Notes_Python_DBMS_Java.pdf")

# Step 2: Check whether PDF exists
if not pdf_path.exists():
    print("PDF file not found!")
else:
    # Step 3: Read PDF
    reader = PdfReader(pdf_path)

    print("PDF successfully loaded!")
    print("Total pages:", len(reader.pages))

    # Step 4: Extract text from all pages
    extracted_text = ""

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        extracted_text += text + "\n"

        print(f"Page {page_number} extracted successfully.")

    # Step 5: Save extracted text
    output_path = Path("extracted_text.txt")
    output_path.write_text(extracted_text, encoding="utf-8")

    print("\nText extraction completed!")
    print("Extracted text saved in:", output_path)

    print("\nFirst 500 characters:")
    print(extracted_text[:500])

# Step 6: Split extracted text into chunks

chunk_size = 500
chunk_overlap = 50

chunks = []

start = 0

while start < len(extracted_text):
    end = start + chunk_size

    chunk = extracted_text[start:end]
    chunks.append(chunk)

    start = end - chunk_overlap

# Display chunk information
print("\nTotal chunks created:", len(chunks))

for i, chunk in enumerate(chunks, start=1):
    print(f"\nChunk {i}:")
    print(chunk[:100])

# Step 7: Generate embeddings

from sentence_transformers import SentenceTransformer

print("\nLoading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

print("Embedding model loaded successfully!")

# Convert chunks into numerical vectors
embeddings = model.encode(chunks)

print("\nEmbeddings generated successfully!")
print("Total embeddings:", len(embeddings))
print("Dimensions of each embedding:", len(embeddings[0]))

# Step 8: Store embeddings in ChromaDB

import chromadb

print("\nCreating ChromaDB collection...")

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="pdf_documents"
)

# Store chunks and their embeddings
collection.add(
    ids=[str(i) for i in range(len(chunks))],
    documents=chunks,
    embeddings=embeddings.tolist()
)

print("Documents stored in ChromaDB successfully!")
print("Total stored documents:", collection.count())

# Step 9: Retrieve relevant information

question = "Who is the Prime Minister of Japan?"
print("\nUser Question:", question)

# Convert user question into embedding
question_embedding = model.encode(question).tolist()

# Search for relevant chunks in ChromaDB
results = collection.query(
    query_embeddings=[question_embedding],
    n_results=3
)

print("\nRelevant information retrieved:")

for i, document in enumerate(results["documents"][0], start=1):
    print(f"\nResult {i}:")
    print(document)


# Combine retrieved documents into one context
context = "\n\n".join(results["documents"][0])

# Create prompt for Gemini
prompt = f"""
You are a helpful PDF Question Answering Assistant.

Answer the question using ONLY the information
provided in the context below.

If the answer is not available in the context,
say: "The information is not available in the PDF."

Context:
{context}

Question:
{question}

Answer:
"""

print("\nContext prepared for Gemini!")
print(prompt)

# Convert question into embedding
question_embedding = model.encode(question).tolist()

# Search ChromaDB
results = collection.query(
    query_embeddings=[question_embedding],
    n_results=3
)

print("\nRelevant information retrieved:")

for i, document in enumerate(results["documents"][0], start=1):
    print(f"\nResult {i}:")
    print(document)

# Step 10: Prepare context for answer generation

context = "\n\n".join(results["documents"][0])

prompt = f"""
You are a helpful PDF Question Answering Assistant.

Answer the question using ONLY the information
provided in the context below.

If the answer is not available in the context,
say: "The information is not available in the PDF."

Context:
{context}

Question:
{question}

Answer:
"""

print("\nPrompt prepared successfully!")
print("\nPrompt:")
print(prompt)

# Send prompt to Gemini
response = gemini_client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=prompt
)

# Display AI-generated answer
print("\n========== RAG CHATBOT ANSWER ==========")
print(response.text)

# Close Gemini client
gemini_client.close()