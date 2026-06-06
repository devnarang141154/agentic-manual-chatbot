import json
import os
from dotenv import load_dotenv
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from groq import Groq

load_dotenv()

# STEP 1 — LOAD COMBINED CONTENT

print("Loading combined content...")
print("=" * 40)

with open("combined_content.json", "r") as f:
    all_content = json.load(f)

print(f"✅ Loaded {len(all_content)} pages of content")


# STEP 2 — CHUNK THE CONTENT

print("\nChunking content...")

# This splits text into overlapping chunks
# chunk_size = max characters per chunk
# chunk_overlap = how many characters overlap between chunks
# overlap helps so answers don't get cut off at chunk boundaries
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = []
chunk_metadata = []

for page_num, page_data in all_content.items():
    content = page_data["content"]
    page_type = page_data["type"]

    # Split this page's content into chunks
    page_chunks = splitter.split_text(content)

    for chunk in page_chunks:
        if chunk.strip():  # only add non-empty chunks
            chunks.append(chunk)
            chunk_metadata.append({
                "page": str(page_num),
                "type": page_type
            })

print(f"✅ Created {len(chunks)} chunks from {len(all_content)} pages")


# STEP 3 — CREATE VECTOR DATABASE

print("\nSetting up ChromaDB...")

# Create a local ChromaDB database
client = chromadb.PersistentClient(path="./vectordb")

# Delete collection if it exists (fresh start)
try:
    client.delete_collection("manual")
except:
    pass

# Create new collection
collection = client.create_collection("manual")
print("✅ ChromaDB collection created")


# STEP 4 — EMBED AND STORE CHUNKS

print("\nEmbedding and storing chunks...")
print("(This may take 5-10 minutes...)")

# Set up embeddings using Ollama
embeddings_model = OllamaEmbeddings(model="nomic-embed-text")

# Process in batches of 50
batch_size = 50
total_batches = len(chunks) // batch_size + 1

for i in range(0, len(chunks), batch_size):
    batch_chunks = chunks[i:i + batch_size]
    batch_metadata = chunk_metadata[i:i + batch_size]
    batch_ids = [f"chunk_{j}" for j in range(i, i + len(batch_chunks))]

    # Generate embeddings for this batch
    batch_embeddings = embeddings_model.embed_documents(batch_chunks)

    # Store in ChromaDB
    collection.add(
        embeddings=batch_embeddings,
        documents=batch_chunks,
        metadatas=batch_metadata,
        ids=batch_ids
    )

    current_batch = i // batch_size + 1
    print(f"  ✅ Batch {current_batch}/{total_batches} stored")

print(f"✅ All {len(chunks)} chunks embedded and stored!")


# STEP 5 — TEST THE RAG PIPELINE

print("\nTesting RAG pipeline...")
print("=" * 40)

# Set up Groq
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def ask_manual(question):
    print(f"\n❓ Question: {question}")

    # Step 1 — embed the question
    question_embedding = embeddings_model.embed_query(question)

    # Step 2 — find most relevant chunks
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=3  # get top 3 most relevant chunks
    )

    # Step 3 — build context from retrieved chunks
    context = ""
    for i, doc in enumerate(results["documents"][0]):
        page = results["metadatas"][0][i]["page"]
        context += f"[Page {page}]: {doc}\n\n"

    # Step 4 — send to Groq with context
    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "system",
                "content": """You are a helpful maintenance manual assistant.
Answer questions using ONLY the provided manual content.
If the answer is not in the provided content, say 'I could not find this information in the manual.'
Always mention which page the information came from."""
            },
            {
                "role": "user",
                "content": f"""Manual content:
{context}

Question: {question}"""
            }
        ]
    )

    answer = response.choices[0].message.content
    print(f"💬 Answer: {answer}")
    print(f"\n📚 Sources used:")
    for i, doc in enumerate(results["documents"][0]):
        page = results["metadatas"][0][i]["page"]
        print(f"  Page {page}: {doc[:100]}...")

    return answer

# Test with 3 questions
ask_manual("What is the maintenance schedule for the forklift?")
ask_manual("How do I troubleshoot the hydraulic system?")
ask_manual("What are the safety rules for operating the forklift?")

print("\n" + "=" * 40)
print("✅ Phase 6 Complete!")
print("Your RAG pipeline is working!")