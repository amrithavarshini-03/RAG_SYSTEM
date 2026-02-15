import os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import ollama

# ==============================
# Configuration
# ==============================
DATA_FOLDER = "data"
TOP_K = 3
CONFIDENCE_THRESHOLD = 0.15
MODEL_NAME = "phi3"   # Change if needed

# ==============================
# Load and Chunk Documents
# ==============================
def load_documents():
    documents = []
    sources = []

    for file in os.listdir(DATA_FOLDER):
        filepath = os.path.join(DATA_FOLDER, file)

        if file.endswith(".txt"):
            with open(filepath, "r", encoding="utf-8") as f:
                text = f.read()

                # Split into chunks by paragraph
                chunks = [
                    chunk.strip()
                    for chunk in text.split("\n\n")
                    if chunk.strip()
                ]

                documents.extend(chunks)
                sources.extend([file] * len(chunks))

    return documents, sources

# ==============================
# Main RAG System
# ==============================
def main():
    print("\n🔎 Initializing Enterprise RAG Assistant...")
    print("Loading knowledge base...\n")

    documents, sources = load_documents()

    if not documents:
        print("❌ No documents found in data folder.")
        return

    # Create TF-IDF Vectorizer
    vectorizer = TfidfVectorizer()
    doc_vectors = vectorizer.fit_transform(documents)

    print("✅ Knowledge base loaded successfully.")
    print("You can now ask questions across all 4 domains.")
    print("Type 'exit' to quit.\n")

    while True:
        user_query = input("💬 Ask your question: ")

        if user_query.lower() == "exit":
            print("👋 Exiting assistant.")
            break

        # Convert query to vector
        query_vector = vectorizer.transform([user_query])

        # Compute similarity
        similarities = cosine_similarity(query_vector, doc_vectors)

        # Get Top-K results
        top_indices = similarities.argsort()[0][-TOP_K:][::-1]
        top_scores = similarities[0][top_indices]

        # Calculate confidence (average similarity)
        confidence_score = float(np.mean(top_scores))

        if confidence_score < CONFIDENCE_THRESHOLD:
            print("\n⚠ No sufficiently relevant information found.")
            print(f"Confidence Score: {confidence_score:.2f}\n")
            continue

        # Retrieve context
        retrieved_chunks = [documents[i] for i in top_indices]
        retrieved_sources = [sources[i] for i in top_indices]

        context = "\n".join(retrieved_chunks)

        # Create prompt
        prompt = f"""
You are an enterprise AI assistant.
Answer the question using ONLY the provided context.
If the answer is not in the context, say that information is not available.

Context:
{context}

Question:
{user_query}
"""

        # Generate answer using Ollama
        response = ollama.chat(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}]
        )

        answer = response["message"]["content"]

        # Display output
        print("\n📌 Answer:")
        print(answer)

        print("\n📄 Sources Used:")
        for src in set(retrieved_sources):
            print(f"- {src}")

        print(f"\n🔢 Confidence Score: {confidence_score:.2f}")
        print("-" * 60)

# ==============================
# Run Program
# ==============================
if __name__ == "__main__":
    main()