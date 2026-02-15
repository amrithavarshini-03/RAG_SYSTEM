# Enterprise Knowledge Assistant using RAG

## 📌 Project Overview

This project implements a Retrieval-Augmented Generation (RAG) based AI assistant that retrieves relevant information from internal documents and generates grounded responses using a Large Language Model (LLM).

The system prevents hallucination by injecting context retrieved from authorized knowledge sources before generating answers.

---

## 🎯 Objective

The main objective is to:

- Improve contextual accuracy
- Reduce hallucination
- Avoid expensive model fine-tuning
- Provide source citation for generated answers
- Implement confidence scoring to prevent unreliable responses

---

## 🏗 Architecture

1. Load internal knowledge documents (4 use cases)
2. Split text into chunks
3. Convert text into vectors using TF-IDF
4. Accept user query
5. Compute cosine similarity
6. Retrieve Top-K relevant chunks
7. Apply confidence threshold
8. Inject retrieved context into LLM
9. Generate grounded answer
10. Display sources and confidence score

---

## 📂 Use Cases Covered

1. Internal Employee Knowledge Base
2. Technical Documentation Support
3. Customer Support Ticket Autocomplete
4. Legal and Compliance Document Audit

---

## 🛠 Technologies Used

- Python
- Scikit-learn (TF-IDF Vectorizer, Cosine Similarity)
- NumPy
- Ollama (Llama3 model)
- Retrieval-Augmented Generation (RAG)

---

## 📁 Project Structure

RAG-Enterprise-Assistant/
│
├── data/
│   ├── employee_kb.txt
│   ├── technical_docs.txt
│   ├── support_tickets.txt
│   └── legal_compliance.txt
│
├── rag_system.py
├── requirements.txt
└── README.md

---

## ▶ How to Run

1. Install dependencies:

pip install -r requirements.txt

2. Make sure Ollama is running locally:

ollama run llama3

3. Run the application:

python rag_system.py

4. Ask questions related to any of the four use cases.

---

## 🔍 Features

- Automatic domain detection
- Top-K retrieval (K=3)
- Confidence scoring using similarity threshold
- Context-grounded LLM responses
- Source attribution
- Reduced hallucination

---

## 🔢 Confidence Score

The system calculates the average similarity score of the Top-K retrieved chunks.

If the score is below threshold, the system does not generate an answer.

---

## 🚀 Future Improvements

- Replace TF-IDF with semantic embeddings
- Integrate FAISS for scalable vector storage
- Deploy as web application
- Add PDF ingestion
- Implement conversational memory

---

## 📌 Conclusion

This project demonstrates how Retrieval-Augmented Generation can transform a general-purpose LLM into a domain-specific assistant capable of delivering reliable, context-aware, and grounded responses.