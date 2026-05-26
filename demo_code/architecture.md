# Package Architecture

**Goal:** Migrating from a deterministic chatbot to an LLM-based RAG chatbot. We want the model to be flexible but 
only when it cannot find what it needs in the knowledge base.

---

## Core requirements:
* **RAG-faithful**, we want to ensure that each KB chunk is relevant and utilised by the LLM.
* **Self-contained**, the chatbot must stay on topic and only be used for questions about its purpose.
* **PII-safe**, anonymising sensitive information to protect sovereign requirements
* **Open-source** backend

## Pipeline Flow
1. Retrieval: leverage *Qdrant* hybrid search on a simple, local RAG database
2. Generation: link KB chunks to an *OpenRouter* endpoint using *LlamaIndex* as a shim