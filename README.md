# 🚀 RAG Recipe Assistant (Production Ready)

Advanced LangChain-powered Retrieval Augmented Generation system combining vector search with large language models. This is the **production-ready** solution providing intelligent recipe assistance with full observability.

## Key Features

- **🧠 LangChain Integration**: Structured prompts, chains, and memory
- **📊 LangSmith Tracing**: Complete observability and debugging
- **🔒 Pydantic Models**: Type safety and data validation
- **🗄️ Vector Search**: Semantic similarity using FAISS
- **🔄 Database Agnostic**: Migrate to Pinecone/PostgreSQL/ChromaDB
- **🎯 Multi-modal Search**: Title, ingredient, and hybrid search
- **📈 Confidence Scoring**: Quality assessment for all responses

## Quick Start

```bash
# Clone repository
git clone https://github.com/yourusername/recipe_assistant.git
cd recipe_assistant

# Create .env file with credentials
      - OPENAI_API_KEY
      - LANGCHAIN_TRACING_V2
      - LANGCHAIN_API_KEY
      - LANGCHAIN_PROJECT

# Download and save in dataset/ file https://recipenlg.cs.put.poznan.pl/

# Create a container
docker-compose up --build
```

---

# 📊 LangSmith Observability

Every RAG interaction is automatically traced in LangSmith for:

- **Performance Monitoring**: Track latency, token usage, costs
- **Quality Assessment**: Evaluate response quality and relevance
- **Debugging**: Inspect retrieval results and prompt performance
- **A/B Testing**: Compare different models and strategies

View traces at: https://smith.langchain.com/

---

# EMBEDDING MODEL EVALUATION
📊 Results:
Best model for current task: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2