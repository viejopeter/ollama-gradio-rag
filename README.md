# Local PDF RAG Chatbot

An educational, 100% local Retrieval-Augmented Generation (RAG) chatbot web application built using **Gradio**, **LangChain**, and **Ollama**.

This project is designed as a learning resource to understand the fundamentals of RAG, text processing, embedding vectorization, and building interactive web interfaces for AI models.

---

## 🚀 Key Features

* **100% Local and Private:** Your uploaded PDFs never leave your machine.
* **No Network Latency:** Ollama runs on your local machine, avoiding serverless cloud API cold starts.
* **Vector Store Caching:** The app intelligently caches the vector database so the PDF is loaded and embedded **only once**, reducing follow-up question times from minutes to seconds.
* **Clean & Documented:** Every file contains rich inline comments explaining the fundamental concepts.

---

## 🛠️ Tech Stack

* **Gradio:** For constructing the web application UI.
* **LangChain:** For orchestrating the Document loaders, Text splitters, Prompt templates, and Retrieval chains.
* **Chroma DB:** An in-memory vector database used to store and query text embeddings.
* **Ollama:** To host and run the LLM and Embedding models locally.

---

## 📋 Prerequisites

Before running the application, make sure you have:

1. [Ollama](https://ollama.com/) installed and running on your system.
2. The required local models downloaded:
   ```bash
   # Download the LLM chat model
   ollama pull gemma4:e2b
   
   # Download the dedicated text embedding model
   ollama pull nomic-embed-text
   ```

---

## 🏃 Getting Started

### 1. Installation

You can install the dependencies using standard `pip` or using `uv`:

**Using standard pip:**
```bash
pip install -r requirements.txt
```

**Using uv:**
```bash
# Install dependencies
uv sync
```

### 2. Configuration (`.env`)

Configure the application by modifying the variables in the `.env` file:
```env
API_KEY=ollama
API_BASE_URL=http://localhost:11434/v1
CHAT_MODEL=gemma4:e2b
EMBEDDING_MODEL=nomic-embed-text

TEMPERATURE=0.3
MAX_TOKENS=256
CHUNK_SIZE=1000
CHUNK_OVERLAP=50
SERVER_NAME=0.0.0.0
SERVER_PORT=7860
```
*Note: If no `.env` file is present, the app will automatically default to the local Ollama settings above.*

### 3. Launching the App

Run the Gradio web server:
```bash
uv run python app.py
```

Once launched, open the local URL in your browser (usually `http://localhost:7860`).

---

## 📁 Project Structure

Here is how the project files are organized:

* 📄 **[app.py](file:///home/codeinfra/projects/tests/gradio-course/app.py)**  
  Handles the Gradio user interface creation, file upload handling, and server deployment.
* 📄 **[rag_pipeline.py](file:///home/codeinfra/projects/tests/gradio-course/rag_pipeline.py)**  
  Contains the core RAG logic: loading PDFs, splitting them into chunks, embedding vectors, building/caching the database, and retrieving context to answer queries.
* 📄 **[models.py](file:///home/codeinfra/projects/tests/gradio-course/models.py)**  
  Defines the functions to initialize the LLM chat client (`gemma4:e2b`) and the embeddings client (`nomic-embed-text`) using OpenAI-compatible endpoints.
* 📄 **[config.py](file:///home/codeinfra/projects/tests/gradio-course/config.py)**  
  Manages configuration variables from the `.env` file and defines fallback default values.
* 📄 **[test_document.pdf](file:///home/codeinfra/projects/tests/gradio-course/test_document.pdf)**  
  A basic 1-page PDF document about Machine Learning fundamentals to test your installation.
