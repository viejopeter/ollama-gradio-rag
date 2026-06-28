from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

from config import settings
from models import get_llm, get_embeddings


# Simple global variables to cache the last processed PDF
_cached_file_path = None
_cached_vectorstore = None


def build_vectorstore(file_path: str):
    global _cached_file_path, _cached_vectorstore

    # If this exact file path was already processed, return the cached database
    if file_path == _cached_file_path and _cached_vectorstore is not None:
        return _cached_vectorstore

    # Step 1: Load the PDF document
    loader = PyPDFLoader(file_path)
    documents = loader.load()

    # Step 2: Split the document into smaller text chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    chunks = splitter.split_documents(documents)

    # Step 3: Embed the chunks and store them in the Chroma vector database
    vectorstore = Chroma.from_documents(chunks, get_embeddings())

    # Save to cache so we don't repeat this slow process on the next question
    _cached_file_path = file_path
    _cached_vectorstore = vectorstore
    return vectorstore


def answer_question(file_path: str, query: str) -> str:
    # Build or retrieve the vector database
    vectorstore = build_vectorstore(file_path)
    
    # Configure the retriever to find the top 4 most relevant chunks
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    # Define the template for asking the LLM questions
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Answer the question using the provided context only. "
            "If the answer is not in the document, say you do not know. "
            "Context: {context}"
        ),
        ("human", "{input}")
    ])

    # Combine retriever, prompt, and LLM into a RAG (Retrieval-QA) chain
    qa_chain = create_stuff_documents_chain(get_llm(), prompt)
    rag_chain = create_retrieval_chain(retriever, qa_chain)

    # Ask the question
    response = rag_chain.invoke({"input": query})
    return response["answer"]