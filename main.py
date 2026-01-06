from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_openai import OpenAIEmbeddings
from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore

pdf_path=Path(__file__).parent / "microbesrelatedstuff.pdf"


file_path = pdf_path
loader = PyPDFLoader(file_path)
docs=loader.load();

text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=300)
texts = text_splitter.split_documents(documents=docs)

embeddings = OllamaEmbeddings(
    model="nomic-embed-text",base_url="http://localhost:11434/"
    # With the `text-embedding-3` class
    # of models, you can specify the size
    # of the embeddings you want returned.
    # dimensions=1024
)


vector_store = QdrantVectorStore.from_documents(
   
    documents=texts,
    embedding=embeddings,
    collection_name="learning_rag",
    url="http://localhost:6333"
)

print("indexing of document is done....")