from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from document_loader import load_all_doc

CHROMA_PATH = './chroma_db'
DATA_DIR = 'data'

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vectorstore = Chroma(
    persist_directory=CHROMA_PATH,
    embedding_function=embeddings
)

def build_vector_db():
    docs = load_all_doc(DATA_DIR)
    splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
    chunks = splitter.split_documents(docs)
    Chroma.from_documents(embedding=embeddings, persist_directory=CHROMA_PATH, documents=chunks)
    print("Vector DB Built")

def retrieve(query: str, k: int = 3) -> str:
    result = vectorstore.similarity_search(query=query, k=k)
    return "\n\n".join(doc.page_content for doc in result) if result else ""