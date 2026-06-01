from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from document_loader import load_all_doc
from langchain_chroma import Chroma
docs=load_all_doc('data')



txt_splitter=RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=40
)

chunks=txt_splitter.split_documents(docs)

embeddings=HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
vectorstore=Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

print(type(vectorstore))
print("Vector Db created")
