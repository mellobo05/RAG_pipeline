#Using langchain 
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

#1.Load PDF
loader = PyPDFLoader("Nike_Financial_Report.pdf")
documents = loader.load()

#2.Chunk 
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1024,
    chunk_overlap=128,
)
chunks = splitter.split_documents(documents)

#3+4 Embed + store in FAISS( Langchain handles both in one line)
"""
In LangChain, FAISS.from_documents is a convenience constructor that:
Takes your raw documents (a list of Document objects).
Embeds them using the embedding function you pass (e.g. OpenAIEmbeddings()).
Builds a FAISS index from those embeddings.
Returns a FAISS vector store that you can use for similarity search / retrieval.
"""
embeddings = HuggingFaceEmbeddings(model_name= "sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(chunks, embeddings)

#Save
vectorstore.save_local("nike_faiss_index")
print(f"Indexed {len(chunks)} chunks")
