from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint


#load saved index
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.load_local(
    "nike_faiss_index",
    embeddings,
    allow_dangerous_deserialization=True,
)

#Retriever - Top 5 chunks
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

#LLM 
base_llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Meta-Llama-3-8B-Instruct",
    temperature = 0.1,
    max_new_tokens = 512,
)
llm = ChatHuggingFace(llm= base_llm)

#RAG chain 
qa_chain = RetrievalQA.from_chain_type(
    llm = llm,
    retriever = retriever,
    return_source_documents= True # shows which chunks were used
)

#chatloop
while True:
    query = input("You: ")
    if query.lower() == "exit":
        break
    result = qa_chain.invoke({"query": query})
    print(f"\n {result['result']}\n")