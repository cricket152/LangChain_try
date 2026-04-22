from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_community.document_loaders import CSVLoader

vector_stores=InMemoryVectorStore(
    embedding=DashScopeEmbeddings()
)

loader=CSVLoader(
    file_path="./data/ctflearning.csv",
    encoding="utf-8",
    source_column="source"
)

doc=loader.load()

vector_stores.add_documents(
    documents=doc,
    ids=["id"+str(i) for i in range(1,len(doc)+1)]
)

vector_stores.delete(ids=["id1","id2"])

result=vector_stores.similarity_search("CTF难度简不简单呀？",k=2)
print(result)