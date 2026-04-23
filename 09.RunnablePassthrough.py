import os
from xml.dom.minidom import Document
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_community.document_loaders import CSVLoader
from langchain_chroma.vectorstores import Chroma

def format_func(docs : list[Document]):
    if not docs:
        return "没有找到参考资料"
    
    formatted_str="["
    for doc in docs:
        formatted_str+=doc.page_content+","
    formatted_str=formatted_str[:-1]+"]"

    return formatted_str

def print_prompt(prompt):
    print(prompt.to_string())
    print("="*20)
    return prompt

#初始化提示词内容
prompt=ChatPromptTemplate.from_messages(
    [
        ("system", "请严格根据参考资料的内容给予简洁、准确、标准的答复，无需进行额外分析，参考资料：{context}"),
        ("human","用户提问：{input}")
    ]
)

load_dotenv()
api_key=os.getenv("DEEPSEEK_API_KEY")
api_base_url=os.getenv("DEEPSEEK_BASE_URL")
model=ChatOpenAI(model="deepseek-chat", api_key=api_key,base_url=api_base_url,temperature=0)

#内存存储向量
vector_stores=InMemoryVectorStore(
    embedding=DashScopeEmbeddings()
)

vector_stores.add_texts(
    ["打ICPC享美好人生","ICPC也太简单了吧简直有手就行","CTF比赛要被AI取代了","CTF不如ICPC"]
)

query="我要去打CTF还是ICPC呢？"

#将RAG检索导入对话链
retriever=vector_stores.as_retriever(search_kwargs={"k":2})

chain={"input":RunnablePassthrough(), "context":retriever | format_func} | prompt | print_prompt | model | StrOutputParser()

res=chain.invoke(query) 

print(res)