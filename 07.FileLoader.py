from langchain_community.document_loaders import JSONLoader,TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# loader=JSONLoader(
#     file_path="./data/stu.json",
#     jq_schema=".score.Chinese",
#     text_content=False
# )

# document=loader.load()
# print(type(document))
# print(str(document))

loader=TextLoader(
    file_path="./data/ILoveU.txt",
    encoding="utf-8"
)

document=loader.load()

#txt文件分割器
splitter=RecursiveCharacterTextSplitter(
    chunk_size=30,#分段的最大字符数
    chunk_overlap=2,#分段之间允许重叠的最大字符数
    separators=["\n\n","\n","。",".","!","?"," ", ""],
    length_function=len
)

split_document=splitter.split_documents(document)
print(split_document)