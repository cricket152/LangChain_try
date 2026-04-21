import os
from dotenv import load_dotenv 
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.output_parsers import JsonOutputParser

strparser=StrOutputParser()
jsonparser=JsonOutputParser()

load_dotenv()

api_key=os.getenv("DEEPSEEK_API_KEY")
api_base_url=os.getenv("DEEPSEEK_BASE_URL")

model = ChatOpenAI(model="deepseek-chat", api_key=api_key,base_url=api_base_url,temperature=1)

first_prompt = ChatPromptTemplate.from_template("我邻居姓{lastname},他家生了一个{gender},请为他/她起一个名字，并封装到JSON格式,返回给我。"
                                                "要求key的值为name，value值就是你起的名字，严格遵守格式要求")

second_prompt = ChatPromptTemplate.from_template("姓名{name},请给我解析他/她的含义")

chain=first_prompt | model | jsonparser | second_prompt | model | strparser

res = chain.invoke({"lastname": "李", "gender": "女孩"})

print(res)