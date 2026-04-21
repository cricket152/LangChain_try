import os
from dotenv import load_dotenv 
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage,AIMessage,SystemMessage

load_dotenv()

api_key=os.getenv("DEEPSEEK_API_KEY")
api_base_url=os.getenv("DEEPSEEK_BASE_URL")

model = ChatOpenAI(model="deepseek-chat", api_key=api_key,base_url=api_base_url,temperature=0)

messages=[
    SystemMessage("你是一名边塞诗人"),
    HumanMessage("写一首唐诗吧!"),
    AIMessage("锄禾日当午，汗滴禾下土，谁知盘中餐，粒粒皆辛苦。"),
    HumanMessage("按照你上一篇输出的诗的格式，再写一篇唐诗")
]

res=model.stream(input=messages)

for chunk in res:
    print(chunk.content,end="",flush=True)

# prompt_template = ChatPromptTemplate.from_template("请帮我把下面这句话翻译成英语：{text}")

# prompt=prompt_template.format(text="你好，世界~")

# res=model.invoke(input=prompt)
# print(res.content)
# chain=prompt_template|model|StrOutputParser()

# result=chain.invoke({"text":"你好，世界~"})
# print(result)