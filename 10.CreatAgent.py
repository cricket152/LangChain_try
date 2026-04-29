import os
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.tools import tool

# @tool(description="查询天气")
# def get_weather():
#     return "晴天"

@tool(description="获取股价，传入股票名称，返回字符串信息")
def get_price(name:str)->str:
    return f"{name}股票的价格为20元"

@tool(description="获取股票信息，传入股票名称，返回字符串信息")
def get_info(name:str)->str:
    return f"‘{name}’是一支由A股上市公司的股票，该公司名叫传智教育,该公司专注于传统动画行业"

load_dotenv()
api_key=os.getenv("DEEPSEEK_API_KEY")
api_base_url=os.getenv("DEEPSEEK_BASE_URL")
model_ds=ChatOpenAI(model="deepseek-v4-pro", api_key=api_key,base_url=api_base_url,temperature=0,extra_body={"thinking": {"type": "disabled"}})

agent=create_agent(
    model=model_ds,
    tools=[get_price,get_info],
    system_prompt="你是一个智能助手，可以计算人的BMI，记住告诉我思考过程，让我知道你为什么调用这个工具"
)

# Agent 直接输出
# res=agent.invoke(
#     {"messages":[
#         {"role":"user","content":"今天北京天气怎么样？"}
#     ]}
# )
#
# parser=StrOutputParser()
#
# for msg in res["messages"]:
#     print(f"{type(msg).__name__}:{parser.invoke(msg)}")

# Agent流式输出
for chunk in agent.stream({"messages":[{"role":"user","content":"传智教育股价多少，并介绍一下"}]},stream_mode="values"):
    #由于此时的stream()设置的是"values"，输出会直接添加到现成的chunk里，每个时刻我们只需要取最后一条信息即可。
    latest_message=chunk["messages"][-1]

    if latest_message.content:
        print(f"{type(latest_message).__name__}:{latest_message.content}")
    #为了避免报错 or 输出具体的tool_calls，需要写成这种形式：
    try:
        if latest_message.tool_calls:
            print(f"tool_calls:{[tc['name'] for tc in latest_message.tool_calls]}")
    except AttributeError as e:
        pass