import os
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.tools import tool

@tool(description="获取体重信息，返回值为整数，单位千克")
def get_weight()->int:
    return 90

@tool(description="获取身高信息，返回值为整数，单位厘米")
def get_height()->int:
    return 172

load_dotenv()
api_key=os.getenv("DEEPSEEK_API_KEY")
api_base_url=os.getenv("DEEPSEEK_BASE_URL")
model_ds=ChatOpenAI(model="deepseek-v4-pro", api_key=api_key,base_url=api_base_url,temperature=0,extra_body={"thinking": {"type": "disabled"}})

agent=create_agent(
    model=model_ds,
    tools=[get_weight,get_height],
    system_prompt="""你是严格遵循React框架的智能体，必须按照[思考->行动->观察->再思考]的流程解决问题。
    且**每轮只能调用一个工具**，禁止单次多用多种工具。
    并告知给我你的思考过程，工具调用原因，按思考、行动、观察三个结构告诉我。
    """,
)

# Agent流式输出
for chunk in agent.stream({"messages":[{"role":"user","content":"计算我的BMI值"}]},stream_mode="values"):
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