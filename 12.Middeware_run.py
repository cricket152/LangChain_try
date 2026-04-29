import os
from dotenv import load_dotenv
from langchain.agents import create_agent, AgentState
from langchain.agents.middleware import before_agent, after_agent, before_model, after_model, wrap_model_call, \
    wrap_tool_call
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.tools import tool
from langgraph.runtime import Runtime


@tool(description="获取城市天气信息，传入城市名称字符串，返回字符串")
def get_weather(city:str):
    return f"{city}天气：晴天"

#langchain中间件的返回值不允许是字符串，需要打印
@before_agent
def log_before_agent(state: AgentState,runtime: Runtime):
    print(f"[Before Agent]Agent启动，并附带了{len(state['messages'])}条消息")

@after_agent
def log_after_agent(state: AgentState,runtime: Runtime):
    print(f"[After Agent]Agent运行结束，并附带了{len(state['messages'])}条消息")

@before_model
def log_before_model(state: AgentState,runtime: Runtime):
    print(f"[Before Model]Model启动，并附带了{len(state['messages'])}条消息")

@after_model
def log_after_model(state: AgentState,runtime: Runtime):
    print(f"[After Model]Model运行完毕，并附带了{len(state['messages'])}条消息")

@wrap_model_call
def model_call_hook(request,handler):
    print("模型调用啦~")
    return handler(request)

@wrap_tool_call
def monitor_hook(request,handler):
    print(f"调用工具：{request.tool_call['name']}")
    print(f"传入参数：{request.tool_call['args']}")
    return handler(request)

load_dotenv()
api_key=os.getenv("DEEPSEEK_API_KEY")
api_base_url=os.getenv("DEEPSEEK_BASE_URL")
model_ds=ChatOpenAI(model="deepseek-v4-pro", api_key=api_key,base_url=api_base_url,temperature=0,extra_body={"thinking": {"type": "disabled"}})

agent=create_agent(
    model=model_ds,
    tools=[get_weather],
    middleware=[log_before_agent,log_after_agent,log_before_model,log_after_model,model_call_hook,monitor_hook]
)

res=agent.invoke(
    {"messages":[
        {"role":"user","content":"北京今天天气怎么样？"}
    ]}
)

parser=StrOutputParser()

for msg in res["messages"]:
    print(f"{type(msg).__name__}:{parser.invoke(msg)}")
