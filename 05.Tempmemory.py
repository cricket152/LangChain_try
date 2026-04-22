import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

strparser=StrOutputParser()

load_dotenv()
api_key=os.getenv("DEEPSEEK_API_KEY")
api_base_url=os.getenv("DEEPSEEK_BASE_URL")
model=ChatOpenAI(model="deepseek-chat", api_key=api_key,base_url=api_base_url,temperature=0)

def print_prompt(full_prompt):
    print("="*20+full_prompt.to_string()+"="*20)
    return full_prompt

prompt=ChatPromptTemplate.from_template("这是你与该用户过往的历史记录消息：{history_chat}，这是用户的新消息：{input}，请你给出回应。")
base_chain=prompt | print_prompt | model | strparser

chat_history_store={}
def get_history_chat(session_id):
    if session_id not in chat_history_store:
        chat_history_store[session_id]=InMemoryChatMessageHistory()
    return chat_history_store[session_id]

conversation_chain=RunnableWithMessageHistory(
    base_chain,
    get_history_chat,
    input_messages_key="input",
    history_messages_key="history_chat"
)

if __name__=="__main__":
    session_config={"configurable":{"session_id":"user_001"}}

    print(conversation_chain.invoke({"input":"小明家有两只狗"},session_config))
    print(conversation_chain.invoke({"input":"小红家有三只猫"},session_config))
    print(conversation_chain.invoke({"input":"小明和小红家一共有几只宠物？"},session_config))
