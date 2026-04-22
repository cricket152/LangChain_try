import os
import json
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory

from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage,messages_from_dict,message_to_dict
from typing import Sequence

class FileChatMessageHistory(BaseChatMessageHistory):
    
    def __init__(self,session_id,storage_path):
        self.session_id=session_id
        self.storage_path=storage_path
        #连接访问路径
        self.file_path=os.path.join(self.storage_path,f"{self.session_id}.json")

        #确保存在该目录，不存在则创建
        os.makedirs(self.storage_path, exist_ok=True)

    def add_messages(self, messages: Sequence[BaseMessage]) -> None:
        all_messages=list(self.messages)
        all_messages.extend(messages)

        #把BaseMessage对象转换成dict对象
        dict_messages=[message_to_dict(m) for m in all_messages]
        with open(self.file_path,"w",encoding="utf-8") as f:
            json.dump(dict_messages,f)

    @property
    def messages(self) -> list[BaseMessage]:
        try:
            with open(self.file_path,"r",encoding="utf-8") as f:
                messages_data=json.load(f)
                return messages_from_dict(messages_data)
        except FileNotFoundError:
            return []

    def clear(self) -> None:
        with open(self.file_path,"w",encoding="utf-8") as f:
            json.dump([],f)


strparser=StrOutputParser()

load_dotenv()
api_key=os.getenv("DEEPSEEK_API_KEY")
api_base_url=os.getenv("DEEPSEEK_BASE_URL")
model=ChatOpenAI(model="deepseek-chat", api_key=api_key,base_url=api_base_url,temperature=0)

def print_prompt(full_prompt):
    print("="*20+full_prompt.to_string()+"="*20+'\n')
    return full_prompt

prompt=ChatPromptTemplate.from_template("这是你与该用户过往的历史记录消息：{history_chat}，这是用户的新消息：{input}，请你给出回应。")
base_chain=prompt | print_prompt | model | strparser

def get_history_chat(session_id):
    return FileChatMessageHistory(session_id,"./chat_history")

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
    # print(conversation_chain.invoke({"input":"小明和小红家一共有几只宠物？"},session_config))