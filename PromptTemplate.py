import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate,FewShotPromptTemplate

load_dotenv()

openai_api_key = os.getenv("DEEPSEEK_API_KEY")
openai_url = os.getenv("DEEPSEEK_BASE_URL")

model = ChatOpenAI(model="deepseek-chat",api_key=openai_api_key, base_url=openai_url)

prompt_template = PromptTemplate.from_template("{one}的反义词是{two}")

example=[{"one":"大","two":"小"},
          {"one":"小","two":"大"}]

few_shot_prompt= FewShotPromptTemplate(
    example_prompt=prompt_template,
    examples=example,
    prefix="请你给出定词的反义词，有如下实例：",
    suffix="请输入{input_word}的反义词：",
    input_variables=["input_word"],
)

prompt_text=few_shot_prompt.invoke({"input_word":"左"}).to_string()

print(prompt_text)

print(model.invoke(input=prompt_text).content)

