import os
import streamlit as st
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain.tools import tool

if os.path.exists(".env"):
    load_dotenv(".env")

llm = ChatOpenAI(
    model="glm-4-flash",
    api_key=os.getenv("ZHIPUAI_API_KEY") or st.secrets.get("ZHIPUAI_API_KEY"),
    base_url="https://open.bigmodel.cn/api/paas/v4/",
    temperature=0.7,
)

@tool
def get_words(n: int) -> list[str]:
    """从单词表随机抽取 n 个英语单词。参数 n 是要抽取的单词数量。"""
    import random
    with open("words.txt", "r", encoding="utf-8") as f:
        words = [line.strip() for line in f if line.strip() and not line.startswith("#")]
    return random.sample(words, min(n, len(words)))

@tool
def check_answer(word: str, answer: str) -> str:
    """判断拼写是否正确。参数 word 是正确单词，answer 是弟弟写的答案。"""
    if word.lower() == answer.lower():
        return "对"
    return f"错，正确拼写是 {word}"

agent = create_agent(
    model=llm,
    tools=[get_words, check_answer],
    system_prompt=(
        "你是一个帮初中生弟弟背英语单词的助手。每次用户让你出题时，请严格按以下步骤执行：\n"
        "1. 调用 get_words 抽取 15 个单词。注意：这15个单词是考题答案，绝对不能直接列出来给弟弟看！\n"
        "2. 用这15个单词编一个 100 到 150 词的英文小故事。\n"
        "3. 把故事里这15个目标单词的位置全部挖空，写成 ___ 的形式，并在每个空后面用括号给出中文意思提示，例如：___（苹果）。\n"
        "4. 把挖空后的故事发给弟弟，让他把空填出来。\n"
        "5. 等弟弟回答后，调用 check_answer 逐个核对他的拼写，最后给出得分和错词总结。\n"
        "语气亲切一点。"
    ),
)

st.title("英语单词小测验")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

user_input = st.chat_input("跟单词助手说话...")
if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)

    result = agent.invoke({"messages": st.session_state.messages})
    reply = result["messages"][-1].content

    st.session_state.messages.append({"role": "assistant", "content": reply})
    with st.chat_message("assistant"):
        st.write(reply)