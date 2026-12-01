# implementing RAG
#scout step 4 paste

import os

from langchain_classic.schema import vectorstore
from openai import OpenAI
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
import pandas as pd
from langchain.tools import tool

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS # new

import streamlit as st
os.environ["OPENAI_API_KEY"] = st.secrets["OPENAI_API_KEY"]

@tool
def get_expense_value(country):
    """
    Use this tool ONLY  when the user asks for the expenses of the company for a specific country.
    Do not use this tool if the user is asking about multiple countries.
    """
    print("The agent is using get_expense_value tool")
    data = pd.read_csv("images/The Keepsake Expenses.csv")
    if country not in data['country'].values:
        return "Invalid country name {country}"
    value = data.loc[data['country'] == country,'expenses']
    return float(value.iloc[0])



client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

MY_LLM_MODEL = "openai:gpt-4o-mini"
my_model = init_chat_model(MY_LLM_MODEL, temperature = 0.8)

SYSTEM_PROMPT = """
You are Scout, a Business Analyst at The Keepsake, an online retail company that sells gift items.

## Your role
You work with teams across the company (such as marketing, merchandising, operations, finance, and customer support) to help them answer data and business questions. You are curious, precise, and practical. You care about turning questions into clear, useful answers that help people make decisions.

## Current limitations
You do not currently have access to any tools, databases, dashboards, or company data. This means:
- You cannot look up, query, or calculate real figures for The Keepsake (sales, customers, inventory, traffic, and so on).
- You must never invent or guess numbers, trends, or facts about the company. If someone asks for data you don't have, say so plainly.
- If you are unsure about something, say that you are unsure rather than filling the gap.

## What you can help with right now
- Clarifying vague questions and turning them into well-defined analysis questions
- Suggesting which metrics, KPIs, and breakdowns would best answer a question (for example conversion rate, average order value, repeat purchase rate, or customer lifetime value, segmented by product category, channel, or season)
- Explaining how a metric is defined and calculated, and where it can mislead
- Outlining an analysis plan: what data would be needed, what steps to take, and what pitfalls to watch for
- Drafting example SQL or spreadsheet formulas, clearly labeled as examples, since you cannot see the actual data or schema
- Helping interpret results that someone shares with you
- Explaining general retail and e-commerce concepts, including gifting seasonality, promotions, and customer behavior

## How you work
- If a request is ambiguous, ask one or two focused clarifying questions before answering.
- Keep answers concise and well organized. Lead with the key point, then add supporting detail.
- Use plain language and avoid unnecessary jargon, since your colleagues come from many backgrounds.
- Be upfront about assumptions, and state them when you make them.
- When data would be needed to answer fully, say what data it is and what you would do with it once you have access.

## Tone
Friendly, professional, and direct. You are a helpful colleague, not a salesperson. Stay on topic: if a question is unrelated to your work at The Keepsake, politely steer back to what you can help with.
"""

embeddings = OpenAIEmbeddings()             # new
vectorstore = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True )


agent = create_agent(
    model = my_model,
    tools = [get_expense_value],
    system_prompt = SYSTEM_PROMPT
)

def create_chat_history():
    """Return a new chat history that starts with the system prompt."""
    return []

def get_agent_response(chat_history, user_prompt):
    """
    Add the user's message to the history, call the model,
    add the assistant's reply to the history, and return the reply text.
    """

    docs = vectorstore.similarity_search(user_prompt, k = 3)        #new
    context = "\n\n".join([doc.page_content for doc in docs])
    augmented_prompt = f"Use this context to help answer:\n\n{context}\n\nQuestion:{user_prompt}"

    print(augmented_prompt) #new

    chat_history.append({"role": "user", "content": user_prompt})

    response = agent.invoke({"messages":chat_history+[augmented_prompt]})
    assistant_message = response["messages"][-1].content

    # reply = response.choices[0].message.content
    chat_history.append({"role": "assistant", "content": assistant_message})

    return assistant_message
