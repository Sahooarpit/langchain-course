from dotenv import load_dotenv
import os

from langchain_core.messages import HumanMessage
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain.agents import create_agent
from langchain_tavily import TavilySearch
from pydantic import BaseModel, Field


load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

class Source(BaseModel):
    """Schema for all sources used by agent"""

    url:str = Field(description="Source URL")

class AgentResponse(BaseModel):
    """Scema for agent response"""

    answer:str = Field(description="Answer to the question")
    sources:list[Source] = Field(description="Sources used to answer the question")

def main():
    print("Hello from langchain-course!")

    llm = ChatGoogleGenerativeAI(temperature=0, model = "gemini-3.5-flash")
    # llm = ChatOllama(temperature=0, model = "gemma4:e4b-gpu")
    tools = [TavilySearch()]

    agent = create_agent(
        tools=tools,
        model=llm,
        response_format=AgentResponse
    )

    chat = agent.invoke({"messages":HumanMessage(content="What is the weather like in belfast today")})
    print(chat)

if __name__ == "__main__":
    main()
