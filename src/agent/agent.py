import sys
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from search_tools import search_docs, search_tickets

load_dotenv()


class AgentResponse(BaseModel):
    status: Literal["resolved", "escalated"]
    answer: str = ""           # populated when resolved
    confidence: int = 0        # 1-10, populated when resolved
    reason: str = ""           # populated when escalated
    summary: str = ""          # populated when escalated
    suggested_answer: str = "" # populated when escalated


tools = [search_docs, search_tickets]
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
agent = create_agent(llm, tools)

DECISION_PROMPT = """You are a FastAPI support agent. Based on the context below, answer the user's question.

If you can answer confidently (confidence 7 or above out of 10), set status="resolved" and fill answer + confidence.
If the context is insufficient, set status="escalated" and fill reason, summary, and suggested_answer.

Context gathered:
{context}

User question: {question}
"""

def handle_ticket(question: str) -> AgentResponse:
    result = agent.invoke({"messages": [("human", question)]})
    context = "\n".join(
        m.content for m in result["messages"] if hasattr(m, "content") and m.content
    )
    decision_llm = llm.with_structured_output(AgentResponse)
    return decision_llm.invoke(DECISION_PROMPT.format(context=context, question=question))

if __name__ == "__main__":
    question = input("Enter support ticket: ")
    response = handle_ticket(question)
    print(f"\nStatus: {response.status}")
    if response.status == "resolved":
        print(f"Confidence: {response.confidence}/10")
        print(f"Answer: {response.answer}")
    else:
        print(f"Reason: {response.reason}")
        print(f"Summary: {response.summary}")
        print(f"Suggested answer: {response.suggested_answer}")
