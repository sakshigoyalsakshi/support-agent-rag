from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from pathlib import Path
import json

load_dotenv()
OUTPUT_FILE = Path(__file__).resolve().parent / "tickets.json"


PROMPT = """Generate 40 realistic FastAPI customer support tickets as a JSON array.
Each ticket must have exactly these fields:
- "id": "ticket_001" through "ticket_040"
- "question": a realistic user question or error report
- "resolution": a specific, actionable resolution

Cover these topics across the 40 tickets:
- 422 Unprocessable Entity errors
- dependency injection issues
- OAuth2 and JWT authentication setup
- CORS configuration
- background tasks
- request body validation with Pydantic
- path and query parameter errors
- database session management with SQLAlchemy
- file uploads
- WebSockets

Return ONLY the JSON array, no explanation, no markdown code blocks.
"""

def generate():
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
    chain = llm | StrOutputParser()
    print("Generating tickets...")
    result = chain.invoke(PROMPT)
    tickets = json.loads(result)
    OUTPUT_FILE.write_text(json.dumps(tickets, indent=2))
    print(f"Saved {len(tickets)} tickets to {OUTPUT_FILE}")

if __name__ == "__main__":
    generate()
