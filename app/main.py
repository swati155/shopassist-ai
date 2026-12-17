"""FastAPI HTTP service exposing the ShopAssist AI agent."""

from fastapi import FastAPI
from fastapi.responses import RedirectResponse

from app.agent import ShopAssistAgent
from app.schemas import ChatRequest, ChatResponse

app = FastAPI(
    title="ShopAssist AI",
    description="Python e-commerce support and product discovery agent prototype.",
    version="1.0.0",
)

agent = ShopAssistAgent()


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    return agent.handle_message(session_id=req.session_id, message=req.message)


@app.get("/sessions/{session_id}")
def get_session_state(session_id: str) -> dict:
    history, state = agent.memory.get_session(session_id)
    return {"session_id": session_id, "history_turns": len(history) // 2, "state": state}


@app.delete("/sessions/{session_id}")
def reset_session(session_id: str) -> dict[str, str]:
    agent.memory.reset_session(session_id)
    return {"status": "reset", "session_id": session_id}
