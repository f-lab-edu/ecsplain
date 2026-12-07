import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .errors import BadRequestError
from .routers.chat import chat
from .routers.client_session import client_session
from .routers.explanation import explanation

logging.basicConfig(level=logging.INFO)

app = FastAPI()
app.include_router(chat)
app.include_router(client_session)
app.include_router(explanation)


@app.exception_handler(BadRequestError)
def handle_bad_request(request: Request, exc: BadRequestError) -> JSONResponse:
    """서비스가 '잘못된 요청'이라고 알린 에러를 어느 라우터에서 나든 400 으로."""
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
