import importlib

import pytest

MODULES = [
    "core.expl.config",
    "core.expl.utils",
    "app.settings",
    "app.db",
    "app.models.article",
    "app.models.chat",
    "app.models.chat_message",
    "app.models.client_session",
    "app.models.explanation",
    "app.models.retrieval_chunk",
    "app.repositories.article",
    "app.repositories.chat_message",
    "app.repositories.client_session",
    "app.repositories.explanation",
    "app.repositories.retrieval_chunk",
    "app.services.article",
    "app.services.client_connect",
    "app.services.explanation",
    "app.services.ingest",
    "app.services.prompt",
    "app.services.retrieval",
    "app.services.stream_chat",
    "app.routers.chat",
    "app.routers.client_session",
    "app.routers.explanation",
    "app.main",
]


@pytest.mark.parametrize("name", MODULES)
def test_import(name):
    importlib.import_module(name)


def test_routes_registered():
    from app.main import app

    paths = {route.path for route in app.routes}
    assert {
        "/health",
        "/client_session/connect",
        "/explanation/options",
        "/explanation/generate/{client_session_id}",
        "/chat/get_stream/{client_session_id}",
    } <= paths
