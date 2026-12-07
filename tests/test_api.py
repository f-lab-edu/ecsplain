"""API 시나리오 테스트. OpenAI·PostgreSQL 없이 돈다 (가짜 LLM·임베딩, SQLite)."""

import json
import math
from types import SimpleNamespace

import pytest
from sqlalchemy.dialects import postgresql
from sqlmodel import Session, SQLModel, select

from tests.fakes import FakeEmbeddings, FakeLLM

ARTICLE_A = "한국은행이 기준금리를 연 3.5%로 동결했다. " * 8
ARTICLE_B = "원·달러 환율이 1400원을 넘어서며 외국인 자금 유출 우려가 커지고 있다. " * 6


def _cosine_distance(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return 1 - dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


@pytest.fixture
def api(monkeypatch):
    import app.services.explanation as svc_expl
    import app.services.ingest as svc_ingest
    import app.services.retrieval as svc_retrieval
    from app.db import engine
    from app.main import app
    from app.models.retrieval_chunk import RetrievalChunk
    from app.settings import get_settings
    from fastapi.testclient import TestClient

    import core.expl.utils as core_utils

    SQLModel.metadata.drop_all(engine)
    SQLModel.metadata.create_all(engine)

    llm = FakeLLM()
    configs = []

    def fake_get_llm(config):
        configs.append(config)
        return llm

    monkeypatch.setattr(core_utils, "get_llm", fake_get_llm)

    emb = FakeEmbeddings(dimension=3)
    monkeypatch.setattr(svc_ingest, "get_embedding", lambda settings: emb)
    monkeypatch.setattr(svc_retrieval, "get_embedding", lambda settings: emb)

    # SQLite 에는 pgvector 연산자가 없어서 같은 규칙을 파이썬으로
    # (임계값·자기 기사 제외·가까운 순·top-k)
    def fake_similarity(settings, db_session, query_emb, exclude_article_id=None):
        rows = []
        for chunk in db_session.exec(select(RetrievalChunk)).all():
            if chunk.article_id == exclude_article_id:
                continue
            dist = _cosine_distance(list(chunk.embedding), query_emb)
            if dist <= settings.dist_threshold:
                rows.append((dist, chunk))
        return [chunk for _, chunk in sorted(rows, key=lambda r: r[0])][: settings.retrieval_k]

    monkeypatch.setattr(svc_retrieval, "read_retrieval_chunks_with_similarity", fake_similarity)
    monkeypatch.setattr(svc_expl, "convert_text_to_pdf", lambda text: b"%PDF-" + text.encode())

    get_settings.cache_clear()
    client = TestClient(app, raise_server_exceptions=False)
    yield SimpleNamespace(client=client, llm=llm, configs=configs, emb=emb, engine=engine)
    get_settings.cache_clear()


def _connect(api):
    resp = api.client.post("/client_session/connect")
    assert resp.status_code == 200
    return resp.json()["session_id"]


def _generate(api, sid, text, **extra):
    return api.client.post(f"/explanation/generate/{sid}", json={"text": text, **extra})


def _explanations(api):
    from app.models.explanation import Explanation

    with Session(api.engine) as db:
        return list(db.exec(select(Explanation).order_by(Explanation.id)).all())


def _human_text(messages):
    return "\n".join(m.content for m in messages if m.type == "human")


def _parse_sse(text):
    events, event = [], "message"
    for line in text.splitlines():
        if line.startswith("event:"):
            event = line[len("event:") :].strip()
        elif line.startswith("data:"):
            events.append((event, json.loads(line[len("data:") :].strip())))
    return events


# ---------------------------------------------------------------------------
# 세션
# ---------------------------------------------------------------------------
def test_health_and_session_lifecycle(api):
    assert api.client.get("/health").json() == {"status": "ok"}
    assert api.client.get("/client_session/connect").status_code == 405

    sid = _connect(api)
    assert api.client.delete(f"/client_session/disconnect/{sid}").json() == {"disconnected": True}
    assert api.client.delete(f"/client_session/disconnect/{sid}").status_code == 404
    # 삭제된 세션으로는 생성·채팅 모두 404 (LLM 호출 전 차단)
    assert _generate(api, sid, ARTICLE_A).status_code == 404
    assert api.client.post(f"/chat/get_stream/{sid}", json={"query": "질문"}).status_code == 404
    assert api.llm.calls == []


# ---------------------------------------------------------------------------
# 설명 생성
# ---------------------------------------------------------------------------
def test_options(api):
    assert api.client.get("/explanation/options").json() == {
        "generation_models": ["gpt-4.1-2025-04-14", "gpt-5", "gpt-5-mini"],
        "default": "gpt-4.1-2025-04-14",
    }


def test_request_validation(api):
    sid = _connect(api)
    empty = _generate(api, sid, "")
    assert empty.status_code == 400 and "비어" in empty.json()["detail"]
    assert _generate(api, sid, "   \n  ").status_code == 400  # 공백만
    short = _generate(api, sid, "너무 짧은 기사")
    assert short.status_code == 400 and "짧아요" in short.json()["detail"]
    assert _generate(api, sid, ARTICLE_A, options={"generation_model": "gpt-4o"}).status_code == 422
    assert _generate(api, sid, ARTICLE_A, options={"embedding_model": "x"}).status_code == 422
    assert api.llm.calls == []


def test_explanation_prompt_contains_retrieved_context(api):
    from app.models.retrieval_chunk import RetrievalChunk

    sid = _connect(api)
    assert _generate(api, sid, ARTICLE_A).status_code == 200
    resp = _generate(api, sid, ARTICLE_B)
    assert resp.status_code == 200 and resp.content.startswith(b"%PDF-")

    prompt_text = _human_text(api.llm.calls[-1])
    # 프롬프트 파일의 문구가 들어가고, 치환되지 않은 자리표시자가 남지 않음
    assert "위의 예시를 바탕으로" in prompt_text and "{{" not in prompt_text
    assert ARTICLE_B.strip() in prompt_text

    with Session(api.engine) as db:
        chunks_a = db.exec(select(RetrievalChunk).where(RetrievalChunk.article_id == 1)).all()
        chunks_b = db.exec(select(RetrievalChunk).where(RetrievalChunk.article_id == 2)).all()
    assert chunks_a and chunks_b
    # 다른 기사(A)의 청크는 근거로 들어가고, 입력 기사(B) 자신의 청크는 제외
    assert chunks_a[0].content in prompt_text
    latest = _explanations(api)[-1]
    assert set(latest.retrieval_json["chunk_ids"]) <= {c.id for c in chunks_a}
    assert latest.retrieval_json["chunk_ids"]
    assert latest.status == "completed" and latest.model == "gpt-4.1-2025-04-14"
    assert api.configs[-1].prompt_path == "core/expl/prompts/explanation_v1.1.txt"


def test_first_article_has_no_context(api):
    sid = _connect(api)
    _generate(api, sid, ARTICLE_A)
    assert "(관련 문서 없음)" in _human_text(api.llm.calls[-1])
    assert _explanations(api)[-1].retrieval_json["chunk_ids"] == []


def test_reuse_and_model_selection(api):
    sid = _connect(api)
    _generate(api, sid, ARTICLE_A)
    _generate(api, sid, ARTICLE_A)
    assert len(api.llm.calls) == 1  # 같은 기사·모델·프롬프트 → 재사용

    _generate(api, sid, ARTICLE_A, options={"generation_model": "gpt-5"})
    assert len(api.llm.calls) == 2 and api.configs[-1].openai_model == "gpt-5"


def test_prod_ignores_client_config(api):
    sid = _connect(api)
    _generate(api, sid, ARTICLE_A, config={"openai_model": "expensive", "prompt_version": "v2"})
    assert api.configs[-1].openai_model == "gpt-4.1-2025-04-14"
    assert api.configs[-1].prompt_version == "v1.1"


def _prompt_dir(tmp_path, versions):
    for version in versions:
        (tmp_path / f"explanation_{version}.txt").write_text(
            f"[{version}] 참고:\n{{{{context}}}}\n기사:\n{{{{input}}}}", encoding="utf-8"
        )
    return str(tmp_path)


def test_eval_env_honors_config_and_skips_reuse(api, monkeypatch, tmp_path):
    from app.settings import get_settings

    monkeypatch.setenv("RAG_API_ENV", "eval")
    monkeypatch.setenv("APP_PROMPT_DIR", _prompt_dir(tmp_path, ["v1.1", "v2"]))
    get_settings.cache_clear()
    sid = _connect(api)
    _generate(api, sid, ARTICLE_A, config={"prompt_version": "v2"})
    _generate(api, sid, ARTICLE_A, config={"prompt_version": "v2"})
    assert len(api.llm.calls) == 2
    assert api.configs[-1].prompt_version == "v2"
    # 버전을 바꾸면 프롬프트 파일도 같이 바뀜
    assert api.configs[-1].prompt_path.endswith("explanation_v2.txt")
    assert "[v2]" in _human_text(api.llm.calls[-1])
    assert _explanations(api)[-1].prompt_version == "v2"


def test_eval_env_unknown_prompt_version_is_400(api, monkeypatch):
    from app.settings import get_settings

    monkeypatch.setenv("RAG_API_ENV", "eval")
    get_settings.cache_clear()
    sid = _connect(api)
    resp = _generate(api, sid, ARTICLE_A, config={"prompt_version": "v9"})
    assert resp.status_code == 400 and "v9" in resp.json()["detail"]
    assert api.llm.calls == []


def test_prompt_version_comes_from_app_setting(api, monkeypatch, tmp_path):
    # 설명의 버전·파일은 APP_PROMPT_VERSION 하나로 정해짐 (RAG_API_PROMPT_VERSION 과 달라도)
    from app.settings import get_settings

    monkeypatch.setenv("APP_PROMPT_DIR", _prompt_dir(tmp_path, ["v3"]))
    monkeypatch.setenv("APP_PROMPT_VERSION", "v3")
    get_settings.cache_clear()
    sid = _connect(api)
    _generate(api, sid, ARTICLE_A)
    assert api.configs[-1].prompt_version == "v3"
    assert "[v3]" in _human_text(api.llm.calls[-1])
    assert _explanations(api)[-1].prompt_version == "v3"

    # 버전을 올리면 같은 기사도 새로 생성 (예전 프롬프트 결과를 재사용하지 않음)
    (tmp_path / "explanation_v4.txt").write_text("{{context}} {{input}}", encoding="utf-8")
    monkeypatch.setenv("APP_PROMPT_VERSION", "v4")
    get_settings.cache_clear()
    _generate(api, sid, ARTICLE_A)
    assert len(api.llm.calls) == 2


def test_missing_prompt_file_fails_at_startup(monkeypatch):
    import pytest as _pytest
    from app.settings import Settings
    from pydantic import ValidationError

    monkeypatch.setenv("APP_PROMPT_VERSION", "v999")
    with _pytest.raises(ValidationError, match="v999"):
        Settings()


def test_rate_limit_returns_429_and_records_failure(api):
    sid = _connect(api)
    api.llm.error = "rate"
    resp = _generate(api, sid, ARTICLE_A)
    assert resp.status_code == 429
    failed = _explanations(api)[-1]
    assert failed.status == "failed" and failed.error_message.startswith("RateLimitError")


def test_embedding_failure_leaves_no_half_saved_article(api, monkeypatch):
    import app.services.ingest as svc_ingest
    from app.models.article import Article

    def broken(settings):
        raise RuntimeError("embedding down")

    monkeypatch.setattr(svc_ingest, "get_embedding", broken)
    sid = _connect(api)
    assert _generate(api, sid, ARTICLE_A).status_code == 500
    with Session(api.engine) as db:
        assert db.exec(select(Article)).all() == []

    monkeypatch.setattr(svc_ingest, "get_embedding", lambda settings: api.emb)
    assert _generate(api, sid, ARTICLE_A).status_code == 200


# ---------------------------------------------------------------------------
# 채팅
# ---------------------------------------------------------------------------
def _chat(api, sid, query, **extra):
    resp = api.client.post(f"/chat/get_stream/{sid}", json={"query": query, **extra})
    assert resp.status_code == 200
    return _parse_sse(resp.text)


def _chat_messages(api, sid):
    from app.models.chat_message import ChatMessage

    with Session(api.engine) as db:
        stmt = select(ChatMessage).where(ChatMessage.session_id == sid).order_by(ChatMessage.id)
        return list(db.exec(stmt).all())


def test_chat_streams_and_saves_both_messages(api):
    sid = _connect(api)
    _generate(api, sid, ARTICLE_A)

    api.llm.reply = "첫 줄\n둘째 줄"
    events = _chat(api, sid, "금리 동결이 뭐예요?")
    tokens = "".join(payload["token"] for event, payload in events if event == "message")
    assert tokens.strip() == "첫 줄\n둘째 줄"  # 줄바꿈이 그대로 전달됨
    assert events[-1][0] == "end"

    prompt_text = _human_text(api.llm.calls[-1])
    assert ARTICLE_A.strip()[:30] in prompt_text and "설명 본문" in prompt_text

    saved = _chat_messages(api, sid)
    assert [m.role for m in saved] == ["human", "ai"]
    assert saved[1].content.strip() == "첫 줄\n둘째 줄"
    assert saved[1].model == "gpt-5-mini" and saved[1].article_id == 1


def test_chat_history_keeps_roles_and_order(api):
    sid = _connect(api)
    _generate(api, sid, ARTICLE_A)
    api.llm.reply = "답1"
    _chat(api, sid, "질문1")
    api.llm.reply = "답2"
    _chat(api, sid, "질문2")

    history = [(m.type, m.content.strip()) for m in api.llm.calls[-1]][1:-1]
    assert history == [("human", "질문1"), ("ai", "답1")]


def test_chat_uses_article_of_latest_explanation(api):
    # 같은 기사를 다른 세션이 먼저 올렸어도(재사용), 채팅은 설명이 만들어진 그 기사를 봄
    other = _connect(api)
    _generate(api, other, ARTICLE_B)
    sid = _connect(api)
    _generate(api, sid, ARTICLE_B, options={"generation_model": "gpt-5"})
    _chat(api, sid, "질문")
    assert ARTICLE_B.strip()[:30] in _human_text(api.llm.calls[-1])


def test_chat_error_event(api):
    sid = _connect(api)
    api.llm.error = "boom"
    events = _chat(api, sid, "질문")
    assert events[-1][0] == "error"
    assert [m.role for m in _chat_messages(api, sid)] == ["human"]


def test_chat_settings_fixed_in_prod(api):
    sid = _connect(api)
    _chat(api, sid, "질문", config={"openai_model": "expensive", "reasoning_effort": "high"})
    assert api.configs[-1].openai_model == "gpt-5-mini"
    assert api.configs[-1].reasoning_effort == "minimal"


def test_chat_request_validation(api):
    sid = _connect(api)
    assert api.client.post(f"/chat/get_stream/{sid}", json={"query": ""}).status_code == 422
    assert api.client.post(f"/chat/get_stream/{sid}", json={}).status_code == 422


# ---------------------------------------------------------------------------
# 리포지토리 (SQL 확인)
# ---------------------------------------------------------------------------
def test_similarity_query_orders_and_excludes_input_article():
    from app.repositories.retrieval_chunk import read_retrieval_chunks_with_similarity

    captured = {}

    class FakeResult:
        def all(self):
            return []

    class FakeDB:
        def exec(self, statement):
            captured["sql"] = str(statement.compile(dialect=postgresql.dialect()))
            return FakeResult()

    settings = SimpleNamespace(dist_threshold=0.3, retrieval_k=5)
    read_retrieval_chunks_with_similarity(settings, FakeDB(), [0.1, 0.2, 0.3], exclude_article_id=7)
    sql = " ".join(captured["sql"].split())
    assert "<=>" in sql
    assert "article_id !=" in sql
    assert "ORDER BY retrievalchunk.embedding <=>" in sql
    assert "LIMIT" in sql


def test_recent_chat_history_is_latest_k_in_order(api):
    from app.models.chat_message import ChatMessageCreate, ChatMessagePublic
    from app.repositories.chat_message import (
        create_chat_message,
        read_top_chat_messages_with_session_id,
    )

    sid = _connect(api)
    with Session(api.engine) as db:
        for i in range(5):
            create_chat_message(
                db, ChatMessageCreate(content=f"m{i}", role="human", session_id=sid)
            )
        result = read_top_chat_messages_with_session_id(db, ChatMessagePublic(session_id=sid), 3)
    assert [m.content for m in result] == ["m2", "m3", "m4"]


def test_works_without_output_parser(api, monkeypatch):
    # RAG_API_OUTPUT_PARSER=false 면 체인이 문자열 대신 메시지 객체를 돌려줌
    import core.expl.config as core_config

    base = core_config.get_config("base_config")
    monkeypatch.setattr(
        core_config, "base_config", base.model_copy(update={"output_parser": False})
    )
    sid = _connect(api)
    assert _generate(api, sid, ARTICLE_A).status_code == 200
    assert _explanations(api)[-1].content == "설명 본문"

    events = _chat(api, sid, "질문")
    assert "".join(p["token"] for e, p in events if e == "message").strip() == "설명 본문"


def test_chunks_are_embedded_in_one_batch(api):
    # 기사 하나의 조각들을 조각 수만큼이 아니라 한 번의 임베딩 호출로
    from app.models.retrieval_chunk import RetrievalChunk

    sid = _connect(api)
    _generate(api, sid, ARTICLE_A)
    with Session(api.engine) as db:
        n_chunks = len(db.exec(select(RetrievalChunk)).all())
    assert n_chunks > 1
    assert api.emb.batch_calls == 1


def test_embedding_client_is_reused_per_model_and_key():
    from types import SimpleNamespace

    from app.services.ingest import _embedding_client, get_embedding

    _embedding_client.cache_clear()
    a = SimpleNamespace(embedding_model="text-embedding-3-large", openai_api_key="sk-a")
    b = SimpleNamespace(embedding_model="text-embedding-3-large", openai_api_key="sk-b")
    assert get_embedding(a) is get_embedding(a)  # 같은 모델·키면 재사용
    assert get_embedding(a) is not get_embedding(b)  # 키가 다르면 따로


def test_bad_request_errors_become_400_from_any_route(api, monkeypatch):
    # BadRequestError 를 상속한 에러는 라우터에서 따로 잡지 않아도 400 + detail
    import app.services.explanation as svc_expl
    from app.errors import ArticleValidationError, BadRequestError, PromptNotFoundError

    assert issubclass(ArticleValidationError, BadRequestError)
    assert issubclass(PromptNotFoundError, BadRequestError)

    class NewInputError(BadRequestError):
        pass

    def raise_new(*args, **kwargs):
        raise NewInputError("새로 추가한 입력 오류")

    monkeypatch.setattr(svc_expl, "_build_overrides", raise_new)
    sid = _connect(api)
    resp = _generate(api, sid, ARTICLE_A)
    assert resp.status_code == 400
    assert resp.json() == {"detail": "새로 추가한 입력 오류"}


def test_article_length_boundaries(api):
    # 길이 규칙은 서비스 한 곳: 공백을 뺀 길이로 판단, 응답은 항상 400 + 한국어 이유
    from app.services.article import MAX_ARTICLE_CHARS, MIN_ARTICLE_CHARS

    sid = _connect(api)

    def status(text):
        return _generate(api, sid, text).status_code

    assert status("가" * (MIN_ARTICLE_CHARS - 1)) == 400
    assert status("나" * MIN_ARTICLE_CHARS) == 200
    assert status("다" * MAX_ARTICLE_CHARS) == 200
    too_long = _generate(api, sid, "라" * (MAX_ARTICLE_CHARS + 1))
    assert too_long.status_code == 400 and "길어요" in too_long.json()["detail"]
    # 앞뒤 공백은 세지 않음: 본문은 최대 길이 이내라 통과 (예전에는 모델이 422 로 먼저 막았음)
    assert status("  " + "마" * MAX_ARTICLE_CHARS + "  ") == 200
