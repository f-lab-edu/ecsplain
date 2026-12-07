import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Generator, Optional

import requests
import streamlit as st
from settings import get_settings  # web 쪽 settings.py (public_ip)
from streamlit_pdf_viewer import pdf_viewer

logger = logging.getLogger()
logging.basicConfig(level=logging.INFO)

settings = get_settings()
API_URL = f"http://{settings.public_ip}:8000"
SESSION_NOT_FOUND = "session not found"  # API 라우터가 세션이 없을 때 보내는 detail

st.set_page_config(page_title="ECSPLAINER", layout="wide")

st.markdown("""
<style>
/* -----------------------------
   App layout / background
------------------------------ */
:root{
  --bg: #F6F7FB;
  --panel: #FFFFFF;
  --border: rgba(15,23,42,0.10);
  --text: rgba(15,23,42,0.92);
  --muted: rgba(15,23,42,0.55);
  --shadow: 0 1px 2px rgba(0,0,0,0.05), 0 16px 36px rgba(0,0,0,0.08);
  --shadow-soft: 0 1px 2px rgba(0,0,0,0.04), 0 10px 24px rgba(0,0,0,0.06);
  --radius: 14px;
}

html, body, [data-testid="stAppViewContainer"]{
  background: var(--bg) !important;
  color: var(--text);
}

header { visibility: hidden; height: 0; }

.block-container{
  padding-top: 0.25rem !important;
  padding-bottom: 0.25rem !important;
  padding-left: 0.6rem !important;
  padding-right: 0.6rem !important;
}

/* -----------------------------
   Panels
------------------------------ */
div[data-testid="stHorizontalBlock"] > div[data-testid="column"],
div[data-testid="stHorizontalBlock"] > div{
  background: #FFFFFF !important;
  border: 1px solid rgba(15,23,42,0.08) !important;
  border-radius: 14px !important;
  box-shadow: 0 1px 2px rgba(0,0,0,0.05), 0 16px 36px rgba(0,0,0,0.10) !important;
  overflow: hidden !important;
}

div[data-testid="stHorizontalBlock"] > div > div{
  padding: 10px 12px 12px 12px !important;
}

/* -----------------------------
   Tabs
------------------------------ */
div[data-testid="stTabs"]{
  margin-top: 0 !important;
}
div[data-testid="stTabs"] [role="tablist"]{
  padding: 8px !important;
  gap: 8px;
  border-bottom: none !important;
  background: #F6F7FB !important;
  border-radius: 12px !important;
  display: inline-flex !important;
  width: auto !important;
}
div[data-testid="stTabs"] button[role="tab"]{
  border-radius: 8px !important;
  padding: 10px 20px !important;
  font-weight: 600 !important;
  font-size: 14px !important;
  border: none !important;
  background: transparent !important;
  color: rgba(15,23,42,0.55) !important;
  transition: all 0.2s ease !important;
  box-shadow: none !important;
}
div[data-testid="stTabs"] button[role="tab"]:hover{
  background: rgba(15,23,42,0.04) !important;
  color: rgba(15,23,42,0.75) !important;
}
div[data-testid="stTabs"] button[role="tab"][aria-selected="true"]{
  background: #FFFFFF !important;
  color: #2563EB !important;
  box-shadow: 0 1px 3px rgba(15,23,42,0.08), 0 2px 8px rgba(37,99,235,0.12) !important;
}
div[data-testid="stTabs"] [data-testid="stTabsContent"]{
  padding-top: 16px !important;
}

/* -----------------------------
   TextArea
------------------------------ */
div[data-testid="stTextArea"]{
  background: transparent !important;
  border: 0 !important;
  box-shadow: none !important;
  padding: 0 !important;
}
div[data-testid="stTextArea"] textarea{
  border-radius: 12px !important;
  border: 1px solid rgba(15,23,42,0.10) !important;
  background: #F9FAFB !important;
  box-shadow: var(--shadow-soft) !important;
}
div[data-testid="stTextArea"] textarea:focus{
  outline: none !important;
  border-color: rgba(15,23,42,0.18) !important;
  box-shadow: 0 1px 2px rgba(0,0,0,0.06), 0 12px 28px rgba(0,0,0,0.08) !important;
}

/* -----------------------------
   Buttons
------------------------------ */
div.stButton > button{
  border-radius: 10px !important;
  border: 1px solid rgba(15,23,42,0.10) !important;
  box-shadow: 0 1px 2px rgba(0,0,0,0.04) !important;
  font-weight: 600;
}

/* -----------------------------
   Chat Messages
------------------------------ */
div[data-testid="stChatMessage"]{
  padding: 8px 16px !important;
  margin-bottom: 16px !important;
  display: flex !important;
}

/* Chat message 내용 텍스트 크기 */
div[data-testid="stChatMessage"] p {
  font-size: 16px !important;
  line-height: 1.6 !important;
}

/* Chat message 아바타 크기 조절 */
div[data-testid="stChatMessage"] img {
  width: 80px !important;
  height: 80px !important;
  min-width: 80px !important;
  min-height: 80px !important;
  border-radius: 50% !important;
  object-fit: cover !important;
}

/* 아바타 컨테이너 */
div[data-testid="stChatMessage"] > div:first-child {
  width: 80px !important;
  height: 80px !important;
  min-width: 80px !important;
  min-height: 80px !important;
}

/* User 메시지: 오른쪽 정렬 */
div[data-testid="stChatMessage"]:has(img[src*="user"]) {
  flex-direction: row-reverse !important;
}

div[data-testid="stChatMessage"]:has(img[src*="user"]) > div:first-child {
  margin-left: 16px !important;
  margin-right: 0 !important;
}

/* Assistant 메시지: 왼쪽 정렬 */
div[data-testid="stChatMessage"]:has(img[src*="ai"]) {
  flex-direction: row !important;
}

div[data-testid="stChatMessage"]:has(img[src*="ai"]) > div:first-child {
  margin-right: 16px !important;
  margin-left: 0 !important;
}

/* -----------------------------
   ChatInput
------------------------------ */
div[data-testid="stChatInput"] {
  padding: 0 !important;
  margin: 0 !important;
  overflow: visible !important;
}

div[data-testid="stChatInput"] > div {
  background: transparent !important;
  border: 0 !important;
  box-shadow: none !important;
  padding: 0 !important;
  margin: 0 !important;
  overflow: visible !important;
}

div[data-testid="stChatInput"] div[data-baseweb="textarea"] {
  display: flex !important;
  align-items: center !important;
  gap: 12px !important;
  width: 100% !important;
  min-height: 56px !important;
  
  background: rgba(255,255,255,0.96) !important;
  border: 1px solid rgba(15,23,42,0.12) !important;
  border-radius: 16px !important;
  box-shadow: 0 1px 2px rgba(15,23,42,0.06), 0 12px 30px rgba(15,23,42,0.10) !important;
  
  padding: 14px 14px 14px 20px !important;
  overflow: visible !important;
}

div[data-testid="stChatInput"] div[data-baseweb="base-input"] {
  background: transparent !important;
  border: 0 !important;
  box-shadow: none !important;
  outline: none !important;
  padding: 0 !important;
  margin: 0 !important;
  flex: 1 !important;
  display: flex !important;
  align-items: center !important;
  overflow: visible !important;
}

div[data-testid="stChatInput"] div[data-baseweb="base-input"]::before,
div[data-testid="stChatInput"] div[data-baseweb="base-input"]::after {
  display: none !important;
}

div[data-testid="stChatInput"] textarea[data-testid="stChatInputTextArea"] {
  flex: 1 !important;
  width: 100% !important;
  min-width: 0 !important;
  
  background: transparent !important;
  border: 0 !important;
  box-shadow: none !important;
  outline: none !important;
  
  padding: 0 !important;
  margin: 0 !important;
  
  font-size: 15px !important;
  line-height: 1.5 !important;
  resize: none !important;
  text-indent: 0 !important;
}

div[data-testid="stChatInput"] textarea[data-testid="stChatInputTextArea"]::placeholder {
  color: rgba(15,23,42,0.4) !important;
  opacity: 1 !important;
}

div[data-testid="stChatInput"] button {
  flex-shrink: 0 !important;
  width: 42px !important;
  height: 42px !important;
  min-width: 42px !important;
  min-height: 42px !important;
  
  border-radius: 10px !important;
  border: 0 !important;
  margin: 0 !important;
  padding: 0 !important;
  
  background: #2563EB !important;
  box-shadow: 0 4px 12px rgba(37,99,235,0.25) !important;
  
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
  align-self: center !important;
  
  cursor: pointer !important;
  
  position: relative !important;
  overflow: hidden !important;
}

div[data-testid="stChatInput"] button svg {
  display: none !important;
}

div[data-testid="stChatInput"] button::before {
  content: "🗝️" !important;
  font-size: 22px !important;
  position: absolute !important;
  top: 50% !important;
  left: 50% !important;
  transform: translate(-50%, -50%) !important;
  filter: brightness(0) invert(1) !important;
  text-shadow: 0 0 3px rgba(255,255,255,0.8) !important;
}

div[data-testid="stChatInput"] button:hover {
  background: #1d4ed8 !important;
  box-shadow: 0 6px 16px rgba(37,99,235,0.35) !important;
  transform: scale(1.05) !important;
  transition: all 0.2s ease !important;
}

div[data-testid="stChatInput"] button:hover svg {
  display: none !important;
}

div[data-testid="stChatInput"] div[data-baseweb="textarea"]:focus-within {
  border-color: rgba(59,130,246,0.40) !important;
  box-shadow: 0 0 0 3px rgba(59,130,246,0.14), 0 12px 30px rgba(15,23,42,0.12) !important;
}

div[data-testid="stChatInput"] textarea[data-testid="stChatInputTextArea"]:focus {
  outline: none !important;
  border: 0 !important;
  box-shadow: none !important;
}
</style>
""", unsafe_allow_html=True)

col1, col2 = st.columns([1, 1], gap="small", width="stretch", border=False)

# ---------------------------------------------------------------------------
# 초기화 (다른 코드보다 먼저)
# ---------------------------------------------------------------------------
HEIGHT = 800
avatars = {
    "assistant": "/app/assets/ai_icon_512.png",
    "user": "/app/assets/user_icon_512.png",
}
if "messages" not in st.session_state:
    st.session_state.messages = []
if "is_streaming" not in st.session_state:
    st.session_state.is_streaming = False


# ---------------------------------------------------------------------------
# API 호출
# ---------------------------------------------------------------------------
def connect(force: bool = False):
    # 평소에는 세션이 없을 때만, force=True면 있어도 새로 받음 (서버가 404를 줬을 때)
    if force or "session_id" not in st.session_state:
        resp = requests.post(f"{API_URL}/client_session/connect", timeout=10)
        resp.raise_for_status()
        st.session_state.session_id = resp.json()["session_id"]


@st.cache_data(ttl=300)  # 5분마다 서버 목록 갱신
def load_options():
    resp = requests.get(f"{API_URL}/explanation/options", timeout=5)
    resp.raise_for_status()
    return resp.json()


@st.cache_resource
def get_executor() -> ThreadPoolExecutor:
    """설명 생성을 백그라운드에서 돌릴 스레드 풀 (서버 전체에서 하나만 만듦)."""
    return ThreadPoolExecutor(max_workers=8, thread_name_prefix="explain")


def is_session_missing(resp: requests.Response) -> bool:
    """우리 API 가 '세션이 없다'고 한 404 인지. 주소가 틀린 404·프록시 404 와 구분."""
    if resp.status_code != 404:
        return False
    try:
        return resp.json().get("detail") == SESSION_NOT_FOUND
    except ValueError:  # 본문이 JSON 이 아님 (프록시가 보낸 404 등)
        return False


def call_generate_api(session_id: int, text: str, model: Optional[str]) -> dict:
    """백그라운드 스레드에서 실행되는 순수 함수.
    화면과 연결되지 않은 스레드라 st.session_state나 st.* 함수를 쓰면 안 됨.
    결과: {"pdf": bytes} 또는 {"error": str}. 세션을 새로 받았으면 "new_session_id"도 포함."""
    payload: dict = {"text": text}
    # 사용자가 고른 모델이 있으면 함께 보냄. 없으면 서버 기본 모델(APP_GENERATION_MODEL)
    if model:
        payload["options"] = {"generation_model": model}

    result: dict = {}
    for attempt in range(2):
        try:
            resp = requests.post(
                f"{API_URL}/explanation/generate/{session_id}",
                json=payload,
                timeout=(5, 300),  # 연결 5초, 생성은 최대 5분
            )
        except requests.RequestException:
            return {**result, "error": "서버에 연결하지 못했어요."}

        if is_session_missing(resp) and attempt == 0:
            # 세션이 없어졌으면 새로 받고 한 번 더 (session_state 갱신은 화면 쪽에서)
            try:
                r = requests.post(f"{API_URL}/client_session/connect", timeout=10)
                r.raise_for_status()
            except requests.RequestException:
                return {"error": "서버에 연결하지 못했어요."}
            session_id = r.json()["session_id"]
            result["new_session_id"] = session_id
            continue
        if resp.status_code == 404:  # 세션 문제가 아닌 404: 주소가 틀렸거나 서버 버전이 다름
            message = "설명 서버 주소를 찾지 못했어요. 잠시 후 다시 시도해 주세요."
            return {**result, "error": message}
        if resp.status_code == 422:  # 요청 형식 오류 (허용 안 된 모델 등). 기사 길이는 400 + 이유
            return {**result, "error": "요청 형식이 올바르지 않아요. 모델 선택을 확인해 주세요."}
        if not resp.ok:
            try:
                detail = resp.json().get("detail")
            except ValueError:
                detail = None
            message = detail if isinstance(detail, str) else "설명 생성에 실패했어요."
            return {**result, "error": message}

        return {**result, "pdf": resp.content}

    return {**result, "error": "설명 생성에 실패했어요."}


def collect_explanation_result() -> bool:
    """백그라운드 작업이 끝났으면 결과를 session_state로 옮김. 옮겼으면 True."""
    future = st.session_state.get("explain_future")
    if future is None or not future.done():
        return False

    st.session_state.pop("explain_future")
    try:
        result = future.result()
    except Exception:
        logger.exception("설명 생성 작업 실패")
        result = {"error": "설명 생성에 실패했어요."}

    if "new_session_id" in result:
        st.session_state.session_id = result["new_session_id"]
    if "pdf" in result:
        st.session_state.article_pdf = result["pdf"]
    else:
        st.session_state.explain_error = result["error"]
    return True


def parse_answer(lines):
    """서버가 보내는 SSE(event + JSON data)를 글자 조각으로. 오류도 화면에 문장으로 표시."""
    event = "message"
    try:
        for line in lines:
            line = (line or "").rstrip("\r\n")
            if line.startswith("event:"):
                event = line[len("event:"):].strip()
            elif line.startswith("data:"):
                try:
                    payload = json.loads(line[len("data:"):].strip() or "{}")
                except ValueError:
                    continue
                if event == "message":
                    yield payload.get("token", "")
                elif event == "error":
                    yield f"\n\n({payload.get('detail', '답변 중 문제가 생겼어요.')})"
                    return
                elif event == "end":
                    return
    except requests.RequestException:
        yield "\n\n(서버와 연결이 끊겼어요. 다시 질문해 주세요.)"


def _error_lines(detail: str):
    """화면에 보여줄 오류 문장 하나를 서버 응답과 같은 SSE 형식으로."""
    return iter(["event: error", "data: " + json.dumps({"detail": detail}, ensure_ascii=False)])


def get_stream(query):
    """질문을 보내고 응답 줄을 돌려줌. 실패하면 화면에 보여줄 문장 하나만 돌려줌."""
    try:
        resp = requests.post(
            f"{API_URL}/chat/get_stream/{st.session_state.session_id}",
            json={"query": query},
            stream=True,
            timeout=(5, 300),
        )
    except requests.RequestException:
        return _error_lines("서버에 연결하지 못했어요.")
    if is_session_missing(resp):
        connect(force=True)  # 세션이 없어졌으면 새로 받음
        return _error_lines("연결이 새로 만들어졌어요. 기사를 다시 넣고 질문해 주세요.")
    if resp.status_code == 404:  # 세션 문제가 아닌 404: 주소가 틀렸거나 서버 버전이 다름
        return _error_lines("채팅 서버 주소를 찾지 못했어요. 잠시 후 다시 시도해 주세요.")
    if not resp.ok:
        return _error_lines("질문을 처리하지 못했어요.")
    resp.encoding = "utf-8"
    return resp.iter_lines(decode_unicode=True)


# ---------------------------------------------------------------------------
# 화면 콜백
# ---------------------------------------------------------------------------
def conversation_fragment():
    for message in st.session_state.messages:
        with st.chat_message(message["role"], avatar=avatars[message["role"]]):
            if isinstance(message["content"], str):
                st.markdown(message["content"])
            elif isinstance(message["content"], Generator):
                message["content"] = st.write_stream(message["content"])
                st.session_state.is_streaming = False
                st.rerun()


def chat_input_submit():
    query = st.session_state.chat_input_submit
    st.session_state.messages.append({"role": "user", "content": query})
    st.session_state.is_streaming = True

    answer = parse_answer(get_stream(query))
    st.session_state.messages.append({"role": "assistant", "content": answer})


def request_explanation(tab: str = "설명"):
    """'설명 생성'·'다시 시도' 버튼 콜백.

    백그라운드에서 생성을 시작하고 탭을 바꿈 (기다리지 않음).
    """
    # 입력창(위젯)은 텍스트 탭이 닫히면 값이 지워지므로, 제출한 기사를 별도 키에 보관
    if "article_text" in st.session_state:
        st.session_state.article_draft = st.session_state.article_text
    st.session_state.pop("article_pdf", None)
    st.session_state.pop("explain_error", None)
    # 백그라운드 작업 시작. 이전 작업이 아직 돌고 있으면 그 결과는 버려짐
    st.session_state.explain_future = get_executor().submit(
        call_generate_api,
        st.session_state.session_id,
        st.session_state.get("article_draft", ""),
        st.session_state.get("generation_model"),
    )
    st.session_state.explain_started_at = time.time()
    st.session_state.article_tab = tab


def explanation_panel():
    """설명 탭 내용. 생성 중에는 fragment로 이 부분만 2초마다 다시 그려 진행 상태를 확인."""
    if collect_explanation_result():
        st.rerun()  # 끝났으면 화면 전체를 다시 그려서 주기적 확인을 멈춤

    if "explain_future" in st.session_state:
        elapsed = int(time.time() - st.session_state.get("explain_started_at", time.time()))
        st.info(f"설명을 생성하고 있어요... ({elapsed}초) 그동안 오른쪽에서 질문할 수 있어요.")
    elif "article_pdf" in st.session_state:
        st.download_button(
            "PDF 내려받기", st.session_state.article_pdf,
            file_name="explanation.pdf", mime="application/pdf",
        )
        with st.container(height=HEIGHT, border=False):
            pdf_viewer(st.session_state.article_pdf)
    elif "explain_error" in st.session_state:
        st.error(st.session_state.explain_error)
        # fragment 안의 버튼은 fragment만 다시 실행해서, 2초 확인이 켜지지 않음
        # → 작업을 시작한 뒤 화면 전체를 다시 실행해야 확인이 켜짐
        if st.button("다시 시도"):
            request_explanation()
            st.rerun()
    else:
        st.info("아직 생성된 설명이 없어요. 텍스트 탭에서 '설명 생성'을 눌러 주세요.")


# ---------------------------------------------------------------------------
# 화면
# ---------------------------------------------------------------------------
connect()

with col1:
    # 생성 모델 선택 (서버가 허용한 목록, 기본값은 서버 설정)
    try:
        opts = load_options()
        st.selectbox(
            "설명 모델",
            opts["generation_models"],
            index=opts["generation_models"].index(opts["default"]),
            key="generation_model",
        )
    except requests.RequestException:
        logger.warning("모델 목록을 불러오지 못해 서버 기본 모델을 사용합니다.")

    # on_change="rerun": 어느 탭이 열렸는지 추적해야 .open이 True/False가 됨 (지정 안 하면 None)
    tab_text, tab_pdf = st.tabs(["텍스트", "설명"], on_change="rerun", key="article_tab")

    if tab_text.open:
        # 다른 탭에 다녀오면 입력창 값이 지워지므로, 보관해 둔 기사로 다시 채움
        if "article_text" not in st.session_state:
            st.session_state.article_text = st.session_state.get("article_draft", "")
        with tab_text:
            with st.container(height=HEIGHT, border=False):
                with st.form(key="test", border=False):
                    st.text_area(
                        "기사 입력", placeholder="텍스트를 입력하세요", key="article_text",
                        height=HEIGHT - 100, label_visibility="hidden",
                    )
                    st.form_submit_button(
                        "설명 생성", on_click=request_explanation, type="primary"
                    )

    if tab_pdf.open:
        with tab_pdf:
            # 생성 중일 때만 2초마다 이 부분을 다시 실행 (끝나면 멈춤)
            pending = "explain_future" in st.session_state
            st.fragment(explanation_panel, run_every="2s" if pending else None)()

with col2:
    with st.container(height=HEIGHT, border=False):
        conversation_fragment()

    st.chat_input("질문을 입력하세요.", key="chat_input_submit", on_submit=chat_input_submit)
