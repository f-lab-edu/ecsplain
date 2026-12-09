// FastAPI 호출 모음.
// 브라우저는 같은 도메인의 /api/* 로 요청하고, Caddy(운영)나 Vite(개발)가 /api 를 떼고 FastAPI 로 넘긴다.
// 그래서 CORS 설정이 필요 없다.

const API = "/api";

// API 라우터가 세션이 없을 때 보내는 detail (service/rag_api/app/routers/*.py)
const SESSION_NOT_FOUND = "session not found";

// 기사 길이 규칙. 서버(service/rag_api/app/services/article.py)와 같은 값.
// 화면에서 먼저 안내하려는 용도이고, 최종 검사는 서버가 한다.
export const MIN_ARTICLE_CHARS = 100;
export const MAX_ARTICLE_CHARS = 20000;

export class ApiError extends Error {}

export type Options = { generation_models: string[]; default: string };

// ---------------------------------------------------------------------------
// 세션
// ---------------------------------------------------------------------------
let sessionId: number | null = null;

async function connect(): Promise<number> {
  const resp = await fetch(`${API}/client_session/connect`, { method: "POST" });
  if (!resp.ok) throw new ApiError("서버에 연결하지 못했어요.");
  const body = (await resp.json()) as { session_id: number };
  sessionId = body.session_id;
  return sessionId;
}

export async function ensureSession(): Promise<number> {
  return sessionId ?? connect();
}

/** '새 기사' 로 처음부터 시작할 때: 다음 요청에서 새 세션을 받음 (대화 기록이 섞이지 않게). */
export function resetSession(): void {
  sessionId = null;
}

/** 404 중에서도 '세션 없음'일 때만 true. 주소가 틀린 404 와 구분한다. */
async function isSessionMissing(resp: Response): Promise<boolean> {
  if (resp.status !== 404) return false;
  try {
    const body = (await resp.clone().json()) as { detail?: unknown };
    return body.detail === SESSION_NOT_FOUND;
  } catch {
    return false;
  }
}

/** 서버가 보낸 detail 문자열을 꺼냄. 없으면 fallback. */
async function errorMessage(resp: Response, fallback: string): Promise<string> {
  if (resp.status === 404) return "서버 주소를 찾지 못했어요. 잠시 후 다시 시도해 주세요.";
  if (resp.status === 422) return "요청 형식이 올바르지 않아요. 모델 선택을 확인해 주세요.";
  try {
    const body = (await resp.json()) as { detail?: unknown };
    if (typeof body.detail === "string") return body.detail;
  } catch {
    // JSON 이 아니면 fallback
  }
  return fallback;
}

// ---------------------------------------------------------------------------
// 설정
// ---------------------------------------------------------------------------
export async function loadOptions(): Promise<Options> {
  const resp = await fetch(`${API}/explanation/options`);
  if (!resp.ok) throw new ApiError("모델 목록을 불러오지 못했어요.");
  return (await resp.json()) as Options;
}

// ---------------------------------------------------------------------------
// 설명 생성 (PDF)
// ---------------------------------------------------------------------------
export async function generateExplanation(
  text: string,
  model: string | null,
  signal?: AbortSignal,
): Promise<Blob> {
  const payload: Record<string, unknown> = { text };
  if (model) payload.options = { generation_model: model };

  // 세션이 사라졌으면 새로 받아서 한 번만 다시 시도
  for (let attempt = 0; attempt < 2; attempt++) {
    const sid = await ensureSession();
    let resp: Response;
    try {
      resp = await fetch(`${API}/explanation/generate/${sid}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal,
      });
    } catch (e) {
      if ((e as Error).name === "AbortError") throw e;
      throw new ApiError("서버에 연결하지 못했어요.");
    }

    if (attempt === 0 && (await isSessionMissing(resp))) {
      await connect();
      continue;
    }
    if (!resp.ok) throw new ApiError(await errorMessage(resp, "설명 생성에 실패했어요."));
    return await resp.blob();
  }
  throw new ApiError("설명 생성에 실패했어요.");
}

// ---------------------------------------------------------------------------
// 채팅 (SSE 스트림)
// ---------------------------------------------------------------------------
// 서버 이벤트 (service/rag_api/app/services/stream_chat.py)
//   event: message  data: {"token": "..."}
//   event: end      data: {}
//   event: error    data: {"detail": "..."}
type SseEvent = { event: string; data: string };

/** fetch 응답 본문을 SSE 이벤트 단위로 잘라서 돌려줌 (EventSource 는 POST 를 못 써서 직접 파싱). */
async function* readSse(body: ReadableStream<Uint8Array>): AsyncGenerator<SseEvent> {
  const reader = body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      // stream: true → 한글처럼 여러 바이트 글자가 조각 경계에서 잘려도 다음 조각과 이어 붙임
      buffer += decoder.decode(value, { stream: true });
      // 서버는 줄 끝을 \r\n 으로 보냄. 조각 끝의 \r 은 다음 조각의 \n 과 짝일 수 있으니 남겨 둠
      let carry = "";
      if (buffer.endsWith("\r")) {
        carry = "\r";
        buffer = buffer.slice(0, -1);
      }
      buffer = buffer.replace(/\r\n?/g, "\n");
      let idx: number;
      while ((idx = buffer.indexOf("\n\n")) !== -1) {
        const block = buffer.slice(0, idx);
        buffer = buffer.slice(idx + 2);
        let event = "message";
        const data: string[] = [];
        for (const line of block.split("\n")) {
          if (line.startsWith("event:")) event = line.slice(6).trim();
          else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
          // ": ping" 같은 주석 줄은 무시
        }
        if (data.length) yield { event, data: data.join("\n") };
      }
      buffer += carry;
    }
  } finally {
    reader.releaseLock();
  }
}

/** 질문을 보내고 답변 조각(token)을 하나씩 돌려줌. 실패하면 ApiError. */
export async function* streamChat(query: string, signal?: AbortSignal): AsyncGenerator<string> {
  const sid = await ensureSession();
  let resp: Response;
  try {
    resp = await fetch(`${API}/chat/get_stream/${sid}`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify({ query }),
      signal,
    });
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e;
    throw new ApiError("서버에 연결하지 못했어요.");
  }

  if (await isSessionMissing(resp)) {
    // 대화 맥락(기사)은 이전 세션에 묶여 있으니, 새 세션만 받고 다시 시작하도록 안내
    await connect();
    throw new ApiError("연결이 새로 만들어졌어요. 기사를 다시 넣고 질문해 주세요.");
  }
  if (!resp.ok || !resp.body) throw new ApiError(await errorMessage(resp, "질문을 처리하지 못했어요."));

  let ended = false;
  for await (const { event, data } of readSse(resp.body)) {
    if (event === "message") {
      try {
        const token = (JSON.parse(data) as { token?: unknown }).token;
        if (typeof token === "string") yield token;
      } catch {
        // 형식이 다른 줄은 건너뜀
      }
    } else if (event === "error") {
      let detail = "답변 생성 중 문제가 생겼어요.";
      try {
        const d = (JSON.parse(data) as { detail?: unknown }).detail;
        if (typeof d === "string") detail = d;
      } catch {
        // 기본 문구 사용
      }
      throw new ApiError(detail);
    } else if (event === "end") {
      ended = true;
      break;
    }
  }
  if (!ended) throw new ApiError("서버와 연결이 끊겼어요. 다시 질문해 주세요.");
}
