import { useCallback, useEffect, useRef, useState } from "react";

import ArticlePanel from "./components/ArticlePanel";
import ChatPanel from "./components/ChatPanel";
import Header from "./components/Header";
import { Alert } from "./components/Icons";
import {
  ApiError,
  MAX_ARTICLE_CHARS,
  MIN_ARTICLE_CHARS,
  ensureSession,
  generateExplanation,
  loadOptions,
  resetSession,
  streamChat,
} from "./lib/api";
import type { Generation, Message, Tab } from "./types";

let seq = 0;
const newId = () => `m${Date.now()}-${seq++}`;

export default function App() {
  // 설정 · 연결
  const [models, setModels] = useState<string[]>([]);
  const [model, setModel] = useState<string | null>(null);
  const [offline, setOffline] = useState(false);

  // 기사 · 설명
  const [tab, setTab] = useState<Tab>("text");
  const [text, setText] = useState("");
  const [generation, setGeneration] = useState<Generation>({ status: "idle" });
  const genAbort = useRef<AbortController | null>(null);

  // 채팅
  const [messages, setMessages] = useState<Message[]>([]);
  const [streaming, setStreaming] = useState(false);
  const chatAbort = useRef<AbortController | null>(null);

  // 처음 열 때: 모델 목록 + 세션
  useEffect(() => {
    loadOptions()
      .then((o) => {
        setModels(o.generation_models);
        setModel(o.default);
      })
      .catch(() => undefined); // 목록이 없으면 서버 기본 모델로 생성
    ensureSession()
      .then(() => setOffline(false))
      .catch(() => setOffline(true));
  }, []);

  // 만든 PDF 주소(blob:)는 바뀌거나 화면을 떠날 때 정리
  const pdfUrl = generation.status === "done" ? generation.url : null;
  useEffect(() => {
    return () => {
      if (pdfUrl) URL.revokeObjectURL(pdfUrl);
    };
  }, [pdfUrl]);

  // ------------------------------------------------------------------ 설명 생성
  const generate = useCallback(async () => {
    const length = text.trim().length;
    if (length < MIN_ARTICLE_CHARS || length > MAX_ARTICLE_CHARS) return;

    genAbort.current?.abort(); // 앞의 요청이 남아 있으면 버림
    const ctrl = new AbortController();
    genAbort.current = ctrl;

    setGeneration({ status: "loading", startedAt: Date.now() });
    setTab("explanation");
    try {
      const pdf = await generateExplanation(text, model, ctrl.signal);
      if (ctrl.signal.aborted) return;
      setGeneration({ status: "done", url: URL.createObjectURL(pdf), model });
      setOffline(false);
    } catch (e) {
      if (ctrl.signal.aborted) return;
      const message = e instanceof ApiError ? e.message : "설명 생성에 실패했어요.";
      setGeneration({ status: "error", message });
    }
  }, [text, model]);

  // ------------------------------------------------------------------ 채팅
  const send = useCallback(async (query: string) => {
    const userMsg: Message = { id: newId(), role: "user", content: query };
    const aiId = newId();
    setMessages((prev) => [...prev, userMsg, { id: aiId, role: "assistant", content: "", streaming: true }]);
    setStreaming(true);

    const ctrl = new AbortController();
    chatAbort.current = ctrl;
    const update = (patch: Partial<Message> | ((m: Message) => Partial<Message>)) =>
      setMessages((prev) =>
        prev.map((m) => (m.id === aiId ? { ...m, ...(typeof patch === "function" ? patch(m) : patch) } : m)),
      );

    try {
      for await (const token of streamChat(query, ctrl.signal)) {
        update((m) => ({ content: m.content + token }));
      }
      update({ streaming: false });
    } catch (e) {
      if (ctrl.signal.aborted) {
        // 사용자가 멈춤: 받은 데까지 남김
        update((m) => ({ streaming: false, content: m.content || "(답변을 멈췄어요)" }));
      } else {
        const message = e instanceof ApiError ? e.message : "질문을 처리하지 못했어요.";
        update((m) =>
          m.content
            ? { streaming: false, content: `${m.content}\n\n_(${message})_` }
            : { streaming: false, error: true, content: message },
        );
      }
    } finally {
      setStreaming(false);
      chatAbort.current = null;
    }
  }, []);

  const stop = useCallback(() => chatAbort.current?.abort(), []);

  // ------------------------------------------------------------------ 처음부터
  const reset = useCallback(() => {
    genAbort.current?.abort();
    chatAbort.current?.abort();
    resetSession(); // 새 세션: 이전 기사·대화가 답변에 섞이지 않게
    setText("");
    setGeneration({ status: "idle" });
    setMessages([]);
    setTab("text");
  }, []);

  const step: 1 | 2 | 3 =
    generation.status === "done" ? 3 : text.trim().length >= MIN_ARTICLE_CHARS || generation.status !== "idle" ? 2 : 1;

  return (
    <div className="mx-auto flex min-h-full max-w-[1440px] lg:h-full flex-col px-4 pb-4 pt-4 sm:px-6">
      <Header
        step={step}
        onReset={reset}
        canReset={text.length > 0 || messages.length > 0 || generation.status !== "idle"}
      />

      {offline && (
        <div className="mb-3 flex items-center gap-2 rounded-xl border border-amber-200 bg-amber-50 px-4 py-2.5 text-[14px] text-amber-800">
          <Alert className="h-4 w-4 shrink-0" />
          서버에 연결하지 못했어요. 잠시 후 새로고침해 주세요.
        </div>
      )}

      <main className="grid min-h-0 flex-1 grid-cols-1 gap-4 lg:grid-cols-2 [&>section]:h-[78vh] lg:[&>section]:h-auto">
        <ArticlePanel
          tab={tab}
          onTab={setTab}
          text={text}
          onText={setText}
          models={models}
          model={model}
          onModel={setModel}
          generation={generation}
          onGenerate={generate}
        />
        <ChatPanel
          messages={messages}
          streaming={streaming}
          hasArticle={generation.status !== "idle"}
          onSend={send}
          onStop={stop}
        />
      </main>
    </div>
  );
}
