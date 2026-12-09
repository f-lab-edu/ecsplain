import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

import type { Message } from "../types";
import { Alert, Bulb, Chat, Send, Stop } from "./Icons";

const SUGGESTIONS = ["이 기사 세 줄로 요약해 줘", "어려운 용어만 골라서 설명해 줘", "내 생활에는 어떤 영향이 있어?"];

type Props = {
  messages: Message[];
  streaming: boolean;
  hasArticle: boolean;
  onSend: (query: string) => void;
  onStop: () => void;
};

export default function ChatPanel({ messages, streaming, hasArticle, onSend, onStop }: Props) {
  const [draft, setDraft] = useState("");
  const listRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  // 새 메시지·토큰이 오면 맨 아래로
  useEffect(() => {
    const el = listRef.current;
    if (el) el.scrollTo({ top: el.scrollHeight });
  }, [messages]);

  // 입력창 높이를 내용에 맞춤 (최대 5줄 정도)
  useEffect(() => {
    const el = inputRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 140)}px`;
  }, [draft]);

  function send(text: string) {
    const q = text.trim();
    if (!q || streaming) return;
    onSend(q);
    setDraft("");
  }

  return (
    <section className="flex min-h-0 flex-col overflow-hidden rounded-2xl border border-slate-200/80 bg-white shadow-[0_1px_2px_rgba(15,23,42,0.04),0_8px_24px_rgba(15,23,42,0.05)]">
      <div className="flex items-center gap-2 border-b border-slate-100 px-5 py-3.5">
        <Chat className="h-[18px] w-[18px] text-brand-600" />
        <h2 className="text-[15px] font-semibold text-slate-900">기사에 대해 묻기</h2>
      </div>

      <div ref={listRef} className="thin-scroll min-h-0 flex-1 overflow-y-auto px-5 py-5" aria-live="polite">
        {messages.length === 0 ? (
          <Empty hasArticle={hasArticle} onPick={send} disabled={streaming} />
        ) : (
          <ul className="flex flex-col gap-5">
            {messages.map((m) => (
              <MessageItem key={m.id} message={m} />
            ))}
          </ul>
        )}
      </div>

      <div className="border-t border-slate-100 p-4">
        <div className="flex items-end gap-2 rounded-2xl border border-slate-200 bg-slate-50/60 p-2 pl-4 transition focus-within:border-brand-200 focus-within:bg-white focus-within:ring-4 focus-within:ring-brand-50">
          <textarea
            ref={inputRef}
            rows={1}
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                e.preventDefault();
                send(draft);
              }
            }}
            maxLength={4000}
            placeholder="궁금한 점을 물어보세요"
            aria-label="질문"
            className="thin-scroll max-h-[140px] flex-1 resize-none bg-transparent py-2 text-[15px] leading-6 text-slate-800 outline-none placeholder:text-slate-400"
          />
          {streaming ? (
            <button
              type="button"
              onClick={onStop}
              aria-label="답변 멈추기"
              className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-slate-800 text-white transition hover:bg-slate-700"
            >
              <Stop className="h-4 w-4" />
            </button>
          ) : (
            <button
              type="button"
              onClick={() => send(draft)}
              aria-label="보내기"
              disabled={!draft.trim()}
              className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-brand-600 text-white transition hover:bg-brand-700 active:scale-95 disabled:bg-slate-200 disabled:text-slate-400"
            >
              <Send className="h-[18px] w-[18px]" />
            </button>
          )}
        </div>
        <p className="mt-2 px-1 text-[12px] text-slate-400">Enter 보내기 · Shift+Enter 줄바꿈 · AI 답변은 틀릴 수 있어요</p>
      </div>
    </section>
  );
}

function Empty({ hasArticle, onPick, disabled }: { hasArticle: boolean; onPick: (q: string) => void; disabled: boolean }) {
  return (
    <div className="flex h-full flex-col items-center justify-center gap-2 text-center">
      <div className="flex h-12 w-12 items-center justify-center rounded-full bg-amber-50 text-amber-500">
        <Bulb className="h-6 w-6" />
      </div>
      <p className="text-[15px] font-semibold text-slate-800">궁금한 용어나 배경을 물어보세요</p>
      <p className="max-w-xs text-[14px] text-slate-500">
        {hasArticle ? "설명을 기다리는 동안에도 질문할 수 있어요." : "기사를 넣고 설명을 생성하면 그 기사를 바탕으로 답해 드려요."}
      </p>
      <div className="mt-3 flex max-w-md flex-wrap justify-center gap-2">
        {SUGGESTIONS.map((s) => (
          <button
            key={s}
            type="button"
            disabled={disabled}
            onClick={() => onPick(s)}
            className="rounded-full border border-slate-200 bg-white px-3.5 py-1.5 text-[13px] text-slate-600 transition hover:border-brand-200 hover:bg-brand-50 hover:text-brand-700 disabled:opacity-50"
          >
            {s}
          </button>
        ))}
      </div>
    </div>
  );
}

function MessageItem({ message }: { message: Message }) {
  const isUser = message.role === "user";
  return (
    <li className={"flex gap-3 " + (isUser ? "flex-row-reverse" : "")}>
      <img
        src={isUser ? "/user.png" : "/ai.png"}
        alt={isUser ? "나" : "ECSPLAIN"}
        className="h-8 w-8 shrink-0 rounded-lg ring-1 ring-slate-200"
      />
      {isUser ? (
        <div className="max-w-[80%] whitespace-pre-wrap rounded-2xl rounded-tr-md bg-brand-600 px-4 py-2.5 text-[15px] leading-7 text-white">
          {message.content}
        </div>
      ) : message.error ? (
        <div className="flex max-w-[85%] items-start gap-2 rounded-2xl rounded-tl-md border border-rose-100 bg-rose-50 px-4 py-2.5 text-[14px] leading-6 text-rose-700">
          <Alert className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{message.content}</span>
        </div>
      ) : (
        <div className="min-w-0 max-w-[85%] rounded-2xl rounded-tl-md bg-slate-50 px-4 py-2.5">
          {message.content ? (
            <div className={"prose-chat " + (message.streaming ? "typing-caret" : "")}>
              <ReactMarkdown remarkPlugins={[remarkGfm]}>{message.content}</ReactMarkdown>
            </div>
          ) : (
            <span className="flex gap-1 py-2" aria-label="답변 준비 중">
              {[0, 1, 2].map((i) => (
                <span
                  key={i}
                  className="h-1.5 w-1.5 animate-bounce rounded-full bg-slate-400"
                  style={{ animationDelay: `${i * 0.15}s` }}
                />
              ))}
            </span>
          )}
        </div>
      )}
    </li>
  );
}
