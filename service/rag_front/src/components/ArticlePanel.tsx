import { useEffect, useState } from "react";

import { MAX_ARTICLE_CHARS, MIN_ARTICLE_CHARS } from "../lib/api";
import type { Generation, Tab } from "../types";
import { Alert, Download, External, FileText, Refresh, Sparkles, Spinner } from "./Icons";

type Props = {
  tab: Tab;
  onTab: (tab: Tab) => void;
  text: string;
  onText: (text: string) => void;
  models: string[];
  model: string | null;
  onModel: (model: string) => void;
  generation: Generation;
  onGenerate: () => void;
};

export default function ArticlePanel(props: Props) {
  const { tab, onTab, models, model, onModel, generation } = props;
  const busy = generation.status === "loading";

  return (
    <section className="flex min-h-0 flex-col overflow-hidden rounded-2xl border border-slate-200/80 bg-white shadow-[0_1px_2px_rgba(15,23,42,0.04),0_8px_24px_rgba(15,23,42,0.05)]">
      {/* 패널 머리 */}
      <div className="flex items-center justify-between gap-3 border-b border-slate-100 px-5 pt-4">
        <div className="flex items-end gap-4 sm:gap-5">
          <h2 className="flex items-center gap-2 whitespace-nowrap pb-3 text-[15px] font-semibold text-slate-900">
            <FileText className="h-[18px] w-[18px] text-brand-600" />
            기사
          </h2>
          <div role="tablist" className="flex gap-4 text-[14px]">
            <TabButton active={tab === "text"} onClick={() => onTab("text")}>
              텍스트
            </TabButton>
            <TabButton active={tab === "explanation"} onClick={() => onTab("explanation")}>
              설명
              {busy && <Spinner className="h-3.5 w-3.5 text-brand-500" />}
              {generation.status === "done" && <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />}
            </TabButton>
          </div>
        </div>

        {models.length > 0 && (
          <label className="mb-3 flex min-w-0 items-center gap-2 text-[13px] text-slate-500">
            <span className="hidden sm:inline">모델</span>
            <select
              value={model ?? ""}
              onChange={(e) => onModel(e.target.value)}
              disabled={busy}
              className="min-w-0 max-w-[150px] truncate rounded-lg border border-slate-200 bg-slate-50 py-1.5 pl-2.5 pr-7 sm:max-w-none text-[13px] text-slate-700 outline-none transition focus:border-brand-200 focus:ring-2 focus:ring-brand-100 disabled:opacity-50"
            >
              {models.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
          </label>
        )}
      </div>

      {/* 본문 */}
      <div className="flex min-h-0 flex-1 flex-col">
        {tab === "text" ? <TextTab {...props} /> : <ExplanationTab {...props} />}
      </div>
    </section>
  );
}

function TabButton({
  active,
  onClick,
  children,
}: {
  active: boolean;
  onClick: () => void;
  children: React.ReactNode;
}) {
  return (
    <button
      type="button"
      role="tab"
      aria-selected={active}
      onClick={onClick}
      className={
        "-mb-px flex items-center gap-1.5 whitespace-nowrap border-b-2 pb-3 transition " +
        (active ? "border-brand-600 font-semibold text-brand-700" : "border-transparent text-slate-500 hover:text-slate-800")
      }
    >
      {children}
    </button>
  );
}

// ---------------------------------------------------------------------------
// 텍스트 탭
// ---------------------------------------------------------------------------
function TextTab({ text, onText, generation, onGenerate }: Props) {
  const [touched, setTouched] = useState(false);
  const length = text.trim().length;
  const tooShort = length < MIN_ARTICLE_CHARS;
  const tooLong = length > MAX_ARTICLE_CHARS;
  const busy = generation.status === "loading";

  const hint = tooLong
    ? `기사가 너무 길어요. ${MAX_ARTICLE_CHARS.toLocaleString()}자 이하로 줄여 주세요.`
    : tooShort
      ? `${MIN_ARTICLE_CHARS}자 이상 입력해 주세요. (${MIN_ARTICLE_CHARS - length}자 더)`
      : null;

  function submit() {
    setTouched(true);
    if (tooShort || tooLong || busy) return;
    onGenerate();
  }

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-3 p-5">
      <textarea
        value={text}
        onChange={(e) => onText(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) submit();
        }}
        placeholder={"설명이 필요한 경제 기사 본문을 붙여 넣으세요.\n\n예) 한국은행이 기준금리를 연 3.50%로 동결했다. 금융통화위원회는 …"}
        aria-label="기사 본문"
        className="thin-scroll min-h-[240px] flex-1 resize-none rounded-xl border border-slate-200 bg-slate-50/60 p-4 text-[15px] leading-7 text-slate-800 outline-none transition placeholder:text-slate-400 focus:border-brand-200 focus:bg-white focus:ring-4 focus:ring-brand-50"
      />

      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="text-[13px]">
          <span className={"tabular-nums " + (tooLong ? "text-rose-600" : "text-slate-400")}>
            {length.toLocaleString()} / {MAX_ARTICLE_CHARS.toLocaleString()}자
          </span>
          {touched && hint && <span className="ml-3 text-rose-600">{hint}</span>}
        </div>

        <div className="flex items-center gap-3">
          <span className="hidden text-[12px] text-slate-400 lg:inline">⌘/Ctrl + Enter</span>
          <button
            type="button"
            onClick={submit}
            disabled={busy}
            className="flex items-center gap-2 rounded-xl bg-brand-600 px-5 py-2.5 text-[14px] font-semibold text-white shadow-sm transition hover:bg-brand-700 active:scale-[0.98] disabled:cursor-wait disabled:opacity-60"
          >
            {busy ? <Spinner className="h-4 w-4" /> : <Sparkles className="h-4 w-4" />}
            {busy ? "생성 중…" : "설명 생성"}
          </button>
        </div>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// 설명 탭
// ---------------------------------------------------------------------------
function ExplanationTab({ generation, onGenerate, onTab }: Props) {
  if (generation.status === "loading") return <Loading startedAt={generation.startedAt} />;

  if (generation.status === "error") {
    return (
      <Center>
        <div className="flex h-12 w-12 items-center justify-center rounded-full bg-rose-50 text-rose-500">
          <Alert className="h-6 w-6" />
        </div>
        <p className="text-[15px] font-semibold text-slate-800">설명을 만들지 못했어요</p>
        <p className="max-w-sm text-[14px] text-slate-500">{generation.message}</p>
        <div className="mt-2 flex gap-2">
          <button
            type="button"
            onClick={() => onTab("text")}
            className="rounded-lg border border-slate-200 px-4 py-2 text-[14px] text-slate-600 hover:bg-slate-50"
          >
            기사 수정
          </button>
          <button
            type="button"
            onClick={onGenerate}
            className="flex items-center gap-1.5 rounded-lg bg-brand-600 px-4 py-2 text-[14px] font-semibold text-white hover:bg-brand-700"
          >
            <Refresh className="h-4 w-4" />
            다시 시도
          </button>
        </div>
      </Center>
    );
  }

  if (generation.status === "done") {
    return (
      <div className="flex min-h-0 flex-1 flex-col">
        <div className="flex items-center justify-between gap-2 border-b border-slate-100 px-5 py-2.5 text-[13px]">
          <span className="text-slate-500">
            {generation.model ? (
              <>
                <span className="font-medium text-slate-700">{generation.model}</span> 로 생성한 해설
              </>
            ) : (
              "생성한 해설"
            )}
          </span>
          <div className="flex gap-1.5">
            <a
              href={generation.url}
              target="_blank"
              rel="noreferrer"
              className="flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-slate-600 hover:bg-slate-100"
            >
              <External className="h-4 w-4" />새 탭
            </a>
            <a
              href={generation.url}
              download="ecsplain_explanation.pdf"
              className="flex items-center gap-1.5 rounded-lg bg-brand-50 px-2.5 py-1.5 font-medium text-brand-700 hover:bg-brand-100"
            >
              <Download className="h-4 w-4" />
              PDF 내려받기
            </a>
          </div>
        </div>
        {canShowPdfInline() ? (
          <iframe title="기사 해설 PDF" src={generation.url} className="min-h-[420px] w-full flex-1 bg-slate-100" />
        ) : (
          <Center>
            <div className="flex h-12 w-12 items-center justify-center rounded-full bg-emerald-50 text-emerald-600">
              <FileText className="h-6 w-6" />
            </div>
            <p className="text-[15px] font-semibold text-slate-800">해설이 준비됐어요</p>
            <p className="text-[14px] text-slate-500">이 브라우저는 화면 안에서 PDF를 보여 줄 수 없어요. 위의 버튼으로 열어 보세요.</p>
          </Center>
        )}
      </div>
    );
  }

  return (
    <Center>
      <div className="flex h-12 w-12 items-center justify-center rounded-full bg-brand-50 text-brand-600">
        <Sparkles className="h-6 w-6" />
      </div>
      <p className="text-[15px] font-semibold text-slate-800">아직 생성한 해설이 없어요</p>
      <p className="text-[14px] text-slate-500">기사를 붙여 넣고 ‘설명 생성’을 누르면 여기에 해설이 나와요.</p>
      <button
        type="button"
        onClick={() => onTab("text")}
        className="mt-2 rounded-lg border border-slate-200 px-4 py-2 text-[14px] text-slate-600 hover:bg-slate-50"
      >
        기사 입력하러 가기
      </button>
    </Center>
  );
}

function Loading({ startedAt }: { startedAt: number }) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    const id = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, []);
  const sec = Math.max(0, Math.floor((now - startedAt) / 1000));

  return (
    <Center>
      <Spinner className="h-10 w-10 text-brand-500" />
      <p className="text-[15px] font-semibold text-slate-800">해설을 만들고 있어요…</p>
      <p className="text-[14px] text-slate-500">
        <span className="tabular-nums">{sec}</span>초 경과 · 기사 길이와 모델에 따라 시간이 걸릴 수 있어요
      </p>
      <p className="mt-1 rounded-lg bg-slate-50 px-3 py-2 text-[13px] text-slate-500">
        기다리는 동안 오른쪽에서 궁금한 점을 먼저 물어봐도 돼요.
      </p>
    </Center>
  );
}

/** 페이지 안에 PDF 를 띄울 수 있는 브라우저인지 (대부분의 휴대폰 브라우저는 못 함). */
function canShowPdfInline(): boolean {
  const nav = navigator as Navigator & { pdfViewerEnabled?: boolean };
  if (typeof nav.pdfViewerEnabled === "boolean") return nav.pdfViewerEnabled;
  return !/Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
}

function Center({ children }: { children: React.ReactNode }) {
  return <div className="flex flex-1 flex-col items-center justify-center gap-2 p-8 text-center">{children}</div>;
}
