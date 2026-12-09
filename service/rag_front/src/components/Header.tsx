import { Check, ChevronRight, Refresh } from "./Icons";

const STEPS = ["기사 입력", "설명 생성", "질문하기"];

type Props = {
  step: 1 | 2 | 3;
  onReset: () => void;
  canReset: boolean;
};

export default function Header({ step, onReset, canReset }: Props) {
  return (
    <header className="flex flex-wrap items-center justify-between gap-3 px-1 pb-3">
      <div className="flex items-center gap-3">
        <img src="/ai.png" alt="" className="h-10 w-10 rounded-xl ring-1 ring-slate-200" />
        <div>
          <h1 className="text-[17px] font-bold tracking-tight text-brand-900">ECSPLAIN</h1>
          <p className="text-[13px] text-slate-500">어려운 경제 기사를 쉽게 풀어 주는 AI</p>
        </div>
      </div>

      <div className="flex items-center gap-3">
        <ol className="hidden items-center gap-1 text-[13px] md:flex" aria-label="진행 단계">
          {STEPS.map((label, i) => {
            const n = i + 1;
            const state = n < step ? "done" : n === step ? "current" : "todo";
            return (
              <li key={label} className="flex items-center gap-1">
                {i > 0 && <ChevronRight className="h-3.5 w-3.5 text-slate-300" />}
                <span
                  aria-current={state === "current" ? "step" : undefined}
                  className={
                    "flex items-center gap-1.5 rounded-full px-2.5 py-1 " +
                    (state === "current"
                      ? "bg-brand-600 text-white"
                      : state === "done"
                        ? "bg-brand-50 text-brand-700"
                        : "text-slate-400")
                  }
                >
                  {state === "done" ? (
                    <Check className="h-3.5 w-3.5" />
                  ) : (
                    <span className="tabular-nums">{n}</span>
                  )}
                  {label}
                </span>
              </li>
            );
          })}
        </ol>

        <button
          type="button"
          onClick={onReset}
          disabled={!canReset}
          className="flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-[13px] text-slate-600 transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-40"
        >
          <Refresh className="h-4 w-4" />새 기사
        </button>
      </div>
    </header>
  );
}
