export type Tab = "text" | "explanation";

export type Generation =
  | { status: "idle" }
  | { status: "loading"; startedAt: number }
  | { status: "done"; url: string; model: string | null }
  | { status: "error"; message: string };

export type Message = {
  id: string;
  role: "user" | "assistant";
  content: string;
  streaming?: boolean;
  error?: boolean;
};
