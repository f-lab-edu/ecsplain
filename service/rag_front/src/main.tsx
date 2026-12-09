import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

import "pretendard/dist/web/variable/pretendardvariable-dynamic-subset.css"; // 글꼴을 함께 번들 (외부 CDN 불필요)

import App from "./App";
import "./index.css";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
