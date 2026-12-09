# ECSPLAIN 화면 (React + Vite + TypeScript)

## 로컬에서 띄우기
```bash
cd service/rag_front
npm install          # 처음 한 번
npm run dev          # http://localhost:5173
```
- `/api/*` 요청은 Vite 가 FastAPI(기본 `http://localhost:8000`)로 넘깁니다.
- 다른 API 를 쓰려면: `API_TARGET=http://<주소>:8000 npm run dev`

## 검사 · 빌드
```bash
npm run typecheck    # 타입 검사
npm run build        # dist/ 에 정적 파일 생성
```

## 구조
| 파일 | 역할 |
|---|---|
| `src/lib/api.ts` | FastAPI 호출 (세션 재발급, PDF 생성, 채팅 SSE 파싱) |
| `src/App.tsx` | 화면 상태 (기사·설명·채팅) |
| `src/components/Header.tsx` | 로고 · 진행 단계 · 새 기사 |
| `src/components/ArticlePanel.tsx` | 기사 입력 · 설명(PDF) 탭 |
| `src/components/ChatPanel.tsx` | 질문 · 스트리밍 답변 |

## 배포
`docker/Dockerfile.front` 가 이 폴더를 빌드해 Caddy 이미지(`/srv`)에 담고,
`docker/Caddyfile` 이 화면과 `/api` 프록시를 함께 처리합니다.
