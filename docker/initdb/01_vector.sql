-- DB 를 처음 만들 때(데이터 볼륨이 비어 있을 때) 한 번만 실행됨
-- retrievalchunk.embedding 컬럼이 쓰는 vector 타입
CREATE EXTENSION IF NOT EXISTS vector;
