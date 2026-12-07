#!/bin/bash 


python3 preprocess/generation/eval/generate.py \
    --prompt_path core/expl/prompts/expl_detailed.txt \
    --model_name gpt-5.2 \
    --request_dir data/eval/mmr/simul/query  \
    --save_dir data/eval/mmr/simul/difficult/reasoning/explanation/prompt \
    --request_url https://api.openai.com/v1/responses \
    --max_tokens 32768 \
    --temperature 1.0 \
    --top_p 0.95 \
    --api_key $OPENAI_API_KEY \
    --max_requests_per_minute 5 \
    --flush_threshold 10 \
    --reasoning_effort high