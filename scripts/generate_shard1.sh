#!/bin/bash 


python3 preprocess/generation/exaone/async_generate.py \
    --prompt_path core/expl/prompts/base_expl.txt \
    --model_name LGAI-EXAONE/K-EXAONE-236B-A23B \
    --request_dir data/proc_data/shard1  \
    --compare_dir data/sample_gen/20260113-100450/54361511f8254a7db99787de293e08c7/LGAI-EXAONE/K-EXAONE-236B-A23B/shard1 \
    --save_dir data/sample_gen/20260127-070558/318423b85d844ba38933f2967348d3ff/LGAI-EXAONE/K-EXAONE-236B-A23B/shard1 \
    --request_url https://api.friendli.ai/serverless/v1/chat/completions \
    --max_tokens 32768 \
    --temperature 1.0 \
    --top_p 0.95 \
    --api_key $FRIENDLI_TOKEN_SHARD1 \
    --max_requests_per_minute 100 \
    --flush_threshold 10 \
    --do_compare_gen \
    --do_continue