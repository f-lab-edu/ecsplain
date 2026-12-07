#!/bin/bash 

python3 preprocess/generation/exaone/generate.py \
    --prompt_path core/expl/prompts/expl_detailed.txt \
    --model_name LGAI-EXAONE/K-EXAONE-236B-A23B \
    --read_dir data/proc_data \
    --save_dir data/sample_gen \
    --base_url https://api.friendli.ai/serverless/v1 \
    --flush_threshold 10 \
    --api_key $FRIENDLI_TOKEN_SHARD1 \
    --continue