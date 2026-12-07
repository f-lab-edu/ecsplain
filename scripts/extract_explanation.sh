#!/bin/bash 


python3 preprocess/generation/eval/extract_explanation.py \
    --read_dir data/eval/mmr/simul/difficult/reasoning/explanation/prompt/20260320-101911/9fbc2c30c6dd433289c7b6baa12d53ac/gpt-5.2\
    --write_dir  /Users/choiseokung/Desktop/취업/프로젝트/ecsplain/ecsplain/data/eval/mmr/simul/difficult/reasoning/explanation/prompt/20260320-101911/9fbc2c30c6dd433289c7b6baa12d53ac/gpt-5.2/extract/step3 \
    --read_key openai_explanation \
    --st_splitter '[3단계]' \
    --ed_splitter '[4단계]'