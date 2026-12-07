#!/bin/bash


python3 preprocess/generation/eval/calc_score_distribution.py \
    --read_dir data/eval/mmr/simul/difficult/reasoning/evaluation/base/context/20260320-133447/0c98b6cde6334e8ea18f6b90a608e011/gpt-5.2 \
    --read_key evaluation \
    --splitter 'Contextuality'

python3 preprocess/generation/eval/calc_score_distribution.py \
    --read_dir data/eval/mmr/simul/difficult/reasoning/evaluation/prompt/step4/context/20260321-181051/802bd865b0474cde915bb7fa22c604e6/gpt-5.2 \
    --read_key evaluation \
    --splitter 'Contextuality'

python3 preprocess/generation/eval/calc_score_distribution.py \
    --read_dir data/eval/mmr/simul/difficult/reasoning/evaluation/base/lucid/20260321-074122/3a629ec49b8b42ff85df4dc742b3b62b/gpt-5.2 \
    --read_key evaluation \
    --splitter 'Lucidity'

python3 preprocess/generation/eval/calc_score_distribution.py \
    --read_dir data/eval/mmr/simul/difficult/reasoning/evaluation/prompt/step4/lucid/20260321-182112/576822c7de1f466eb9eb07f4e64d6fc7/gpt-5.2 \
    --read_key evaluation \
    --splitter 'Lucidity'

python3 preprocess/generation/eval/calc_score_distribution.py \
    --read_dir data/eval/mmr/simul/difficult/reasoning/evaluation/prompt/step3/lucid/20260321-191301/4cb8306bb4944931bf1b8aec22c16280/gpt-5.2 \
    --read_key evaluation \
    --splitter 'Lucidity'