#!/bin/bash

python3 preprocess/generation/eval/topic_random_sample.py \
    --read_file_path data/eval/mmr/orig/eval.jsonl \
    --write_file_path data/eval/mmr/simul/eval.jsonl \
    --sample_num_per_topic 10 