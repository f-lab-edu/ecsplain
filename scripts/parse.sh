#!/bin/bash 

python3 preprocess/rawdata/extract.py \
    --read_data_dir data/raw_data/NIKL_NEWSPAPER_2024_v1.0 \
    --write_data_dir data/proc_data \
    --extract_topic 경제 \
    --flush_threshold 3000

