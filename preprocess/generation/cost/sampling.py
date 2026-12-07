import argparse
import json
import os
import random
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import tqdm

from core.expl.utils import get_answer, get_llm, get_retriever

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PRICE_PER_1M = {
    "gpt-5.2": {"price_input_nocache": 1.75, "price_input_cache": 0.175, "price_output": 14},
    "gpt-5.1": {"price_input_nocache": 1.25, "price_input_cache": 0.125, "price_output": 10},
    "gpt-5": {"price_input_nocache": 1.25, "price_input_cache": 0.125, "price_output": 10},
}


def get_config():
    argparser = argparse.ArgumentParser()
    argparser.add_argument(
        "--prompt_path", type=Path, default="core/expl/prompts/explanation_v1.1.txt"
    )
    argparser.add_argument(
        "--save_path", type=Path, default="results/gpt4_con_detailed_openai.json"
    )
    argparser.add_argument("--read_path", type=Path, default="data/expl.json")

    argparser.add_argument("--openai_api_key", type=str, default=None)
    argparser.add_argument("--embedding_model", type=str, default="text-embedding-3-large")
    argparser.add_argument("--openai_model", type=str, default="gpt-5.1")
    argparser.add_argument("--retrieval_k", type=int, default=5)
    argparser.add_argument("--reasoning_effort", type=str, default="high")
    argparser.add_argument("--chroma_dir", type=str, default=".")
    argparser.add_argument("--data_dir", type=str, default=".")
    argparser.add_argument("--temperature", type=float, default=0.)
    argparser.add_argument("--top_p", type=float, default=1.)

    argparser.add_argument("--sample_num", type=int, default=0)


    return argparser.parse_args()

def read_data(config):
    with open(config.read_path, "r", encoding="utf-8") as read_fp:
        data = list()
        if "jsonl" in config.read_path:
            for line in read_fp.readlines():
                js = json.loads(line)
                data.append(js)

        else:
            data = json.load(read_fp)

    if config.sample_num > 0:
        data = random.sample(data, k=config.sample_num)

    return data


def write_data(config, data):
    base_dir = "/".join(config.save_path.split("/")[:-1])
    os.makedirs(base_dir, exist_ok=True)

    with open(config.save_path, "w", encoding="utf-8") as write_fp:
        json.dump(data, write_fp, ensure_ascii=False, indent=4)


def sample_data(config):
    processed = set()
    if config.save_path.exists():
        for line in config.save_path.read_text().strip().split('\n'):
            js = json.loads(line)
            processed.add(js['id'])
    
    samples = list()
    for line in config.read_path.read_text().strip().split('\n'):
        js = json.loads(line)
        if js['id'] in processed:
            continue 
        js['input'] = js['source']
        samples.append(js)
    
    samples = random.sample(samples, config.sample_num - len(processed))

    return samples

def calc_cost(model, input_tok_num, cached_tok_num, output_tok_num):
    new_tok_num = input_tok_num - cached_tok_num 

    price_input_nocache = PRICE_PER_1M[model]['price_input_nocache']
    price_input_cache = PRICE_PER_1M[model]['price_input_cache']
    price_output = PRICE_PER_1M[model]['price_output']

    cost_dict = dict()
    cost_dict['cost_input_nocache'] = (new_tok_num * price_input_nocache) / 10 ** 6 
    cost_dict['cost_input_cache'] = (cached_tok_num * price_input_cache)/ 10 ** 6 
    cost_dict['cost_output'] = (output_tok_num * price_output)/ 10 ** 6 

    cost_dict['cost_total'] = cost_dict['cost_input_nocache']
    cost_dict['cost_total'] += cost_dict['cost_input_cache']
    cost_dict['cost_total'] += cost_dict['cost_output']

    return cost_dict


def main(config):
    if config.openai_api_key is None:
        config.openai_api_key = os.environ.get("OPENAI_API_KEY")

    if (not config.save_path.exists()) or (not config.save_path.is_file()):
        date_str = datetime.now().strftime('%Y%m%d-%H%M%S')
        run_id = uuid4().hex
        setattr(config, 'save_path', PROJECT_ROOT / config.save_path / date_str / f'{run_id}.jsonl')
    else:
        date_str = config.save_path.parts[-2]
        run_id = config.save_path.parts[-1].split('.')[0]

    samples = sample_data(config)
    # 검색기와 모델은 한 번만 만들어 재사용
    retriever, llm = get_retriever(config), get_llm(config)
    for instance in tqdm.tqdm(samples):
        instance["date_str"] = date_str 
        instance["run_id"] = run_id 
        while True:
            try:
                answer, _ = get_answer(
                    config, instance["source"], retriever=retriever, llm=llm, parse=False
                )
                time.sleep(0.5)
                instance["explanation"] = answer.content[0]['text']

                instance.update(answer.usage_metadata)
                instance.update(PRICE_PER_1M[config.openai_model])
                instance.update(calc_cost(
                    config.openai_model, 
                    instance['input_tokens'],
                    instance['input_token_details']['cache_read'],
                    instance['output_tokens']
                ))
                
                instance['params'] = {
                    'openai_model': config.openai_model, 
                    'reasoning_effort': config.reasoning_effort,
                    'temperature': config.temperature,
                    'top_p': config.top_p
                }

                config.save_path.parent.mkdir(parents=True, exist_ok=True)
                with config.save_path.open('a', encoding="utf-8") as save_fp:
                    js = json.dumps(instance, ensure_ascii=False)
                    save_fp.write(js + '\n')
                break
            except Exception as e:
                print(e)
                if "limit" not in str(e):
                    break

                time.sleep(2)

if __name__ == "__main__":
    config = get_config()
    main(config)
