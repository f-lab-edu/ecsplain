from openai import OpenAI 
import os 
import argparse 
from pathlib import Path
import glob
import json
import uuid
from datetime import datetime 
import time 

PROJECT_ROOT = Path(__file__).resolve().parents[3]

def get_config():
    argparser = argparse.ArgumentParser()

    argparser.add_argument(
        "--prompt_path", type=Path, default=Path("prompts/expl/con_detailed.txt")
    )
    argparser.add_argument(
        "--model_name", type=str, default="LGAI-EXAONE/K-EXAONE-236B-A23B"
    )
    argparser.add_argument(
        "--read_dir", type=Path, default=Path("")
    )
    argparser.add_argument(
        "--save_dir", type=Path, default=Path("data/proc_data")
    )
    argparser.add_argument(
        "--base_url", type=str, default="https://api.friendli.ai/serverless/v1"
    )
    argparser.add_argument(
        "--flush_threshold", type=int, default=3000
    )
    argparser.add_argument(
        "--do_continue", action="store_true"
    )
    argparser.add_argument(
        "--api_key", type=str, default=""
    )

    return argparser.parse_args()

def main(config):
    client = OpenAI(
        api_key = config.api_key,
        base_url = config.base_url
    )

    prompt_path = PROJECT_ROOT / config.prompt_path 
    prompt = prompt_path.read_text(encoding="utf-8")
    prompt = prompt.replace("{context}", "")

    read_path = str(PROJECT_ROOT / config.read_dir / f"*.jsonl")
    read_files = sorted(glob.glob(read_path, recursive=True))

    write_id = 0 
    exclude_ids = set()
    if config.do_continue:
        exclude_pat = str(config.save_dir / '*.jsonl')
        exclude_files = glob.glob(exclude_pat, recursive=True)
        for exclude_file in exclude_files:
            exclude_file = Path(exclude_file)
            file_name, _ = exclude_file.name.split('.')
            write_id = max(
                write_id, int(file_name.replace('synthetic_data', ''))
            )

            lines = exclude_file.read_text().split('\n')
            for line in lines: 
                js = json.loads(line.strip())
                exclude_ids.add(js['id'])
        write_id += 1
        write_dir = config.save_dir
    else:
        date_str = datetime.now().strftime('%Y%m%d-%H%M%S')
        run_id = uuid.uuid4().hex
        write_dir = PROJECT_ROOT / config.save_dir / date_str / run_id / config.model_name
        write_dir.mkdir(exist_ok=True, parents=True)

    complete_data = list()
    for read_file in read_files:
        log_datetime = datetime.now().strftime("%Y/%m/%d %H:%m:%S")
        print(f'[PROCESS]: {read_file}, {log_datetime}')
        read_path = Path(read_file)
        lines = read_path.read_text(encoding="utf-8").split("\n")
        for line in lines: 
            js = json.loads(line)
            if js['id'] in exclude_ids: 
                log_datetime = datetime.now().strftime("%Y/%m/%d %H:%m:%S")
                print(f'[JUMP]: {read_file}, {js["id"]}, {log_datetime}')
                continue
            inp_prompt = prompt.replace("{input}", js['paragraph'])

            endure_cnt = 10 
            while endure_cnt > 0:
                try:
                    completion = client.chat.completions.create(
                        model=config.model_name, 
                        extra_body={
                            "chat_template_kwargs": {
                                "chat_template_kwargs": {
                                    "enable_thinking": True
                                }
                            }
                        },
                        messages=[
                            { "role": "system", "content": "당신은 한국인 경제 전문가 입니다."},
                            { "role": "user", "content": inp_prompt}
                        ]
                    )
                    js['explanation'] =  completion.choices[0].message.content 
                    complete_data.append(js)
                    break  
                except Exception as e: 
                    print(e)
                    print(f'WAIT {0.5 * (10 - endure_cnt)} SECOND')
                    time.sleep(0.5 * (10 - endure_cnt))
                    endure_cnt -= 1
                    continue
            
            if len(complete_data) >= config.flush_threshold: 
                for i in range(
                    1, len(complete_data) // config.flush_threshold + 1 
                ):
                    write_path = write_dir / f'synthetic_data{write_id}.jsonl'
                    log_datetime = datetime.now().strftime("%Y/%m/%d %H:%m:%S")
                    print(f'[WRITE]: {write_path}, {log_datetime}')
                    st, ed = (i-1) * config.flush_threshold, i * config.flush_threshold
                    write_path.write_text('\n'.join([
                        json.dumps(js, ensure_ascii=False)  for js in complete_data[st:ed]
                    ]), encoding="utf-8")

                    write_id += 1
                
                complete_data = complete_data[ed:]

    if len(complete_data) > config.flush_threshold: 
        for i in range(
            1, len(complete_data) // config.flush_threshold + 1 
        ):
            write_path = write_dir / f'synthetic_data{write_id}.jsonl'
            log_datetime = datetime.now().strftime("%Y/%m/%d %H:%m:%S")
            print(f'[WRITE]: {write_path}, {log_datetime}')
            st, ed = (i-1) * config.flush_threshold, i * config.flush_threshold
            write_path.write_text('\n'.join([
                json.dumps(js, ensure_ascii=False)  for js in complete_data[st:ed]
            ]), encoding="utf-8")

            write_id += 1
        
        if len(complete_data[ed:]) > 0: 
            log_datetime = datetime.now().strftime("%Y/%m/%d %H:%m:%S")
            print(f'[WRITE]: {write_path}, {log_datetime}')
            write_path.write_text('\n'.join([
                json.dumps(js, ensure_ascii=False)  for js in complete_data[ed:]
            ]), encoding="utf-8")

if __name__ == "__main__":
    config = get_config() 
    main(config)

