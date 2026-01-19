"""
API Request Parallel Processor 

Using the OpenAI API to process lots of text quickly takes some care.
If you trickle in a million API requests one by one, they'll take days to complete.
If you flood a million API requests in parallel, they'll exceed the rate limits and fail with errors.
To maximize throughput, parallel requests need to be throttled to stay under rate limits.

This script parallelizes requests to the OpenAI API while throttling to stay under rate limits.

Features:
    - Streams requests from file, to avoid running out of memory for giant jobs 
    - Makes requests concurrently to maxmize throughput
    - Throttles request and token usage, to stay under rate limits 
    - Retries failed requests up to {max_attempts} times, to avoid missing data 
    - Logs errors, to diagnose problems with requests 

Example command to call script:
```
python examples/api_request_parallel_processor.py \
    --request_filepath examples/data/example_requests_to_parallel_process.jsonl \
    --save_filepath examples/data/example_requests_to_parallel_process_results.jsonl \
    --request_url https://api.openai.com/v1/embeddings \
    --max_requests_per_minute 1500 \
    --max_tokens_per_minute 6250000 \
    --token_encoding_name cl100k_base \
    --max_attempts 5\
    --logging_level 20
```

Inputs:
- request_file_path: str
- save_file_path: str, optional
- request_url: str, optional 
- api_key: str, optional
- max_requests_per_minute: float, optional
- max_tokens_per_minute: float, optional 
- token_encoding_name: str, optional 
- max_attempts: int, optional 
- logging_level: int, optional


The script is structured as follows 
    - Imports
    - Define main() 
        - Initialize things
        - In main loop:
            - Get next request if one is not already waiting for capacity 
            - Update available token & request capacity 
            - If enough capacity available, call API 
            - The loop pauses if a rate limit error is hit 
            - The loop breaks when no tasks remain 
    - Define dataclasses
        - StatusTracker (stores script metadata counters; only one instance is created)
        - APIRequest (store API inputs, outputs, metadata; one method to call API)
    - Define functions 
        - api_endpoint_from_url (extracts API endpoint from request URL)
        - append_to_jsonl (writes to results file)
        - num_tokens_consumed_from_request (bigger function to infer token usage from request)
        - task_id_generator_function (yeilds 0, 1, 2, ....)
    - Run main() 
"""

import aiohttp 
import argparse 
import asyncio
import json 
import logging 
import os 
import re 
import tiktoken 
import time 
from dataclasses import dataclass, field 
from pathlib import Path

import glob

PROJECT_ROOT = Path(__file__).resolve().parents[3]


from collections import Counter 

@dataclass 
class StatusTracker:
    """Stores metadata about the script's progress. Only one instance is created"""

    num_tasks_started: int = 0 
    num_tasks_in_progress: int = 0 # script ends when this reaches 0 
    num_tasks_succeeded: int = 0
    num_tasks_failed: int = 0
    num_rate_limit_errors: int = 0
    num_api_errors: int = 0 # excluding rate limit errors, counted above
    num_other_errors: int = 0
    time_of_last_rate_limit_error: int = 0 # used to cool off after hitting rate limits


@dataclass 
class WriterState:
    save_dir_path: Path 
    write_id: int 
    flush_threshold: int

@dataclass
class APIRequest:
    """
        Stores an API request's inputs, outputs and other metadata. 
        Contains a method to make an API call
    """

    task_id: int
    request_json: dict
    token_consumption: int
    attempts_left: int 
    metadata: dict
    result: list = field(default_factory=list)

    async def call_api(
        self,
        session: aiohttp.ClientSession,
        request_url: str,
        request_header: dict,
        orig_data: dict,
        retry_queue: asyncio.Queue,
        save_queue: asyncio.Queue,
        status_tracker: StatusTracker,
    ):
        """Calls the OpenAI API and saves results."""
        logging.info(f"Starting request #{self.task_id}")
        error = None 
        try:
            async with session.post(
                url = request_url, headers=request_header, json=self.request_json
            ) as response:
                if response.status >= 400:
                    message = await response.text()
                    mesasge = message.strip()
                    logging.warning(
                        f"Request {self.task_id} failed with error {message}"
                    )
                    status_tracker.num_api_errors += 1 
                    error = response 
                    if response.status == 429:
                        status_tracker.time_of_last_rate_limit_error = time.time()
                        status_tracker.num_rate_limit_errors += 1 
                        status_tracker.num_api_errors -= (
                            1 # rate limit errors are counted separately
                        )
                else:
                    response = await response.json() 
                    if 'content' not in response['choices'][0]['message']:
                        raise ValueError("Invalid API response: missing message.content")
                    if 'reasoning_content' not in response['choices'][0]['message']:
                        raise ValueError("Invalid API response: missing message.reasoning_content")
        except Exception as e:
            logging.warning(f"Request {self.task_id} failed with Exception {e}")
            status_tracker.num_other_errors += 1 
            error = e  

        if error:
            self.result.append(error)
            if self.attempts_left:
                retry_queue.put_nowait((self, orig_data))
            else:
                logging.error(
                    f"Request {self.request_json} failed after all attempts. Saving errors: {self.result}"
                )
                # data = (
                #     [self.request_json, [str(e) for e in self.result], self.metadata]
                #     if self.metadata 
                #     else [self.request_json, [str(e) for e in self.result]]
                # )
                # append_to_jsonl(data, save_filepath)
                
                status_tracker.num_tasks_in_progress -= 1 
                status_tracker.num_tasks_failed += 1
        else:
            orig_data['explanation'] = response['choices'][0]['message']['content'] 
            orig_data['reasoning_content'] = response['choices'][0]['message']['reasoning_content']
            # data = (
            #     [self.request_json, response, self.metadata]
            #     if self.metadata
            #     else [self.request_json, response]
            # )
            await save_queue.put(orig_data)
            #append_to_jsonl(data, save_filepath)
            status_tracker.num_tasks_in_progress -= 1 
            status_tracker.num_tasks_succeeded += 1 
            #logging.debug(f"Request {self.task_id} saved to {save_filepath}")
            logging.info(f"Request {self.task_id} ready to be saved")


def api_endpoint_from_url(request_url):
    """Extract the API endpoint from the request URL."""
    match = re.search("^https://[^/]+/v\\d+(.+)$", request_url)
    if match is None:
        match = re.search(
            r"^https://[^/]+/serverless/v\d+/(.+)$",
            request_url
        )
    return match[1]

def append_to_jsonl(data ,filename: str) -> None:
    json_string = json.dumps(data)
    with open(filename, "a") as f:
        f.write(json_string + "\n")

def num_tokens_consumed_from_request(
    request_json: dict,
    api_endpoint: str,
    token_encoding_name: str
):
    """
        Count the number of tokens in the request.
        Only supports completion and embedding requests.
    """
    encoding = tiktoken.get_encoding(token_encoding_name)
    if api_endpoint.endswith("completions"):
        max_tokens = request_json.get("max_tokens", 15)
        n = request_json.get("n", 1)
        completion_tokens = n * max_tokens 

        if api_endpoint.startswith("chat/"):
            num_tokens = 0 
            messages = request_json["message"] if "message" in request_json else request_json["messages"]
            for message in messages:
                num_tokens += 4 # every message follows <im_start>{role/name}\n{content}<im_end>\n
                for key, value in message.items():
                    num_tokens += len(encoding.encode(value))
                    if key == "name":   # if there's a name, the role is omitted 
                        num_tokens -= 1 
            num_tokens += 2 # every reply is primed wiht <im_start>assistant
            return num_tokens + completion_tokens 
        else:
            prompt = request_json["prompt"]
            if isinstance(prompt, str):
                prompt_tokens = len(encoding.encode(prompt))
                num_tokens = prompt_tokens + completion_tokens
                return num_tokens 
            elif isinstance(prompt, list):
                prompt_tokens = sum([len(encoding.encode(p)) for p in prompt])
                num_tokens = prompt_tokens + completion_tokens * len(prompt)
                return num_tokens 
            else:
                raise TypeError(
                    "Expecting either string or list of strings for 'prompt' field in completion request "
                ) 
    elif api_endpoint == "embeddings":
        input = request_json["input"]
        if isinstance(input, str):
            num_tokens = len(encoding.encode(input))
            return num_tokens 
        elif isinstance(input, list):
            num_tokens = sum([len(encoding.encode(i)) for i in input])
            return num_tokens 
        else:
            raise TypeError(
                "Expecting either string or list of strings for 'inputs' field in embedding request"
            )
    else:
        raise NotImplementedError(
            f"API endpoint '{api_endpoint}' not implemented in this script"
        )

def task_id_generator_function():
    """Generate integers 0, 1, 2, and so on""" 
    task_id = 0 
    while True:
        yield task_id 
        task_id += 1 

async def flush(
    items: list[str],
    flush_path: Path
):
    await asyncio.to_thread(
        flush_path.write_text, '\n'.join(items),
        encoding="utf-8"
    )

async def batch_write_to_jsonl(
    queue: asyncio.Queue,
    writer_state: WriterState
):
    buffer = list() 
    while queue.qsize() > 0:
        item = await queue.get()
        buffer.append(item)

        if len(buffer) >= writer_state.flush_threshold:
            to_flush = buffer[:writer_state.flush_threshold]
            save_path = (
                writer_state.save_dir_path 
                / f'synthetic_data{writer_state.write_id}.jsonl'
            )
            to_flush = [
                json.dumps(js, ensure_ascii=False)
                for js in buffer[:writer_state.flush_threshold]
            ]
            save_path.write_text(
                '\n'.join(to_flush), encoding="utf-8"
            )
            del buffer[:writer_state.flush_threshold]
            writer_state.write_id += 1
            break

    
async def process_api_requests_from_file(
    prompt_filepath: Path,
    requests_dir_path: str, 
    save_dir_path: str, 
    request_url: str, 
    model_name: str,
    api_key: str,
    max_requests_per_minute: float, 
    max_tokens_per_minute: float, 
    max_tokens: int,
    temperature: float, 
    top_p: float,
    token_encoding_name: str, 
    max_attempts: int, 
    flush_threshold: int,
    logging_level: int 
): 
    ## 1. 기본 설정
    prompt = prompt_filepath.read_text()

    ## 1-1.rate limit error 발생 시 대기 시간 설정 
    seconds_to_pause_after_rate_limit_error = 15 
    seconds_to_sleep_each_loop = (
        0.001 # 1 ms limits max throughput to 1000 requests per second 
    )

    ## 1-2. log 관련 설정 
    logging.basicConfig(level = logging_level)

    ## 1-3. 통신 관련 설정 
    api_endpoint = api_endpoint_from_url(request_url)
    request_header = {
        "Authorization": f"Bearer {api_key}"
    }
    if "/deployments" in request_url:
        request_header = {"api-key": f"{api_key}"}

    ## 1-4. 
    queue_of_requests_to_retry = asyncio.Queue()
    queue_of_results_to_save = asyncio.Queue(maxsize=flush_threshold)
    task_id_generator = (
        task_id_generator_function()
    )

    ## 1-5. 
    available_request_capacity = max_requests_per_minute
    available_token_capacity = max_tokens_per_minute 
    last_update_time = time.time()

    ## 1-6. 
    file_not_finished = True 
    logging.debug(f"Initialization complete.")
    status_tracker = StatusTracker()
    next_request = None 

    ## 1-7. 처리한 데이터의 id 저장 및 Writer State 생성 
    write_id = -1
    exclude_ids = set()
    pat = str(save_dir_path / '*.jsonl')
    for file_name in glob.glob(pat, recursive=True):
        exclude_file = Path(file_name)
        file_name, _ = exclude_file.name.split('.')
        write_id = max(
            write_id, int(file_name.replace('synthetic_data', ''))
        )

        lines = exclude_file.read_text().split('\n')
        for line in lines: 
            js = json.loads(line.strip())
            exclude_ids.add(js['id'])
    write_id += 1
    writer_state = WriterState(
        write_id = write_id, save_dir_path = save_dir_path, 
        flush_threshold = flush_threshold,
    )

    pat = str(requests_dir_path / '*.jsonl')
    requests_filepaths = sorted(glob.glob(pat, recursive=True))
    for requests_filepath in requests_filepaths:
        file_not_finished = True
        
        ## 3. main request loop 실행 
        with open(requests_filepath) as file:
            requests = file.__iter__()
            logging.debug(f"File opened. Entering main loop")
            #timeout = aiohttp.ClientTimeout(total=600, connect=30, sock_connect=30, sock_read=600)
            async with aiohttp.ClientSession() as session:
                while True:
                    if queue_of_results_to_save.qsize() >= flush_threshold:
                        await batch_write_to_jsonl(
                            queue_of_results_to_save, writer_state
                        )
                    elif next_request is None: 
                        if not queue_of_requests_to_retry.empty():
                            next_request, data = queue_of_requests_to_retry.get_nowait()
                            logging.debug(
                                f"Retrying request {next_request.task_id}: {next_request}"
                            )
                        elif file_not_finished:
                            try:
                                data = json.loads(next(requests))
                                if data['id'] in exclude_ids:
                                    continue
                                user_input = prompt.replace('{context}', '')
                                user_input = user_input.replace('{input}', data['paragraph'])
                                request_json = {
                                    'model': model_name,
                                    'chat_template_kwargs': {
                                        'enable_thinking': True
                                    },
                                    'messages':[
                                        {'role': 'user', 'content': user_input}
                                    ],
                                    'temperature': temperature, 
                                    'top_p': top_p,
                                }

                                next_request = APIRequest(
                                    task_id = next(task_id_generator),
                                    request_json = request_json,
                                    token_consumption = num_tokens_consumed_from_request(
                                        request_json, api_endpoint, token_encoding_name
                                    ),
                                    attempts_left=max_attempts,
                                    metadata=request_json.pop("metadata", None)
                                )
                                status_tracker.num_tasks_started += 1 
                                status_tracker.num_tasks_in_progress += 1 
                                logging.debug(
                                    f"Reading request {next_request.task_id}: {next_request}"
                                ) 
                            except StopIteration:
                                logging.debug("Read file exhausted")
                                file_not_finished = False 
                
                    current_time = time.time()
                    seconds_since_update = current_time - last_update_time 
                    available_request_capacity = min(
                        available_request_capacity 
                        + max_requests_per_minute * seconds_since_update / 60.0,
                        max_requests_per_minute,
                    )
                    available_token_capacity = min(
                        available_token_capacity
                        + max_tokens_per_minute * seconds_since_update / 60.0,
                        max_tokens_per_minute,
                    )
                    last_update_time = current_time 

                    if next_request:
                        next_request_tokens = next_request.token_consumption 
                        if (
                            available_request_capacity >= 1
                            and available_token_capacity >= next_request_tokens 
                        ):
                            available_request_capacity -= 1 
                            available_token_capacity -= next_request_tokens 
                            next_request.attempts_left -= 1 

                            sample_id = data['id']
                            asyncio.create_task(
                                next_request.call_api(
                                    session=session,
                                    request_url=request_url,
                                    request_header=request_header,
                                    orig_data=data,
                                    retry_queue=queue_of_requests_to_retry,
                                    save_queue=queue_of_results_to_save,
                                    status_tracker=status_tracker
                                )
                            )
                            next_request = None 

                    if status_tracker.num_tasks_in_progress == 0:
                        break 

                    await asyncio.sleep(seconds_to_sleep_each_loop)

                    seconds_since_rate_limit_error = (
                        time.time() - status_tracker.time_of_last_rate_limit_error
                    )
        
                    if (
                        seconds_since_rate_limit_error
                        < seconds_to_pause_after_rate_limit_error
                    ):
                        remaining_seconds_to_pause = (
                            seconds_to_pause_after_rate_limit_error
                            - seconds_since_rate_limit_error
                        )
                        await asyncio.sleep(remaining_seconds_to_pause)
                        logging.warning(
                            f"Pausing to cool down until {time.ctime(status_tracker.time_of_last_rate_limit_error + seconds_to_pause_after_rate_limit_error)}"
                        )

        #await queue_of_results_to_save.put(None)
        #await writer_task

    # after finishing, log final status
    logging.info(
        f"""Parallel processing complete. Results saved to {save_dir_path}"""
    )
    if status_tracker.num_tasks_failed > 0:
        logging.warning(
            f"{status_tracker.num_tasks_failed} / {status_tracker.num_tasks_started} requests failed. Errors logged to {save_dir_path}."
        )
    if status_tracker.num_rate_limit_errors > 0:
        logging.warning(
            f"{status_tracker.num_rate_limit_errors} rate limit errors received. Consider running at a lower rate."
        )
    

def get_config():
    argparser = argparse.ArgumentParser() 

    argparser.add_argument(
        "--request_filepath"
    ) 
    argparser.add_argument(
        "--request_dir", type=Path, default=Path('.')
    )
    argparser.add_argument(
        "--save_filepath", default=None
    )
    argparser.add_argument(
        "--save_dir", type=Path, default=Path('.')
    )
    argparser.add_argument(
        "--request_url", default="https://api.openai.com/v1/embeddings"
    )
    argparser.add_argument(
        "--model_name", type=str, default="LGAI-EXAONE/K-EXAONE-236B-A23B"
    )
    argparser.add_argument(
        "--api_key", default=os.getenv("OPENAI_API_KEY")
    )
    argparser.add_argument(
        "--max_requests_per_minute", type=int, default=10 * 0.5
    )
    argparser.add_argument(
        "--max_tokens_per_minute", type=int, default=250000 * 0.5
    )
    argparser.add_argument(
        "--max_tokens", type=int, default=250000 * 0.5
    )
    argparser.add_argument(
        "--token_encoding_name", default="cl100k_base"
    )
    argparser.add_argument(
        "--max_attempts", type=int, default=5
    )
    argparser.add_argument(
        "--logging_level", default=logging.INFO
    )
    argparser.add_argument(
        "--prompt_path", type=Path, default=Path("core/expl/prompts/expl_detailed.txt")
    )
    argparser.add_argument(
        "--temperature", type=float, default=1.0
    )
    argparser.add_argument(
        "--top_p", type=float, default=0.95
    )
    argparser.add_argument(
        "--flush_threshold", type=int, default=3000
    )


    return argparser.parse_args() 


def main(config):
    # if config.save_filepath is None:
    #     config.save_filepath = config.requests_filepath.replace(".jsonl", "_results.jsonl")
    if config.request_dir:
        config.request_dir = PROJECT_ROOT / config.request_dir
        assert config.request_dir.exists(), f"{config.request_dir} 디렉토리가 존재하지 않습니다."
    if config.save_dir:
        config.save_dir = PROJECT_ROOT / config.save_dir

    asyncio.run(
        process_api_requests_from_file(
            prompt_filepath=config.prompt_path,
            requests_dir_path=config.request_dir,
            save_dir_path=config.save_dir,
            request_url=config.request_url,
            model_name=config.model_name,
            api_key=config.api_key,
            max_requests_per_minute=float(config.max_requests_per_minute),
            max_tokens_per_minute=float(config.max_tokens) * float(config.max_requests_per_minute) * 2,
            max_tokens=int(config.max_tokens),
            temperature=config.temperature,
            top_p=config.top_p,
            token_encoding_name=config.token_encoding_name,
            max_attempts=int(config.max_attempts),
            flush_threshold=config.flush_threshold,
            logging_level=int(config.logging_level)
        )
    )

if __name__ == "__main__":
    config = get_config()
    main(config)


