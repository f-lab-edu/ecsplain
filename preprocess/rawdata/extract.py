import argparse 
from pathlib import Path 
import glob 
import json 

PROJECT_ROOT = Path(__file__).resolve().parents[2]

def get_config():
    argparser = argparse.ArgumentParser()

    argparser.add_argument(
        "--read_data_dir", type=Path, default=Path("")
    )
    argparser.add_argument(
        "--write_data_dir", type=Path, default=Path("")
    )
    argparser.add_argument(
        "--extract_topic", type=str, default="경제"
    )
    argparser.add_argument(
        "--flush_threshold", type=int, default=3000
    )

    return argparser.parse_args()

def main(config):
    data_pattern = PROJECT_ROOT / config.read_data_dir / "*.json"
    file_names = glob.glob(str(data_pattern), recursive=True)

    config.write_data_dir = PROJECT_ROOT / config.write_data_dir
    config.write_data_dir.mkdir(exist_ok=True)
    
    write_file_id = 0 
    complete_data = list()
    for file_name in file_names:        
        js = json.loads(Path(file_name).read_text(encoding="utf-8"))
        for document in js['document']:
            topic = document['metadata']['topic']
            if topic != config.extract_topic: 
                continue 
            paragraph = ' '.join([
              p['form'].replace('<p>', '').replace('</p>', '')  
              for p in document['paragraph']
            ])
            document['paragraph'] = paragraph  
            complete_data.append(json.dumps(document, ensure_ascii=False))

        
        if len(complete_data) >= config.flush_threshold:
            for i in range(
                1, len(complete_data) // config.flush_threshold + 1
            ):
                write_path = (
                    config.write_data_dir / f'proc_data_{config.extract_topic}{write_file_id}.jsonl'
                )

                st, ed = (i-1) * config.flush_threshold, i * config.flush_threshold
                write_path.write_text(
                    '\n'.join(complete_data[st:ed]),
                    encoding="utf-8"
                )

                write_file_id += 1 
            
            complete_data = complete_data[ed:]

    if len(complete_data) > 0: 
        for i in range(
            1, len(complete_data) // config.flush_threshold + 1
        ):
            write_path = (
            config.write_data_dir / f'proc_data_{config.extract_topic}{write_file_id}.jsonl'
            )

            st, ed = (i-1) * config.flush_threshold, i * config.flush_threshold
            write_path.write_text(
                '\n'.join(complete_data[st:ed]),
                encoding="utf-8"
            )

            write_file_id += 1 
        
        if len(complete_data[ed:]) > 0:
            write_path = (
                    config.write_data_dir / f'proc_data_{config.extract_topic}{write_file_id}.jsonl'
                )
            write_path.write_text(
                '\n'.join(complete_data[ed:]),
                encoding="utf-8"
            )
        





if __name__ == "__main__":
    config = get_config() 
    main(config)