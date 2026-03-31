import glob
import os
import ollama
from tqdm import tqdm

SYSTEM_PROMPT = "你是一个中文文本校对助手。请在尽量保持原文不变的前提下，修正其中的错别字和语法错误，让语句更加通顺。只输出修正后的文本，不要添加任何解释或标注。"

base_dir = os.path.dirname(__file__)
output_dir = os.path.join(base_dir, 'output')
reformat_dir = os.path.join(base_dir, 'reformat')
os.makedirs(reformat_dir, exist_ok=True)

files = sorted(glob.glob(os.path.join(output_dir, '*-transcript.txt')))


def fix_text(text):
    if not text.strip():
        return text
    response = ollama.chat(
        model='qwen3.5',
        messages=[
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': text},
        ],
        think=False,
    )
    return response['message']['content'].strip()


for filepath in tqdm(files):
    basename = os.path.basename(filepath)
    # 2024-1-20-transcript.txt -> 2024-1-20-reformat.txt
    new_name = basename.replace('-transcript.txt', '-reformat.txt')
    out_path = os.path.join(reformat_dir, new_name)
    print(f"Processing: {basename}")

    with open(filepath, 'r', encoding='utf-8') as f, \
         open(out_path, 'w', encoding='utf-8') as out:
        for line in tqdm(f):
            line = line.rstrip('\n')
            if line.startswith('[SPEAKER_'):
                out.write(line + '\n')
            else:
                content = line.strip()
                if content:
                    fixed = fix_text(content)
                    out.write(fixed + '\n')
                else:
                    out.write('\n')
            out.flush()

    print(f"Written: {out_path}")
