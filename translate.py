import ssl
import os
import httpx

import whisper
import torch

import torchaudio
from pyannote.audio import Pipeline
from pyannote.audio.pipelines.utils.hook import ProgressHook
import sys
import json


def load_dotenv(path=".env"):
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip('"\'')
                if key and key not in os.environ:
                    os.environ[key] = value
    except FileNotFoundError:
        return

load_dotenv()

# ========== 配置 ==========
BASE_NAME = "2025-6-25"             # 文件名（不含扩展名）
WAV_FILE = os.path.join("input", BASE_NAME + ".wav")          # 输入文件
OUTPUT_FILE = os.path.join("output", BASE_NAME + "-transcript.txt")  # 输出文件
HF_TOKEN = os.getenv("HF_TOKEN")
if not HF_TOKEN:
    raise RuntimeError("请先在 .env 文件中填写 HF_TOKEN")
MIN_SPEAKERS = 2
MAX_SPEAKERS = 3
WHISPER_MODEL = "large"        # CPU 上建议用 medium
# ==========================

def format_time(seconds):
    """把秒数转成 HH:MM:SS 格式"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

def main():
    os.makedirs("cache", exist_ok=True)
    os.makedirs("output", exist_ok=True)

    if not os.path.exists(WAV_FILE):
        print(f"错误：找不到文件 {WAV_FILE}")
        sys.exit(1)

    # Step 1: Whisper 转写（获取带时间戳的文字片段）
    segments_cache = os.path.join("cache", BASE_NAME + "_segments.json")
    if os.path.exists(segments_cache):
        print("Step 1/2: 发现本地缓存，跳过 Whisper 转写...")
        with open(segments_cache, "r", encoding="utf-8") as f:
            segments = json.load(f)
        print(f"  已加载 {len(segments)} 个片段")
    else:
        print("Step 1/2: Whisper 转写中...")
        model = whisper.load_model(WHISPER_MODEL)
        result = model.transcribe(
            WAV_FILE,
            language="zh",
            condition_on_previous_text=False,
            verbose=True
        )
        segments = result["segments"]
        with open(segments_cache, "w", encoding="utf-8") as f:
            json.dump(segments, f, ensure_ascii=False)
        print(f"  转写完成，共 {len(segments)} 个片段（已缓存到 {segments_cache}）")

    # Step 2: pyannote 说话人分离
    diarization_cache = os.path.join("cache", BASE_NAME + "_diarization.rttm")
    if os.path.exists(diarization_cache):
        print("Step 2/2: 发现本地缓存，跳过说话人分离...")
        from pyannote.database.util import load_rttm
        annotations = load_rttm(diarization_cache)
        annotation = list(annotations.values())[0]
        print(f"  已加载说话人分离结果（从 {diarization_cache}）")
    else:
        print("Step 2/2: 说话人分离中（这步比较慢）...")
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            token=HF_TOKEN
        )

        # 如果有 GPU 可以加速（Mac MPS 或 CUDA）
        if torch.cuda.is_available():
            pipeline.to(torch.device("cuda"))
        elif torch.backends.mps.is_available():
            pipeline.to(torch.device("mps"))

        with ProgressHook() as hook:
            diarization = pipeline(
                WAV_FILE,
                hook=hook,
                min_speakers=MIN_SPEAKERS,
                max_speakers=MAX_SPEAKERS
            )

        annotation = diarization.speaker_diarization
        with open(diarization_cache, "w") as f:
            annotation.write_rttm(f)
        print(f"  说话人分离完成（已缓存到 {diarization_cache}）")

    # Step 3: 把说话人信息和文字片段合并
    def get_speaker(start, end):
        """找到和这个时间段重叠最多的说话人"""
        overlaps = {}
        for turn, _, speaker in annotation.itertracks(yield_label=True):
            overlap_start = max(start, turn.start)
            overlap_end = min(end, turn.end)
            overlap = overlap_end - overlap_start
            if overlap > 0:
                overlaps[speaker] = overlaps.get(speaker, 0) + overlap
        if not overlaps:
            return "UNKNOWN"
        return max(overlaps, key=overlaps.get)

    print("合并结果中...")
    lines = []
    prev_speaker = None
    current_texts = []
    for seg in segments:
        start = seg["start"]
        end = seg["end"]
        text = seg["text"].strip()
        speaker = get_speaker(start, end)

        # 同一说话人连续发言则合并显示
        if speaker != prev_speaker:
            if prev_speaker is not None and current_texts:
                lines.append(f"  {'，'.join(current_texts)}")
            lines.append(f"\n[{speaker}] {format_time(start)}")
            prev_speaker = speaker
            current_texts = [text]
        else:
            current_texts.append(text)

    # 最后一个说话人的文字
    if current_texts:
        lines.append(f"  {'，'.join(current_texts)}")

    output = "\n".join(lines)

    # 写入文件
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write(output)

    print(f"\n完成！结果已保存到 {OUTPUT_FILE}")
    print("\n===== 预览 =====")
    print(output[:500])

if __name__ == "__main__":
    main()
