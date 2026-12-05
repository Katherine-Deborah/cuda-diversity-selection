"""One-time: decompress the 8 raw HH-RLHF .jsonl.gz files (HF cache) into cpipe/raw/<subset>-<src>.jsonl (byte-exact)."""
import gzip, shutil, time
from pathlib import Path
from huggingface_hub import hf_hub_download
out = Path(__file__).resolve().parent / "raw"; out.mkdir(exist_ok=True)
for sub in ["harmless-base", "helpful-base", "helpful-online", "helpful-rejection-sampled"]:
    for src in ("train", "test"):
        p = hf_hub_download("Anthropic/hh-rlhf", f"{sub}/{src}.jsonl.gz", repo_type="dataset")
        with gzip.open(p, "rb") as f, open(out / f"{sub}-{src}.jsonl", "wb") as g: shutil.copyfileobj(f, g)
        print(sub, src, (out / f"{sub}-{src}.jsonl").stat().st_size)
