"""Python profile of ONE forward pass of a Qwen3-VL model over the four views of one location (which function eats the time?)."""
import os, sys, time, cProfile, pstats, io
import torch, transformers
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
M = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-VL-2B-Instruct"
proc = AutoProcessor.from_pretrained(M); proc.tokenizer.padding_side = "left"
CPU = os.environ.get("DEV") == "cpu"
model = AutoModelForImageTextToText.from_pretrained(M, dtype=torch.float32 if CPU else torch.bfloat16, device_map="cpu" if CPU else {"": 0}).eval()
D = os.environ["DATA_DIR"]
ims = [Image.open(f"{D}/train/img_000000_{v}.jpg").convert("RGB") for v in ("north", "east", "south", "west")]
msgs = [[{"role": "user", "content": [{"type": "image", "image": im} for im in ims] + [{"type": "text", "text": "Describe the place in one sentence."}]}]]
inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt", padding=True).to("cpu" if CPU else "cuda")
print({k: (tuple(v.shape), str(v.dtype)) for k, v in inp.items()}, "threads", torch.get_num_threads(), flush=True)
with torch.inference_mode():
    pr = cProfile.Profile(); t = time.time(); pr.enable(); out = model(**inp); CPU or torch.cuda.synchronize(); pr.disable(); print(f"forward: {time.time() - t:.1f} s", flush=True)
    s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(14); print("\n".join(l[:200] for l in s.getvalue().splitlines() if l.strip())[:4000], flush=True)
    s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(60); print("\n".join(l[:200] for l in s.getvalue().splitlines() if ("transformers" in l or "torch/nn/modules" in l) and "_call_impl" not in l and "_wrapped_call" not in l)[:6000], flush=True)
