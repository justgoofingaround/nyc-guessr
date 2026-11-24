"""Where does the time go when a Qwen3-VL model answers about four views? (stage timings + a Python profile of one generate call)
  py <gpu> scripts/vlm_prof.py [model] [locations]"""
import os, sys, time, cProfile, pstats, io
import torch, transformers
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
M = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-VL-2B-Instruct"; NL = int(sys.argv[2]) if len(sys.argv) > 2 else 2
print(torch.__version__, transformers.__version__, torch.cuda.get_device_name(0), flush=True)
proc = AutoProcessor.from_pretrained(M); proc.tokenizer.padding_side = "left"
model = AutoModelForImageTextToText.from_pretrained(M, dtype=torch.bfloat16, device_map={"": 0}).eval()
print("devices:", {str(p.device) for p in model.parameters()}, "| dtypes:", {str(p.dtype) for p in model.parameters()}, "| class:", type(model).__name__, flush=True)
print("generation config:", str(model.generation_config).replace("\n", " ")[:400], flush=True)
D = os.environ["DATA_DIR"]
def views(r): return [Image.open(f"{D}/train/img_{r:06d}_{v}.jpg").convert("RGB") for v in ("north", "east", "south", "west")]
msgs = [[{"role": "user", "content": [{"type": "image", "image": im} for im in views(r)] + [{"type": "text", "text": "Describe the place in one sentence."}]}] for r in range(NL)]
inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt", padding=True).to("cuda")
print({k: (tuple(v.shape), str(v.dtype)) for k, v in inp.items()}, flush=True)
def T(f):
    torch.cuda.synchronize(); t = time.time(); out = f(); torch.cuda.synchronize(); return time.time() - t, out
with torch.inference_mode():
    for rep in range(2):
        for name, f in (("full forward (prompt only)", lambda: model(**inp)),
                        ("generate 1 token", lambda: model.generate(**inp, max_new_tokens=1, min_new_tokens=1, do_sample=False)),
                        ("generate 8 tokens", lambda: model.generate(**inp, max_new_tokens=8, min_new_tokens=8, do_sample=False)),
                        ("generate 32 tokens", lambda: model.generate(**inp, max_new_tokens=32, min_new_tokens=32, do_sample=False)),
                        ("generate 32 tokens, use_cache=True", lambda: model.generate(**inp, max_new_tokens=32, min_new_tokens=32, do_sample=False, use_cache=True))):
            try: t, _ = T(f); print(f"  rep {rep}: {name}: {t:.2f} s", flush=True)
            except Exception as e: print(f"  rep {rep}: {name}: FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
    pr = cProfile.Profile(); pr.enable(); model.generate(**inp, max_new_tokens=4, min_new_tokens=4, do_sample=False); torch.cuda.synchronize(); pr.disable()
    s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(22); print("\n".join(l[:230] for l in s.getvalue().splitlines() if l.strip())[:6000], flush=True)
    s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(45); print("\n".join(l[:230] for l in s.getvalue().splitlines() if "transformers" in l or "torch/nn" in l)[:7000], flush=True)
