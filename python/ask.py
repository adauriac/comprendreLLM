#!/usr/bin/env python3

"""Ask a (possibly fine-tuned) Qwen model a question.

Usage: ask.py [PROMPT] [--model MODEL_ID_OR_PATH]
"""

import argparse
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "HuggingFaceTB/SmolLM-135M-Instruct" #"Qwen/Qwen2.5-0.5B-Instruct"

def localModelChooser():
    """
    to choose a local model
    return the model_id or None 
    """
    from huggingface_hub import scan_cache_dir
    cache_info = scan_cache_dir()
    repos = sorted((r for r in cache_info.repos if r.repo_type == "model"),key=lambda r: r.size_on_disk)
    for k,repo in enumerate(repos):
        if repo.repo_type == "model":
            print(f"{k:<3} {repo.size_on_disk / 1024**3:6.2f} Go {repo.repo_id}")
    while True:
        try:
            ans = input("which index (empty for no model) ")
            if ans=="":
                return None
            k = int(ans)
            if k<0 or k>=len(repos):
                continue
        except:
            continue
        return repos[k].repo_id
# FIN  localModelChooser():
# #############################################################################

class myHelpFormatter(argparse.HelpFormatter):
    def _format_action(self, action):
        if action.option_strings and action.dest != "help":
            action.help = str(action.default)
        return super()._format_action(action)
# FIN myHelpFormatter()
# #############################################################################

def hook(module, inputs, output):
    global verbose,INPUT,OUTPUT
    if not verbose:
        return
    print(f"\nCouche : {module.layer_name}")
    print("Input :", inputs[0].shape)
    print("Output :", output[0].shape if isinstance(output, tuple) else output.shape)
    if module.layer_name == "layers.0":
        print("vais sauvegarder output de 0")
        OUTPUT = output
    elif module.layer_name == "layers.1":
        print("vais sauvegarder input de 1")
        INPUT = inputs
    else:
        print(f"{verbose=}")
        verbose = False
        print(f"{verbose=}")
    input("hit return")
# FIN hook
# ############################################################################

parser = argparse.ArgumentParser(formatter_class=myHelpFormatter,color=False)
parser.add_argument("prompt", nargs="?", default="Write a hello world program")
parser.add_argument("--model", default=DEFAULT_MODEL)
parser.add_argument("--max-new-tokens", type=int, default=3)
args = parser.parse_args()
if args.model == "ask":
    args.model = localModelChooser()
print(args.model)

tokenizer = AutoTokenizer.from_pretrained(args.model)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(device)
model.eval()
prompt = input("enter the prompt : ") if args.prompt=="" else args.prompt
messages = [{"role": "user", "content": prompt}]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt").to(device)

verbose = True
INPUT = None
OUTPUT = None
handles = []
for name, module in model.model.named_modules():
    if name.startswith("layers.") and name.count(".") == 1:
        module.layer_name = name
        handles.append(module.register_forward_hook(hook))
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
for handle in handles:
    handle.remove()
answer = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
print(answer)
