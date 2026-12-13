#!/usr/bin/env python3

"""Ask a (possibly fine-tuned) Qwen model a question.

Usage: ask.py [PROMPT] [--model MODEL_ID_OR_PATH]
"""

import argparse
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import LogitsProcessor,LogitsProcessorList

DEFAULT_MODEL = "HuggingFaceTB/SmolLM-135M-Instruct" #"Qwen/Qwen2.5-0.5B-Instruct"

def promptToTensor(model,prompt):
    messages = [{"role": "user", "content": prompt}]
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.no_grad():
        x = model.model.embed_tokens(inputs["input_ids"])
    return x
# FIN def promptToTensor(model,prompt):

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

class TokenHook(LogitsProcessor):
    def __call__(self, input_ids, scores):
        # input_ids contient les tokens déjà générés
        # scores contient les logits du prochain token
        next_token = scores.argmax(dim=-1)
        print("generate(): Token choisi: ", next_token.item()," Texte: ", tokenizer.decode(next_token))
        return scores
# FIN class TokenHook(LogitsProcessor)

def hook(module, inputs, output):
    global verbose,INPUTS,OUTPUTS
    if verbose:
        print(f"\nCouche : {module.layer_name}")
        print("Input :", inputs[0].shape)
        print("Output :", output[0].shape if isinstance(output, tuple) else output.shape)
    INPUTS.append(inputs[0][0]) # inputs is a tuple, and look at the first batch (first dim)
    OUTPUTS.append(output[0]) # 
# FIN hook
# ############################################################################

def prettyString(A):
    """
    A is a tensor with 1 dimension
    """
    str = f"{A}"
    str = str.replace("\n","")
    str = str.replace("tensor([","")
    str = str[:str.index("]")]
    return str
# FIN prettyString
# ############################################################################

parser = argparse.ArgumentParser(formatter_class=myHelpFormatter,color=False)
parser.add_argument("prompt", nargs="?", default="Write a hello world program")
parser.add_argument("--model", default=DEFAULT_MODEL)
parser.add_argument("--max-new-tokens", type=int, default=3)
parser.add_argument("--verbose", type=int, default=0)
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

# go now !
verbose = args.verbose!=0
INPUTS = []
OUTPUTS = []
handles = []
for name, module in model.model.named_modules():
    if name.startswith("layers.") and name.count(".") == 1:
        module.layer_name = name
        handles.append(module.register_forward_hook(hook))
processor = LogitsProcessorList([TokenHook()]) if True else None # if True every token generated in generate will be printed
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False,logits_processor=processor)
for handle in handles:
    handle.remove()
answer = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
print(f"{prompt=} {answer=}")

# tests
nl = model.config.num_hidden_layers
PR=promptToTensor(model,prompt)
print(f"\t\t\t\t **** TESTS ****")
print(f"Testing input prompt=input(0): {torch.allclose(PR,INPUTS[0])}")
print(f"Testing output(n-1)=input(n) for all loops : {all(torch.equal(a, b) for a, b in zip(INPUTS[1:nl], OUTPUTS[0:nl-1]))}")
print(f"Testing what happens after last layer")
lastOUTPUTS = list(OUTPUTS[i+nl-1] for i in range(0,len(OUTPUTS),nl))
W = model.lm_head.weight
for lastOUTPUT in lastOUTPUTS:
    O = lastOUTPUT
    N = model.model.norm(O) # first index = batch number
    logits = N @ W.T
    next_token_logits = logits[-1,:]
    probs = torch.softmax(next_token_logits,dim=-1)
    next_token_id = torch.argmax(probs)
    if verbose:
        print(f"prob : {prettyString(probs)}")
        print(f"logits : {prettyString(logits)}")
        print(f"{next_token_id=}")
    token = tokenizer.decode(next_token_id)
    print(int(next_token_id),token,end="  ")
print("")
