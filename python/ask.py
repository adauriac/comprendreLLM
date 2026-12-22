#!/usr/bin/env python3

"""Ask a (possibly fine-tuned) Qwen model a question.

Usage: ask.py [PROMPT] [--model MODEL_ID_OR_PATH]
"""

import argparse
import sys
from sys import exit
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import LogitsProcessor,LogitsProcessorList
import torch.nn.functional as F

DEFAULT_MODEL = "HuggingFaceTB/SmolLM-135M-Instruct" #"Qwen/Qwen2.5-0.5B-Instruct"

def calculate_layer_output(model, input_tensor, layer_idx,verbose=0):
    global calculate_layer_outputCpt
    calculate_layer_outputCpt += 1
    VERBEUX = verbose
    layer = model.model.layers[layer_idx]
    # --------------------------------------------------
    # Weights
    # --------------------------------------------------
    if VERBEUX:
        print(f"\nDÉBUT DES TENSORS DE DIM INDÉPENDANTE DU PROMPT ET CONFIG.")
    qW = layer.self_attn.q_proj.weight # [576, 576]
    if VERBEUX:
        print(f"{qW.shape=}")   # JC
    kW = layer.self_attn.k_proj.weight # [192, 576]
    if VERBEUX:
        print(f"{kW.shape=}")   # JC
    vW = layer.self_attn.v_proj.weight # [192, 576]
    if VERBEUX:
        print(f"{vW.shape=}")   # JC
    oW = layer.self_attn.o_proj.weight # [576, 576]
    if VERBEUX:
        print(f"{oW.shape=}")   # JC
    gateW = layer.mlp.gate_proj.weight
    if VERBEUX:
        print(f"{gateW.shape=}")   # JC
    upW = layer.mlp.up_proj.weight
    if VERBEUX:
        print(f"{upW.shape=}")   # JC
    downW = layer.mlp.down_proj.weight
    if VERBEUX:
        print(f"{downW.shape=}")   # JC
    norm1 = layer.input_layernorm.weight
    if VERBEUX:
        print(f"{norm1.shape=}")   # JC
    norm2 = layer.post_attention_layernorm.weight
    if VERBEUX:
        print(f"{norm2.shape=}")   # JC
    # --------------------------------------------------
    # Configuration
    # --------------------------------------------------
    n_heads = model.config.num_attention_heads
    if VERBEUX:
        print(f"{n_heads=}")   # JC
    n_kv_heads = model.config.num_key_value_heads
    if VERBEUX:
        print(f"{n_kv_heads=}")   # JC
    head_dim = model.config.head_dim
    if VERBEUX:
        print(f"{head_dim=}")   # JC
    hidden_size = model.config.hidden_size
    if VERBEUX:
        print(f"{hidden_size=}")   # JC
    eps = model.config.rms_norm_eps
    if VERBEUX:
        print(f"{eps=}")   # JC
    # Input: [seq_len, hidden_size]
    x = input_tensor
    if VERBEUX:
        print(f"{x.shape=}")   # JC
    seq_len = x.shape[0]
    if VERBEUX:
        print(f"{seq_len=}")   # JC
    # --------------------------------------------------
    # RMSNorm
    # --------------------------------------------------
    def rms_norm(x, weight):
        variance = x.float().pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(variance + eps).to(x.dtype) * weight
    # --------------------------------------------------
    # 1. Self-attention
    # --------------------------------------------------
    if VERBEUX:
        print(f"\nSELF-ATTENTION TENSOR PROMPT DÉPENDANT")
    residual = x
    if VERBEUX:
        print(f"{residual.shape=}")   # JC
    h = rms_norm(x, norm1)
    if VERBEUX:
        print(f"{h.shape=}")   # JC
    q = h @ qW.T
    if VERBEUX:
        print(f"intermédiaire {q.shape=}")   # JC
    k = h @ kW.T
    if VERBEUX:
        print(f"intermédiaire {k.shape=}")   # JC
    v = h @ vW.T
    if VERBEUX:
        print(f"intermédiaire {v.shape=}")   # JC
    # Split into heads
    q = q.view(seq_len, n_heads, head_dim).transpose(0, 1)
    if VERBEUX:
        print(f"{q.shape=}")   # JC
    k = k.view(seq_len, n_kv_heads, head_dim).transpose(0, 1)
    if VERBEUX:
        print(f"{k.shape=}")   # JC
    v = v.view(seq_len, n_kv_heads, head_dim).transpose(0, 1)
    if VERBEUX:
        print(f"{v.shape=}")   # JC
    # --------------------------------------------------
    # 2. RoPE
    # --------------------------------------------------
    if VERBEUX:
        print(f"\nDÉBUT de RoPE Rotary Position Embedding")
    positions = torch.arange(seq_len, device=x.device)
    if VERBEUX:
        print(f"{positions.shape=}")   # JC
    inv_freq = model.model.rotary_emb.inv_freq.to(
            device=x.device,
            dtype=torch.float32
        )
    if VERBEUX:
        print(f"{inv_freq.shape=}")   # JC
    freqs = torch.outer(positions.float(), inv_freq)
    if VERBEUX:
        print(f"{freqs.shape=}")   # JC
    emb = torch.cat((freqs, freqs), dim=-1)
    if VERBEUX:
        print(f"{emb.shape=}")   # JC
    cos = emb.cos().to(x.dtype)
    if VERBEUX:
        print(f"{cos.shape=}")   # JC
    sin = emb.sin().to(x.dtype)
    if VERBEUX:
        print(f"{sin.shape=}")   # JC
    def rotate_half(t):
        t1 = t[..., :head_dim // 2]
        t2 = t[..., head_dim // 2:]
        return torch.cat((-t2, t1), dim=-1)
    q = q * cos.unsqueeze(0) + rotate_half(q) * sin.unsqueeze(0)
    k = k * cos.unsqueeze(0) + rotate_half(k) * sin.unsqueeze(0)
    # --------------------------------------------------
    # 3. Grouped Query Attention
    # --------------------------------------------------
    if VERBEUX:
        print(f"\nDÉBUT de Grouped Query Attention")
    repeat_factor = n_heads // n_kv_heads
    if VERBEUX:
        print(f"{repeat_factor=}")   # JC
    k = k.repeat_interleave(repeat_factor, dim=0)
    v = v.repeat_interleave(repeat_factor, dim=0)
    if VERBEUX:
        print(f"{v.shape=}")   # JC
    scores = q @ k.transpose(-2, -1)
    if VERBEUX:
        print(f"{scores.shape=}")   # JC
    scores = scores / (head_dim ** 0.5)
    if VERBEUX:
        print(f"{scores.shape=}")   # JC
    # Causal mask
    causal_mask = torch.triu(
        torch.ones(seq_len, seq_len,
                   dtype=torch.bool, device=x.device),
        diagonal=1
    )
    if VERBEUX:
        print(f"{causal_mask.shape=}")   # JC
    scores = scores.masked_fill(
            causal_mask.unsqueeze(0),
            torch.finfo(scores.dtype).min
        )
    attn = F.softmax(scores.float(), dim=-1).to(q.dtype)
    if VERBEUX:
        print(f"{attn.shape=}")   # JC
    context = attn @ v
    # Merge heads
    context = context.transpose(0, 1).contiguous()
    if VERBEUX:
        print(f"{context.shape=}")   # JC
    context = context.view(seq_len, hidden_size)
    if VERBEUX:
        print(f"{context.shape=}")   # JC
    # Output projection
    attn_output = context @ oW.T
    if VERBEUX:
        print(f"{attn_output.shape=}")   # JC
    # First residual connection
    h = residual + attn_output
    if VERBEUX:
        print(f"{h.shape=}")   # JC
    # --------------------------------------------------
    # 4. MLP (SwiGLU)
    # --------------------------------------------------
    if VERBEUX:
        print(f"\nDÉBUT DU Multi Layer Perceptron (MLP)")
    residual = h
    h = rms_norm(h, norm2)
    if VERBEUX:
        print(f"{h.shape=}")   # JC
    gate = h @ gateW.T
    if VERBEUX:
        print(f"{gate.shape=}")   # JC
    up = h @ upW.T
    if VERBEUX:
        print(f"{up.shape=}")   # JC
    mlp_hidden = F.silu(gate) * up
    if VERBEUX:
        print(f"{mlp_hidden.shape=}")   # JC
    mlp_output = mlp_hidden @ downW.T
    if VERBEUX:
        print(f"{mlp_output.shape=}")   # JC
    # Second residual connection
    output = residual + mlp_output
    if VERBEUX:
        print(f"{output.shape=}")   # JC
    if VERBEUX:
        print(f"returning output\n")
    return output
# FIN calculate_layer_output(model, input_tensor, layer_idx)
# ###############################################################

def calculate_layerk_output(model, k,input_tensor):
    # apply input_tensor to the layek of the model
    layer = model.model.layers[k]
    # On ajoute la dimension batch :
    # [14, 576] devient [1, 14, 576]
    x = input_tensor.unsqueeze(0)
    seq_len = x.shape[1]
    device = x.device
    dtype = x.dtype
    # Positions des tokens : 0, 1, ..., 13
    position_ids = torch.arange(
        seq_len, device=device
    ).unsqueeze(0)
    # Encodages positionnels RoPE
    position_embeddings = model.model.rotary_emb(
        x, position_ids
    )
    # Masque causal : un token ne peut pas regarder
    # les tokens qui le suivent.
    mask = torch.zeros(
        (seq_len, seq_len),
        device=device,
        dtype=dtype
    )
    future = torch.triu(
        torch.ones(
            (seq_len, seq_len),
            device=device,
            dtype=torch.bool
        ),
        diagonal=1
    )
    mask = mask.masked_fill(
        future, torch.finfo(dtype).min
    )
    # Dimensions : [batch, heads, seq_len, seq_len]
    mask = mask.unsqueeze(0).unsqueeze(0)
    # Calcul de la couche
    with torch.no_grad():
        output = layer(
            hidden_states=x,
            attention_mask=mask,
            position_ids=position_ids,
            position_embeddings=position_embeddings,
            use_cache=False
        )
    if isinstance(output, tuple):
        output = output[0]
    # On retire la dimension batch
    return output.squeeze(0)
#     FIN calculate_layerk_output
#############################################################################

def analyseTensorName(name):
    # return prefix,couche,postfix
    ns = name.split('.')
    for i,n in enumerate(ns):
        if n.isdigit():
            break
    if not n.isdigit():
        return name,None,None
    return '.'.join(ns[0:i]),n,'.'.join(ns[i+1:])
# FIN def analyseTensorName(name)
#############################################################################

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
#############################################################################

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
        print("From TokenHook : Token choisi: ", next_token.item()," Texte: ", tokenizer.decode(next_token))
        return scores
# FIN class TokenHook(LogitsProcessor)
#############################################################################

def hook(module, inputs, output):
    global verbose,INPUTS,OUTPUTS,hookCpt
    hookCpt += 1
    if verbose:
        print(f"\nFrom hook {hookCpt=}  {module.layer_name=}")
        print(f"From hook {inputs[0].shape=}")
        print(f"From hook Output : output[0].shape={output[0].shape if isinstance(output, tuple) else output.shape}")
    # the first dimension is batch of no interest here
    INPUTS.append(inputs[0][0].detach().clone()) # inputs is a tuple, and look at the first batch (first dim)
    OUTPUTS.append(output[0].detach().clone()) # 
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
parser.add_argument("prompt", nargs="?", default="What is the capital of Venezuela? ")
parser.add_argument("--model", default=DEFAULT_MODEL)
parser.add_argument("--max-new-tokens", type=int, default=3)
parser.add_argument("--verbose", type=int, default=0)
parser.add_argument("--onlyAnalyzeGenerate",type=int,default=0)
parser.add_argument("--use_cache",type=int,default=0)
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
hookCpt = 0
for name, module in model.model.named_modules():
    if name.startswith("layers.") and name.count(".") == 1:
        module.layer_name = name
        handles.append(module.register_forward_hook(hook)) # hook() will be called at the end of a layer
processor = LogitsProcessorList([TokenHook()]) if True else None # if True every token generated in generate will be printed
with torch.no_grad():
    out = model.generate(**inputs,
                         max_new_tokens=args.max_new_tokens,
                         do_sample=False,
                         logits_processor=processor,
                         use_cache = args.use_cache
                         )
for handle in handles:
    handle.remove()
answer = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
print(f"{prompt=} {answer=}")
if args.onlyAnalyzeGenerate:
    print(f"I only analyse generate() therefore I quit. Use --onlyAnalyzeGenerate")
    sys.exit(1)

# tests
print(f"\t\t\t\t **** TESTS ****")
nl = model.config.num_hidden_layers
PR=promptToTensor(model,prompt)
print(f"Testing input prompt=input(0): {torch.allclose(PR,INPUTS[0])}")
for i in range(len(OUTPUTS)//nl):
    print(f"{i=} Testing output(n-1)=input(n) {OUTPUTS[i*nl].shape=} for all loops : {all(torch.equal(a, b) for a, b in zip(INPUTS[i*nl+1:(i+1)*nl], OUTPUTS[i*nl:(i+1)*nl-1]))}")
input('hit return ')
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

input(f"Will now compute output from inputs using ONLY the tensors, no generate() or layer() (hit return))")
calculate_layer_outputCpt  = 0
# for i in range(len(model.model.layers)):
for i in range(len(OUTPUTS)):
    layer = i%nl
    token = i//nl
    if layer==0:
        print(f"************************ {token=} *****************************************")
    with torch.no_grad():
        calculated = calculate_layer_output(model, INPUTS[i], layer, 1)
    diff = (calculated - OUTPUTS[i]).abs()
    allAreClose = torch.allclose(calculated, OUTPUTS[i], rtol=1e-3, atol=1e-4);
    print(
        f"Layer {layer:2d}: "
        f"max={diff.max().item():.3e} "
        f"mean={diff.mean().item():.3e} "
        f"allclose={allAreClose}"
    )
    if not allAreClose:
        expected = OUTPUTS[i]
        print("you can compare expected and calculated to find what is wrong, good luck")
        exit(123)
        input(f"{i=} ie {(i//nl)+1}ieme tokens layer {i%nl} OOPS calculate_layer_output produced a WRONG result")
    
"""
PARAMETERS PROMPT INDEPENDANT 
               576 = embeddings dim,
               1536 = intermediate_size,
               3 = num_key_value_head,
               64 = head_dim
   souvent utilisés
               192 = kv_dim = num_key_value_head x head_dim

qW.shape=torch.Size([576, 576])
kW.shape=torch.Size([192, 576])
vW.shape=torch.Size([192, 576])
oW.shape=torch.Size([576, 576])
gateW.shape=torch.Size([1536, 576])
upW.shape=torch.Size([1536, 576])
downW.shape=torch.Size([576, 1536])
norm1.shape=torch.Size([576])
norm2.shape=torch.Size([576])
n_heads=9
n_kv_heads=3
head_dim=64
hidden_size=576
eps=1e-05

       EXAMPLE WITH A 37 TOKEN'S PROMPT 

DÉBUT DES TENSORS DE DIM INDÉPENDANTE DU PROMPT ET CONFIG.
qW.shape=torch.Size([576, 576])
kW.shape=torch.Size([192, 576])
vW.shape=torch.Size([192, 576])
oW.shape=torch.Size([576, 576])
gateW.shape=torch.Size([1536, 576])
upW.shape=torch.Size([1536, 576])
downW.shape=torch.Size([576, 1536])
norm1.shape=torch.Size([576])
norm2.shape=torch.Size([576])
n_heads=9
n_kv_heads=3
head_dim=64
hidden_size=576
eps=1e-05
x.shape=torch.Size([37, 576])
seq_len=37

SELF-ATTENTION TENSOR PROMPT DÉPENDANT
residual.shape=torch.Size([37, 576])
h.shape=torch.Size([37, 576])
intermédiaire q.shape=torch.Size([37, 576])
intermédiaire k.shape=torch.Size([37, 192])
intermédiaire v.shape=torch.Size([37, 192])
q.shape=torch.Size([9, 37, 64])
k.shape=torch.Size([3, 37, 64])
v.shape=torch.Size([3, 37, 64])

DÉBUT de RoPE Rotary Position Embedding
positions.shape=torch.Size([37])
inv_freq.shape=torch.Size([32])
freqs.shape=torch.Size([37, 32])
emb.shape=torch.Size([37, 64])
cos.shape=torch.Size([37, 64])
sin.shape=torch.Size([37, 64])

DÉBUT de Grouped Query Attention
repeat_factor=3
v.shape=torch.Size([9, 37, 64])
scores.shape=torch.Size([9, 37, 37])
scores.shape=torch.Size([9, 37, 37])
causal_mask.shape=torch.Size([37, 37])
attn.shape=torch.Size([9, 37, 37])
context.shape=torch.Size([37, 9, 64])
context.shape=torch.Size([37, 576])
attn_output.shape=torch.Size([37, 576])
h.shape=torch.Size([37, 576])

DÉBUT DU Multi Layer Perceptron (MLP)
h.shape=torch.Size([37, 576])
gate.shape=torch.Size([37, 1536])
up.shape=torch.Size([37, 1536])
mlp_hidden.shape=torch.Size([37, 1536])
mlp_output.shape=torch.Size([37, 576])
output.shape=torch.Size([37, 576])
returning output

"""
"""
Voici les tenseurs de SmolLM-135M, avec les noms Hugging Face et les formes PyTorch (sortie, entrée).
Hyperparamètres (config.json officiel) : 30 couches, dimension cachée 576, 9 têtes d'attention, 3 têtes clé/valeur (GQA), MLP de 1536, vocabulaire de 49152. La dimension par tête est 64. huggingface

Tenseur	                        Shape	        Paramètres
model.embed_tokens.weight       (49152, 576)	28 311 552
Par couche model.layers.{0..29}.		
input_layernorm.weight	        (576,)	        576
self_attn.q_proj.weight	        (576, 576)	331 776
self_attn.k_proj.weight	        (192, 576)	110 592
self_attn.v_proj.weight	        (192, 576)	110 592
self_attn.o_proj.weight	        (576, 576)	331 776
post_attention_layernorm.weight	(576,)	        576
mlp.gate_proj.weight	        (1536, 576)	884 736
mlp.up_proj.weight	        (1536, 576)	884 736
mlp.down_proj.weight	        (576, 1536)	884 736
Sortie		
model.norm.weight	        (576,)	        576
lm_head.weight	               (49152, 576)	partagé avec l'embedding

Cela fait 3 540 096 paramètres par couche et 134 515 008 au total, sur 272 tenseurs distincts. Il n'y a aucun biais.

Activations (batch B, longueur T) :

entrée (B, T), puis états cachés (B, T, 576)
Q :                  (B, 9, T, 64)
K et V :             (B, 3, T, 64), répétés 3 fois pour obtenir 9 têtes
scores d'attention : (B, 9, T, T)
logits :             (B, T, 49152)

SmolLM2-135M a les mêmes dimensions principales, mais un contexte de 8192 positions au lieu de 2048
"""
