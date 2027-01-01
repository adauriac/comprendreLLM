#!/usr/bin/env python3
"""generate() contre myGenerate() pour Llama/SmolLM, Mistral, Qwen2, Qwen3,
GPT-2 et GPT-NeoX (Pythia).

Usage : python etude_modeles.py MODELE [--dtype float32|bfloat16] [--device cpu|cuda]
"""
import argparse,sys

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT_CHAT = "Quelle est la capitale du Venezuela"
PROMPT_BASE = "La capitale du Venezuela est"  # modèles sans gabarit de conversation
PROMPT_CHAT = "Je souhaite savoir quelle est la capitale du venezuela"
PROMPT_BASE = "Mais vraiment la capitale du venezuela est"  # modèles sans gabarit de conversation
FAMILLES_LLAMA = ("llama", "mistral", "qwen2", "qwen3")

"""
examples:
for m in gpt2 EleutherAI/pythia-160m-deduped HuggingFaceTB/SmolLM-135M \
         HuggingFaceTB/SmolLM-135M-Instruct HuggingFaceTB/SmolLM2-360M \
         Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-Coder-1.5B-Instruct; do
    echo "== $m"; python etude_modeles.py "$m"
done

Famille              Particularités
SmolLM, SmolLM2	     Llama : le calcul d’origine
Mistral v0.2	     comme Llama (sa configuration change seulement les valeurs)
Qwen2.5	             comme Llama, avec des biais sur Q, K et V
Qwen3	             comme Llama, avec une RMSNorm de Q et K par tête
GPT-2                LayerNorm, positions apprises, matrices transposées, pas de RoPE
Pythia	             attention et MLP en parallèle, RoPE sur une partie de chaque tête


"""
# ---------------------------------------------------------------- chargement
def charger(nom, device, dtype):
    tok = AutoTokenizer.from_pretrained(nom)
    model = AutoModelForCausalLM.from_pretrained(
        nom, attn_implementation="eager", dtype=getattr(torch, dtype),
        device_map={"": device})
    if getattr(model, "is_quantized", False):
        model.dequantize()  # le calcul autonome a besoin des poids en clair
    return tok, model.eval()
# FIN charger()

def tokeniser(tok, device):
    if getattr(tok, "chat_template", None):
        texte = tok.apply_chat_template(
            [{"role": "user", "content": PROMPT_CHAT}],
            tokenize=False, add_generation_prompt=True)
        ids = tok(texte, return_tensors="pt", add_special_tokens=False).input_ids
    else:
        ids = tok(PROMPT_BASE, return_tensors="pt").input_ids
    return ids.to(device)
# FIN tokeniser()

def ids_de_fin(model):
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = model.config.eos_token_id
    if eos is None:
        return []
    return list(eos) if isinstance(eos, (list, tuple)) else [eos]
# FIN ids_de_fin()

def blocs(model):
    famille = model.config.model_type
    if famille == "gpt2":
        return model.transformer.h
    if famille == "gpt_neox":
        return model.gpt_neox.layers
    if famille in FAMILLES_LLAMA:
        return model.model.layers
    raise NotImplementedError(f"famille non prise en charge : {famille}")
# FIN blocs()

# ------------------------------------------------------- generate() + hooks
def generer_avec_hooks(model, input_ids, max_new_tokens):
    inputs, outputs = [], []
    def pre_hook(i):
        def hook(module, args, kwargs):
            if i == 0:
                inputs.append([])
                outputs.append([])
            x = args[0] if args else kwargs["hidden_states"]
            inputs[-1].append(x.detach().clone())
        return hook
    def post_hook(module, args, sortie):
        y = sortie[0] if isinstance(sortie, tuple) else sortie
        outputs[-1].append(y.detach().clone())
    handles = []
    for i, bloc in enumerate(blocs(model)):
        handles.append(bloc.register_forward_pre_hook(pre_hook(i), with_kwargs=True))
        handles.append(bloc.register_forward_hook(post_hook))
    fin = ids_de_fin(model)
    try:
        sequence = model.generate(
            input_ids, attention_mask=torch.ones_like(input_ids),
            max_new_tokens=max_new_tokens, use_cache=False,
            do_sample=False, num_beams=1, repetition_penalty=1.0,
            pad_token_id=fin[0] if fin else 0)
    finally:
        for h in handles:
            h.remove()
    return sequence, inputs, outputs
# FIN generer_avec_hooks()

# ------------------------------------------------------------ briques de base
def lineaire(x, poids, nom):
    return F.linear(x, poids[nom + ".weight"], poids.get(nom + ".bias"))
# FIN lineaire

def conv1d(x, poids, nom):
    """La « Conv1D » de GPT-2 : une couche linéaire à la matrice transposée."""
    return x @ poids[nom + ".weight"] + poids[nom + ".bias"]
# FIN conv1d()

def rms_norm(x, poids, nom, eps):
    z = x.float()
    z = z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + eps)
    return (poids[nom + ".weight"] * z).to(x.dtype)
# FIN rms_norm()

def layer_norm(x, poids, nom, eps):
    return F.layer_norm(x, (x.shape[-1],), poids[nom + ".weight"],
                        poids[nom + ".bias"], eps)
# FIN layer_norm()

def attention(q, k, v, echelle):
    """q, k, v : (batch, têtes, séquence, d). Renvoie (batch, séquence, têtes*d)."""
    n_q, n_kv = q.shape[1], k.shape[1]
    k = k.repeat_interleave(n_q // n_kv, dim=1)
    v = v.repeat_interleave(n_q // n_kv, dim=1)
    scores = q @ k.transpose(-2, -1) * echelle
    T = q.shape[2]
    futur = torch.ones(T, T, dtype=torch.bool, device=q.device).triu(1)
    scores = scores.masked_fill(futur, torch.finfo(scores.dtype).min)
    proba = scores.softmax(-1, dtype=torch.float32).to(q.dtype)
    return (proba @ v).transpose(1, 2).flatten(2)
# FIN attention()

def rotation(x, dim_rot, theta):
    """RoPE sur les dim_rot premières composantes de chaque tête."""
    T = x.shape[2]
    exposants = torch.arange(0, dim_rot, 2, device=x.device).float() / dim_rot
    angles = torch.outer(torch.arange(T, device=x.device).float(),
                         1.0 / (theta ** exposants))
    angles = torch.cat((angles, angles), -1)
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    a, reste = x[..., :dim_rot], x[..., dim_rot:]
    m = dim_rot // 2
    a_tourne = torch.cat((-a[..., m:], a[..., :m]), -1)
    return torch.cat((a * cos + a_tourne * sin, reste), -1)
# FIN rotation()

def param_rope(config, nom, ancien_nom, defaut):
    """transformers 5 : config.rope_parameters ; avant : attribut direct."""
    rp = getattr(config, "rope_parameters", None)
    if rp and nom in rp:
        return rp[nom]
    return getattr(config, ancien_nom, defaut)
# FIN param_rope()

# -------------------------------------------- outputs[i] à partir de inputs[i]
def couche_llama(x, i, poids, c):
    """Llama, SmolLM, Mistral, Qwen2, Qwen3."""
    if c.model_type == "mistral":
        assert not getattr(c, "sliding_window", None), "fenêtre glissante non gérée"
    p = f"model.layers.{i}."
    B, T, _ = x.shape
    n, n_kv = c.num_attention_heads, c.num_key_value_heads
    d = getattr(c, "head_dim", None) or c.hidden_size // n
    theta = param_rope(c, "rope_theta", "rope_theta", 10000.0)
    h = rms_norm(x, poids, p + "input_layernorm", c.rms_norm_eps)
    def tetes(nom, nb):
        return lineaire(h, poids, p + "self_attn." + nom).view(B, T, nb, d)

    q, k, v = tetes("q_proj", n), tetes("k_proj", n_kv), tetes("v_proj", n_kv)
    if c.model_type == "qwen3":  # normalisation par tête de Q et K
        q = rms_norm(q, poids, p + "self_attn.q_norm", c.rms_norm_eps)
        k = rms_norm(k, poids, p + "self_attn.k_norm", c.rms_norm_eps)
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    q, k = rotation(q, d, theta), rotation(k, d, theta)
    x = x + lineaire(attention(q, k, v, d ** -0.5), poids, p + "self_attn.o_proj")
    h = rms_norm(x, poids, p + "post_attention_layernorm", c.rms_norm_eps)
    m = F.silu(lineaire(h, poids, p + "mlp.gate_proj")) \
        * lineaire(h, poids, p + "mlp.up_proj")
    return x + lineaire(m, poids, p + "mlp.down_proj")
# FIN couche_llama()

def couche_gpt2(x, i, poids, c):
    p = f"transformer.h.{i}."
    B, T, H = x.shape
    n = c.num_attention_heads
    d = H // n
    h = layer_norm(x, poids, p + "ln_1", c.layer_norm_epsilon)
    q, k, v = (t.view(B, T, n, d).transpose(1, 2)
               for t in conv1d(h, poids, p + "attn.c_attn").split(H, dim=-1))
    x = x + conv1d(attention(q, k, v, d ** -0.5), poids, p + "attn.c_proj")
    h = layer_norm(x, poids, p + "ln_2", c.layer_norm_epsilon)
    m = F.gelu(conv1d(h, poids, p + "mlp.c_fc"), approximate="tanh")
    return x + conv1d(m, poids, p + "mlp.c_proj")
# FIN couche_gpt2()

def couche_gpt_neox(x, i, poids, c):
    """Pythia : attention et MLP calculés en parallèle, RoPE partielle."""
    p = f"gpt_neox.layers.{i}."
    B, T, H = x.shape
    n = c.num_attention_heads
    d = H // n
    theta = param_rope(c, "rope_theta", "rotary_emb_base", 10000.0)
    part = param_rope(c, "partial_rotary_factor", "rotary_pct", 0.25)
    h = layer_norm(x, poids, p + "input_layernorm", c.layer_norm_eps)
    qkv = lineaire(h, poids, p + "attention.query_key_value")
    q, k, v = qkv.view(B, T, n, 3 * d).transpose(1, 2).chunk(3, dim=-1)
    q, k = rotation(q, int(d * part), theta), rotation(k, int(d * part), theta)
    a = lineaire(attention(q, k, v, d ** -0.5), poids, p + "attention.dense")
    h2 = layer_norm(x, poids, p + "post_attention_layernorm", c.layer_norm_eps)
    m = F.gelu(lineaire(h2, poids, p + "mlp.dense_h_to_4h"))
    m = lineaire(m, poids, p + "mlp.dense_4h_to_h")
    if c.use_parallel_residual:
        return m + a + x
    x = a + x  # variante séquentielle (autres GPT-NeoX)
    h2 = layer_norm(x, poids, p + "post_attention_layernorm", c.layer_norm_eps)
    m = F.gelu(lineaire(h2, poids, p + "mlp.dense_h_to_4h"))
    return lineaire(m, poids, p + "mlp.dense_4h_to_h") + x
# FIN couche_gpt_neox()

def calcul_couche(x, i, poids, config):
    if config.model_type == "gpt2":
        return couche_gpt2(x, i, poids, config)
    if config.model_type == "gpt_neox":
        return couche_gpt_neox(x, i, poids, config)
    return couche_llama(x, i, poids, config)
# FIN calcul_couche()

# ----------------------------------------------------------- début et fin
def entree_premiere_couche(input_ids, poids, config):
    if config.model_type == "gpt2":  # positions apprises, ajoutées à l'entrée
        T = input_ids.shape[1]
        return poids["transformer.wte.weight"][input_ids] \
            + poids["transformer.wpe.weight"][:T]
    if config.model_type == "gpt_neox":
        return poids["gpt_neox.embed_in.weight"][input_ids]
    return poids["model.embed_tokens.weight"][input_ids]
# FIN entree_premiere_couche()

def token_suivant(sortie, poids, c):
    x = sortie[:, -1:, :]
    if c.model_type == "gpt2":
        h = layer_norm(x, poids, "transformer.ln_f", c.layer_norm_epsilon)
        W = poids.get("lm_head.weight", poids["transformer.wte.weight"])
    elif c.model_type == "gpt_neox":
        h = layer_norm(x, poids, "gpt_neox.final_layer_norm", c.layer_norm_eps)
        W = poids["lm_head.weight" if "lm_head.weight" in poids else "embed_out.weight"]
    else:
        h = rms_norm(x, poids, "model.norm", c.rms_norm_eps)
        W = poids.get("lm_head.weight")
        if W is None:
            W = poids["model.embed_tokens.weight"]
    return F.linear(h[:, -1, :], W).argmax(-1, keepdim=True)
# FIN token_suivant()

@torch.no_grad()
def myGenerate(model, input_ids, max_new_tokens):
    poids, config = model.state_dict(), model.config
    fin = ids_de_fin(model)
    sequence = input_ids.clone()
    for _ in range(max_new_tokens):
        x = entree_premiere_couche(sequence, poids, config)
        for i in range(config.num_hidden_layers):
            x = calcul_couche(x, i, poids, config)
        nouveau = token_suivant(x, poids, config)
        sequence = torch.cat((sequence, nouveau), dim=1)
        if nouveau.item() in fin:
            break
    return sequence
# FIN myGenerate()

# ------------------------------------------------------------- vérifications
@torch.no_grad()
def etudier(tok, model, max_new_tokens=32):
    poids, config = model.state_dict(), model.config
    input_ids = tokeniser(tok, next(model.parameters()).device)
    sequence, inputs, outputs = generer_avec_hooks(model, input_ids, max_new_tokens)
    n_prompt = input_ids.shape[1]
    n_tokens = sequence.shape[1] - n_prompt
    L = config.num_hidden_layers
    print(f"{config.model_type} : {n_tokens} tokens, {L} couches")
    print("inputs[i] == outputs[i-1] :",
          all(torch.equal(inputs[t][i], outputs[t][i - 1])
              for t in range(n_tokens) for i in range(1, L)))
    e0 = ec = 0.0
    tokens_ok = True
    for t in range(n_tokens):
        x0 = entree_premiere_couche(sequence[:, : n_prompt + t], poids, config)
        e0 = max(e0, (x0 - inputs[t][0]).abs().max().item())
        for i in range(L):
            y = calcul_couche(inputs[t][i], i, poids, config)
            e = (y - outputs[t][i]).abs().max() / outputs[t][i].abs().max()
            ec = max(ec, e.item())
        tokens_ok &= token_suivant(outputs[t][-1], poids, config).item() \
            == sequence[0, n_prompt + t].item()
    print(f"écart max, entrée de la couche 0 : {e0:.2e}")
    print(f"écart relatif max sur une couche : {ec:.2e}")
    print("tokens retrouvés depuis la dernière couche :", tokens_ok)
    mienne = myGenerate(model, input_ids, max_new_tokens)
    print("myGenerate == generate :", torch.equal(mienne, sequence))
    print("generate   :", repr(tok.decode(sequence[0, n_prompt:])))
    print("myGenerate :", repr(tok.decode(mienne[0, n_prompt:])))
    return inputs,outputs
# FIN etudier()

@torch.no_grad()
def repondre(tok, model, prompt=None, max_new_tokens=100):
    chat = getattr(tok, "chat_template", None)
    texte = prompt or (PROMPT_CHAT if chat else PROMPT_BASE)
    if chat:
        texte = tok.apply_chat_template([{"role": "user", "content": texte}],
                                        tokenize=False, add_generation_prompt=True)
    entrees = tok(texte, return_tensors="pt",
                  add_special_tokens=not chat).to(model.device)
    fin = ids_de_fin(model)
    sortie = model.generate(**entrees, max_new_tokens=max_new_tokens,
                            do_sample=False, num_beams=1, repetition_penalty=1.0,
                            pad_token_id=fin[0] if fin else 0)
    return tok.decode(sortie[0, entrees.input_ids.shape[1]:], skip_special_tokens=True)
# FIN repondre()

def listModelInCache():
    try :
        from huggingface_hub import scan_cache_dir
    except ImportError:
        return []
    hf_cache_info = scan_cache_dir()
    return sorted(
        hf_cache_info.repos,
        key=lambda repo: repo.size_on_disk,
        reverse=True)
# FIN listModelInCache()

def saveTensorInFile(inputs,outputs,fmt='np'):
    import numpy,time
    from pathlib import Path
    dir = time.ctime().replace(" ","_").replace("__","_")
    print(f"creating ./{dir}/")
    Path(dir).mkdir(parents=True, exist_ok=True)
    nbTok = len(inputs)
    nbLay = len(inputs[0])
    for tok in range(nbTok):
        for lay in range(nbLay):
            ten = inputs[tok][lay][0]
            name = f"{dir}/inp.tok.{tok}.lay.{lay}"
            if fmt=='np':
                numpy.save(name,ten.detach().cpu().numpy())
            else:
                numpy.savetxt(name+"."+fmt,ten.detach().cpu().numpy(),fmt="%.9g")
            ten = outputs[tok][lay][0]
            name =  f"{dir}/out.tok.{tok}.lay.{lay}"
            if fmt=='np':
                numpy.save(name,ten.detach().cpu().numpy())
            else:
                numpy.savetxt(name+"."+fmt,ten.detach().cpu().numpy(),fmt="%.9g")
    return
# FIN saveTensorInFile()
    
def tenseur(IO,token,layer,row):
    return IO[token][layer][0][row,:]
# FIN tenseurInFile()
    
if __name__ == "__main__":
    modelsList = ["gpt2","EleutherAI/pythia-160m-deduped","HuggingFaceTB/SmolLM-135M", 
                  "HuggingFaceTB/SmolLM-135M-Instruct","HuggingFaceTB/SmolLM2-360M", 
                  "Qwen/Qwen2.5-0.5B-Instruct","Qwen/Qwen2.5-Coder-1.5B-Instruct",
                  "mistralai/Mistral-7B-Instruct-v0.2"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--model",default="")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--responseOnly", action="store_true")
    ap.add_argument("--prompt",default=None)
    args = ap.parse_args()
    if args.model == "":
        repos = listModelInCache()
        if False:  # pour ne pas retaper chaque fois le model
            print("some nicknames:")
            for k,repo in enumerate(repos):
                print(f"{k:<3} -> {repo.repo_id:<60} : {repo.size_on_disk_str}")
            ans = input("Enter the number of the model ")
            try:
                k = int(ans)
                ok = True
            except:
                ok = False
            if k<0 or k>=len(repos) or not ok:
                exit(2)
        else:
            k=2
        args.model = repos[k].repo_id
    if args.responseOnly:
        tok, model = charger(args.model, args.device, args.dtype)
        answer = repondre(tok, model, prompt=args.prompt, max_new_tokens=100)
        print(f"{answer=}")
        sys.exit(3)
    model= charger(args.model, args.device, args.dtype)
    inputs,outputs = etudier(*model)
    # saveTensorInFile(inputs,outputs)
    #saveTensorInFile(inputs,outputs,fmt='txt')
    inputsSqeeze =  [[t.squeeze(0) for t in ss_liste] for ss_liste in inputs]
    outputsSqeeze = [[t.squeeze(0) for t in ss_liste] for ss_liste in outputs]
