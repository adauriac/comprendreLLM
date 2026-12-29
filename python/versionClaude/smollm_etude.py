#!/usr/bin/env python3
"""Étude de HuggingFaceTB/SmolLM-135M-Instruct : generate() contre myGenerate()."""

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

NOM = "HuggingFaceTB/SmolLM-135M-Instruct"
PROMPT = "Quelle est la capitale du Venezuela"
MAX_NEW_TOKENS = 30

# ---------------------------------------------------------------- chargement
def charger(device="cpu"):
    tok = AutoTokenizer.from_pretrained(NOM)
    model = AutoModelForCausalLM.from_pretrained(NOM, attn_implementation="eager")
    model = model.to(device=device, dtype=torch.float32).eval()
    return tok, model
# FIN charger

def tokeniser(tok, prompt, device):
    """Texte -> identifiants (avec le gabarit de conversation du modèle Instruct)."""
    texte = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    return tok(texte, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
# FIN tokeniser

def ids_de_fin(model):
    eos = model.generation_config.eos_token_id
    if eos is None:
        return set()
    return set(eos) if isinstance(eos, (list, tuple)) else {eos}
# FIN ids_de_fin

def generer_avec_hooks(model, input_ids, max_new_tokens):
    """Renvoie la séquence et, pour chaque token t et chaque couche i,
    inputs[t][i] et outputs[t][i]."""
    couches = model.model.layers
    inputs, outputs = [], []
    def pre_hook(i):
        def hook(module, args, kwargs):
            if i == 0:  # début d'un nouveau token
                inputs.append([])
                outputs.append([])
            x = args[0] if args else kwargs["hidden_states"]
            inputs[-1].append(x.detach().clone())
        return hook
    def post_hook(module, args, sortie):
        # selon la version de transformers : un tenseur ou un tuple
        y = sortie[0] if isinstance(sortie, tuple) else sortie
        outputs[-1].append(y.detach().clone())
    handles = []
    for i, couche in enumerate(couches):
        handles.append(couche.register_forward_pre_hook(pre_hook(i), with_kwargs=True))
        handles.append(couche.register_forward_hook(post_hook))
    try:
        sequence = model.generate(
            input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=max_new_tokens,
            use_cache=False,
            do_sample=False,          # glouton : déterministe
            num_beams=1,
            repetition_penalty=1.0,
            pad_token_id=model.generation_config.eos_token_id
            if isinstance(model.generation_config.eos_token_id, int) else 0,
        )
    finally:
        for h in handles:
            h.remove()
    return sequence, inputs, outputs
# FIN def generer_avec_hooks(model, input_ids, max_new_tokens):

# ------------------------------- calcul autonome (aucun module transformers)
def rms_norm(x, poids, eps):
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    return poids * (x * torch.rsqrt(variance + eps))
# FIN rms_norm()

def rope(seq_len, head_dim, theta, device):
    """cos et sin des rotations (encodage de position RoPE)."""
    exposants = torch.arange(0, head_dim, 2, device=device).float() / head_dim
    inv_freq = 1.0 / (theta ** exposants)
    positions = torch.arange(seq_len, device=device).float()
    angles = torch.outer(positions, inv_freq)
    angles = torch.cat((angles, angles), dim=-1)
    return angles.cos(), angles.sin()
# FIN rope()

def tourner(x, cos, sin):
    moitie = x.shape[-1] // 2
    x_tourne = torch.cat((-x[..., moitie:], x[..., :moitie]), dim=-1)
    return x * cos + x_tourne * sin
# FIN tourner()

def calcul_couche(x, i, poids, config,t):
    """outputs[i] en fonction de inputs[i]. x : (batch, séquence, hidden)."""
    def lin(v, nom):
        return F.linear(v, poids[p + nom + ".weight"], poids.get(p + nom + ".bias"))
    def saveTensor(x,i,t,com=""):
        """ save the tensor x in a named file"""
        import time
        name = f"tensor.layer.{i}_token.{t}.{time.ctime().replace(' ','_')}.{com}"

        X = x[0].clone() if len(x.shape)==3 else x
        out = ""
        for i,Y in enumerate(X):
            for j,x in enumerate(Y):
                out += f"{i} {j} {float(x)}\n"
        with open(name,"w") as f:
            f.write(out)
    p = f"model.layers.{i}."
    B, T, _ = x.shape
    n_tetes = config.num_attention_heads
    n_kv = config.num_key_value_heads
    d = getattr(config, "head_dim", None) or config.hidden_size // n_tetes
    rp = getattr(config, "rope_parameters", None)
    theta = rp["rope_theta"] if rp else config.rope_theta

    # 1) auto-attention causale
    if t==1 and i==0:
        saveTensor(x,i,t,"avantatt")
    h = rms_norm(x, poids[p + "input_layernorm.weight"], config.rms_norm_eps)
    q = lin(h, "self_attn.q_proj").view(B, T, n_tetes, d).transpose(1, 2)
    k = lin(h, "self_attn.k_proj").view(B, T, n_kv, d).transpose(1, 2)
    v = lin(h, "self_attn.v_proj").view(B, T, n_kv, d).transpose(1, 2)
    cos, sin = rope(T, d, theta, x.device)
    q, k = tourner(q, cos, sin), tourner(k, cos, sin)
    # plusieurs têtes Q partagent une même tête K/V
    k = k.repeat_interleave(n_tetes // n_kv, dim=1)
    v = v.repeat_interleave(n_tetes // n_kv, dim=1)
    scores = q @ k.transpose(-2, -1) / d ** 0.5
    futur = torch.ones(T, T, dtype=torch.bool, device=x.device).triu(1)
    scores = scores.masked_fill(futur, torch.finfo(scores.dtype).min)
    attention = scores.softmax(dim=-1) @ v
    attention = attention.transpose(1, 2).reshape(B, T, n_tetes * d)
    x = x + lin(attention, "self_attn.o_proj")
    # 2) MLP
    if t==1 and i==0:
        saveTensor(x,i,t,"avantMLP")
    h = rms_norm(x, poids[p + "post_attention_layernorm.weight"], config.rms_norm_eps)
    mlp = F.silu(lin(h, "mlp.gate_proj")) * lin(h, "mlp.up_proj")
    x = x + lin(mlp, "mlp.down_proj")
    if t==1 and i==0:
        saveTensor(x,i,t,"avantReturn")
    return x
# FIN calcul_couche()

def entree_premiere_couche(input_ids, poids):
    """identifiants -> inputs[0] : simple lecture dans la table de plongement."""
    return poids["model.embed_tokens.weight"][input_ids]
# FIN entree_premiere_couche()

def token_suivant(sortie_derniere_couche, poids, config):
    """outputs[-1] -> identifiant du token suivant."""
    h = rms_norm(sortie_derniere_couche[:, -1, :], poids["model.norm.weight"],
                 config.rms_norm_eps)
    # SmolLM partage les poids entre le plongement et la tête de sortie
    W = poids.get("lm_head.weight")
    if W is None:
        W = poids["model.embed_tokens.weight"]
    logits = F.linear(h, W)
    return logits.argmax(dim=-1, keepdim=True)
# FIN token_suivant()

@torch.no_grad()
def myGenerate(model, input_ids, max_new_tokens):
    """Même résultat que generate() glouton. Le modèle ne sert qu'à fournir
    ses poids et sa configuration."""
    poids, config = model.state_dict(), model.config
    fin = ids_de_fin(model)
    sequence = input_ids.clone()
    for t in range(max_new_tokens):
        x = entree_premiere_couche(sequence, poids)
        for i in range(config.num_hidden_layers):
            x = calcul_couche(x, i, poids, config,t)
        nouveau = token_suivant(x, poids, config)
        sequence = torch.cat((sequence, nouveau), dim=1)
        if nouveau.item() in fin:
            break
    return sequence
# FIN myGenerate()
# ############################################################################################

# ------------------------------------------------------------- vérifications
@torch.no_grad()
def etudier(tok, model, prompt=PROMPT, max_new_tokens=MAX_NEW_TOKENS):
    device = next(model.parameters()).device
    poids, config = model.state_dict(), model.config
    input_ids = tokeniser(tok, prompt, device)

    sequence, inputs, outputs = generer_avec_hooks(model, input_ids, max_new_tokens)
    n_prompt = input_ids.shape[1]
    n_tokens = sequence.shape[1] - n_prompt
    n_couches = config.num_hidden_layers
    print(f"{n_tokens} tokens générés, {n_couches} couches")
    assert len(inputs) == n_tokens
    assert all(len(a) == len(b) == n_couches for a, b in zip(inputs, outputs))

    # 1) inputs[i] == outputs[i-1], égalité exacte
    ok = all(torch.equal(inputs[t][i], outputs[t][i - 1])
             for t in range(n_tokens) for i in range(1, n_couches))
    print("inputs[i] == outputs[i-1] :", ok)

    ecart_entree = ecart_couche = 0.0
    tokens_ok = True
    for t in range(n_tokens):
        contexte = sequence[:, : n_prompt + t]
        # 2) entrée de la première couche
        x0 = entree_premiere_couche(contexte, poids)
        ecart_entree = max(ecart_entree, (x0 - inputs[t][0]).abs().max().item())
        # 3) chaque couche, isolément
        for i in range(n_couches):
            y = calcul_couche(inputs[t][i], i, poids, config,t)
            # écart relatif : l'amplitude des activations varie selon la couche
            ecart = (y - outputs[t][i]).abs().max() / outputs[t][i].abs().max()
            ecart_couche = max(ecart_couche, ecart.item())
        # 4) token à partir de la dernière couche
        tokens_ok &= token_suivant(outputs[t][-1], poids, config).item() \
            == sequence[0, n_prompt + t].item()

    print(f"écart max sur l'entrée de la couche 0 : {ecart_entree:.2e}")
    print(f"écart relatif max sur une couche      : {ecart_couche:.2e}")
    print("tokens retrouvés depuis la dernière couche :", tokens_ok)

    # 5) generate() contre myGenerate()
    mienne = myGenerate(model, input_ids, max_new_tokens)
    print("myGenerate == generate :", torch.equal(mienne, sequence))
    print("generate   :", repr(tok.decode(sequence[0, n_prompt:])))
    print("myGenerate :", repr(tok.decode(mienne[0, n_prompt:])))
    return sequence, inputs, outputs
# FIN etudier()
# #######################################################################

if __name__ == "__main__":
    repos = showModel()
    for k,repo in enumerate(repos):
        print(f"{k:<3} {repo.repo_id:<60} : {repo.size_on_disk_str}")
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{device=}")
    tok, model = charger(device)
    etudier(tok, model)
