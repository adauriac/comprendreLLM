#!/usr/bin/env python3

import torch
import numpy as np
import sys,argparse
from transformers import AutoModelForCausalLM
from pathlib import Path

def load_model(path):
    print(f"Chargement de {path}")
    model = AutoModelForCausalLM.from_pretrained(
        path,
        dtype=torch.float32,
        device_map="cpu",
        local_files_only=True
    )
    return model.state_dict()

def splitTensorName(name):
    return '.'.join(s for s in name.split('.') if not s.isdigit()),'.'.join(s for s in name.split('.') if s.isdigit())

def prepareOutput(tor,tun):
    """
    return a list of string describing the two tensors
    """
    ans = ["# {tensorName=}"]
    if len(tor.shape)==1:
        return [
            f"{i} {tor[i].item():.6f} {tun[i].item():.6f}\n"
             for i in range(tor.shape[0])
         ]
    if len(tor.shape)==2:
        return[
             f"{i} {j} {tor[i,j].item():.6f} {tun[i,j].item():.6f}\n"
             for i in range(tor.shape[0])
             for j in range(tor.shape[1])
         ] 
    return []

def computeStat(original,finetuned):
    diffs = []
    sames = []
    for name in sorted(original.keys()):
        w0 = original[name].float()
        w1 = finetuned[name].float()
        if  torch.equal(w1,w0):
            sames.append(name)
            continue
        if w0.shape != w1.shape:
            print(f"{name} has not the same shape in both models")
            continue
        diff = w1 - w0
        norm0 = torch.linalg.vector_norm(w0).item()
        norm_diff = torch.linalg.vector_norm(diff).item()
        relative = (norm_diff / norm0 if norm0 > 0 else float("nan")) # norm0==0 shoud not occurs since w0!=w1
        diffs.append({
            "tensor": name,
            "shape": str(tuple(w0.shape)),
            "n_parameters": w0.numel(),
            "norm_original": norm0,
            "norm_difference": norm_diff,
            "relative_difference": relative,
            "max_difference": diff.abs().max().item(),
            "mean_difference": diff.abs().mean().item(),
            "std_difference": diff.std().item(),
        })
    return diffs,sames

def initName(nameDiffs):
    D = dict()
    for name in nameDiffs:
        nom,cou = splitTensorName(name)
        D[nom,cou] = name
    return D

def output(diffs):
    diffsSorted = sorted(diffs,key=lambda x:x['max_difference'])
    diffsSorted.reverse()
    l = max(map(lambda x:len(x),nameDiffs))
    print(f"name                                            max diff.     relat. diff.  shape")
    for x in diffsSorted:
        print(f"{x['tensor']:<{l}} {x['max_difference']:8.3e}     {x['relative_difference']:8.3e}     {x['shape']}")
    return

# ######################################################################
#                    EN AVANT SIMONE
# ######################################################################
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--base", default="Qwen/Qwen2.5-0.5B-Instruct")
p.add_argument("--finetuned", default="./qwen-ocaml-nocode")
args = p.parse_args()

original = load_model(args.base)
finetuned = load_model(args.finetuned)
diffs,sames = computeStat(original,finetuned)
nameDiffs = list(map(lambda x:x["tensor"],diffs))
D = initName(nameDiffs)
nameDiffWithoutLayers = list(set(map(lambda x:x[0],D.keys())))
concernedLayers = list(set(map(lambda x:x[1],D.keys())))
print(f"{len(sames)} tensors are exactly the same and {len(diffs)} are different")
print(f"The Different tensors concern the layers {concernedLayers} and are \n\t{'\n\t'.join(nameDiffWithoutLayers)}")

if input("Would you like to know more ? (y/[n]) ") != 'y':
    sys.exit(2)
output(diffs)

if input("Would you like to know more ? (y/[n]) ") != 'y':
   sys.exit(3)
print(f"You can now visualize or save tensors")
while True:
    print(f"{concernedLayers=}")
    for i,name in enumerate(nameDiffWithoutLayers):
        tensorName = D[name,concernedLayers[0]]
        print(f"{i:<4} {name} {tuple(original[tensorName].shape)}")
    ans = input("enter index_of_the_name layer {save|show} [nth first] (empty->stop) ")
    if ans=='':
        break
    try:
        ind,layer,x = ans.split()[:3]
    except:
        continue
    if x not in ['show','save']:
        continue
    save = x=='save'
    nth = ans.split()[3] if len(ans.split())==4 else -1        
    if layer not in concernedLayers:
        continue
    if int(ind)<0 or int(ind) >= len(nameDiffWithoutLayers):
        continue
    name = nameDiffWithoutLayers[int(ind)]
    tensorName = D[(name,layer)]
    tor = original[tensorName]
    tun = finetuned[tensorName]
    print(f"{tensorName=} shape={tor.shape}")
    ans = prepareOutput(tor,tun)
    ans.insert(0,f"# {tensorName} i [j] original fine-tuned\n")
    if save:
        f = open(f"diff_{tensorName}.txt","w")
    else:
        f = sys.stdout
    f.writelines(ans)
    if f!=sys.stdout:
        input(f"{f.name} closed. Hit return")
        f.close()
        
