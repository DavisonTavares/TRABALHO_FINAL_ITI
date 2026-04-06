# -*- coding: utf-8 -*-
import argparse
import csv
import json
import os
import random
import re
from collections import defaultdict
from typing import List, Tuple
from ppm_compressor import PPMModel, PPMCompressor

def normalize(text: str, lower: bool = True, squeeze_ws: bool = True) -> str:
    if lower:
        text = text.lower()
    if squeeze_ws:
        text = re.sub(r"\s+", " ", text).strip()
    return text

def load_pos_neg_lists(csv_path: str, lower=True, squeeze_ws=True) -> Tuple[List[str], List[str]]:
    pos, neg = [], []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            t = (row.get("text_pt") or "").strip()
            s = (row.get("sentiment") or "").strip()
            if not t:
                continue
            t = normalize(t, lower=lower, squeeze_ws=squeeze_ws)
            if s == "pos":
                pos.append(t)
            elif s == "neg":
                neg.append(t)
    return pos, neg

def stratified_split(items: List[str], seed: int, train_frac=0.6, val_frac=0.2):
    rnd = random.Random(seed)
    idxs = list(range(len(items)))
    rnd.shuffle(idxs)
    n = len(items)
    n_train = int(n * train_frac)
    n_val   = int(n * val_frac)
    train_idx = idxs[:n_train]
    val_idx   = idxs[n_train:n_train+n_val]
    test_idx  = idxs[n_train+n_val:]
    take = lambda arr, idxs: [arr[i] for i in idxs]
    return take(items, train_idx), take(items, val_idx), take(items, test_idx)

def dict_to_model(model_dict: dict, k_max: int) -> PPMModel:
    model = PPMModel(k_max)
    model.contexts.clear()
    for ctx_str, freq_dict in model_dict.items():
        ctx = ctx_str.encode("latin1")
        dd = defaultdict(int)
        for sym_str, count in freq_dict.items():
            dd[int(sym_str)] = int(count)
        model.contexts[ctx] = dd
    return model

def compress_len(model: PPMModel, text: str, k: int, adapt: bool = False):
    comp = PPMCompressor(k)
    comp.model = model
    data = text.encode("utf-8", errors="replace")
    compressed, stats = comp.compress(data, adapt=adapt)
    return len(compressed)

def main():
    ap = argparse.ArgumentParser(description="Avaliação no conjunto de teste (20%) usando o melhor K salvo.")
    ap.add_argument("--csv", default="imdb-reviews-pt-br.csv", help="Caminho do CSV")
    ap.add_argument("--models", default="ppm_models", help="Pasta onde estão os modelos e val_results.json")
    ap.add_argument("--seed", type=int, default=42, help="Seed do split (tem que bater com o treino)")
    ap.add_argument("--lower", action="store_true", help="Normalizar para minúsculas")
    ap.add_argument("--squeeze-ws", action="store_true", help="Colapsar espaços")
    ap.add_argument("--k", type=int, default=7, help="(Opcional) forçar K específico; senão lê do val_results.json")
    args = ap.parse_args()

    # carrega best_k do relatório, a não ser que o usuário force um K
    val_report_path = os.path.join(args.models, "val_results.json")
    if args.k is None:
        with open(val_report_path, "r", encoding="utf-8") as f:
            rep = json.load(f)
        best_k = int(rep["best_k"])
        print(f"[Info] Lendo best_k={best_k} de {val_report_path}")
    else:
        best_k = int(args.k)
        print(f"[Info] Usando K fornecido via --k = {best_k}")

    # carrega modelos POS/NEG do best_k
    pos_path = os.path.join(args.models, f"ppm_pos_k{best_k}.json")
    neg_path = os.path.join(args.models, f"ppm_neg_k{best_k}.json")
    if not (os.path.exists(pos_path) and os.path.exists(neg_path)):
        raise FileNotFoundError("Modelos não encontrados para o K escolhido.")

    with open(pos_path, "r", encoding="utf-8") as f:
        pos_saved = json.load(f)
    with open(neg_path, "r", encoding="utf-8") as f:
        neg_saved = json.load(f)

    model_pos = dict_to_model(pos_saved["model"], best_k)
    model_neg = dict_to_model(neg_saved["model"], best_k)

    # refaz split para obter o conjunto de teste
    pos_all, neg_all = load_pos_neg_lists(args.csv, lower=args.lower, squeeze_ws=args.squeeze_ws)
    _, _, pos_test = stratified_split(pos_all, seed=args.seed, train_frac=0.6, val_frac=0.2)
    _, _, neg_test = stratified_split(neg_all, seed=args.seed, train_frac=0.6, val_frac=0.2)

    total = len(pos_test) + len(neg_test)
    correct = 0
    tp = tn = fp = fn = 0

    # avalia POS
    for txt in pos_test:
        lp = compress_len(model_pos, txt, best_k, adapt=False)
        ln = compress_len(model_neg, txt, best_k, adapt=False)
        pred = "pos" if lp < ln else "neg"
        if pred == "pos":
            correct += 1; tp += 1
        else:
            fn += 1

    # avalia NEG
    for txt in neg_test:
        lp = compress_len(model_pos, txt, best_k, adapt=False)
        ln = compress_len(model_neg, txt, best_k, adapt=False)
        pred = "pos" if lp < ln else "neg"
        if pred == "neg":
            correct += 1; tn += 1
        else:
            fp += 1

    acc = correct / total if total else 0.0
    print(f"\n[TEST] K={best_k}  acc={acc:.4f}  ({correct}/{total})")
    print(f"      TP={tp}  TN={tn}  FP={fp}  FN={fn}")

if __name__ == "__main__":
    main()
