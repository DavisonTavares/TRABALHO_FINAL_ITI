# -*- coding: utf-8 -*-
import argparse
import csv
import json
import os
import random
import re
from collections import defaultdict
from typing import List, Tuple, Dict
from ppm_compressor import PPMModel, PPMCompressor

# ---------- utils ----------

def normalize(text: str, lower: bool = True, squeeze_ws: bool = True) -> str:
    if lower:
        text = text.lower()
    if squeeze_ws:
        text = re.sub(r"\s+", " ", text).strip()
    return text

def load_pos_neg_lists(
    csv_path: str,
    text_col: str = "text_pt",
    sent_col: str = "sentiment",
    pos_label: str = "pos",
    neg_label: str = "neg",
    lower: bool = True,
    squeeze_ws: bool = True,
) -> Tuple[List[str], List[str]]:
    pos, neg = [], []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            t = (row.get(text_col) or "").strip()
            s = (row.get(sent_col) or "").strip()
            if not t:
                continue
            t = normalize(t, lower=lower, squeeze_ws=squeeze_ws)
            if s == pos_label:
                pos.append(t)
            elif s == neg_label:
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

def train_concatenated(texts: List[str], k: int) -> PPMModel:
    model = PPMModel(k)
    data = " ".join(texts).encode("utf-8", errors="replace")
    context = b""
    for s in data:
        model.update(context, s)
        if k > 0:
            context = (context + bytes([s]))[-k:]
    return model

def model_to_dict(model: PPMModel) -> Dict[str, Dict[str, int]]:
    out = {}
    for ctx, freq in model.contexts.items():
        ctx_str = ctx.decode("latin1")
        out[ctx_str] = {str(sym): int(cnt) for sym, cnt in dict(freq).items()}
    return out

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
    compressed, stats = comp.compress(data, adapt=adapt)  # adapt controla atualização
    return len(compressed), stats

# ---------- validação com adaptação condicional ----------

def validate_with_conditional_adaptation(
    model_pos: PPMModel,
    model_neg: PPMModel,
    val_pos: List[str],
    val_neg: List[str],
    k: int,
) -> Tuple[float, int, int]:
    """
    Validação:
      - classifica cada review (adapt=False nos dois modelos)
      - SE acertar, adapta o modelo correto (compress(..., adapt=True))
      - retorna acurácia e totais (num acertos, num exemplos)
    """
    total = 0
    correct = 0

    # Positivas com label POS
    for txt in val_pos:
        lp, _ = compress_len(model_pos, txt, k, adapt=False)
        ln, _ = compress_len(model_neg, txt, k, adapt=False)
        pred = "pos" if lp < ln else "neg"
        total += 1
        if pred == "pos":
            correct += 1
            # adapta SOMENTE se acertou
            compress_len(model_pos, txt, k, adapt=True)

    # Negativas com label NEG
    for txt in val_neg:
        lp, _ = compress_len(model_pos, txt, k, adapt=False)
        ln, _ = compress_len(model_neg, txt, k, adapt=False)
        pred = "pos" if lp < ln else "neg"
        total += 1
        if pred == "neg":
            correct += 1
            # adapta SOMENTE se acertou
            compress_len(model_neg, txt, k, adapt=True)

    acc = correct / total if total else 0.0
    return acc, correct, total

# ---------- main ----------

def main():
    ap = argparse.ArgumentParser(description="Treino+Validação PPM com split 60/20/20 e K=1..10")
    ap.add_argument("--csv", default="imdb-reviews-pt-br.csv", help="Caminho do CSV")
    ap.add_argument("--outdir", default="ppm_models", help="Pasta de saída para modelos e relatório")
    ap.add_argument("--seed", type=int, default=42, help="Seed do split estratificado")
    ap.add_argument("--kmin", type=int, default=1, help="K mínimo")
    ap.add_argument("--kmax", type=int, default=10, help="K máximo")
    ap.add_argument("--lower", action="store_true", help="Normalizar para minúsculas")
    ap.add_argument("--squeeze-ws", action="store_true", help="Colapsar espaços")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # 1) Carrega listas
    pos_all, neg_all = load_pos_neg_lists(
        args.csv,
        text_col="text_pt",
        sent_col="sentiment",
        pos_label="pos",
        neg_label="neg",
        lower=args.lower,
        squeeze_ws=args.squeeze_ws,
    )
    print(f"[OK] Lidos {len(pos_all)} POS e {len(neg_all)} NEG.")

    # 2) Split estratificado 60/20/20 por classe
    pos_train, pos_val, pos_test = stratified_split(pos_all, seed=args.seed, train_frac=0.6, val_frac=0.2)
    neg_train, neg_val, neg_test = stratified_split(neg_all, seed=args.seed, train_frac=0.6, val_frac=0.2)

    print(f"[Split] POS: train={len(pos_train)} val={len(pos_val)} test={len(pos_test)}")
    print(f"[Split] NEG: train={len(neg_train)} val={len(neg_val)} test={len(neg_test)}")

    # 3) Loop K=1..10: treina e valida
    results = []
    best = {"k": None, "val_acc": -1.0}

    for k in range(args.kmin, args.kmax + 1):
        print(f"\n=== K={k} ===")
        # treina nos 60%
        model_pos = train_concatenated(pos_train, k)
        model_neg = train_concatenated(neg_train, k)

        # valida nos 20% (com adaptação condicional após acertos)
        acc, correct, total = validate_with_conditional_adaptation(
            model_pos, model_neg, pos_val, neg_val, k
        )
        print(f"[Val] acc={acc:.4f} ({correct}/{total})")

        results.append({"k": k, "val_acc": acc, "correct": correct, "total": total})

        # escolhe melhor (maior acc; em empate, menor K)
        if acc > best["val_acc"] or (acc == best["val_acc"] and (best["k"] is None or k < best["k"])):
            best = {"k": k, "val_acc": acc}
            # também guardamos snapshot dos modelos adaptados pela validação
            best_models = (model_pos, model_neg)

    # 4) Salva melhores modelos e relatório
    best_k = best["k"]
    print(f"\n[BEST] K={best_k} com val_acc={best['val_acc']:.4f}")

    pos_dict = model_to_dict(best_models[0])
    neg_dict = model_to_dict(best_models[1])

    pos_json = os.path.join(args.outdir, f"ppm_pos_k{best_k}.json")
    neg_json = os.path.join(args.outdir, f"ppm_neg_k{best_k}.json")
    with open(pos_json, "w", encoding="utf-8") as f:
        json.dump({"k": best_k, "model": pos_dict}, f)
    with open(neg_json, "w", encoding="utf-8") as f:
        json.dump({"k": best_k, "model": neg_dict}, f)

    report = {
        "seed": args.seed,
        "kmin": args.kmin,
        "kmax": args.kmax,
        "lower": args.lower,
        "squeeze_ws": args.squeeze_ws,
        "results": results,
        "best_k": best_k,
        "best_val_acc": best["val_acc"],
        "splits": {
            "pos": {"train": len(pos_train), "val": len(pos_val), "test": len(pos_test)},
            "neg": {"train": len(neg_train), "val": len(neg_val), "test": len(neg_test)},
        },
    }
    with open(os.path.join(args.outdir, "val_results.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # 5) (Opcional) salva também os índices/reviews de teste pra reuso no classify
    with open(os.path.join(args.outdir, "test_pos.jsonl"), "w", encoding="utf-8") as f:
        for t in pos_test:
            f.write(json.dumps({"text": t, "label": "pos"}, ensure_ascii=False) + "\n")
    with open(os.path.join(args.outdir, "test_neg.jsonl"), "w", encoding="utf-8") as f:
        for t in neg_test:
            f.write(json.dumps({"text": t, "label": "neg"}, ensure_ascii=False) + "\n")

    print(f"\n[OK] Modelos salvos:\n  {pos_json}\n  {neg_json}")
    print(f"[OK] Relatório: {os.path.join(args.outdir, 'val_results.json')}")
    print(f"[OK] Test sets: test_pos.jsonl, test_neg.jsonl")

if __name__ == "__main__":
    main()
