import argparse
import csv
import json
import os
import re
from typing import Tuple
from ppm_compressor import PPMModel  # usa seu PPM com exclusão de símbolos (Method C)

def normalize(text: str, lower: bool = True, squeeze_ws: bool = True) -> str:
    if lower:
        text = text.lower()
    if squeeze_ws:
        text = re.sub(r"\s+", " ", text).strip()
    return text

def load_pos_neg_from_csv(
    csv_path: str,
    text_col: str = "text_pt",
    sent_col: str = "sentiment",
    pos_label: str = "pos",
    neg_label: str = "neg",
    lower: bool = True,
    squeeze_ws: bool = True
) -> Tuple[str, str, int, int]:
    pos_list, neg_list = [], []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            t = row.get(text_col, "")
            s = (row.get(sent_col, "") or "").strip()
            if not t:
                continue
            t = normalize(t, lower=lower, squeeze_ws=squeeze_ws)
            if s == pos_label:
                pos_list.append(t)
            elif s == neg_label:
                neg_list.append(t)
            # ignora quaisquer outros rótulos
    # concatenar em UM textão por classe
    pos_text = "\n".join(pos_list)
    neg_text = "\n".join(neg_list)
    return pos_text, neg_text, len(pos_list), len(neg_list)

def train_to_dict(text: str, k_max: int) -> dict:
    """
    Treina um PPMModel só atualizando contextos (sem codificar),
    depois extrai as contagens para um dicionário serializável.
    """
    model = PPMModel(k_max)
    data = text.encode("utf-8", errors="replace")
    context = b""
    for s in data:
        model.update(context, s)
        context = (context + bytes([s]))[-k_max:]

    model_dict = {}
    # contexts: Dict[bytes, Dict[int,int] ou defaultdict]
    for ctx, freq in model.contexts.items():
        ctx_str = ctx.decode("latin1")
        # chaves do símbolo como string para serializar
        model_dict[ctx_str] = {str(sym): int(cnt) for sym, cnt in dict(freq).items()}
    return model_dict

def main():
    ap = argparse.ArgumentParser(description="Treina 2 modelos PPM (pos/neg) a partir de um CSV PT-BR.")
    ap.add_argument("--csv", default="imdb-reviews-pt-br.csv", help="Caminho do imdb-reviews-pt-br.csv (padrão: ./imdb-reviews-pt-br.csv)")
    ap.add_argument("--k", type=int, default=7, help="Ordem máxima do PPM (K)")
    ap.add_argument("--outdir", default="ppm_models", help="Diretório de saída para modelos e .txt")
    ap.add_argument("--text-col", default="text_pt", help="Nome da coluna de texto em PT")
    ap.add_argument("--sent-col", default="sentiment", help="Nome da coluna de sentimento")
    ap.add_argument("--pos-label", default="pos", help="Rótulo usado para positivo (padrão: 'pos')")
    ap.add_argument("--neg-label", default="neg", help="Rótulo usado para negativo (padrão: 'neg')")
    ap.add_argument("--no-lower", action="store_true", help="Não converter texto para minúsculas")
    ap.add_argument("--keep-ws", action="store_true", help="Não compactar espaços em branco")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    pos_text, neg_text, npos, nneg = load_pos_neg_from_csv(
        args.csv,
        text_col=args.text_col,
        sent_col=args.sent_col,
        pos_label=args.pos_label,
        neg_label=args.neg_label,
        lower=not args.no_lower,
        squeeze_ws=not args.keep_ws
    )

    # salvar os textões para inspeção
    pos_txt_path = os.path.join(args.outdir, "reviews_pos.txt")
    neg_txt_path = os.path.join(args.outdir, "reviews_neg.txt")
    with open(pos_txt_path, "w", encoding="utf-8") as f:
        f.write(pos_text)
    with open(neg_txt_path, "w", encoding="utf-8") as f:
        f.write(neg_text)

    print(f"[OK] Lidos {npos} POS e {nneg} NEG do CSV.")
    print(f"    Salvos: {pos_txt_path}  |  {neg_txt_path}")

    # treinar e salvar modelos em JSON
    pos_model_dict = train_to_dict(pos_text, args.k)
    neg_model_dict = train_to_dict(neg_text, args.k)

    pos_json = os.path.join(args.outdir, f"ppm_pos_k{args.k}.json")
    neg_json = os.path.join(args.outdir, f"ppm_neg_k{args.k}.json")

    with open(pos_json, "w", encoding="utf-8") as f:
        json.dump({"k": args.k, "model": pos_model_dict}, f)
    with open(neg_json, "w", encoding="utf-8") as f:
        json.dump({"k": args.k, "model": neg_model_dict}, f)

    print(f"\n[OK] Modelos salvos:")
    print(f"    {pos_json}")
    print(f"    {neg_json}")

if __name__ == "__main__":
    main()
