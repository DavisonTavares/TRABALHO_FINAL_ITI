import argparse
import json
import os
from collections import defaultdict
from ppm_compressor import PPMModel, PPMCompressor


def dict_to_model(model_dict: dict, k_max: int) -> PPMModel:
    """
    Reconstrói um PPMModel (apenas contagens) a partir do dicionário salvo em JSON.
    """
    model = PPMModel(k_max)
    # zera qualquer estado inicial
    if hasattr(model, "contexts"):
        model.contexts.clear()

    # contexts: { bytes_ctx -> defaultdict(int){sym:int->count} }
    for ctx_str, freq_dict in model_dict.items():
        ctx = ctx_str.encode("latin1")
        dd = defaultdict(int)
        for sym_str, count in freq_dict.items():
            dd[int(sym_str)] = int(count)
        model.contexts[ctx] = dd

    # se seu PPMModel usa structures auxiliares (totais/escapes), preencha aqui caso precise
    return model


def compress_once(model: PPMModel, text: str, k_max: int, adapt: bool = False):
    """
    Faz 1 compressão com o modelo fornecido.
    IMPORTANTÍSSIMO: adapt=False -> NÃO atualiza o modelo (modo estático).
    """
    comp = PPMCompressor(k_max)
    comp.model = model
    data = text.encode("utf-8", errors="replace")
    compressed, stats = comp.compress(data, adapt=adapt)  # <— estático por padrão!
    return len(compressed), stats


def main():
    ap = argparse.ArgumentParser(description="Classificação por PPM estático (teste em duplicata).")
    ap.add_argument("--k", type=int, default=7, help="Ordem máxima K (precisa bater com o modelo salvo).")
    ap.add_argument("--models", type=str, default="ppm_models", help="Pasta com ppm_pos_k{K}.json e ppm_neg_k{K}.json")
    ap.add_argument("--text", type=str, required=True, help="Texto a classificar/testar.")
    args = ap.parse_args()

    paths = {
        "POS": os.path.join(args.models, f"ppm_pos_k{args.k}.json"),
        "NEG": os.path.join(args.models, f"ppm_neg_k{args.k}.json"),
    }

    models = {}
    for label, path in paths.items():
        if not os.path.exists(path):
            raise FileNotFoundError(f"Modelo não encontrado: {path}")
        with open(path, "r", encoding="utf-8") as f:
            saved = json.load(f)
        # (opcional) checar se k bate
        if "k" in saved and saved["k"] != args.k:
            print(f"[Aviso] K do arquivo ({saved['k']}) ≠ K solicitado ({args.k}). Prosseguindo assim mesmo.")
        models[label] = dict_to_model(saved["model"], args.k)

    print(f"\nTexto de teste: {args.text!r}")
    print(f"K = {args.k}\n")

    results = {}
    for label in ["POS", "NEG"]:
        model = models[label]  # MESMO objeto de modelo nas duas rodadas
        # 1ª compressão (modelo estático)
        size1, stats1 = compress_once(model, args.text, args.k, adapt=True)
        # 2ª compressão (sem recarregar o modelo; se estiver estático, deve repetir)
        size2, stats2 = compress_once(model, args.text, args.k, adapt=True)

        results[label] = ((size1, stats1), (size2, stats2))

        r1 = stats1.get("compression_ratio", float("nan"))
        r2 = stats2.get("compression_ratio", float("nan"))
        delta = size2 - size1

        print(f"=== {label} ===")
        print(f"  1ª vez: {size1} bytes (ratio={r1:.4f})")
        print(f"  2ª vez: {size2} bytes (ratio={r2:.4f})")
        print(f"  Δ bytes (2ª - 1ª): {delta}\n")

    # Predição como antes (usando a 1ª vez de cada um)
    best_label = min(("POS", "NEG"), key=lambda L: results[L][0][0])
    print(f"➡️  Predição (menor tamanho na 1ª compressão): {best_label}")


if __name__ == "__main__":
    main()
