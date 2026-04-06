"""
PPM-C (Prediction by Partial Matching - Compression) Implementation
Compressor-descompressor para símbolos de bytes (0-255)
"""

import math
import time
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Optional
import pickle


class ArithmeticCoder:
    """Range coder com 32 bits de precisão, cumulativas inteiras."""
    def __init__(self):
        self.precision = 32
        self.full = (1 << self.precision) - 1
        self.half = (self.full >> 1) + 1
        self.quarter = (self.half >> 1)
        self.three_quarters = self.half + self.quarter

    @staticmethod
    def _build_cumulative(freqs: dict[int,int], esc_count: int):
        # constrói lista [(sym, freq)] ordenada + cumulativas
        symbols = sorted(freqs.keys())
        total = sum(freqs.values()) + esc_count
        cum = [0]
        items = []
        for s in symbols:
            items.append((s, freqs[s]))
            cum.append(cum[-1] + freqs[s])
        if esc_count > 0:
            items.append((256, esc_count))  # ESC = 256
            cum.append(cum[-1] + esc_count)
        return items, cum, total

    def encode_symbol(self, low, high, pending, out_bits, sym, freqs, esc_count):
        items, cum, total = self._build_cumulative(freqs, esc_count)
        lookup = {s: i for i, (s, _) in enumerate(items)}
        if sym not in lookup:
            raise ValueError("Símbolo não presente para encode")
        idx = lookup[sym]
        c_low = cum[idx]
        c_high = cum[idx + 1]

        rng = high - low + 1
        high = low + (rng * c_high // total) - 1
        low  = low + (rng * c_low  // total)

        while True:
            if high < self.half:
                out_bits.append(0)
                out_bits.extend([1]*pending)
                pending = 0
            elif low >= self.half:
                out_bits.append(1)
                out_bits.extend([0]*pending)
                pending = 0
                low -= self.half
                high -= self.half
            elif low >= self.quarter and high < self.three_quarters:
                pending += 1
                low -= self.quarter
                high -= self.quarter
            else:
                break
            low = (low << 1) & self.full
            high = ((high << 1) & self.full) | 1
        return low, high, pending

    def finish(self, low, pending, out_bits):
        pending += 1
        if low < self.quarter:
            out_bits.append(0)
            out_bits.extend([1]*pending)
        else:
            out_bits.append(1)
            out_bits.extend([0]*pending)

    @staticmethod
    def bits_to_bytes(bits):
        while len(bits) % 8:
            bits.append(0)
        b = bytearray()
        for i in range(0, len(bits), 8):
            v = 0
            for j in range(8):
                v |= (bits[i+j] << (7-j))
            b.append(v)
        return bytes(b)

    # -------- Decoder --------
    def decode_symbol(self, code, low, high, in_bits_iter, freqs, esc_count):
        items, cum, total = self._build_cumulative(freqs, esc_count)
        rng = high - low + 1
        value = ((code - low + 1)*total - 1)//rng

        # busca binária na cumulativa
        lo, hi = 0, len(cum)-1
        while lo+1 < hi:
            mid = (lo+hi)//2
            if cum[mid] <= value:
                lo = mid
            else:
                hi = mid
        idx = lo
        sym = items[idx][0]

        c_low = cum[idx]
        c_high = cum[idx+1]
        high = low + (rng * c_high // total) - 1
        low  = low + (rng * c_low  // total)

        def read_bit():
            try:
                return next(in_bits_iter)
            except StopIteration:
                return 0

        while True:
            if high < self.half:
                pass
            elif low >= self.half:
                low -= self.half; high -= self.half; code -= self.half
            elif low >= self.quarter and high < self.three_quarters:
                low -= self.quarter; high -= self.quarter; code -= self.quarter
            else:
                break
            low = (low<<1) & self.full
            high = ((high<<1) & self.full) | 1
            code = ((code<<1) & self.full) | read_bit()
        return sym, code, low, high



class PPMModel:
    """Modelo PPM para predição por correspondência parcial"""
    
    def __init__(self, k_max: int):
        self.k_max = k_max
        self.contexts = defaultdict(lambda: defaultdict(int))  # contexto -> símbolo -> contagem
        self.context_totals = defaultdict(int)  # contexto -> total de símbolos
        self.escape_counts = defaultdict(int)  # contexto -> contagem de escape
        
    def update(self, context: bytes, symbol: int):
        """Atualiza o modelo com um novo símbolo no contexto dado"""
        for k in range(min(len(context) + 1, self.k_max + 1)):
            ctx = context[-k:] if k > 0 else b''
            ctx_key = ctx
            
            if symbol not in self.contexts[ctx_key]:
                # Primeiro aparecimento deste símbolo neste contexto
                self.escape_counts[ctx_key] += 1
            
            self.contexts[ctx_key][symbol] += 1
            self.context_totals[ctx_key] += 1
    
    def get_probabilities(self, context: bytes) -> Dict[int, float]:
        """Obtém probabilidades para o próximo símbolo dado o contexto"""
        probabilities = {}
        excluded_symbols = set()
        
        # Tentar contextos de k_max até 0
        for k in range(min(len(context), self.k_max), -1, -1):
            ctx = context[-k:] if k > 0 else b''
            ctx_key = ctx
            
            if ctx_key in self.contexts:
                # Calcular probabilidades para símbolos neste contexto
                total_count = self.context_totals[ctx_key]
                escape_count = self.escape_counts[ctx_key]
                
                if total_count > 0:
                    for symbol, count in self.contexts[ctx_key].items():
                        if symbol not in excluded_symbols:
                            prob = count / total_count
                            if symbol in probabilities:
                                probabilities[symbol] += prob * (1 - sum(probabilities.values()))
                            else:
                                probabilities[symbol] = prob
                    
                    # Adicionar símbolos vistos para exclusão
                    excluded_symbols.update(self.contexts[ctx_key].keys())
                    
                    # Probabilidade de escape
                    if escape_count > 0 and sum(probabilities.values()) < 1.0:
                        escape_prob = escape_count / total_count
                        remaining_prob = (1 - sum(probabilities.values())) * escape_prob
                        # Continuar para contexto menor
                        if remaining_prob > 0:
                            continue
                    else:
                        break
        
        # Se não há probabilidades, usar distribuição uniforme
        if not probabilities:
            probabilities = {i: 1.0/256 for i in range(256)}
        
        # Normalizar probabilidades
        total_prob = sum(probabilities.values())
        if total_prob > 0:
            probabilities = {k: v/total_prob for k, v in probabilities.items()}
        
        return probabilities
    
    def get_distribution_method_c(self, context: bytes, exclude: set) -> tuple[dict[int, int], int, int]:
        """
        Retorna (freqs, T, r) para método C no contexto.
        freqs: {símbolo: contagem} só dos símbolos não excluídos
        T: soma das contagens
        r: número de símbolos distintos (vira freq do ESC)
        """
        counts = self.contexts.get(context, {})
        if not counts:
            return {}, 0, 0
        freqs = {s:c for s,c in counts.items() if s not in exclude}
        T = sum(freqs.values())
        r = len(freqs)
        return freqs, T, r



class PPMCompressor:
    """Compressor PPM-C principal"""
    
    def __init__(self, k_max: int):
        self.k_max = k_max
        self.model = PPMModel(k_max)
        self.coder = ArithmeticCoder()
        
    def compress(self, data: bytes, adapt: bool = False):
        """
        Comprime os bytes usando PPM-C + codificação aritmética.
        Versão com LOG (trace) para acompanhar ordem/ctx, ESC/HIT e adaptação.
        """
        import time
        TRACE = False  # coloque False se quiser silenciar os logs

        start = time.time()
        low, high, pending = 0, self.coder.full, 0
        out_bits = []
        context = b''

        for i, s in enumerate(data):
            excl = set()
            context_len = min(self.k_max, len(context))

            if TRACE:
                ctx_show = context.decode("latin1").replace(" ", "␠")
                ch_show = chr(s) if 32 <= s < 127 else f"#{s}"
                print(f"\n[{i:02d}] símbolo={s} '{ch_show}' contexto='{ctx_show}'")

            # back-off do PPM-C: k -> ... -> 0 -> -1
            for k in range(context_len, -2, -1):
                if k == -1:
                    # ordem -1: distribuição uniforme nos símbolos ainda não excluídos
                    candidates = [b for b in range(256) if b not in excl]
                    freqs = {b: 1 for b in candidates}
                    if TRACE:
                        print(f"   => residual k=-1 (uniforme), candidatos={len(freqs)}  excl={sorted(excl)}")
                    low, high, pending = self.coder.encode_symbol(
                        low, high, pending, out_bits, s, freqs, 0
                    )
                    break

                # contexto da ordem k (b'' para k=0)
                ctx = context[-k:] if k > 0 else b""
                freqs, T, r = self.model.get_distribution_method_c(ctx, excl)

                if TRACE:
                    keys = list(freqs.keys())
                    # printa só alguns símbolos para não poluir
                    def _sym(x): 
                        return chr(x) if 32 <= x < 127 else (f"#{x}")
                    preview = ", ".join(_sym(x) for x in keys[:12])
                    if len(keys) > 12:
                        preview += ", ..."
                    ctx_print = ctx.decode("latin1").replace(" ", "␠")
                    print(f"   try k={k:<2} ctx='{ctx_print}'  T={T} r={r}  "
                          f"dist=[{preview}]  excl={sorted(excl)}")

                if T + r == 0:
                    # não há nada nesse contexto (segue para k-1)
                    continue

                if s in freqs:
                    # HIT: codifica s nessa ordem, com ESC de peso r (pro coder)
                    if TRACE:
                        print(f"       HIT em k={k} (ctx='{ctx.decode('latin1').replace(' ', '␠')}')")
                    low, high, pending = self.coder.encode_symbol(
                        low, high, pending, out_bits, s, freqs, r
                    )
                    break
                else:
                    # ESC: codifica ESC (símbolo 256) e desce a ordem; exclui símbolos vistos aqui
                    if TRACE:
                        print(f"       ESC em k={k} (ctx='{ctx.decode('latin1').replace(' ', '␠')}')")
                    low, high, pending = self.coder.encode_symbol(
                        low, high, pending, out_bits, 256, freqs, r
                    )
                    excl.update(freqs.keys())

            # Atualização adaptativa do modelo
            # Atualização do modelo (somente se adapt=True)
            if adapt:
                self.model.update(context, s)
            if TRACE:
                print(f"   (ADAPTA) update: adicionou '{ch_show}' ao contexto='{ctx_show}'")

            # desliza o contexto
            context = (context + bytes([s]))[-self.k_max:]

        # finaliza o coder e monta saída
        self.coder.finish(low, pending, out_bits)
        compressed = self.coder.bits_to_bytes(out_bits)
        stats = {
            'original_size': len(data),
            'compressed_size': len(compressed),
            'compression_ratio': len(compressed) / len(data) if data else 0,
            'compression_time': time.time() - start,
            'k_max': self.k_max
        }
        return compressed, stats


    
    def decompress(self, compressed_data: bytes, original_length: int):
        # 1) bytes -> bits e iterador
        bits = []
        for b in compressed_data:
            for i in range(8):
                bits.append((b >> (7 - i)) & 1)
        it = iter(bits)
    
        # 2) inicializa o range decoder
        low, high = 0, self.coder.full
        code = 0
        for _ in range(self.coder.precision):
            try:
                code = (code << 1) | next(it)
            except StopIteration:
                code <<= 1
    
        # 3) decodifica símbolo a símbolo com PPM-C (ESC + exclusão)
        out = bytearray()
        model = PPMModel(self.k_max)  # modelo NOVO no decoder!
        context = b''
    
        while len(out) < original_length:
            excl = set()
            while True:
                for k in range(min(self.k_max, len(context)), -2, -1):
                    ctx = context[-k:] if k > 0 else (b'' if k == 0 else None)
    
                    if k == -1:
                        # ordem -1: uniforme sobre A \ excl
                        candidates = [i for i in range(256) if i not in excl]
                        freqs = {i: 1 for i in candidates}
                        sym, code, low, high = self.coder.decode_symbol(code, low, high, it, freqs, 0)
                        s = sym
                        break
                    
                    freqs, T, r = model.get_distribution_method_c(ctx, excl)
                    if T + r == 0:
                        continue
                    
                    sym, code, low, high = self.coder.decode_symbol(code, low, high, it, freqs, r)
                    if sym == 256:
                        # ESC: desce de ordem e aplica exclusão
                        excl.update(freqs.keys())
                        continue
                    else:
                        s = sym
                        break
                break
            
            out.append(s)
            model.update(context, s)
            context = (context + bytes([s]))[-self.k_max:]
    
        return bytes(out)



    
    def calculate_entropy(self, data: bytes) -> float:
        """Calcula a entropia dos dados"""
        if not data:
            return 0.0
        
        # Contar frequências
        frequencies = Counter(data)
        length = len(data)
        
        # Calcular entropia
        entropy = 0.0
        for count in frequencies.values():
            if count > 0:
                prob = count / length
                entropy -= prob * math.log2(prob)
        
        return entropy


def test_compressor_with_kmax_range(test_data: bytes, max_k: int = 10) -> List[Dict]:
    """Testa o compressor com diferentes valores de k_max"""
    results = []
    
    print(f"Testando compressor PPM-C com dados de {len(test_data)} bytes")
    print("K_max\tTamanho Original\tTamanho Comprimido\tRazão\tEntropia\tTempo Comp.")
    print("-" * 80)
    
    for k in range(max_k + 1):
        compressor = PPMCompressor(k)
        
        # Comprimir
        compressed, stats = compressor.compress(test_data)
        
        # Calcular entropia
        entropy = compressor.calculate_entropy(test_data)
        
        result = {
            'k_max': k,
            'original_size': stats['original_size'],
            'compressed_size': stats['compressed_size'],
            'compression_ratio': stats['compression_ratio'],
            'entropy': entropy,
            'compression_time': stats['compression_time'],
            'average_length': stats['compression_ratio'] * 8  # bits por símbolo
        }
        
        results.append(result)
        
        print(f"{k}\t{result['original_size']}\t\t{result['compressed_size']}\t\t"
              f"{result['compression_ratio']:.4f}\t{result['entropy']:.4f}\t"
              f"{result['compression_time']:.4f}s")
    
    return results


if __name__ == "__main__":
    # Teste básico
    test_data = b"hello world hello world this is a test string for ppm compression"
    results = test_compressor_with_kmax_range(test_data, 5)
    
    # Encontrar melhor k_max
    best_result = min(results, key=lambda x: x['compression_ratio'])
    print(f"\nMelhor resultado: K_max = {best_result['k_max']} "
          f"com razão de compressão = {best_result['compression_ratio']:.4f}")
