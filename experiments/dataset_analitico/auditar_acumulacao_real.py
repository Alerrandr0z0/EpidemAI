"""Compara acumulação com média por grupo usando entradas sintéticas e modelo local."""

import argparse
import copy
import json
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from .treino_debertinha import ClassificadorBlocos, criar_otimizador, tokenizar_blocos, treinar_epoca


def comparar(modelo, dados, pesos):
    """Compara a implementação com médias corretas e com o controle residual incorreto."""
    if not dados or len(dados) % 8 == 0:
        raise ValueError("o ensaio exige um grupo residual")
    referencia = copy.deepcopy(modelo)
    incorreto = copy.deepcopy(modelo)
    otimizadores = [criar_otimizador(m, taxa=1e-4, lr_encoder=2e-5, lr_cabeca=5e-4)
                    for m in (modelo, referencia, incorreto)]
    treinar_epoca(modelo, dados, otimizadores[0], torch.device("cpu"), pesos=pesos, acumulacao=8)
    for candidato, otimizador, divisor_antigo in (
        (referencia, otimizadores[1], False), (incorreto, otimizadores[2], True),
    ):
        candidato.train()
        for inicio in range(0, len(dados), 8):
            grupo = dados[inicio:inicio + 8]
            otimizador.zero_grad(set_to_none=True)
            divisor = 8 if divisor_antigo else len(grupo)
            for entrada, rotulo in grupo:
                perda = nn.functional.cross_entropy(candidato(**entrada), torch.tensor([rotulo]))
                (perda * pesos[rotulo] / divisor).backward()
            otimizador.step()

    fora_tolerancia = 0
    max_parametros = max_media = max_variancia = 0.0
    controle_detectado = False
    passos = set()
    for (nome, a), (nome_ref, b), (nome_antigo, c) in zip(
        modelo.named_parameters(), referencia.named_parameters(), incorreto.named_parameters(), strict=True,
    ):
        if nome != nome_ref or nome != nome_antigo:
            raise ValueError("modelos incompatíveis")
        ea, eb, ec = (otimizadores[0].state[a], otimizadores[1].state[b], otimizadores[2].state[c])
        passos.update((int(ea["step"].item()), int(eb["step"].item()), int(ec["step"].item())))
        for x, y, categoria in ((a, b, "parametros"), (ea["exp_avg"], eb["exp_avg"], "media"),
                                 (ea["exp_avg_sq"], eb["exp_avg_sq"], "variancia")):
            delta = (x.detach() - y.detach()).abs().max().item()
            if categoria == "parametros":
                max_parametros = max(max_parametros, delta)
            elif categoria == "media":
                max_media = max(max_media, delta)
            else:
                max_variancia = max(max_variancia, delta)
            fora_tolerancia += not torch.allclose(x, y, rtol=1e-4, atol=2e-7)
        controle_detectado |= not torch.allclose(eb["exp_avg"], ec["exp_avg"], rtol=1e-4, atol=2e-7)
    if len(passos) != 1:
        raise ValueError("números de passos divergentes")
    return {"exemplos": len(dados), "passos": passos.pop(), "residuo": len(dados) % 8,
            "max_diferenca_parametros": max_parametros, "max_diferenca_exp_avg": max_media,
            "max_diferenca_exp_avg_sq": max_variancia, "tensores_fora_tolerancia": fora_tolerancia,
            "controle_incorreto_detectado": controle_detectado}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modelo", type=Path, help="Diretório local com pesos e tokenizer")
    args = parser.parse_args()
    if not args.modelo.is_dir():
        parser.error("modelo deve ser um diretório local existente")
    torch.set_num_threads(2)
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(args.modelo, local_files_only=True, trust_remote_code=False)
    encoder = AutoModel.from_pretrained(args.modelo, local_files_only=True, trust_remote_code=False)
    for modulo in encoder.modules():
        if isinstance(modulo, nn.Dropout):
            modulo.p = 0.0
    modelo = ClassificadorBlocos(encoder, dimensao=encoder.config.hidden_size, classes=4, dropout=0.0).float()
    dados = [(tokenizar_blocos(f"Pergunta: Exemplo sintético {i}", tokenizer, 128), i % 4)
             for i in range(107)]
    resultado = comparar(modelo, dados, [0.6, 0.9, 2.1, 1.3])
    print(json.dumps(resultado, ensure_ascii=False, indent=2))
    if resultado["tensores_fora_tolerancia"] or not resultado["controle_incorreto_detectado"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
