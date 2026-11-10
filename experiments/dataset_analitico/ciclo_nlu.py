"""Seleção e calibração no novo desenvolvimento, com checkpoint auditável."""

import copy
import json
import math
import platform
import random
from pathlib import Path

import torch

from .avaliacao_nlu_unificado import avaliar_pedidos
from .decodificacao_nlu import LimiaresNLU
from .inferencia_nlu import inferir_preparado
from .treino_nlu import calibrar_limiares, perda_multitarefa, treinar_epoca_nlu


@torch.no_grad()
def avaliar_desenvolvimento(modelo, exemplos: list[dict], limiares: LimiaresNLU) -> dict:
    """Loss end-to-end: BIO + cabeças em spans previstos + penalidade de omissão.

    Spans não associados não recebem rótulo fictício. Cada FN/FP acrescenta
    log(4)/max(1,C_ouro). Omissão total mantém a loss BIO e a penalidade;
    não se transforma perda de componentes em melhora da seleção de época.
    Essa loss substituta é critério de seleção, não estimativa de recall.
    """
    if not exemplos:
        raise ValueError("desenvolvimento vazio")
    previsoes, ouro, perdas = [], [], []
    indevidas = 0
    for exemplo in exemplos:
        anotacao = exemplo["ouro"]
        previsto, saidas, spans = inferir_preparado(modelo, anotacao.entrada, exemplo["tokens"], limiares)
        previsoes.append(previsto)
        ouro.append(anotacao)
        referencia = {_chave(c): c for c in anotacao.componentes}
        reais_por_id = {c.id: _chave(c) for c in anotacao.componentes}
        previstos_por_id = {c.id: _chave(c) for c in previsto.componentes}
        for componente in previsto.componentes:
            if componente.decisao != "executar":
                continue
            real = referencia.get(_chave(componente))
            if real is None or real.decisao != "executar":
                indevidas += 1
                continue
            exigidas = {reais_por_id[d] for d in real.depende_de}
            preservadas = {previstos_por_id[d] for d in componente.depende_de}
            # Conservador: não remover um bloqueador obrigatório mesmo se outro
            # bloqueador ainda impedir a execução neste instante.
            indevidas += int(not exigidas.issubset(preservadas))
        if saidas is None:
            raise ValueError("exemplo de desenvolvimento excede orçamento")
        device = saidas["bio"].device
        por_span = {span: i for i, span in enumerate(exemplo["spans"])}
        alvos_decisao = torch.full((len(spans),), -100, dtype=torch.long, device=device)
        alvos_dep = torch.full((len(spans), len(spans)), -100., device=device)
        associados = {}
        for i, span in enumerate(spans):
            if span in por_span:
                associados[i] = por_span[span]
                alvos_decisao[i] = exemplo["alvos"]["decisoes"][por_span[span]]
        for i, real_i in associados.items():
            for j, real_j in associados.items():
                alvos_dep[i, j] = exemplo["alvos"]["dependencias"][real_i, real_j]
        # Primeira passagem pode não ter cabeças caso BIO seja inválido.
        n = len(spans)
        completas = {"bio": saidas["bio"],
                     "decisoes": saidas["decisoes"] if n else saidas["bio"].new_empty((0, 4)),
                     "dependencias": saidas["dependencias"] if n else saidas["bio"].new_empty((0, 0))}
        alvos = {"bio": exemplo["alvos"]["bio"].to(device), "decisoes": alvos_decisao,
                 "dependencias": alvos_dep}
        loss = float(perda_multitarefa(completas, alvos))
        faltas = len(por_span) + len(spans) - 2 * len(associados)
        loss += faltas * math.log(4) / max(1, len(por_span))
        if not math.isfinite(loss):
            raise ValueError("loss de desenvolvimento não finita")
        perdas.append(loss)
    metricas = avaliar_pedidos(ouro, previsoes)
    metricas["loss"] = sum(perdas) / len(perdas)
    metricas["execucoes_indevidas"] = indevidas
    return metricas


def _chave(componente):
    return (componente.trecho.fonte, componente.trecho.inicio, componente.trecho.fim)


def ajustar_nlu(modelo, treino: list[dict], desenvolvimento: list[dict], *,
                config: dict, saida: Path, hashes: dict) -> dict:
    if not treino or not desenvolvimento:
        raise ValueError("treino e desenvolvimento devem ser não vazios")
    saida.mkdir(parents=True, exist_ok=True)
    if any(saida.iterdir()):
        raise ValueError("saída não está vazia")
    candidatos = [LimiaresNLU.model_validate(c) for c in config["candidatos_limiares"]]
    otimizador = torch.optim.AdamW(modelo.parameters(), lr=config["taxa"])
    historico = []
    melhor = None
    versoes = {"python": platform.python_version(), "torch": str(torch.__version__)}
    from importlib.metadata import PackageNotFoundError, version
    try:
        versoes["transformers"] = version("transformers")
    except PackageNotFoundError:
        versoes["transformers"] = None
    for epoca in range(1, config["epocas"] + 1):
        loss = treinar_epoca_nlu(modelo, treino, otimizador, acumulacao=config["acumulacao"])
        dev = avaliar_desenvolvimento(modelo, desenvolvimento, candidatos[0])
        historico.append({"epoca": epoca, "loss_treino": loss, "desenvolvimento": dev})
        checkpoint = {"epoca": epoca, "modelo": copy.deepcopy(modelo.state_dict()),
                      "otimizador": copy.deepcopy(otimizador.state_dict()),
                      "rng_cpu": torch.get_rng_state(), "rng_python": random.getstate(),
                      "rng_cuda": torch.cuda.get_rng_state_all() if next(modelo.parameters()).is_cuda else None,
                      "config": config, "hashes": hashes, "versoes": versoes,
                      "desenvolvimento": dev, "supervisao": "spans_ouro_apenas_no_treino"}
        torch.save(checkpoint, saida / "ultimo.pt")
        if melhor is None or dev["loss"] < melhor["desenvolvimento"]["loss"]:
            melhor = checkpoint
    modelo.load_state_dict(melhor["modelo"])
    avaliacoes = []

    def avaliar(candidato):
        dev = avaliar_desenvolvimento(modelo, desenvolvimento, candidato)
        avaliacoes.append({"limiares": candidato.model_dump(), "metricas": dev})
        return {"execucoes_indevidas": dev["execucoes_indevidas"],
                "cadeia_exata": dev["cadeia_exata"]["taxa"], "cobertura": dev["cobertura"]}

    limiares = calibrar_limiares(candidatos, avaliar)
    melhor["limiares"] = limiares.model_dump()
    melhor["calibracao"] = avaliacoes
    torch.save(melhor, saida / "melhor.pt")
    relatorio = {"melhor_epoca": melhor["epoca"], "limiares": limiares.model_dump(),
                 "historico": historico, "hashes": hashes, "versoes": versoes,
                 "desenvolvimento": next(a["metricas"] for a in avaliacoes if a["limiares"] == limiares.model_dump()),
                 "limitacoes": ["Loss substituta end-to-end de seleção; sem calibração probabilística garantida.",
                                "Não é avaliação confirmatória nem certificação de segurança."]}
    (saida / "metricas.json").write_text(json.dumps(relatorio, ensure_ascii=False, indent=2), encoding="utf-8")
    return relatorio
