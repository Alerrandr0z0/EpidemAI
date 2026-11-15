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
def avaliar_desenvolvimento(
    modelo,
    exemplos: list[dict],
    limiares: LimiaresNLU,
    *,
    pesos_perda: dict[str, float] | None = None,
) -> dict:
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
        loss = float(perda_multitarefa(completas, alvos, pesos=pesos_perda))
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


def _chave_selecao_epoca(dev: dict) -> tuple[float, float, float, float, float]:
    """Prioriza recall médio das decisões, F1 de spans e F1 de arestas sobre abstenção por loss."""
    decisoes = dev.get("decisoes")
    spans = dev.get("spans")
    if isinstance(decisoes, dict) and isinstance(spans, dict):
        recalls = [
            float(item.get("recall", 0.0))
            for item in decisoes.values()
            if isinstance(item, dict) and item.get("total", 0) > 0
        ]
        recall_medio = sum(recalls) / len(recalls) if recalls else 0.0
        f1_spans = float(spans.get("f1", 0.0))
        f1_arestas = float((dev.get("arestas") or {}).get("f1") or 0.0)
        exata = float(dev.get("cadeia_exata", {}).get("taxa", 0.0))
        return (
            round(recall_medio, 6),
            round(f1_spans, 6),
            round(f1_arestas, 6),
            round(exata, 6),
            -float(dev["loss"]),
        )
    return (0.0, 0.0, 0.0, 0.0, -float(dev["loss"]))


def _sem_decay(nome: str) -> bool:
    return (
        nome.endswith(".bias")
        or nome == "bias"
        or "LayerNorm" in nome
        or "layernorm" in nome.lower()
        or "layer_norm" in nome.lower()
        or "projecao_span.2" in nome
    )


def criar_otimizador_nlu(modelo, config: dict) -> torch.optim.Optimizer:
    """Cria AdamW com taxas separadas para encoder e cabeças e decay seletivo."""
    taxa = float(config["taxa"])
    taxa_cabecas = float(config.get("taxa_cabecas", taxa))
    weight_decay = float(config.get("weight_decay", 0.0))
    if not math.isfinite(taxa) or taxa <= 0:
        raise ValueError("taxa deve ser finita e positiva")
    if not math.isfinite(taxa_cabecas) or taxa_cabecas <= 0:
        raise ValueError("taxa_cabecas deve ser finita e positiva")
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay deve ser finito e não negativo")

    if hasattr(modelo, "encoder") and (taxa_cabecas != taxa or weight_decay > 0.0):
        params_norm = {
            id(param)
            for modulo in modelo.modules()
            if isinstance(modulo, torch.nn.LayerNorm)
            for param in modulo.parameters(recurse=False)
        }
        encoder_com_decay, encoder_sem_decay = [], []
        cabecas_com_decay, cabecas_sem_decay = [], []
        for nome, param in modelo.named_parameters():
            if not param.requires_grad:
                continue
            eh_encoder = nome.startswith("encoder.")
            sem_decay = id(param) in params_norm or _sem_decay(nome) or weight_decay == 0.0
            if eh_encoder:
                (encoder_sem_decay if sem_decay else encoder_com_decay).append(param)
            else:
                (cabecas_sem_decay if sem_decay else cabecas_com_decay).append(param)

        grupos = []
        for params, lr_grupo, wd_grupo in (
            (encoder_com_decay, taxa, weight_decay),
            (encoder_sem_decay, taxa, 0.0),
            (cabecas_com_decay, taxa_cabecas, weight_decay),
            (cabecas_sem_decay, taxa_cabecas, 0.0),
        ):
            if params:
                grupos.append({"params": params, "lr": lr_grupo, "weight_decay": wd_grupo})
        if not grupos:
            raise ValueError("modelo sem parâmetros treináveis")
        return torch.optim.AdamW(grupos)

    return torch.optim.AdamW(modelo.parameters(), lr=taxa, weight_decay=weight_decay)


def criar_scheduler_nlu(otimizador, config: dict, total_exemplos: int):
    """Cria scheduler linear warmup + cosine decay opcional; retorna None se inativo."""
    warmup_proporcao = float(config.get("warmup_proporcao", 0.0))
    decaimento_cosseno = bool(config.get("decaimento_cosseno", False))
    if not warmup_proporcao and not decaimento_cosseno:
        return None
    passos_por_epoca = math.ceil(max(1, total_exemplos) / max(1, int(config["acumulacao"])))
    total_passos = max(1, passos_por_epoca * max(1, int(config["epocas"])))
    passos_warmup = int(round(total_passos * warmup_proporcao))

    def _fator_lr(passo: int) -> float:
        if passos_warmup > 0 and passo < passos_warmup:
            return float(passo + 1) / float(passos_warmup)
        if not decaimento_cosseno:
            return 1.0
        restante = max(1, total_passos - passos_warmup)
        progresso = min(1.0, max(0.0, float(passo - passos_warmup) / float(restante)))
        return 0.5 * (1.0 + math.cos(math.pi * progresso))

    return torch.optim.lr_scheduler.LambdaLR(otimizador, _fator_lr)


def ajustar_nlu(modelo, treino: list[dict], desenvolvimento: list[dict], *,
                config: dict, saida: Path, hashes: dict) -> dict:
    if not treino or not desenvolvimento:
        raise ValueError("treino e desenvolvimento devem ser não vazios")
    saida.mkdir(parents=True, exist_ok=True)
    if any(saida.iterdir()):
        raise ValueError("saída não está vazia")
    candidatos = [LimiaresNLU.model_validate(c) for c in config["candidatos_limiares"]]
    otimizador = criar_otimizador_nlu(modelo, config)
    scheduler = criar_scheduler_nlu(otimizador, config, len(treino))
    pesos_perda = config.get("pesos_perda")
    jitter_spans = float(config.get("jitter_spans", 0.0))
    kwargs_dev = {"pesos_perda": pesos_perda} if pesos_perda is not None else {}
    historico = []
    melhor = None
    versoes = {"python": platform.python_version(), "torch": str(torch.__version__)}
    from importlib.metadata import PackageNotFoundError, version
    try:
        versoes["transformers"] = version("transformers")
    except PackageNotFoundError:
        versoes["transformers"] = None
    for epoca in range(1, config["epocas"] + 1):
        kwargs_treino: dict = {"acumulacao": config["acumulacao"]}
        if pesos_perda is not None:
            kwargs_treino["pesos_perda"] = pesos_perda
            kwargs_treino["pesos_classes_bio"] = (2.0, 5.0, 1.0)
        if "pesos_classes_bio" in config:
            kwargs_treino["pesos_classes_bio"] = config["pesos_classes_bio"]
        if "pesos_classes_decisao" in config:
            kwargs_treino["pesos_classes_decisao"] = config["pesos_classes_decisao"]
        if "label_smoothing_decisao" in config:
            kwargs_treino["label_smoothing_decisao"] = float(config["label_smoothing_decisao"])
        if "pos_weight_dependencia" in config:
            kwargs_treino["pos_weight_dependencia"] = float(config["pos_weight_dependencia"])
        if "clip_grad_norm" in config:
            kwargs_treino["clip_grad_norm"] = float(config["clip_grad_norm"])
        if scheduler is not None:
            kwargs_treino["scheduler"] = scheduler
        if jitter_spans > 0.0:
            kwargs_treino["jitter_spans"] = jitter_spans
            kwargs_treino["semente_jitter"] = int(config.get("semente", 0)) + epoca
        exemplos_epoca = list(treino)
        if len(exemplos_epoca) > 1:
            rng_epoca = random.Random(int(config.get("semente", 0)) + epoca)
            rng_epoca.shuffle(exemplos_epoca)
        loss = treinar_epoca_nlu(modelo, exemplos_epoca, otimizador, **kwargs_treino)
        dev = avaliar_desenvolvimento(modelo, desenvolvimento, candidatos[0], **kwargs_dev)
        historico.append({"epoca": epoca, "loss_treino": loss, "desenvolvimento": dev})
        checkpoint = {"epoca": epoca, "modelo": copy.deepcopy(modelo.state_dict()),
                      "otimizador": copy.deepcopy(otimizador.state_dict()),
                      "rng_cpu": torch.get_rng_state(), "rng_python": random.getstate(),
                      "rng_cuda": torch.cuda.get_rng_state_all() if next(modelo.parameters()).is_cuda else None,
                      "config": config, "hashes": hashes, "versoes": versoes,
                      "desenvolvimento": dev, "supervisao": "spans_ouro_apenas_no_treino"}
        torch.save(checkpoint, saida / "ultimo.pt")
        if melhor is None or _chave_selecao_epoca(dev) > _chave_selecao_epoca(melhor["desenvolvimento"]):
            melhor = checkpoint
    modelo.load_state_dict(melhor["modelo"])
    avaliacoes = []

    def avaliar(candidato):
        dev = avaliar_desenvolvimento(modelo, desenvolvimento, candidato, **kwargs_dev)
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
