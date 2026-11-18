"""Seleção e calibração no novo desenvolvimento, com checkpoint auditável."""

import copy
import gc
import json
import math
import os
import platform
import random
import sys
import time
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
    decodificacao_dag: bool = False,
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
        previsto, saidas, spans = inferir_preparado(
            modelo, anotacao.entrada, exemplo["tokens"], limiares, decodificacao_dag=decodificacao_dag,
        )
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


def _estado_para_cpu(obj):
    """Move tensores de um state_dict para CPU fora do grafo para evitar retenção em VRAM."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu").clone()
    if isinstance(obj, dict):
        return {k: _estado_para_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_estado_para_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_estado_para_cpu(v) for v in obj)
    return copy.deepcopy(obj)


def _dispositivo_modelo(modelo) -> torch.device:
    parametro = next(modelo.parameters(), None)
    return parametro.device if parametro is not None else torch.device("cpu")


def _rng_cuda_ativo(dispositivo: torch.device):
    if dispositivo.type != "cuda":
        return None
    indice = dispositivo.index if dispositivo.index is not None else torch.cuda.current_device()
    return [torch.cuda.get_rng_state(indice)]


def _liberar_memoria_cuda(dispositivo: torch.device) -> None:
    gc.collect()
    if dispositivo.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _salvar_torch_atomico(obj, destino: Path) -> None:
    temporario = destino.with_name(destino.name + ".tmp")
    torch.save(obj, temporario)
    os.replace(temporario, destino)


def _escrever_json_atomico(dados: dict, destino: Path) -> None:
    temporario = destino.with_name(destino.name + ".tmp")
    temporario.write_text(json.dumps(dados, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporario, destino)


def _resumo_dev(dev: dict) -> dict:
    cadeia = (dev.get("cadeia_exata") or {}).get("taxa")
    spans_f1 = (dev.get("spans") or {}).get("f1")
    arestas_f1 = (dev.get("arestas") or {}).get("f1")
    return {
        "loss": round(float(dev["loss"]), 6),
        "cadeia_exata": round(float(cadeia), 6) if cadeia is not None else None,
        "spans_f1": round(float(spans_f1), 6) if spans_f1 is not None else None,
        "arestas_f1": round(float(arestas_f1), 6) if arestas_f1 is not None else None,
        "cobertura": round(float(dev["cobertura"]), 6) if dev.get("cobertura") is not None else None,
        "execucoes_indevidas": dev.get("execucoes_indevidas"),
    }


def _verificar_prazo(prazo_monotonic: float | None, etapa: str) -> None:
    if prazo_monotonic is not None and time.monotonic() > prazo_monotonic:
        raise TimeoutError(f"tempo limite excedido na etapa {etapa}")


def _log_progresso(mensagem: str) -> None:
    print(mensagem, file=sys.stderr, flush=True)


def ajustar_nlu(modelo, treino: list[dict], desenvolvimento: list[dict], *,
                config: dict, saida: Path, hashes: dict,
                prazo_monotonic: float | None = None, ao_progresso=None) -> dict:
    if not treino or not desenvolvimento:
        raise ValueError("treino e desenvolvimento devem ser não vazios")
    saida.mkdir(parents=True, exist_ok=True)
    if any(saida.iterdir()):
        raise ValueError("saída não está vazia")
    inicio_ajuste = time.monotonic()
    candidatos = [LimiaresNLU.model_validate(c) for c in config["candidatos_limiares"]]
    otimizador = criar_otimizador_nlu(modelo, config)
    scheduler = criar_scheduler_nlu(otimizador, config, len(treino))
    pesos_perda = config.get("pesos_perda")
    jitter_spans = float(config.get("jitter_spans", 0.0))
    decodificacao_dag = bool(config.get("decodificacao_dag", False))
    p_spans_previstos = float(config.get("p_spans_previstos", 0.0))
    epoca_inicio_spans_previstos = int(config.get("epoca_inicio_spans_previstos", 5))
    kwargs_dev: dict = {}
    if pesos_perda is not None:
        kwargs_dev["pesos_perda"] = pesos_perda
    if decodificacao_dag:
        kwargs_dev["decodificacao_dag"] = True
    historico = []
    melhor = None
    versoes = {"python": platform.python_version(), "torch": str(torch.__version__)}
    from importlib.metadata import PackageNotFoundError, version
    try:
        versoes["transformers"] = version("transformers")
    except PackageNotFoundError:
        versoes["transformers"] = None

    total_epocas = int(config["epocas"])

    def _atualizar_status(etapa: str, **extras) -> None:
        dados = {
            "etapa": etapa,
            "total_epocas": total_epocas,
            "tempo_s": round(time.monotonic() - inicio_ajuste, 2),
            "atualizado_em": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **extras,
        }
        _escrever_json_atomico(dados, saida / "status.json")
        if ao_progresso is not None:
            ao_progresso(etapa, dados)

    _atualizar_status("inicio_treino", epoca=0, melhor_epoca=None)
    for epoca in range(1, total_epocas + 1):
        _verificar_prazo(prazo_monotonic, f"epoca_{epoca}")
        t_epoca = time.monotonic()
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
        if p_spans_previstos > 0.0 and epoca >= epoca_inicio_spans_previstos:
            kwargs_treino["p_spans_previstos"] = p_spans_previstos
        exemplos_epoca = list(treino)
        if len(exemplos_epoca) > 1:
            rng_epoca = random.Random(int(config.get("semente", 0)) + epoca)
            rng_epoca.shuffle(exemplos_epoca)
        if prazo_monotonic is not None:
            kwargs_treino["prazo_monotonic"] = prazo_monotonic
        if ao_progresso is not None:
            kwargs_treino["ao_passo"] = lambda passo, total, ep=epoca: ao_progresso(
                f"treino:epoca_{ep}:{passo}/{total}",
                {"etapa": "treino", "epoca": ep, "passo": passo, "total_passos": total},
            )
        loss = treinar_epoca_nlu(modelo, exemplos_epoca, otimizador, **kwargs_treino)
        dev = avaliar_desenvolvimento(modelo, desenvolvimento, candidatos[0], **kwargs_dev)
        duracao_epoca = round(time.monotonic() - t_epoca, 2)
        historico.append({"epoca": epoca, "loss_treino": loss, "desenvolvimento": dev, "duracao_s": duracao_epoca})
        dispositivo_atual = _dispositivo_modelo(modelo)
        checkpoint = {
            "epoca": epoca,
            "modelo": _estado_para_cpu(modelo.state_dict()),
            "otimizador": _estado_para_cpu(otimizador.state_dict()),
            "rng_cpu": torch.get_rng_state(),
            "rng_python": random.getstate(),
            "rng_cuda": _rng_cuda_ativo(dispositivo_atual),
            "config": config,
            "hashes": hashes,
            "versoes": versoes,
            "desenvolvimento": dev,
            "supervisao": "spans_ouro_apenas_no_treino",
        }
        _salvar_torch_atomico(checkpoint, saida / "ultimo.pt")
        if melhor is None or _chave_selecao_epoca(dev) > _chave_selecao_epoca(melhor["desenvolvimento"]):
            melhor = checkpoint
            _salvar_torch_atomico(melhor, saida / "melhor.pt")
        resumo_ultimo = _resumo_dev(dev)
        resumo_melhor = _resumo_dev(melhor["desenvolvimento"])
        _atualizar_status(
            "treino",
            epoca=epoca,
            melhor_epoca=melhor["epoca"],
            loss_treino=round(float(loss), 6),
            duracao_epoca_s=duracao_epoca,
            ultimo_dev=resumo_ultimo,
            melhor_dev=resumo_melhor,
        )
        cadeia_txt = f"{resumo_ultimo['cadeia_exata']:.4f}" if resumo_ultimo["cadeia_exata"] is not None else "n/a"
        arestas_txt = f"{resumo_ultimo['arestas_f1']:.4f}" if resumo_ultimo["arestas_f1"] is not None else "n/a"
        _log_progresso(
            f"[nlu] epoca {epoca}/{total_epocas} | dt={duracao_epoca:.2f}s | "
            f"loss={loss:.4f} | dev_loss={dev['loss']:.4f} | cadeia={cadeia_txt} | "
            f"arestas_f1={arestas_txt} | melhor={melhor['epoca']}"
        )
        _liberar_memoria_cuda(dispositivo_atual)

    modelo.load_state_dict(melhor["modelo"])
    avaliacoes = []
    total_candidatos = len(candidatos)
    _atualizar_status(
        "calibracao",
        epoca=melhor["epoca"],
        melhor_epoca=melhor["epoca"],
        candidato=0,
        total_candidatos=total_candidatos,
    )
    _log_progresso(f"[nlu] calibrando {total_candidatos} limiares (melhor_epoca={melhor['epoca']})...")

    def avaliar(candidato):
        _verificar_prazo(prazo_monotonic, "calibracao")
        dev = avaliar_desenvolvimento(modelo, desenvolvimento, candidato, **kwargs_dev)
        avaliacoes.append({"limiares": candidato.model_dump(), "metricas": dev})
        indice_atual = len(avaliacoes)
        if ao_progresso is not None:
            ao_progresso(
                "calibracao",
                {"etapa": "calibracao", "candidato": indice_atual, "total_candidatos": total_candidatos},
            )
        if indice_atual == 1 or indice_atual == total_candidatos or indice_atual % 10 == 0:
            _log_progresso(
                f"[nlu] calibracao {indice_atual}/{total_candidatos} | "
                f"indevidas={dev['execucoes_indevidas']} | cadeia={dev['cadeia_exata']['taxa']:.4f}"
            )
        return {"execucoes_indevidas": dev["execucoes_indevidas"],
                "cadeia_exata": dev["cadeia_exata"]["taxa"], "cobertura": dev["cobertura"]}

    limiares = calibrar_limiares(candidatos, avaliar)
    melhor["limiares"] = limiares.model_dump()
    melhor["calibracao"] = avaliacoes
    _salvar_torch_atomico(melhor, saida / "melhor.pt")
    relatorio = {"melhor_epoca": melhor["epoca"], "limiares": limiares.model_dump(),
                 "historico": historico, "hashes": hashes, "versoes": versoes,
                 "desenvolvimento": next(a["metricas"] for a in avaliacoes if a["limiares"] == limiares.model_dump()),
                 "limitacoes": ["Loss substituta end-to-end de seleção; sem calibração probabilística garantida.",
                                "Não é avaliação confirmatória nem certificação de segurança."]}
    _escrever_json_atomico(relatorio, saida / "metricas.json")
    _atualizar_status(
        "concluido",
        epoca=melhor["epoca"],
        melhor_epoca=melhor["epoca"],
        limiares=limiares.model_dump(),
        melhor_dev=_resumo_dev(relatorio["desenvolvimento"]),
    )
    _log_progresso(
        f"[nlu] concluido em {time.monotonic() - inicio_ajuste:.2f}s | "
        f"melhor_epoca={melhor['epoca']} | cadeia={relatorio['desenvolvimento']['cadeia_exata']['taxa']:.4f}"
    )
    return relatorio
