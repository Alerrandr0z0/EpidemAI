"""CLI unificada para exportação append-only, processamento fail-closed e Round-Trip (Tier 2)."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from .auditoria_vazamento import extrair_aberturas_proibidas
from .desenho import carregar_e_validar_desenho, resolver_plano_testemunha_papel
from .filtro_qualidade import (
    _normalizar_decisao_rotulo,
    avaliar_round_trip_nivel2,
    montar_prompt_round_trip,
)
from .planejador_blueprints import (
    BlueprintExemploV7,
    gerar_blueprints_auxiliares,
    gerar_blueprints_de_plano,
)
from .realizador import (
    CONFIG_VALIDACAO_PILOTO,
    DEFAULT_MODEL_ID,
    _avaliar_primeira_valida,
    calcular_prompt_hash_instrucoes,
    carregar_cache_realizacoes_com_diagnostico,
    montar_prompt_lote_realizacao,
    preparar_lotes_realizacao,
    processar_respostas_lote,
    salvar_cache_realizacoes_jsonl,
)
from .recursos import PAPEIS_OFICIAIS_RECURSOS, particionar_paragrafos_manuais_por_papel

CAMINHO_DESENHO_PADRAO = Path("data/dataset_analitico/nlu_unificado/v7/desenho_experimental.json")
CACHE_DIR_PADRAO = Path("data/dataset_analitico/nlu_unificado/v7")
SAIDA_SCRATCH_PADRAO = Path("data/scratch")
TAMANHO_LOTE_PADRAO = 20
PAPEL_AUXILIAR = "dev_cal_limiares"


def caminho_cache_padrao(papel: str) -> Path:
    """Retorna o caminho canônico do cache JSONL para um ``papel``."""
    return CACHE_DIR_PADRAO / f"cache_{papel}.jsonl"


def _parse_csv(valor: str | None) -> list[str]:
    if not valor or not valor.strip():
        return []
    return [parte.strip() for parte in valor.split(",") if parte.strip()]


def carregar_blueprints_papel(
    papel: str,
    *,
    desenho_path: Path = CAMINHO_DESENHO_PADRAO,
    quantidade_auxiliar: int = 100,
) -> list[BlueprintExemploV7]:
    """Carrega os blueprints determinísticos oficiais ou auxiliares do ``papel``."""
    if papel not in PAPEIS_OFICIAIS_RECURSOS:
        raise ValueError(f"Papel inválido: {papel!r}. Esperado um de {PAPEIS_OFICIAIS_RECURSOS}")
    por_papel = particionar_paragrafos_manuais_por_papel()
    ancoras_papel = por_papel.get(papel, [])
    if papel == PAPEL_AUXILIAR:
        return gerar_blueprints_auxiliares(
            papel=papel,
            quantidade=quantidade_auxiliar,
            ancoras_manuais=ancoras_papel,
        )
    desenho = carregar_e_validar_desenho(desenho_path)
    if papel not in desenho.particoes_planejadas:
        raise ValueError(f"Papel {papel!r} ausente em particoes_planejadas de {desenho_path}")
    plano = resolver_plano_testemunha_papel(papel, desenho.particoes_planejadas[papel], desenho)
    return gerar_blueprints_de_plano(papel=papel, plano_papel=plano, ancoras_manuais=ancoras_papel)


def _selecionar_lote(
    blueprints: list[BlueprintExemploV7],
    idx_lote: int,
    tamanho_lote: int,
) -> list[BlueprintExemploV7]:
    lotes = preparar_lotes_realizacao(blueprints, tamanho_lote=tamanho_lote)
    if idx_lote < 0 or idx_lote >= len(lotes):
        raise ValueError(f"Índice de lote inválido: {idx_lote}. Total de lotes: {len(lotes)}")
    return lotes[idx_lote]


def _filtrar_com_pares(base: list[BlueprintExemploV7], ids_csv: str | None) -> list[BlueprintExemploV7]:
    solicitados_lista = _parse_csv(ids_csv)
    if not solicitados_lista:
        return base
    solicitados = set(solicitados_lista)
    mapa_base = {bp.blueprint_id: bp for bp in base}
    desconhecidos = sorted(solicitados - set(mapa_base))
    if desconhecidos:
        raise ValueError(f"blueprint_ids fora da seleção: {desconhecidos}")
    pares_sel = {mapa_base[bid].par_minimo_id for bid in solicitados if mapa_base[bid].par_minimo_id is not None}
    expandidos = solicitados | {
        bp.blueprint_id for bp in base if bp.par_minimo_id is not None and bp.par_minimo_id in pares_sel
    }
    return [bp for bp in base if bp.blueprint_id in expandidos]


def _resolver_base_blueprints(
    papel: str,
    *,
    idx_lote: int | None,
    tamanho_lote: int,
    desenho_path: Path,
    quantidade_auxiliar: int,
    blueprints: list[BlueprintExemploV7] | None,
) -> list[BlueprintExemploV7]:
    todos = (
        list(blueprints)
        if blueprints is not None
        else carregar_blueprints_papel(papel, desenho_path=desenho_path, quantidade_auxiliar=quantidade_auxiliar)
    )
    if idx_lote is not None:
        return _selecionar_lote(todos, idx_lote, tamanho_lote)
    return todos


def _gravar_arquivo_exclusivo_atomico(caminho: Path, conteudo: bytes) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(caminho.parent), prefix=f".{caminho.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(conteudo)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_name, 0o644)
        os.link(tmp_name, caminho)
    finally:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass


def _extrair_pergunta_cache(
    obj: Any,
    *,
    prio_hash: dict[str, int],
    model_id_cache: str | None,
    modelos_vistos: set[str],
) -> tuple[str, int, str] | None:
    if not isinstance(obj, dict):
        return None
    bid = str(obj.get("blueprint_id", "")).strip()
    p_h = obj.get("prompt_hash")
    if not bid or not isinstance(p_h, str) or p_h not in prio_hash:
        return None
    if model_id_cache is not None and obj.get("model_id") != model_id_cache:
        return None
    anot = obj.get("anotacao")
    entrada = anot.get("entrada") if isinstance(anot, dict) else None
    perg = entrada.get("pergunta") if isinstance(entrada, dict) else None
    if not isinstance(perg, str) or not perg.strip():
        return None
    modelos_vistos.add(str(obj.get("model_id", "")))
    return bid, prio_hash[p_h], perg


def _coletar_aberturas_cache(
    caminho_cache: Path | None,
    *,
    prompt_hash: str,
    prompt_hashes_aceitos: list[str] | None = None,
    model_id_cache: str | None = None,
) -> list[str]:
    if caminho_cache is None or not caminho_cache.is_file():
        return []
    hashes_ord = list(dict.fromkeys(prompt_hashes_aceitos)) if prompt_hashes_aceitos else [prompt_hash]
    prio_hash = {h: i for i, h in enumerate(hashes_ord)}
    melhor_por_bid: dict[str, tuple[tuple[int, int], str]] = {}
    modelos_vistos: set[str] = set()
    for idx_linha, linha in enumerate(caminho_cache.read_text(encoding="utf-8").splitlines()):
        if not linha.strip():
            continue
        try:
            obj = json.loads(linha)
        except json.JSONDecodeError:
            continue
        extraido = _extrair_pergunta_cache(
            obj, prio_hash=prio_hash, model_id_cache=model_id_cache, modelos_vistos=modelos_vistos,
        )
        if extraido is None:
            continue
        bid, prio, perg = extraido
        chave = (prio, -idx_linha)
        if bid not in melhor_por_bid or chave < melhor_por_bid[bid][0]:
            melhor_por_bid[bid] = (chave, perg)
    if model_id_cache is None and len(modelos_vistos) > 1:
        print(
            f"AVISO: _coletar_aberturas_cache encontrou múltiplos modelos {sorted(modelos_vistos)} "
            f"em {caminho_cache}; informe --model-id-cache para filtrar.",
        )
    perguntas = [perg for _, perg in melhor_por_bid.values()]
    return extrair_aberturas_proibidas(perguntas) if perguntas else []


def exportar_prompt_lote(
    *,
    papel: str,
    idx_lote: int | None = None,
    tentativa: int = 1,
    ids_csv: str | None = None,
    tamanho_lote: int = TAMANHO_LOTE_PADRAO,
    saida_dir: Path = SAIDA_SCRATCH_PADRAO,
    aberturas_de_cache: Path | None = None,
    orientacao_redator: str | None = None,
    model_id_cache: str | None = None,
    prompt_hashes_aceitos: list[str] | None = None,
    desenho_path: Path = CAMINHO_DESENHO_PADRAO,
    quantidade_auxiliar: int = 100,
    blueprints: list[BlueprintExemploV7] | None = None,
) -> tuple[Path, Path]:
    """Exporta prompt ``_tK.txt`` e sidecar criptográfico ``_tK.meta.json`` sem sobrescrever tentativas."""
    if tentativa < 1:
        raise ValueError(f"tentativa deve ser >= 1; recebido {tentativa}")
    if idx_lote is None and not _parse_csv(ids_csv):
        raise ValueError("Informe idx_lote (--lote) ou ids_csv (--ids) para exportar prompt.")

    base = _resolver_base_blueprints(
        papel,
        idx_lote=idx_lote,
        tamanho_lote=tamanho_lote,
        desenho_path=desenho_path,
        quantidade_auxiliar=quantidade_auxiliar,
        blueprints=blueprints,
    )
    lote_alvo = _filtrar_com_pares(base, ids_csv)
    prompt_hash = calcular_prompt_hash_instrucoes()
    aberturas = _coletar_aberturas_cache(
        aberturas_de_cache,
        prompt_hash=prompt_hash,
        prompt_hashes_aceitos=prompt_hashes_aceitos,
        model_id_cache=model_id_cache,
    )
    prompt_txt = montar_prompt_lote_realizacao(lote_alvo, aberturas_proibidas=aberturas)
    if orientacao_redator is not None:
        if not orientacao_redator.strip():
            raise ValueError("Orientação ao redator não pode ser vazia")
        prompt_txt = f"ORIENTAÇÃO ADICIONAL AO REDATOR:\n{orientacao_redator}\n\n{prompt_txt}"

    alvo_label = f"lote_{idx_lote}" if idx_lote is not None else "selecao"
    saida_dir.mkdir(parents=True, exist_ok=True)
    prompt_path = saida_dir / f"{papel}_prompt_{alvo_label}_t{tentativa}.txt"
    meta_path = saida_dir / f"{papel}_prompt_{alvo_label}_t{tentativa}.meta.json"
    if prompt_path.exists() or meta_path.exists():
        raise FileExistsError(
            f"Tentativa {tentativa} ({papel}, {alvo_label}) já existe em {saida_dir}; use --tentativa {tentativa + 1}.",
        )

    prompt_bytes = prompt_txt.encode("utf-8")
    prompt_sha256 = hashlib.sha256(prompt_bytes).hexdigest()

    meta = {
        "papel": papel,
        "idx_lote": idx_lote,
        "tentativa": tentativa,
        "prompt_file": str(prompt_path),
        "prompt_sha256": prompt_sha256,
        "prompt_hash": prompt_hash,
        "n_blueprints": len(lote_alvo),
        "blueprint_ids": [bp.blueprint_id for bp in lote_alvo],
        "spec_hashes": {bp.blueprint_id: bp.spec_hash() for bp in lote_alvo},
        "aberturas_proibidas_herdadas": aberturas,
        "gerado_em": datetime.now(UTC).isoformat(),
    }
    if orientacao_redator is not None:
        meta["orientacao_redator_sha256"] = hashlib.sha256(orientacao_redator.encode()).hexdigest()
    meta_bytes = (json.dumps(meta, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    _gravar_arquivo_exclusivo_atomico(prompt_path, prompt_bytes)
    try:
        _gravar_arquivo_exclusivo_atomico(meta_path, meta_bytes)
    except BaseException:
        prompt_path.unlink(missing_ok=True)
        raise
    print(
        f"Exportado {papel} ({alvo_label}) t{tentativa}: {len(lote_alvo)} blueprints -> {prompt_path} "
        f"(sha256={prompt_sha256[:12]}...)",
    )
    return prompt_path, meta_path


def _validar_sidecar_e_auditoria(
    *,
    papel: str,
    idx_lote: int | None,
    tentativa: int,
    caminho_meta: Path,
    mapa_disponiveis: dict[str, BlueprintExemploV7],
    prompt_hash_atual: str,
    caminho_auditoria: Path,
) -> dict[str, Any]:
    if not caminho_meta.is_file():
        raise FileNotFoundError(f"Sidecar .meta.json obrigatório ausente: {caminho_meta}")
    meta = json.loads(caminho_meta.read_text(encoding="utf-8"))
    esperado = (papel, idx_lote, tentativa)
    recebido = (meta.get("papel"), meta.get("idx_lote"), meta.get("tentativa"))
    if recebido != esperado:
        raise ValueError(f"METADADOS_DIVERGENTES: meta={recebido} != CLI={esperado}")
    if meta.get("prompt_hash") != prompt_hash_atual:
        raise ValueError(
            f"PROMPT_HASH_OBSOLETO: meta={meta.get('prompt_hash')} != atual={prompt_hash_atual}",
        )
    prompt_path = Path(str(meta.get("prompt_file", "")))
    if not prompt_path.is_file():
        raise FileNotFoundError(f"Arquivo de prompt referenciado no meta ausente: {prompt_path}")
    sha_real = hashlib.sha256(prompt_path.read_bytes()).hexdigest()
    if sha_real != meta.get("prompt_sha256"):
        raise ValueError(f"PROMPT_TXT_ALTERADO: sha256 real {sha_real} != meta {meta.get('prompt_sha256')}")

    spec_hashes = meta.get("spec_hashes") or {}
    for bid in meta.get("blueprint_ids", []):
        bp = mapa_disponiveis.get(bid)
        if bp is None or bp.spec_hash() != spec_hashes.get(bid):
            raise ValueError(f"SPEC_HASH_OBSOLETO_NO_PROMPT: {bid}")

    if caminho_auditoria.exists():
        raise FileExistsError(
            f"TENTATIVA_JA_AUDITADA: {caminho_auditoria} já existe (proibida reedição in-place; gere tentativa _t{tentativa + 1}).",
        )
    return meta


def _extrair_respostas_arquivo(caminho_respostas: Path) -> tuple[list[dict[str, Any]], str]:
    resp_bytes = caminho_respostas.read_bytes()
    response_sha256 = hashlib.sha256(resp_bytes).hexdigest()
    dados = json.loads(resp_bytes.decode("utf-8"))
    if isinstance(dados, dict) and "itens" in dados:
        respostas = dados["itens"]
    elif isinstance(dados, list):
        respostas = dados
    else:
        raise ValueError(f"Formato inesperado em {caminho_respostas}: esperado list ou dict com chave 'itens'")
    return respostas, response_sha256


def _coletar_rejeitados_detalhe(
    bp_ids: list[str],
    aprov_set: set[str],
    respostas: list[dict[str, Any]],
    mapa_alvo: dict[str, BlueprintExemploV7],
    *,
    model_id: str,
    prompt_hash: str,
) -> dict[str, str]:
    respostas_por_bid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in respostas:
        if isinstance(r, dict):
            respostas_por_bid[str(r.get("blueprint_id", ""))].append(r)
    rejeitados_detalhe: dict[str, str] = {}
    for bid in bp_ids:
        if bid in aprov_set:
            continue
        candidatas = respostas_por_bid.get(bid)
        if not candidatas:
            rejeitados_detalhe[bid] = "RESPOSTA_AUSENTE"
            continue
        reg, mot = _avaliar_primeira_valida(
            candidatas,
            mapa_alvo[bid],
            config=CONFIG_VALIDACAO_PILOTO,
            model_id=model_id,
            prompt_hash=prompt_hash,
        )
        rejeitados_detalhe[bid] = "PAR_MINIMO_INCOMPLETO" if reg is not None else (mot or "ERRO")
    return rejeitados_detalhe


def processar_retorno_lote(
    *,
    papel: str,
    caminho_respostas: Path,
    caminho_meta: Path,
    tentativa: int,
    worker_id: str,
    idx_lote: int | None = None,
    caminho_cache: Path | None = None,
    model_id: str = DEFAULT_MODEL_ID,
    gate_min_taxa: float = 0.85,
    auditoria_dir: Path = SAIDA_SCRATCH_PADRAO,
    tag: str = "",
    tamanho_lote: int = TAMANHO_LOTE_PADRAO,
    desenho_path: Path = CAMINHO_DESENHO_PADRAO,
    quantidade_auxiliar: int = 100,
    blueprints: list[BlueprintExemploV7] | None = None,
) -> dict[str, Any]:
    """Processa retorno LLM com trava criptográfica no sidecar, auditoria imutável e cache JSONL."""
    cache_efetivo = caminho_cache if caminho_cache is not None else caminho_cache_padrao(papel)
    base = _resolver_base_blueprints(
        papel,
        idx_lote=idx_lote,
        tamanho_lote=tamanho_lote,
        desenho_path=desenho_path,
        quantidade_auxiliar=quantidade_auxiliar,
        blueprints=blueprints,
    )
    mapa_disponiveis = {bp.blueprint_id: bp for bp in base}
    prompt_hash = calcular_prompt_hash_instrucoes()
    alvo_label = f"lote_{idx_lote}" if idx_lote is not None else "selecao"
    tag_limpo = "_".join(tag.split())
    sufixo_tag = f"_{tag_limpo}" if tag_limpo else ""
    caminho_auditoria = auditoria_dir / f"auditoria_{papel}_{alvo_label}{sufixo_tag}_t{tentativa}.json"

    meta = _validar_sidecar_e_auditoria(
        papel=papel,
        idx_lote=idx_lote,
        tentativa=tentativa,
        caminho_meta=caminho_meta,
        mapa_disponiveis=mapa_disponiveis,
        prompt_hash_atual=prompt_hash,
        caminho_auditoria=caminho_auditoria,
    )

    respostas, response_sha256 = _extrair_respostas_arquivo(caminho_respostas)
    bp_ids = list(meta["blueprint_ids"])
    mapa_alvo = {bid: mapa_disponiveis[bid] for bid in bp_ids}

    resultado = processar_respostas_lote(
        respostas,
        mapa_blueprints=mapa_alvo,
        config=CONFIG_VALIDACAO_PILOTO,
        model_id=model_id,
        prompt_hash=prompt_hash,
        ids_esperados=set(bp_ids),
    )

    aprovados = resultado["aprovados"]
    aprov_ids = [r["blueprint_id"] for r in aprovados]
    telemetria = resultado["telemetria_estilo"]
    taxa = len(aprovados) / len(bp_ids) if bp_ids else 0.0
    passou_gate = taxa >= gate_min_taxa
    rejeitados_detalhe = _coletar_rejeitados_detalhe(
        bp_ids,
        set(aprov_ids),
        respostas,
        mapa_alvo,
        model_id=model_id,
        prompt_hash=prompt_hash,
    )

    auditoria = {
        "papel": papel,
        "idx_lote": idx_lote,
        "tentativa": tentativa,
        "tag": tag_limpo or None,
        "model_id": model_id,
        "worker_id": worker_id,
        "prompt_file": meta["prompt_file"],
        "prompt_sha256": meta["prompt_sha256"],
        "prompt_hash": prompt_hash,
        "respostas_file": str(caminho_respostas),
        "response_sha256": response_sha256,
        "n_esperados": len(bp_ids),
        "n_aprovados": len(aprovados),
        "taxa_aprovacao": taxa,
        "gate_min_taxa": gate_min_taxa,
        "passou_gate_1a_passada": passou_gate,
        "telemetria_estilo": telemetria,
        "aprovados_ids": aprov_ids,
        "rejeitados_detalhe": rejeitados_detalhe,
        "auditado_em": datetime.now(UTC).isoformat(),
    }
    print(f"=== Processamento {papel} ({alvo_label}) t{tentativa} ({len(bp_ids)} BPs, model={model_id}) ===")
    print(f"taxa_aprovacao={taxa:.1%} ({len(aprovados)}/{len(bp_ids)}) | passou_gate={passou_gate}")
    print(f"rejeicoes_por_estilo={telemetria.get('rejeicoes')}")
    for bid, mot in rejeitados_detalhe.items():
        print(f"  REJEITADO {bid}: {mot}")

    if aprovados:
        salvar_cache_realizacoes_jsonl(
            cache_efetivo,
            aprovados,
            model_id=model_id,
            prompt_hash=prompt_hash,
        )
        print(f"Salvo no cache: {cache_efetivo} ({len(aprovados)} itens)")

    auditoria_bytes = (json.dumps(auditoria, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    try:
        _gravar_arquivo_exclusivo_atomico(caminho_auditoria, auditoria_bytes)
    except FileExistsError as exc:
        raise FileExistsError(
            f"TENTATIVA_JA_AUDITADA: {caminho_auditoria} já existe (proibida reedição in-place; gere tentativa _t{tentativa + 1}).",
        ) from exc
    print(f"Auditoria gravada: {caminho_auditoria}")
    return auditoria


def _carregar_registros_validos_cache(
    *,
    papel: str,
    caminho_cache: Path,
    model_id: str,
    prompt_hash: str | None = None,
    prompt_hashes_aceitos: list[str] | None = None,
    idx_lote: int | None = None,
    ids_csv: str | None = None,
    tamanho_lote: int = TAMANHO_LOTE_PADRAO,
    desenho_path: Path = CAMINHO_DESENHO_PADRAO,
    quantidade_auxiliar: int = 100,
    blueprints: list[BlueprintExemploV7] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    base = _resolver_base_blueprints(
        papel,
        idx_lote=idx_lote,
        tamanho_lote=tamanho_lote,
        desenho_path=desenho_path,
        quantidade_auxiliar=quantidade_auxiliar,
        blueprints=blueprints,
    )
    bps_alvo = _filtrar_com_pares(base, ids_csv)
    mapa_bps = {bp.blueprint_id: bp for bp in bps_alvo}
    validos, diag = carregar_cache_realizacoes_com_diagnostico(
        caminho_cache,
        mapa_blueprints=mapa_bps,
        model_id=model_id,
        prompt_hash=prompt_hash,
        prompt_hashes_aceitos=prompt_hashes_aceitos,
        config=CONFIG_VALIDACAO_PILOTO,
    )
    registros = [validos[bp.blueprint_id] for bp in bps_alvo if bp.blueprint_id in validos]
    return registros, diag


def exportar_prompt_round_trip(
    *,
    papel: str,
    caminho_saida_prompt: Path,
    caminho_cache: Path | None = None,
    model_id: str = DEFAULT_MODEL_ID,
    prompt_hash: str | None = None,
    prompt_hashes_aceitos: list[str] | None = None,
    idx_lote: int | None = None,
    ids_csv: str | None = None,
    tamanho_lote: int = TAMANHO_LOTE_PADRAO,
    desenho_path: Path = CAMINHO_DESENHO_PADRAO,
    quantidade_auxiliar: int = 100,
    blueprints: list[BlueprintExemploV7] | None = None,
) -> Path:
    """Gera o prompt cego de Round-Trip (Tier 2) a partir de realizações válidas em cache."""
    cache_efetivo = caminho_cache if caminho_cache is not None else caminho_cache_padrao(papel)
    registros, diag = _carregar_registros_validos_cache(
        papel=papel,
        caminho_cache=cache_efetivo,
        model_id=model_id,
        prompt_hash=prompt_hash,
        prompt_hashes_aceitos=prompt_hashes_aceitos,
        idx_lote=idx_lote,
        ids_csv=ids_csv,
        tamanho_lote=tamanho_lote,
        desenho_path=desenho_path,
        quantidade_auxiliar=quantidade_auxiliar,
        blueprints=blueprints,
    )
    if not registros:
        raise ValueError(f"Nenhum registro válido em {cache_efetivo} para gerar prompt RT (diag={diag})")
    prompt = montar_prompt_round_trip(registros)
    caminho_saida_prompt.parent.mkdir(parents=True, exist_ok=True)
    caminho_saida_prompt.write_text(prompt, encoding="utf-8")
    print(f"Prompt Round-Trip cego ({papel}) gerado: {caminho_saida_prompt} ({len(registros)} itens)")
    return caminho_saida_prompt


def _carregar_julgamentos(
    caminhos_julgamentos: Sequence[Path],
    *,
    sobrescrever_julgamentos: bool = False,
) -> dict[str, dict[str, Any]]:
    julg_map: dict[str, dict[str, Any]] = {}
    duplicados: set[str] = set()
    for caminho in caminhos_julgamentos:
        dados = json.loads(caminho.read_text(encoding="utf-8"))
        itens = dados.get("julgamentos", []) if isinstance(dados, dict) else dados
        for j in itens:
            jid = str(j["id"])
            if jid in julg_map:
                duplicados.add(jid)
            julg_map[jid] = j
    if duplicados:
        ids_ord = sorted(duplicados)
        if not sobrescrever_julgamentos:
            raise ValueError(
                f"Julgamentos duplicados entre arquivos ({len(ids_ord)} IDs, ex.: {ids_ord[:5]}); "
                "passe --sobrescrever-julgamentos para aceitar sobrescrita na ordem dos arquivos.",
            )
        print(
            f"AVISO: sobrescrevendo {len(ids_ord)} julgamento(s) duplicado(s) "
            f"(último arquivo vence; ex.: {ids_ord[:5]}).",
        )
    return julg_map


def _indexar_componentes_julgamento(
    julg: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]] | None, list[str]]:
    comps_raw = julg.get("componentes", [])
    if not isinstance(comps_raw, list):
        return None, ["componentes do julgamento nao e lista"]
    mapa: dict[str, dict[str, Any]] = {}
    for comp_j in comps_raw:
        if not isinstance(comp_j, dict) or not comp_j.get("id"):
            return None, ["componente invalido ou sem id no julgamento"]
        cid = str(comp_j["id"])
        if cid in mapa:
            return None, [f"{cid} duplicado no julgamento"]
        mapa[cid] = comp_j
    return mapa, []


def _inspecionar_acordo_item(
    anot: dict[str, Any],
    julg: dict[str, Any],
) -> tuple[bool, bool, list[str]]:
    j_comps, erros_idx = _indexar_componentes_julgamento(julg)
    if j_comps is None:
        return False, False, erros_idx
    ids_ouro = {str(comp["id"]) for comp in anot["componentes"]}
    extras = sorted(set(j_comps) - ids_ouro)
    item_ok_dec = not extras
    item_ok_dep = not extras
    erros_item: list[str] = [f"componentes extras no julgamento: {extras}"] if extras else []
    for comp in anot["componentes"]:
        cid = str(comp["id"])
        jc = j_comps.get(cid)
        if not jc:
            erros_item.append(f"{cid} ausente no julgamento")
            item_ok_dec = False
            item_ok_dep = False
            continue
        dec_prev = _normalizar_decisao_rotulo(jc.get("decisao"))
        dec_ouro = str(comp["decisao"])
        if dec_prev != dec_ouro:
            item_ok_dec = False
            erros_item.append(f"{cid} decisao ouro={dec_ouro} vs prev={dec_prev}")
        dep_raw = jc.get("depende_de", [])
        if not isinstance(dep_raw, list):
            item_ok_dep = False
            erros_item.append(f"{cid} depende_de invalido no julgamento")
            continue
        dep_prev = {str(d) for d in dep_raw}
        dep_ouro = {str(d) for d in comp["depende_de"]}
        if dep_prev != dep_ouro:
            item_ok_dep = False
            erros_item.append(f"{cid} depende_de ouro={sorted(dep_ouro)} vs prev={sorted(dep_prev)}")
    return item_ok_dec, item_ok_dep, erros_item


def _contabilizar_acordos_rt(
    registros: list[dict[str, Any]],
    julg_map: dict[str, dict[str, Any]],
) -> tuple[int, int, list[tuple[str, str, list[str]]], list[tuple[str, str, list[str]]], list[dict[str, Any]]]:
    acordos_decisao = 0
    acordos_dependencia = 0
    falhas_decisao: list[tuple[str, str, list[str]]] = []
    falhas_dependencia: list[tuple[str, str, list[str]]] = []
    detalhes: list[dict[str, Any]] = []

    for reg in registros:
        anot = reg["anotacao"]
        aid = str(anot["id"])
        julg = julg_map.get(aid)
        if not julg:
            print(f"AVISO: Julgamento ausente para {aid}")
            continue
        ok_dec, ok_dep, erros = _inspecionar_acordo_item(anot, julg)
        if ok_dec:
            acordos_decisao += 1
        else:
            falhas_decisao.append((aid, reg["blueprint_id"], erros))
        if ok_dep:
            acordos_dependencia += 1
        else:
            falhas_dependencia.append((aid, reg["blueprint_id"], erros))
        detalhes.append({
            "id": aid,
            "blueprint_id": reg["blueprint_id"],
            "ok_decisao": ok_dec,
            "ok_dependencia": ok_dep,
            "erros": erros,
        })
    return acordos_decisao, acordos_dependencia, falhas_decisao, falhas_dependencia, detalhes


def auditar_round_trip(
    *,
    papel: str,
    caminhos_julgamentos: Sequence[Path],
    caminho_cache: Path | None = None,
    model_id: str = DEFAULT_MODEL_ID,
    prompt_hash: str | None = None,
    prompt_hashes_aceitos: list[str] | None = None,
    judge_model_id: str | None = None,
    proveniencia_tier2: str | None = None,
    sobrescrever_julgamentos: bool = False,
    idx_lote: int | None = None,
    ids_csv: str | None = None,
    tamanho_lote: int = TAMANHO_LOTE_PADRAO,
    caminho_saida: Path = SAIDA_SCRATCH_PADRAO / "resultado_round_trip.json",
    desenho_path: Path = CAMINHO_DESENHO_PADRAO,
    quantidade_auxiliar: int = 100,
    blueprints: list[BlueprintExemploV7] | None = None,
) -> dict[str, Any]:
    """Audita estritamente os julgamentos cegos de Round-Trip (Tier 2) e grava resumo JSON."""
    cache_efetivo = caminho_cache if caminho_cache is not None else caminho_cache_padrao(papel)
    registros, diag = _carregar_registros_validos_cache(
        papel=papel,
        caminho_cache=cache_efetivo,
        model_id=model_id,
        prompt_hash=prompt_hash,
        prompt_hashes_aceitos=prompt_hashes_aceitos,
        idx_lote=idx_lote,
        ids_csv=ids_csv,
        tamanho_lote=tamanho_lote,
        desenho_path=desenho_path,
        quantidade_auxiliar=quantidade_auxiliar,
        blueprints=blueprints,
    )
    if not registros:
        raise ValueError(f"Nenhum registro válido em {cache_efetivo} para auditar RT (diag={diag})")
    julg_map = _carregar_julgamentos(
        caminhos_julgamentos,
        sobrescrever_julgamentos=sobrescrever_julgamentos,
    )
    aprov_rt, quar_rt, res_rt = avaliar_round_trip_nivel2(
        registros,
        julg_map,
        rejeitar_divergencia_arestas=True,
        propagar_pares_minimos=True,
        exigir_julgamento_completo=True,
        descartar_pares_orfaos=True,
    )
    acordos_dec, acordos_dep, falhas_dec, falhas_dep, detalhes = _contabilizar_acordos_rt(registros, julg_map)
    taxa_dec = acordos_dec / len(registros) if registros else 0.0
    taxa_dep = acordos_dep / len(registros) if registros else 0.0

    print(f"Diagnóstico cache ({papel}): {diag}")
    print(f"Avaliados: {len(registros)} | Aprovados RT: {len(aprov_rt)} | Quarentena: {len(quar_rt)}")
    print(f"Acurácia Decisão: {acordos_dec}/{len(registros)} ({taxa_dec:.1%})")
    print(f"Acurácia DAG:     {acordos_dep}/{len(registros)} ({taxa_dep:.1%})")

    resumo = {
        "papel": papel,
        "n_itens": len(registros),
        "model_id": model_id,
        "judge_model_id": judge_model_id,
        "proveniencia_tier2": proveniencia_tier2,
        "acordos_decisao": acordos_dec,
        "taxa_decisao": taxa_dec,
        "acordos_dependencia": acordos_dep,
        "taxa_dependencia": taxa_dep,
        "concordancia_decisao": res_rt["concordancia_decisao"],
        "concordancia_arestas": res_rt["concordancia_arestas"],
        "concordancia_conjunta": res_rt["concordancia_conjunta"],
        "rejeitados_round_trip": res_rt["rejeitados_round_trip"],
        "quarentena_blueprint_ids": [r["blueprint_id"] for r in quar_rt],
        "motivos": res_rt["motivos"],
        "divergencias_decisao_ids": res_rt["divergencias_decisao_ids"],
        "divergencias_arestas_ids": res_rt["divergencias_arestas_ids"],
        "falhas_dependencia": falhas_dep,
        "falhas_decisao": falhas_dec,
        "detalhes": detalhes,
    }
    caminho_saida.parent.mkdir(parents=True, exist_ok=True)
    caminho_saida.write_text(json.dumps(resumo, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return resumo


def _adicionar_args_origem(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--papel", type=str, required=True, choices=PAPEIS_OFICIAIS_RECURSOS)
    parser.add_argument("--lote", type=int, default=None, help="Índice opcional do lote (0-based)")
    parser.add_argument("--ids", type=str, default=None, help="CSV opcional de blueprint_ids")
    parser.add_argument("--tamanho-lote", type=int, default=TAMANHO_LOTE_PADRAO)
    parser.add_argument("--desenho", type=Path, default=CAMINHO_DESENHO_PADRAO)
    parser.add_argument("--quantidade-auxiliar", type=int, default=100)


def _construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CLI unificada de lotes e Round-Trip do dataset analítico")
    subparsers = parser.add_subparsers(dest="comando", required=True)

    p_exp = subparsers.add_parser("exportar", help="Exporta prompt append-only (_tK.txt) e sidecar .meta.json")
    _adicionar_args_origem(p_exp)
    p_exp.add_argument("--tentativa", type=int, required=True, help="Número da tentativa (>= 1)")
    p_exp.add_argument("--saida-dir", type=Path, default=SAIDA_SCRATCH_PADRAO)
    p_exp.add_argument("--aberturas-de-cache", type=Path, default=None)
    p_exp.add_argument("--model-id-cache", type=str, default=None)
    p_exp.add_argument("--prompt-hashes-aceitos", type=str, default=None)

    p_proc = subparsers.add_parser("processar", help="Valida respostas LLM fail-closed e grava no cache JSONL")
    _adicionar_args_origem(p_proc)
    p_proc.add_argument("--tentativa", type=int, required=True)
    p_proc.add_argument("--meta", type=Path, required=True)
    p_proc.add_argument("--respostas", type=Path, required=True)
    p_proc.add_argument("--worker-id", type=str, required=True)
    p_proc.add_argument("--cache", type=Path, default=None)
    p_proc.add_argument("--model-id", type=str, required=True)
    p_proc.add_argument("--gate-min-taxa", type=float, default=0.85)
    p_proc.add_argument("--auditoria-dir", type=Path, default=SAIDA_SCRATCH_PADRAO)
    p_proc.add_argument("--tag", type=str, default="")

    p_rt_exp = subparsers.add_parser("exportar-rt", help="Gera prompt cego de Round-Trip (Tier 2)")
    _adicionar_args_origem(p_rt_exp)
    p_rt_exp.add_argument("--saida", type=Path, required=True)
    p_rt_exp.add_argument("--cache", type=Path, default=None)
    p_rt_exp.add_argument("--model-id", type=str, required=True)
    p_rt_exp.add_argument("--prompt-hashes-aceitos", type=str, default=None)

    p_rt_aud = subparsers.add_parser("auditar-rt", help="Audita estritamente julgamentos de Round-Trip (Tier 2)")
    _adicionar_args_origem(p_rt_aud)
    p_rt_aud.add_argument("--julgamentos", type=Path, nargs="+", required=True)
    p_rt_aud.add_argument("--cache", type=Path, default=None)
    p_rt_aud.add_argument("--model-id", type=str, required=True)
    p_rt_aud.add_argument("--prompt-hashes-aceitos", type=str, default=None)
    p_rt_aud.add_argument("--judge-model-id", type=str, required=True)
    p_rt_aud.add_argument("--proveniencia-tier2", type=str, required=True)
    p_rt_aud.add_argument("--sobrescrever-julgamentos", action="store_true")
    p_rt_aud.add_argument("--saida", type=Path, default=SAIDA_SCRATCH_PADRAO / "resultado_round_trip.json")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada da CLI de gerenciamento de lotes e Round-Trip."""
    args = _construir_parser().parse_args(list(argv) if argv is not None else None)
    hashes_aceitos = _parse_csv(getattr(args, "prompt_hashes_aceitos", None)) or None

    if args.comando == "exportar":
        exportar_prompt_lote(
            papel=args.papel,
            idx_lote=args.lote,
            tentativa=args.tentativa,
            ids_csv=args.ids,
            tamanho_lote=args.tamanho_lote,
            saida_dir=args.saida_dir,
            aberturas_de_cache=args.aberturas_de_cache,
            model_id_cache=args.model_id_cache,
            prompt_hashes_aceitos=hashes_aceitos,
            desenho_path=args.desenho,
            quantidade_auxiliar=args.quantidade_auxiliar,
        )
        return 0
    if args.comando == "processar":
        processar_retorno_lote(
            papel=args.papel,
            caminho_respostas=args.respostas,
            caminho_meta=args.meta,
            tentativa=args.tentativa,
            worker_id=args.worker_id,
            idx_lote=args.lote,
            caminho_cache=args.cache,
            model_id=args.model_id,
            gate_min_taxa=args.gate_min_taxa,
            auditoria_dir=args.auditoria_dir,
            tag=args.tag,
            tamanho_lote=args.tamanho_lote,
            desenho_path=args.desenho,
            quantidade_auxiliar=args.quantidade_auxiliar,
        )
        return 0
    if args.comando == "exportar-rt":
        exportar_prompt_round_trip(
            papel=args.papel,
            caminho_saida_prompt=args.saida,
            caminho_cache=args.cache,
            model_id=args.model_id,
            prompt_hashes_aceitos=hashes_aceitos,
            idx_lote=args.lote,
            ids_csv=args.ids,
            tamanho_lote=args.tamanho_lote,
            desenho_path=args.desenho,
            quantidade_auxiliar=args.quantidade_auxiliar,
        )
        return 0
    auditar_round_trip(
        papel=args.papel,
        caminhos_julgamentos=args.julgamentos,
        caminho_cache=args.cache,
        model_id=args.model_id,
        prompt_hashes_aceitos=hashes_aceitos,
        judge_model_id=args.judge_model_id,
        proveniencia_tier2=args.proveniencia_tier2,
        sobrescrever_julgamentos=args.sobrescrever_julgamentos,
        idx_lote=args.lote,
        ids_csv=args.ids,
        tamanho_lote=args.tamanho_lote,
        caminho_saida=args.saida,
        desenho_path=args.desenho,
        quantidade_auxiliar=args.quantidade_auxiliar,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
