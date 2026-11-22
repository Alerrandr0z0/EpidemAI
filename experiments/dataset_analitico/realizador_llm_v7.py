"""Gerenciador em lote de realização inline, validação pós-LLM e cache versionado (ADR-007 v1.1.6)."""

from __future__ import annotations

import json
import os
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .alinhador_spans_v7 import (
    ResultadoAlinhamentoV7,
    SpecComponenteBlueprint,
    alinhar_marcadores_inline,
)
from .auditoria_vazamento_v7 import extrair_aberturas_proibidas
from .planejador_blueprints_v7 import BlueprintExemploV7
from .recursos_blueprint_v7 import (
    AGRAVOS_POR_NOME,
    ESTILOS_SUPERFICIE,
    EXPRESSOES_CONECTIVO_EXPLICITO_PROIBIDAS_IMPLICITA,
    PERFIS_AGRAVOS,
    _sem_acentos_lower,
    detectar_vazamento_local_texto,
)
from .tempo_canonico_v7 import validar_datas_texto_envelope

_RE_MARCADOR_INLINE = re.compile(r"\[\[c\d+\|(.*?)\]\]", flags=re.DOTALL)
_RE_ANO_MENCIONADO = re.compile(r"\b(20\d{2})\b")
_RE_PERIODO_EXPLICITO_CLAR = re.compile(
    r"\b(?:20\d{2}|(?:SE|semana\s+epidemiol[oó]gica)\s*0*\d{1,2}|\d{1,2}/\d{1,2}(?:/\d{2,4})?)\b",
    flags=re.IGNORECASE,
)


def _strip_marcadores_inline(texto: str) -> str:
    return _RE_MARCADOR_INLINE.sub(r"\1", unicodedata.normalize("NFC", texto))


def preparar_lotes_realizacao(
    blueprints: list[BlueprintExemploV7],
    *,
    tamanho_lote: int = 20,
    ja_realizados_ids: set[str] | None = None,
) -> list[list[BlueprintExemploV7]]:
    """Agrupa blueprints de um único papel em lotes anti-429 sem separar pares mínimos."""
    vistos = ja_realizados_ids or set()
    pendentes = [bp for bp in blueprints if bp.blueprint_id not in vistos]
    if not pendentes:
        return []
    papeis_presentes = {bp.papel for bp in pendentes}
    if len(papeis_presentes) > 1:
        raise ValueError(f"lote misturando papéis distintos é proibido: {sorted(papeis_presentes)}")

    lotes: list[list[BlueprintExemploV7]] = []
    lote_atual: list[BlueprintExemploV7] = []
    idx = 0
    total = len(pendentes)
    while idx < total:
        bp = pendentes[idx]
        if (
            bp.par_minimo_id is not None
            and idx + 1 < total
            and pendentes[idx + 1].par_minimo_id == bp.par_minimo_id
        ):
            if lote_atual and len(lote_atual) + 2 > tamanho_lote:
                lotes.append(lote_atual)
                lote_atual = []
            lote_atual.extend((bp, pendentes[idx + 1]))
            idx += 2
        else:
            if lote_atual and len(lote_atual) >= tamanho_lote:
                lotes.append(lote_atual)
                lote_atual = []
            lote_atual.append(bp)
            idx += 1
    if lote_atual:
        lotes.append(lote_atual)
    return lotes


def _preparar_slots_prompt(slots: dict[str, Any], *, incluir_dct: bool) -> dict[str, Any]:
    copia = {k: v for k, v in slots.items() if k not in {"cenario_canonico_id", "ano_referencia"}}
    if not incluir_dct:
        copia.pop("data_referencia", None)
        if isinstance(copia.get("periodo_canonico"), dict):
            copia["periodo_canonico"] = {
                k: v for k, v in copia["periodo_canonico"].items() if k != "data_referencia"
            }
    return copia


def montar_prompt_lote_realizacao(
    lote: list[BlueprintExemploV7],
    *,
    aberturas_proibidas: list[str] | None = None,
    teto_exemplos_proibidos: int = 20,
) -> str:
    """Constroi prompt em lote que força diversidade estilística, comprimentos variados e [[cN|...]] em NFC."""
    if not lote:
        raise ValueError("lote vazio para montagem de prompt")
    if len({bp.papel for bp in lote}) > 1:
        raise ValueError("lote contém múltiplos papéis distintos")
    proibidas = list(aberturas_proibidas or [])[:teto_exemplos_proibidos]
    especificacoes = []
    for bp in lote:
        usa_relativo = any(
            isinstance(c.slots.get("periodo_canonico"), dict)
            and c.slots["periodo_canonico"].get("formato") == "relativo"
            for c in bp.componentes
        )
        item_spec: dict[str, Any] = {
            "blueprint_id": bp.blueprint_id,
            "estilo": bp.estilo,
            "canal": bp.canal,
            "densidade_slots": bp.densidade_slots,
            "tem_preambulo": bp.tem_preambulo,
            "tem_historico": bp.tem_historico,
            "modo_relacao": bp.modo_relacao,
            "ordem_discurso": "reversa" if bp.eh_ordem_reversa else "direta",
            "par_minimo_id": bp.par_minimo_id,
            "componentes": [
                {
                    "id": c.id,
                    "decisao": c.decisao,
                    "depende_de": c.depende_de,
                    "ordem_discurso": c.ordem_discurso,
                    "tem_anafora": c.tem_anafora,
                    "slots": _preparar_slots_prompt(c.slots, incluir_dct=usa_relativo),
                }
                for c in bp.componentes
            ],
        }
        if usa_relativo:
            item_spec["data_referencia"] = bp.data_referencia
        especificacoes.append(item_spec)

    bloco_proib = (
        f"\nEXPRESSÕES INICIAIS PROIBIDAS NESTE LOTE (NÃO inicie nenhuma frase com elas): {json.dumps(proibidas, ensure_ascii=False)}\n"
        if proibidas
        else "\nVarie TODAS as aberturas dentro deste lote (nenhuma frase pode começar com as mesmas 2 palavras).\n"
    )
    instrucao = (
        "Você é um redator especializado em vigilância epidemiológica brasileira (SINAN, SIVEP-Gripe, MS 2024).\n"
        "Para CADA blueprint abaixo, escreva português natural e fiel ao canal/estilo pedido:\n"
        "- telegrafico_chat: 6–12 palavras diretas estilo WhatsApp de plantão ou barra de busca BI.\n"
        "- coloquial_tecnico: tom técnico informal de equipe de vigilância em campo.\n"
        "- formal_institucional: linguagem precisa de e-mail CIEVS / boletim SES.\n"
        "- indireto_eliptico_historico: preencha `historico` (1 turno curto de contexto) e deixe `pergunta_marcada` elíptica.\n"
        "- REGRAS DE MARCADORES: todos os componentes ficam em `pergunta_marcada` como `[[c0|texto]]`, `[[c1|texto]]`, etc.\n"
        "- Pontuação final (como `?`, `.`, `,`) SEMPRE fora de `]]`, ex.: `[[c0|taxa de SRAG em SP]]?`.\n"
        "- FRONTEIRAS SANEADAS (OBRIGATÓRIO): pontes anafóricas iniciais terminadas em vírgula (`com base nisso/nesse/nessa/no ranking/nos dois/três ...,`, `a partir disso/desse/dessa/desses/dos dois/três ...,`, `cruzando ambos/essas duas séries/os dois ...,`, `combinando ...,`, `somando ...,`, `juntando ...,`, `sobre tal universo/esse/essa ...,`, `dentro desse total/grupo/recorte/universo,`, `usando essa/esse/ambos ...,`, `quanto a eles/elas,`) e saudações/cortesias iniciais (`Olá,`, `Bom dia,`, `Boa tarde,`, `Boa noite,`, `Por favor,`, `Por gentileza,`) devem ficar SEMPRE FORA (imediatamente ANTES) de `[[cN|...]]` — ex. (quando `modo_relacao='explicita'`): `e, a partir desse levantamento, [[c1|qual a distribuição por faixa etária desses casos]]?`, NUNCA `[[c1|a partir desse levantamento, ...]]`. Verbos de comando imediatamente anteriores (`informe`, `levante`, `apure`, `verifique`, `obtenha`, `extraia`, `solicita-se`, `requer-se`, `requisita-se`, `quero saber`, `preciso saber`, `gostaria de saber`, `precisamos saber`, `certifique`, `veja`, `apure-se`, `junte-se`, `autue-se`, `solicite-se`) ficam SEMPRE DENTRO de `[[cN|...]]` (nunca soltos no intervalo antes de `[[cN|`).\n"
        "- Se `tem_preambulo=true`, inclua saudação/contexto curto FORA e ANTES de `[[c0|...]]`.\n"
        "- Se `ordem_discurso='reversa'`, coloque o componente com `ordem_discurso=0` ANTES do(s) pai(s) na frase, com catáfora explícita apontando para o pai posterior sem iniciar `[[cN|...]]` por ponte terminada em vírgula (ex.: `[[c2|qual foi a incidência cruzando os dois recortes detalhados a seguir]], considerando [[c0|...]] e [[c1|...]]?`).\n"
        "- MODO DE RELAÇÃO (`modo_relacao` quando `aridade >= 2`): em `'implicita'`, NÃO use conectivos explícitos de encadeamento (`com base nisso`, `a partir disso/desse/dessa`, `considerando esse resultado`, `e depois,`, `em seguida,`, `na sequência,`); se `depende_de` não for vazio, mantenha âncora anafórica sutil no interior do span (`esses casos`, `nesse recorte`, `desse grupo`). Em `'explicita'`, sinalize explicitamente a coordenação ou o encadeamento mantendo fronteiras saneadas.\n"
        "- TEMPO E ENVELOPE: use fielmente `slots.periodo` (e `data_referencia` somente quando o formato for relativo); NUNCA cite anos, SEs ou datas fora do envelope do papel. Ao usar `série semanal comparada ao ano anterior`, mantenha a expressão relativa \"ao ano anterior\" sem escrever explicitamente o número do ano anterior.\n"
        "- Em componentes `executar` sem `depende_de`, mencione explicitamente `slots.agravo` (ou seu alias conhecido) na pergunta ou no `historico`.\n"
        "- Se `par_minimo_id` não for nulo, mantenha proximidade temática limpa com a decisão específica do componente.\n"
        "- Em `depende_de`: quando `depende_de` NÃO for vazio, expresse dependência referencial/operacional a TODOS os pais listados; quando `depende_de=[]`, mantenha o componente autocontido sem anáfora falsa.\n"
        "- Em componentes `clarificar` (taxonomia CLAMBER): respeite `tipo_ambiguidade`, `slot_ausente_ou_ambiguo`, `descricao_motivo` e `leituras_possiveis` (>= 2 interpretações quando presente) com formulação natural de usuário sem resolver a ambiguidade nem preencher o atributo omitido em `ausencia_slot`, evitando meta-rótulos robóticos (`ainda em aberto`, `ainda não definido`).\n"
        "- Em componentes `nao_respondível` e `fora_escopo`, parafraseie `descricao_motivo` no tom do canal em vez de copiar literalmente a descrição do catálogo.\n"
        "- Em `slots.local`: respeite a localidade sorteada (estado, município ou bairro). Quando `granularidade_local='bairro'` (ex.: `bairro Nova Betânia`), varie naturalmente entre `no bairro <Nome>` e `em <Nome>`; quando `granularidade_local='bairro_municipio'`, cite bairro e município (`no bairro <Bairro>, em <Município>` ou `em <Bairro>, <Município>`). NUNCA mencione UFs, municípios ou bairros de outros papéis.\n"
        "- Em componentes `documental`, fundamente estritamente em `tema_documental`/`ancora_manual.trecho_referencia` sem inventar agravo diferente e inclua `ancora_manual.idx_paragrafo` em `evidencias_citadas`.\n"
        f"{bloco_proib}\n"
        "Responda SOMENTE com JSON válido no formato:\n"
        '{"itens": [{"blueprint_id": "...", "historico": [], "pergunta_marcada": "...", "evidencias_citadas": []}]}\n\n'
        f"BLUEPRINTS:\n{json.dumps(especificacoes, ensure_ascii=False, separators=(',', ':'))}"
    )
    return unicodedata.normalize("NFC", instrucao)


def _anos_extras_blueprint(bp: BlueprintExemploV7) -> set[int]:
    extras: set[int] = set()
    for c in bp.componentes:
        if c.decisao in {"nao_respondível", "fora_escopo"}:
            desc = str(c.slots.get("descricao_motivo", ""))
            for m in _RE_ANO_MENCIONADO.findall(desc):
                extras.add(int(m))
    return extras


def _checar_vazamento_temporal(
    bp: BlueprintExemploV7,
    perg_limpa: str,
    hist_raw: list[str],
) -> str | None:
    anos_extras = _anos_extras_blueprint(bp)
    permitir_manual_2024 = any(c.decisao == "documental" for c in bp.componentes)
    for txt in (perg_limpa, *hist_raw):
        if (
            validar_datas_texto_envelope(
                txt,
                bp.papel,
                anos_extras_permitidos=anos_extras,
                permitir_ano_manual_2024=permitir_manual_2024,
            )
            is not None
        ):
            return "VAZAMENTO_TEMPORAL_PAPEL"
    return None


def _checar_modo_relacao_implicita(bp: BlueprintExemploV7, perg_limpa: str) -> str | None:
    if bp.aridade < 2 or bp.modo_relacao != "implicita":
        return None
    low = _sem_acentos_lower(perg_limpa)
    if any(_sem_acentos_lower(expr) in low for expr in EXPRESSOES_CONECTIVO_EXPLICITO_PROIBIDAS_IMPLICITA):
        return "CONECTIVO_EXPLICITO_EM_IMPLICITA"
    return None


def _texto_menciona_agravo(texto_norm: str, aliases: tuple[str, ...], nome_agravo: str) -> bool:
    t_low = _sem_acentos_lower(texto_norm)
    cands = [_sem_acentos_lower(al) for al in aliases]
    if nome_agravo == "COVID-19":
        cands.append("covid")
    elif nome_agravo == "tuberculose pulmonar":
        cands.append("tb")
    return any(re.search(rf"\b{re.escape(al)}\b", t_low) for al in cands)


def _texto_menciona_algum_agravo(texto_norm: str) -> bool:
    return any(_texto_menciona_agravo(texto_norm, p.aliases_busca, p.nome) for p in PERFIS_AGRAVOS)


def _checar_slots_pos_llm(bp: BlueprintExemploV7, anotacao: Any) -> str | None:
    slots_por_id = {c.id: c.slots for c in bp.componentes}
    texto_total_norm = _sem_acentos_lower(
        anotacao.entrada.pergunta + " " + " ".join(anotacao.entrada.historico),
    )
    for comp in anotacao.componentes:
        slots = slots_por_id.get(comp.id, {})
        if comp.decisao == "executar" and not comp.depende_de:
            ag = str(slots.get("agravo", ""))
            perfil = AGRAVOS_POR_NOME.get(ag)
            if perfil is not None and not _texto_menciona_agravo(texto_total_norm, perfil.aliases_busca, ag):
                return "SLOT_OBRIGATORIO_AUSENTE_TEXTO"
        elif comp.decisao == "clarificar" and slots.get("tipo_ambiguidade") == "ausencia_slot":
            slot_aus = str(slots.get("slot_ausente_ou_ambiguo", ""))
            if slot_aus == "periodo" and _RE_PERIODO_EXPLICITO_CLAR.search(comp.trecho.texto):
                return "SLOT_AUSENTE_PREENCHIDO_CLARIFICAR"
            if slot_aus == "agravo" and _texto_menciona_algum_agravo(_sem_acentos_lower(comp.trecho.texto)):
                return "SLOT_AUSENTE_PREENCHIDO_CLARIFICAR"
    return None


def _checar_evidencias_e_vazamento(
    resp: dict[str, Any],
    bp: BlueprintExemploV7,
    perg_raw: str,
    hist_raw: list[str],
) -> tuple[str | None, list[int]]:
    ev_raw = resp.get("evidencias_citadas", [])
    if not isinstance(ev_raw, list) or not all(isinstance(x, int) and not isinstance(x, bool) for x in ev_raw):
        return "EVIDENCIAS_TIPO_INVALIDO", []

    ancoras_bp = {
        int(c.slots["ancora_manual"]["idx_paragrafo"])
        for c in bp.componentes
        if c.decisao == "documental"
        and isinstance(c.slots.get("ancora_manual"), dict)
        and "idx_paragrafo" in c.slots["ancora_manual"]
    }
    if ancoras_bp and (not ev_raw or not set(ev_raw).issubset(ancoras_bp)):
        return "EVIDENCIA_FORA_BLUEPRINT", []

    locais_bp = tuple(
        str(c.slots["local"])
        for c in bp.componentes
        if isinstance(c.slots.get("local"), str) and str(c.slots["local"]).strip()
    )
    perg_limpa = _strip_marcadores_inline(perg_raw)
    if any(
        detectar_vazamento_local_texto(t, bp.papel, locais_permitidos=locais_bp) is not None
        for t in (perg_limpa, *hist_raw)
    ):
        return "VAZAMENTO_LEXICAL_PAPEL", []

    erro_temp = _checar_vazamento_temporal(bp, perg_limpa, hist_raw)
    if erro_temp is not None:
        return erro_temp, []

    erro_modo = _checar_modo_relacao_implicita(bp, perg_limpa)
    if erro_modo is not None:
        return erro_modo, []
    return None, list(ev_raw)


def _validar_estrutura_resposta_llm(
    resp: Any,
    bp: BlueprintExemploV7,
) -> tuple[str | None, list[str], list[int]]:
    if not isinstance(resp, dict):
        return "TIPO_RESPOSTA_INVALIDO", [], []
    perg_raw = resp.get("pergunta_marcada")
    if not isinstance(perg_raw, str):
        return "PERGUNTA_TIPO_INVALIDO", [], []

    hist_raw = resp.get("historico", [])
    if not isinstance(hist_raw, list) or not all(isinstance(h, str) and bool(h.strip()) for h in hist_raw):
        return "HISTORICO_TIPO_INVALIDO", [], []
    if bool(hist_raw) != bp.tem_historico:
        return "HISTORICO_INCOERENTE", [], []

    erro_ev, ev_cit = _checar_evidencias_e_vazamento(resp, bp, perg_raw, hist_raw)
    if erro_ev is not None:
        return erro_ev, [], []
    return None, [unicodedata.normalize("NFC", h) for h in hist_raw], ev_cit


def _montar_telemetria_estilo(
    totais: Counter[str],
    rejeicoes: Counter[str],
    motivos: dict[str, Counter[str]],
    *,
    ausentes: list[str],
    duplicados: list[str],
    desconhecidos: list[str],
    n_min_alerta: int = 30,
) -> dict[str, Any]:
    estilos_ativos = [est for est in ESTILOS_SUPERFICIE if totais.get(est, 0) > 0]
    taxas_brutas = {est: rejeicoes.get(est, 0) / totais[est] for est in estilos_ativos}
    taxas_suaves = {est: (rejeicoes.get(est, 0) + 0.5) / (totais[est] + 1.0) for est in estilos_ativos}
    razao = (max(taxas_suaves.values()) / min(taxas_suaves.values())) if len(taxas_suaves) >= 2 else 1.0
    n_min_obs = min((totais[est] for est in estilos_ativos), default=0)
    return {
        "totais": {est: totais[est] for est in estilos_ativos},
        "rejeicoes": {est: rejeicoes.get(est, 0) for est in estilos_ativos},
        "taxas_rejeicao": taxas_brutas,
        "taxas_suavizadas": taxas_suaves,
        "razao_max_min_estilo": razao,
        "n_min_observado_por_estilo": n_min_obs,
        "alerta_vies_sobrevivencia": bool(n_min_obs >= n_min_alerta and razao > 3.0),
        "ausentes": ausentes,
        "duplicados": duplicados,
        "desconhecidos": desconhecidos,
        "motivos_por_estilo": {k: dict(v) for k, v in motivos.items()},
    }


def acumular_telemetria_estilo(
    telemetrias: list[dict[str, Any]],
    *,
    n_min_alerta: int = 30,
) -> dict[str, Any]:
    """Consolida contagens de telemetria entre múltiplos lotes antes de acionar alerta."""
    totais: Counter[str] = Counter()
    rejeicoes: Counter[str] = Counter()
    motivos: dict[str, Counter[str]] = defaultdict(Counter)
    ausentes: list[str] = []
    duplicados: list[str] = []
    desconhecidos: list[str] = []
    for tel in telemetrias:
        totais.update(tel.get("totais", {}))
        rejeicoes.update(tel.get("rejeicoes", {}))
        for est, cnt in tel.get("motivos_por_estilo", {}).items():
            motivos[est].update(cnt)
        ausentes.extend(tel.get("ausentes", []))
        duplicados.extend(tel.get("duplicados", []))
        desconhecidos.extend(tel.get("desconhecidos", []))
    return _montar_telemetria_estilo(
        totais,
        rejeicoes,
        motivos,
        ausentes=ausentes,
        duplicados=duplicados,
        desconhecidos=desconhecidos,
        n_min_alerta=n_min_alerta,
    )


def _processar_item_unico(
    resp: Any,
    bp: BlueprintExemploV7,
) -> tuple[dict[str, Any] | None, str | None]:
    erro_pre, hist_norm, ev_cit = _validar_estrutura_resposta_llm(resp, bp)
    if erro_pre is not None:
        return None, erro_pre
    specs = [
        SpecComponenteBlueprint(id=c.id, decisao=c.decisao, depende_de=tuple(c.depende_de))
        for c in bp.componentes
    ]
    res: ResultadoAlinhamentoV7 = alinhar_marcadores_inline(
        item_id=f"v7_{bp.blueprint_id}",
        familia_id=bp.familia_id,
        pergunta_marcada=unicodedata.normalize("NFC", str(resp["pergunta_marcada"])),
        especificacoes=specs,
        historico_marcado=hist_norm,
        esclarecimento=resp.get("esclarecimento"),
        exigir_nfc_entrada=False,
    )
    if not res.aprovado or res.anotacao is None:
        return None, (res.motivo_rejeicao.value if res.motivo_rejeicao is not None else "ALINHAMENTO_FALHOU")
    erro_slots = _checar_slots_pos_llm(bp, res.anotacao)
    if erro_slots is not None:
        return None, erro_slots
    return {
        "blueprint_id": bp.blueprint_id,
        "spec_hash": bp.spec_hash(),
        "papel": bp.papel,
        "estilo": bp.estilo,
        "canal": bp.canal,
        "modo_relacao": bp.modo_relacao,
        "raiz_id": bp.raiz_id,
        "template_id": bp.template_id,
        "cenario_canonico_id": bp.cenario_canonico_id,
        "origem_dado": bp.origem_dado,
        "par_minimo_id": bp.par_minimo_id,
        "evidencias_citadas": ev_cit,
        "anotacao": res.anotacao.model_dump(mode="json"),
    }, None


def processar_respostas_lote(
    respostas: list[dict[str, Any]],
    *,
    mapa_blueprints: dict[str, BlueprintExemploV7],
) -> dict[str, Any]:
    """Valida respostas inline, descarta pares mínimos incompletos e consolida telemetria."""
    totais: Counter[str] = Counter(bp.estilo for bp in mapa_blueprints.values())
    rejeicoes: Counter[str] = Counter()
    motivos: dict[str, Counter[str]] = defaultdict(Counter)
    vistos: set[str] = set()
    duplicados: list[str] = []
    desconhecidos: list[str] = []
    aprovados_parciais: list[dict[str, Any]] = []

    for resp in respostas:
        bid = str(resp.get("blueprint_id", "")) if isinstance(resp, dict) else ""
        bp = mapa_blueprints.get(bid)
        if bp is None:
            desconhecidos.append(bid)
            continue
        if bid in vistos:
            duplicados.append(bid)
            continue
        vistos.add(bid)
        reg, motivo = _processar_item_unico(resp, bp)
        if reg is None:
            rejeicoes[bp.estilo] += 1
            motivos[bp.estilo][motivo or "ERRO"] += 1
        else:
            aprovados_parciais.append(reg)

    ausentes = sorted(set(mapa_blueprints) - vistos)
    for bid_aus in ausentes:
        est = mapa_blueprints[bid_aus].estilo
        rejeicoes[est] += 1
        motivos[est]["RESPOSTA_AUSENTE"] += 1

    contagem_pares = Counter(r["par_minimo_id"] for r in aprovados_parciais if r["par_minimo_id"] is not None)
    aprovados: list[dict[str, Any]] = []
    for r in aprovados_parciais:
        pid = r["par_minimo_id"]
        if pid is not None and contagem_pares[pid] < 2:
            rejeicoes[r["estilo"]] += 1
            motivos[r["estilo"]]["PAR_MINIMO_INCOMPLETO"] += 1
            continue
        aprovados.append(r)

    aberturas = extrair_aberturas_proibidas([a["anotacao"]["entrada"]["pergunta"] for a in aprovados])
    telemetria = _montar_telemetria_estilo(
        totais,
        rejeicoes,
        motivos,
        ausentes=ausentes,
        duplicados=duplicados,
        desconhecidos=desconhecidos,
    )
    return {
        "aprovados": aprovados,
        "telemetria_estilo": telemetria,
        "aberturas_proibidas_sugeridas": aberturas,
    }


def salvar_cache_realizacoes_jsonl(caminho: Path, registros: list[dict[str, Any]]) -> None:
    """Persiste aprovações atomicamente via arquivo temporário em cache JSONL deduplicado."""
    existentes: dict[str, dict[str, Any]] = {}
    if caminho.is_file():
        with caminho.open("r", encoding="utf-8") as fh:
            for linha in fh:
                if linha.strip():
                    obj = json.loads(linha)
                    existentes[str(obj["blueprint_id"])] = obj
    for reg in registros:
        existentes[str(reg["blueprint_id"])] = reg
    caminho.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = caminho.with_name(f"{caminho.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        for bid in sorted(existentes):
            fh.write(json.dumps(existentes[bid], ensure_ascii=False) + "\n")
    os.replace(tmp_path, caminho)


def carregar_cache_realizacoes_jsonl(
    caminho: Path,
    *,
    mapa_blueprints: dict[str, BlueprintExemploV7],
) -> dict[str, dict[str, Any]]:
    """Carrega do cache JSONL apenas realizações cujo ``spec_hash`` coincide com o blueprint atual."""
    if not caminho.is_file():
        return {}
    validos: dict[str, dict[str, Any]] = {}
    with caminho.open("r", encoding="utf-8") as fh:
        for linha in fh:
            if not linha.strip():
                continue
            obj = json.loads(linha)
            bid = str(obj.get("blueprint_id", ""))
            bp = mapa_blueprints.get(bid)
            if bp is not None and obj.get("spec_hash") == bp.spec_hash():
                validos[bid] = obj
    return validos
