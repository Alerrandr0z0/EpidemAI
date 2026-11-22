"""Gerenciador em lote de realização inline, aberturas proibidas e telemetria por estilo (ADR-007 v1.1.6)."""

from __future__ import annotations

import json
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
from .recursos_blueprint_v7 import construir_perfil_realizacao


def preparar_lotes_realizacao(
    blueprints: list[BlueprintExemploV7],
    *,
    tamanho_lote: int = 20,
    ja_realizados_ids: set[str] | None = None,
) -> list[list[BlueprintExemploV7]]:
    """Agrupa blueprints pendentes em lotes pequenos anti-429 com contraste intra-lote."""
    vistos = ja_realizados_ids or set()
    pendentes = [bp for bp in blueprints if bp.blueprint_id not in vistos]
    return [pendentes[i : i + tamanho_lote] for i in range(0, len(pendentes), tamanho_lote)]


def montar_prompt_lote_realizacao(
    lote: list[BlueprintExemploV7],
    *,
    aberturas_proibidas: list[str] | None = None,
    teto_exemplos_proibidos: int = 20,
) -> str:
    """Constroi prompt em lote que força diversidade estilística, comprimentos variados e [[cN|...]] em NFC."""
    proibidas = list(aberturas_proibidas or [])[:teto_exemplos_proibidos]
    especificacoes = []
    for bp in lote:
        perfil = construir_perfil_realizacao(
            bp.estilo,
            bp.densidade_slots,
            seed_chave=bp.blueprint_id,
            tem_preambulo=bp.tem_preambulo,
        )
        especificacoes.append(
            {
                "blueprint_id": bp.blueprint_id,
                "estilo": perfil.estilo,
                "canal": perfil.canal,
                "densidade_slots": perfil.densidade,
                "tem_preambulo": bp.tem_preambulo,
                "tem_historico": bp.tem_historico,
                "conectivo_sugerido": bp.conectivo_sugerido if bp.aridade >= 2 else None,
                "ordem_discurso": "reversa" if bp.eh_ordem_reversa else "direta",
                "par_minimo_id": bp.par_minimo_id,
                "componentes": [
                    {
                        "id": c.id,
                        "decisao": c.decisao,
                        "depende_de": c.depende_de,
                        "ordem_discurso": c.ordem_discurso,
                        "tem_anafora": c.tem_anafora,
                        "slots": c.slots,
                    }
                    for c in bp.componentes
                ],
            },
        )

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
        "- Se `tem_preambulo=true`, inclua saudação/contexto curto ANTES de `[[c0|...]]`.\n"
        "- Se `ordem_discurso='reversa'`, coloque o componente filho antes do componente pai na frase.\n"
        "- Se `par_minimo_id` não for nulo, mantenha proximidade temática limpa com a decisão específica do componente.\n"
        "- Em componentes `clarificar`, respeite estritamente `slot_ausente_ou_ambiguo` e `descricao_motivo`: JAMAIS preencha na pergunta o atributo omitido/ambíguo.\n"
        "- Em componentes `documental`, fundamente estritamente em `tema_documental`/`ancora_manual.trecho_referencia` sem inventar agravo diferente e inclua `ancora_manual.idx_paragrafo` em `evidencias_citadas`.\n"
        f"{bloco_proib}\n"
        "Responda SOMENTE com JSON válido no formato:\n"
        '{"itens": [{"blueprint_id": "...", "historico": [], "pergunta_marcada": "...", "evidencias_citadas": []}]}\n\n'
        f"BLUEPRINTS:\n{json.dumps(especificacoes, ensure_ascii=False, separators=(',', ':'))}"
    )
    return unicodedata.normalize("NFC", instrucao)


def processar_respostas_lote(
    respostas: list[dict[str, Any]],
    *,
    mapa_blueprints: dict[str, BlueprintExemploV7],
) -> dict[str, Any]:
    """Alinha respostas inline via ``alinhar_marcadores_inline`` e audita rejeição por estilo."""
    aprovados: list[dict[str, Any]] = []
    rejeicoes_por_estilo: Counter[str] = Counter()
    totais_por_estilo: Counter[str] = Counter()
    motivos_por_estilo: dict[str, Counter[str]] = defaultdict(Counter)

    for resp in respostas:
        bid = str(resp.get("blueprint_id", ""))
        bp = mapa_blueprints.get(bid)
        if bp is None:
            continue
        totais_por_estilo[bp.estilo] += 1
        specs = [
            SpecComponenteBlueprint(id=c.id, decisao=c.decisao, depende_de=tuple(c.depende_de))
            for c in bp.componentes
        ]
        res: ResultadoAlinhamentoV7 = alinhar_marcadores_inline(
            item_id=f"v7_{bp.blueprint_id}",
            familia_id=bp.familia_id,
            pergunta_marcada=unicodedata.normalize("NFC", str(resp.get("pergunta_marcada", ""))),
            especificacoes=specs,
            historico_marcado=[unicodedata.normalize("NFC", str(h)) for h in (resp.get("historico") or [])],
            esclarecimento=resp.get("esclarecimento"),
            exigir_nfc_entrada=False,
        )
        if not res.aprovado or res.anotacao is None:
            rejeicoes_por_estilo[bp.estilo] += 1
            if res.motivo_rejeicao is not None:
                motivos_por_estilo[bp.estilo][res.motivo_rejeicao.value] += 1
            continue

        ev_cit = [int(x) for x in (resp.get("evidencias_citadas") or [])]
        aprovados.append(
            {
                "blueprint_id": bp.blueprint_id,
                "papel": bp.papel,
                "estilo": bp.estilo,
                "raiz_id": bp.raiz_id,
                "template_id": bp.template_id,
                "cenario_canonico_id": bp.cenario_canonico_id,
                "origem_dado": bp.origem_dado,
                "par_minimo_id": bp.par_minimo_id,
                "evidencias_citadas": ev_cit,
                "anotacao": res.anotacao.model_dump(mode="json"),
            },
        )

    taxas_estilo = {
        est: (rejeicoes_por_estilo[est] / totais_por_estilo[est]) if totais_por_estilo[est] > 0 else 0.0
        for est in totais_por_estilo
    }
    pos_taxas = [t for t in taxas_estilo.values() if t > 0]
    razao_estilo = (max(pos_taxas) / min(pos_taxas)) if len(pos_taxas) >= 2 else 1.0
    aberturas = extrair_aberturas_proibidas([a["anotacao"]["entrada"]["pergunta"] for a in aprovados])

    return {
        "aprovados": aprovados,
        "telemetria_estilo": {
            "totais": dict(totais_por_estilo),
            "rejeicoes": dict(rejeicoes_por_estilo),
            "taxas_rejeicao": taxas_estilo,
            "razao_max_min_estilo": razao_estilo,
            "alerta_vies_sobrevivencia": razao_estilo > 3.0,
            "motivos_por_estilo": {k: dict(v) for k, v in motivos_por_estilo.items()},
        },
        "aberturas_proibidas_sugeridas": aberturas,
    }


def salvar_cache_realizacoes_jsonl(caminho: Path, registros: list[dict[str, Any]]) -> None:
    """Persiste aprovações incrementalmente em cache JSONL deduplicado por ``blueprint_id``."""
    existentes: dict[str, dict[str, Any]] = {}
    if caminho.is_file():
        for linha in caminho.read_text(encoding="utf-8").splitlines():
            if linha.strip():
                obj = json.loads(linha)
                existentes[str(obj["blueprint_id"])] = obj
    for reg in registros:
        existentes[str(reg["blueprint_id"])] = reg
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with caminho.open("w", encoding="utf-8") as fh:
        for bid in sorted(existentes):
            fh.write(json.dumps(existentes[bid], ensure_ascii=False) + "\n")
