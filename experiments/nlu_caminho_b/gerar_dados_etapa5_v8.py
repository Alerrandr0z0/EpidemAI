"""Gera o corpus Caminho B v7 (base_v7 harmonizada + pares mínimos CDA epistêmicos/domínio/PII + MCD e probe rigorosos)."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import date, timedelta
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import random
import re
import sys
from typing import Any
import unicodedata
import zipfile

from epidemai.nlu.canon_trecho_nlu import normalizar_trecho, trecho_canonico
from epidemai.nlu.contrato_nlu_unificado import (
    AnotacaoNLU,
    ComponenteNLU,
    EntradaNLU,
    Trecho,
    validar_anotacao,
)
from experiments.dataset_analitico.saneamento_nlu import sanear_anotacao_v6
from experiments.nlu_caminho_b.auditoria_generalizacao import (
    auditar_probe_linear_tfidf,
    gerar_relatorio_generalizacao,
)
from experiments.nlu_caminho_b.preflight_dados import (
    verificar_dados,
    verificar_qualidade_estrutural,
)
from experiments.nlu_caminho_b.run_etapa5_colab import (
    _resolver_manifestos_etapa5,
    _validar_transferencia,
)

DADOS_V7 = Path("/home/alerrandro/opencode-auditoria-nlu/colab_v7_teste/dados_v7")
EVAL_CROSS_ZIP = Path("/home/alerrandro/opencode-auditoria-nlu/colab_v7_teste/eval_cross.zip")
BENCHMARK_180 = Path(__file__).resolve().parent / "benchmark_180.jsonl"
SAIDA_V8_DIR = Path(__file__).resolve().parent / "dados_etapa5_v8"

_PONT_BORDA = ".,;:?!"
_RE_CONECTOR_INICIO = re.compile(r"^(?:e\s+tamb[eé]m|e\s+depois|e|ou|mas)\s+", flags=re.IGNORECASE)
_RE_ANO_TROCA = re.compile(r"\b(20\d{2})\b")
_RE_NUM = re.compile(r"\b\d+\b")
_RE_DATA = re.compile(r"\b\d{1,2}/\d{1,2}/20\d{2}\b")
_RE_PERIODO = re.compile(
    r"\b(?:19|20)\d{2}\b|\b(?:janeiro|fevereiro|marco|abril|maio|junho|julho|agosto|"
    r"setembro|outubro|novembro|dezembro|trimestre|semestre|mes\s+anterior|ultimos\s+\d+\s+dias)\b|"
    r"\bse\s*\d{1,2}\b|\d{1,2}/\d{1,2}",
    re.IGNORECASE,
)
_RE_AGRAVO_BASE = re.compile(
    r"\b(?:dengue|chikungunya|zika|influenza|srag|sarampo|meningite|hepatite|coqueluche|"
    r"leptospirose|hanseniase|tuberculose|febre|malaria|varicela|caxumba|esquistossomose|"
    r"rubeola|leishmaniose|botulismo|sifilis|covid|colera|raiva|tetano|poliomielite|"
    r"difteria|vsr|agravo|doenca)\b",
    re.IGNORECASE,
)
_RE_METRICA_AGREGADA = re.compile(
    r"\b(?:notificacoes|fichas|casos|obitos|internacoes|incidencia|mortalidade|serie\s+semanal|"
    r"evolucao\s+semanal|distribuicao\s+por\s+faixa\s+etaria|doses)\b",
    re.IGNORECASE,
)
_TERMOS_PROIBIDOS_HOLDOUT = (
    "troponina", "dimero", "carga viral", "copias/ml", "turistas",
    "ambulantes", "entregadores", "passageiros em transito",
)

_ESTILOS_CF = ("nominal", "telegrafico", "verbal_passado")
_EIXOS_CF = ("ano", "mes_se", "ddmm")
_ANOS_PASSADOS = ("2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026")
_ANOS_FUTUROS = ("2028", "2029", "2030", "2031")
_ANOS_CF = tuple(str(a) for a in range(2019, 2031))
_MESES_PT = (
    ("janeiro", 1), ("fevereiro", 2), ("março", 3), ("abril", 4),
    ("maio", 5), ("junho", 6), ("julho", 7), ("agosto", 8),
    ("setembro", 9), ("outubro", 10), ("novembro", 11), ("dezembro", 12),
)

_AGRAVOS_TRN = (
    "dengue", "chikungunya", "zika", "influenza A", "SRAG", "sarampo",
    "meningite meningocócica", "hepatite A", "coqueluche", "leptospirose",
    "hanseníase", "tuberculose pulmonar", "febre amarela", "malária vivax",
    "varicela", "caxumba", "esquistossomose", "rubéola", "hepatite B",
    "leishmaniose visceral", "febre maculosa", "botulismo",
)
_AGRAVOS_CAL = (
    "dengue", "chikungunya", "zika", "influenza", "sarampo", "meningite",
    "coqueluche", "leptospirose", "hepatite A", "SRAG", "malária", "sífilis",
)
_AGRAVOS_DEV_B = (
    "hantavirose", "raiva humana", "brucelose", "tracoma", "bronquiolite",
    "tétano acidental", "poliomielite", "difteria", "parotidite", "pneumonia grave",
    "febre tifoide", "toxoplasmose gestacional", "hepatite C", "psitacose",
)

_LOCAIS_TRN = (
    "Natal/RN", "Campina Grande/PB", "Aracaju/SE", "Maceió/AL", "Fortaleza/CE",
    "São Luís/MA", "Palmas/TO", "Vitória/ES", "Blumenau/SC", "Londrina/PR",
    "Uberaba/MG", "Sorocaba/SP", "Santarém/PA", "Dourados/MS",
    "Joinville/SC", "Maringá/PR", "Bauru/SP", "Juiz de Fora/MG", "Pelotas/RS",
)
_LOCAIS_EPOCA = (
    "Mossoró/RN", "Imperatriz/MA", "Ilhéus/BA", "Foz do Iguaçu/PR",
    "Ribeirão Preto/SP", "Uberlândia/MG", "Petrolândia/PE", "Santarém Novo/PA",
)
_LOCAIS_CAL = (
    "Teresina/PI", "Campo Grande/MS", "Cuiabá/MT", "Porto Velho/RO",
    "Rio Branco/AC", "Boa Vista/RR", "Macapá/AP", "Goiânia/GO",
    "Curitiba/PR", "Recife/PE", "Salvador/BA", "Belém/PA",
)
_LOCAIS_DEV_B = (
    "Caruaru/PE", "Petrolina/PE", "Sobral/CE", "Juazeiro do Norte/CE",
    "Anápolis/GO", "Rio Verde/GO", "Cascavel/PR", "Chapecó/SC",
    "Itajaí/SC", "Montes Claros/MG", "Parnamirim/RN", "Patos/PB",
    "Arapiraca/AL", "Caxias do Sul/RS", "Passo Fundo/RS", "Marabá/PA",
)

_RE_AGRAVO_ESQ = re.compile(
    r"\b("
    + "|".join(
        sorted(
            (re.escape(x) for x in (*_AGRAVOS_TRN, *_AGRAVOS_CAL, *_AGRAVOS_DEV_B, "sífilis congênita", "covid-19")),
            key=len,
            reverse=True,
        )
    )
    + r")\b",
    flags=re.IGNORECASE,
)
_RE_LOC_ESQ = re.compile(
    r"\b("
    + "|".join(
        sorted(
            (
                re.escape(x)
                for x in (
                    *_LOCAIS_TRN, *_LOCAIS_EPOCA, *_LOCAIS_CAL, *_LOCAIS_DEV_B,
                    "RN", "PB", "CE", "PE", "BA", "SP", "RJ", "MG", "PR", "RS", "GO", "PA", "MA", "SE", "PI", "AL",
                    "AC", "AP", "AM", "DF", "ES", "MS", "MT", "RO", "RR", "SC", "TO",
                    "Bahia", "Paraná", "Minas Gerais", "Sergipe", "Goiás", "Ceará", "Pernambuco", "Paraíba",
                    "Piauí", "Alagoas", "Maranhão", "Brasil", "Acre", "Rondônia", "Roraima", "Amapá",
                    "Tocantins", "Rio Grande do Norte", "Mato Grosso", "Mato Grosso do Sul", "Santa Catarina",
                    "Espírito Santo", "Rio de Janeiro", "São Paulo", "Amazonas",
                )
            ),
            key=len,
            reverse=True,
        )
    )
    + r")\b",
    flags=re.IGNORECASE,
)


def _norm(texto: str) -> str:
    txt = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", txt)).strip()


def _sem_acento(texto: str) -> str:
    return unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode("ascii")


def _esqueleto_componente(texto_norm: str) -> str:
    s = _RE_DATA.sub("<DATA>", texto_norm)
    s = _RE_ANO_TROCA.sub("<ANO>", s)
    s = _RE_NUM.sub("<NUM>", s)
    s = _RE_AGRAVO_ESQ.sub("<AGRAVO>", s)
    s = _RE_LOC_ESQ.sub("<LOCAL>", s)
    return re.sub(r"\s+", " ", s).strip()


def _limpar_texto_comp(texto: str, *, nao_final: bool, maiuscula_inicial: bool) -> str:
    limpo = texto.strip()
    limpo = _RE_CONECTOR_INICIO.sub("", limpo).strip()
    limpo = limpo.lstrip(_PONT_BORDA).strip()
    if nao_final:
        limpo = limpo.rstrip(_PONT_BORDA).strip()
    if maiuscula_inicial and limpo:
        limpo = limpo[0].upper() + limpo[1:]
    return limpo


def _sanear_100_canonico(anotacao: AnotacaoNLU) -> AnotacaoNLU:
    saneada = sanear_anotacao_v6(anotacao)
    novos_comps = [
        comp.model_copy(update={"trecho": normalizar_trecho(saneada.entrada, comp.trecho)})
        for comp in saneada.componentes
    ]
    resultado = validar_anotacao(saneada.model_copy(update={"componentes": novos_comps}))
    for comp in resultado.componentes:
        if not trecho_canonico(resultado.entrada, comp.trecho):
            raise ValueError(f"Span não canônico em {resultado.id}: {comp.trecho.texto!r}")
        if comp.trecho.texto[0] in _PONT_BORDA or comp.trecho.texto[-1] in _PONT_BORDA:
            raise ValueError(f"Pontuação residual em {resultado.id}: {comp.trecho.texto!r}")
    return resultado


def _item_1comp(
    item_id: str,
    familia_id: str,
    pergunta: str,
    decisao: str,
    *,
    historico: list[str] | None = None,
) -> AnotacaoNLU:
    anot = AnotacaoNLU(
        versao="2.0.0",
        id=item_id,
        familia_id=familia_id,
        entrada=EntradaNLU(pergunta=pergunta, historico=historico or []),
        componentes=[
            ComponenteNLU(
                id="c0",
                trecho=Trecho(fonte="pergunta", inicio=0, fim=len(pergunta), texto=pergunta),
                decisao=decisao,  # type: ignore[arg-type]
                depende_de=[],
            )
        ],
        esclarecimento=None,
    )
    return _sanear_100_canonico(anot)


def _item_multi(
    item_id: str,
    familia_id: str,
    partes: list[tuple[str, str, list[str]]],
    *,
    ligador: str = "; ",
    ligadores: list[str] | None = None,
    historico: list[str] | None = None,
) -> AnotacaoNLU:
    if len(partes) < 2:
        raise ValueError("item multi-componente requer ao menos 2 partes")
    seps = ligadores if ligadores is not None else [ligador] * (len(partes) - 1)
    if len(seps) != len(partes) - 1:
        raise ValueError("quantidade de ligadores inválida")
    limpas: list[tuple[str, str, list[str]]] = []
    for idx, (txt, dec, deps) in enumerate(partes):
        nao_final = idx < len(partes) - 1
        sep_ant = seps[idx - 1] if idx > 0 else ""
        maiuscula = idx > 0 and any(p in sep_ant for p in ("? ", ". "))
        limpas.append((_limpar_texto_comp(txt, nao_final=nao_final, maiuscula_inicial=maiuscula), dec, deps))
    partes_texto: list[str] = []
    for idx, (txt, _, _) in enumerate(limpas):
        partes_texto.append(txt)
        if idx < len(seps):
            partes_texto.append(seps[idx])
    pergunta = "".join(partes_texto)
    comps: list[ComponenteNLU] = []
    pos = 0
    for idx, (txt, dec, deps) in enumerate(limpas):
        ini = pergunta.index(txt, pos)
        fim = ini + len(txt)
        pos = fim
        comps.append(
            ComponenteNLU(
                id=f"c{idx}",
                trecho=Trecho(fonte="pergunta", inicio=ini, fim=fim, texto=txt),
                decisao=dec,  # type: ignore[arg-type]
                depende_de=list(deps),
            )
        )
    anot = AnotacaoNLU(
        versao="2.0.0",
        id=item_id,
        familia_id=familia_id,
        entrada=EntradaNLU(pergunta=pergunta, historico=historico or []),
        componentes=comps,
        esclarecimento=None,
    )
    return _sanear_100_canonico(anot)


def _data_espalhada(idx: int, ano: int, *, mes_lo: int = 1, mes_hi: int = 12) -> str:
    mes = mes_lo + (idx % max(1, mes_hi - mes_lo + 1))
    dia = 1 + ((idx * 7) % 28)
    return f"{ano:04d}-{mes:02d}-{dia:02d}"


def _data_ref_por_dt(idx: int, ano_pedido: int, dt: int) -> str:
    if dt == 0:
        return _data_espalhada(idx, ano_pedido, mes_lo=1, mes_hi=12)
    if dt < 0:
        return _data_espalhada(idx, min(2028, ano_pedido + 1), mes_lo=1, mes_hi=12)
    return _data_espalhada(idx, max(2019, ano_pedido - 1), mes_lo=1, mes_hi=12)


def _eh_conflito_ontologico_e2(anot: AnotacaoNLU) -> bool:
    """Detecta itens 1c da base_v7 rotulados clarificar sem agravo apesar de métrica agregada + período."""
    if len(anot.componentes) != 1 or anot.componentes[0].decisao != "clarificar":
        return False
    txt = _sem_acento(anot.componentes[0].trecho.texto)
    return (
        not _RE_AGRAVO_BASE.search(txt)
        and bool(_RE_PERIODO.search(txt))
        and bool(_RE_METRICA_AGREGADA.search(txt))
    )


def _preparar_base_v7(
    itens: list[AnotacaoNLU],
    *,
    seed: int,
    p_shift: float = 0.72,
) -> tuple[list[AnotacaoNLU], dict[str, str], int]:
    """Realinha anos, saneia bordas e remove apenas itens malformados ou conflito ontológico E2."""
    rng = random.Random(seed)
    saida: list[AnotacaoNLU] = []
    datas_ref: dict[str, str] = {}
    conflitos_removidos = 0

    for idx, item in enumerate(itens):
        if _eh_conflito_ontologico_e2(item):
            conflitos_removidos += 1
            continue
        tem_nr_futuro = any(
            c.decisao == "nao_respondível" and ("2028" in c.trecho.texto or "2029" in c.trecho.texto)
            for c in item.componentes
        )
        tem_doc = any(c.decisao == "documental" for c in item.componentes)
        pergunta_orig = item.entrada.pergunta
        mapa: dict[str, str] = {}

        if tem_nr_futuro:
            ano_fut = _ANOS_FUTUROS[idx % len(_ANOS_FUTUROS)]
            mapa["2028"] = ano_fut
            ano_ref = int(ano_fut) - 1
            datas_ref[item.id] = f"{ano_ref}-{((idx % 8) + 2):02d}-{((idx % 17) + 10):02d}"
        elif (not tem_doc) and rng.random() < p_shift:
            for orig in ("2021", "2022", "2023", "2024"):
                if orig in pergunta_orig:
                    mapa[orig] = _ANOS_PASSADOS[(idx + int(orig)) % len(_ANOS_PASSADOS)]

        if mapa:
            nova_perg = _RE_ANO_TROCA.sub(lambda m: mapa.get(m.group(1), m.group(1)), pergunta_orig)
            novos_hist = [
                _RE_ANO_TROCA.sub(lambda m: mapa.get(m.group(1), m.group(1)), h)
                for h in item.entrada.historico
            ]
            novos_comps = [
                ComponenteNLU(
                    id=c.id,
                    trecho=Trecho(
                        fonte=c.trecho.fonte,
                        inicio=c.trecho.inicio,
                        fim=c.trecho.fim,
                        texto=nova_perg[c.trecho.inicio : c.trecho.fim],
                    ),
                    decisao=c.decisao,
                    depende_de=list(c.depende_de),
                )
                for c in item.componentes
            ]
            item_novo = AnotacaoNLU(
                versao=item.versao,
                id=item.id,
                familia_id=item.familia_id,
                entrada=EntradaNLU(pergunta=nova_perg, historico=novos_hist),
                componentes=novos_comps,
                esclarecimento=item.esclarecimento,
            )
        else:
            item_novo = item

        san = _sanear_100_canonico(item_novo)
        if verificar_qualidade_estrutural([san.model_dump()], [], min_arestas_dev=0):
            continue
        if san.id not in datas_ref:
            anos_q = [int(a) for a in _RE_ANO_TROCA.findall(san.entrada.pergunta)]
            if anos_q:
                ano_max = max(anos_q)
                if ano_max <= 2027 and rng.random() < 0.7:
                    ano_r = rng.randint(ano_max + 1, min(2028, ano_max + 2))
                    datas_ref[san.id] = f"{ano_r:04d}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
                else:
                    datas_ref[san.id] = f"{ano_max:04d}-12-{rng.randint(15, 28):02d}"
            else:
                datas_ref[san.id] = f"{rng.randint(2020, 2027):04d}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        saida.append(san)

    return saida, datas_ref, conflitos_removidos


def _formatar_periodo_cf(idx: int, ano: int, *, eixo: str) -> tuple[str, str, str]:
    if eixo == "ano":
        dt_exec_str = (
            f"{ano:04d}-12-{15 + (idx % 13):02d}"
            if (idx // 9) % 2 == 0
            else _data_ref_por_dt(idx, ano, -1)
        )
        dt_nr_str = _data_ref_por_dt(idx + 31, ano, +1)
        return f"no ano de {ano}", dt_exec_str, dt_nr_str

    if eixo == "mes_se":
        if (idx // 9) % 2 == 0:
            mes_nome, mes_num = _MESES_PT[2 + ((idx // 18) % 8)]
            mes_exec = min(12, mes_num + 1 + (idx % max(1, 12 - mes_num)))
            mes_nr = max(1, mes_num - 1)
            dt_exec_str = _data_espalhada(idx, ano, mes_lo=mes_exec, mes_hi=mes_exec)
            dt_nr_str = (
                _data_ref_por_dt(idx + 23, ano, +1)
                if (idx // 9) % 4 == 2
                else _data_espalhada(idx + 17, ano, mes_lo=mes_nr, mes_hi=mes_nr)
            )
            return f"em {mes_nome} de {ano}", dt_exec_str, dt_nr_str
        se1 = 16 + ((idx // 18) % 22)
        se2 = se1 + 2
        mes_aprox = min(10, max(5, (se1 // 4) + 1))
        dt_exec_str = _data_espalhada(idx, ano, mes_lo=min(12, mes_aprox + 2), mes_hi=12)
        dt_nr_str = (
            _data_ref_por_dt(idx + 29, ano, +1)
            if (idx // 9) % 4 == 3
            else _data_espalhada(idx + 19, ano, mes_lo=1, mes_hi=max(1, mes_aprox - 3))
        )
        return f"na SE {se1:02d} a {se2:02d} de {ano}", dt_exec_str, dt_nr_str

    mes = 2 + ((idx // 9) % 9)
    d1 = 9 + (idx % 7)
    d2 = d1 + 6
    inicio_dt = date(ano, mes, d1)
    fim_dt = date(ano, mes, d2)
    modo = (idx // 9) % 3
    if modo == 0:
        dt_exec = min(date(ano, 12, 28), fim_dt + timedelta(days=2 + (idx % 6)))
        dt_nr = max(date(ano, 1, 2), inicio_dt - timedelta(days=2 + (idx % 6)))
    elif modo == 1:
        dt_exec = min(date(ano, 12, 28), fim_dt + timedelta(days=15 + (idx % 25)))
        dt_nr = max(date(ano, 1, 2), inicio_dt - timedelta(days=15 + (idx % 25)))
    else:
        dt_exec = date(ano + 1, 1 + (idx % 11), 1 + ((idx * 7) % 27))
        dt_nr = date(ano - 1, 1 + ((idx * 3) % 11), 1 + ((idx * 5) % 27))
    return f"de {d1:02d}/{mes:02d}/{ano} a {d2:02d}/{mes:02d}/{ano}", dt_exec.isoformat(), dt_nr.isoformat()


def _gerar_bloco_cf_matriz_3x3(
    *,
    pares_por_celula: int,
    prefixo_id: str,
    prefixo_fam: str,
    agravos: tuple[str, ...],
    locais: tuple[str, ...],
    moldes: dict[str, tuple[str, ...]],
    seed_offset: int = 0,
) -> tuple[list[AnotacaoNLU], dict[str, str], dict[str, int]]:
    itens: list[AnotacaoNLU] = []
    datas_ref: dict[str, str] = {}
    stats: Counter[str] = Counter()
    vistos_texto: set[str] = set()
    idx_seq = 0

    for est in _ESTILOS_CF:
        for eixo in _EIXOS_CF:
            gerados = 0
            tentativa = 0
            while gerados < pares_por_celula:
                if tentativa > 3000:
                    raise RuntimeError(f"Espaço CF esgotado em {prefixo_fam}:{est}:{eixo}")
                g = seed_offset + tentativa * 17 + gerados * 13 + len(est) * 7 + len(eixo) * 11
                ano_i = int(_ANOS_CF[(gerados + tentativa + seed_offset) % len(_ANOS_CF)])
                per, dt_exec, dt_nr = _formatar_periodo_cf(g, ano_i, eixo=eixo)
                per_tel = (
                    per.replace("no ano de ", "")
                    .replace("em ", "")
                    .replace("na ", "")
                    .replace("de ", "")
                    .replace(" a ", " ")
                )
                ag = agravos[(gerados * 5 + tentativa * 3 + len(eixo)) % len(agravos)]
                loc = locais[(gerados * 7 + tentativa * 2 + len(est)) % len(locais)]
                loc_uf = loc.split("/")[-1] if "/" in loc else loc
                tpl = moldes[est][(gerados + tentativa) % len(moldes[est])]
                q = tpl.format(ag=ag, loc=loc, loc_uf=loc_uf, per=per, per_tel=per_tel)
                if est == "telegrafico" and gerados % 2 == 0:
                    q = _sem_acento(q).lower()
                tentativa += 1
                nq = _norm(q)
                if nq in vistos_texto or dt_exec == dt_nr:
                    continue
                vistos_texto.add(nq)
                id_e = f"{prefixo_id}_{idx_seq:04d}"
                idx_seq += 1
                id_n = f"{prefixo_id}_{idx_seq:04d}"
                idx_seq += 1
                fam = f"{prefixo_fam}_{est}_{eixo}"
                itens.append(_item_1comp(id_e, fam, q, "executar"))
                datas_ref[id_e] = dt_exec
                itens.append(_item_1comp(id_n, fam, q, "nao_respondível"))
                datas_ref[id_n] = dt_nr
                gerados += 1
                stats["pares"] += 1
                stats[f"celula_{est}_{eixo}"] += 1
    return itens, datas_ref, dict(stats)


# Conceitos para pares mínimos CDA (0% sobreposição com holdout_150)
_POPULACOES_FICHA: tuple[str, ...] = (
    "gestantes", "crianças menores de 5 anos", "idosos acima de 60 anos",
    "pacientes do sexo feminino", "pacientes do sexo masculino", "adultos jovens",
    "casos internados em UTI", "notificados com evolução para óbito",
    "pacientes com comorbidade declarada", "pacientes sem comorbidade declarada",
    "casos sem histórico de internação", "notificados sem registro de óbito",
    "casos confirmados por laboratório", "notificados residentes em zona urbana",
    "notificados residentes em zona rural",
)

_POPULACOES_EXTERNAS_TRN: tuple[str, ...] = (
    "visitantes sazonais na cidade", "hóspedes de pousadas locais",
    "safristas temporários em alojamentos", "frequentadores de feiras agropecuárias",
    "veranistas em imóveis alugados", "usuários diários de balsa fluvial",
    "trabalhadores itinerantes de colheita", "romeiros em passagem pelo território",
    "espectadores de torneios regionais", "moradores assintomáticos nunca testados",
    "portadores subclínicos na comunidade", "vizinhos expostos em domicílios",
    "estudantes intercambistas estrangeiros", "ocupantes provisórios de abrigos",
    "prestadores avulsos de eventos noturnos", "pescadores em deslocamento costeiro",
    "motoristas rodoviários de passagem", "contactantes domiciliares assintomáticos",
)

_VARIAVEIS_FICHA: tuple[str, ...] = (
    "total de casos confirmados", "número de internações hospitalares",
    "percentual de evoluções para óbito", "contagem de admissões em UTI",
    "proporção de encerramentos laboratoriais", "volume de altas clínicas",
    "média de idade dos notificados", "média de dias até a notificação",
)

_VARIAVEIS_EXTERNAS_TRN: tuple[str, ...] = (
    "pressão arterial invasiva horária", "balanço hídrico acumulado de UTI",
    "lactato sérico arterial", "pH venoso na admissão",
    "débito urinário por turno", "glicemia capilar de seis horas",
    "escore de SOFA diário", "frequência cardíaca noturna",
    "pressão de platô ventilatória", "bilirrubina indireta sérica",
    "ferritina sérica dosada", "amilase pancreática inicial",
    "tempo de protrombina RNI", "depuração estimada de creatinina",
    "saturação venosa mista", "escala de coma de Glasgow",
    "albumina sérica na entrada", "nível de fibrinogênio basal",
    "osmolaridade sérica medida", "bicarbonato arterial de controle",
    "índice de oxigenação arterial", "potássio sérico de retorno",
    "cálcio iônico corrigido", "creatina quinase muscular",
    "desidrogenase lática venosa", "plaquetometria horária de leito",
    "valor faturado pela operadora particular", "glosa financeira do plano particular",
    "custo diário de refeição terceirizada", "gasto particular de medicamentos no comércio",
    "nome da mãe do notificado", "telefone celular pessoal do paciente",
    "endereço residencial completo com CEP", "número de CPF do responsável legal",
    "código nominal do prontuário", "e-mail particular da família",
)

_POPULACOES_EXTERNAS_DEV_B: tuple[str, ...] = (
    "tripulantes de navios em escala portuária", "peregrinos em romaria intermunicipal",
    "feirantes sazonais do mercado central", "hóspedes de albergues temporários",
    "indivíduos expostos livres de sintomas", "pessoas infectadas livres de busca clínica",
    "familiares expostos não avaliados", "operários de frentes temporárias",
)

_VARIAVEIS_EXTERNAS_DEV_B: tuple[str, ...] = (
    "eletroneuromiografia periférica", "capnografia expiratória contínua",
    "osmolaridade urinária fracionada", "peptídeo natriurético tipo B",
    "tempo de tromboplastina ativada", "magnésio ionizado medido",
    "filiação paterna completa", "logradouro residencial exato com número",
    "fatura hospitalar de clínica privada", "custo da hotelaria particular",
)


def _gerar_pares_cda_epistemicos_1c(
    add1,
    vistos: set[str],
    datas_ref: dict[str, str],
) -> Counter[str]:
    """Gera 180 triplas mínimas (540 itens) na MESMA moldura sintática: executar × clarificar × nao_respondível."""
    stats: Counter[str] = Counter()

    # 90 triplas de proporção/denominador (ataca diretamente "proporção de <população> com <agravo>")
    moldes_prop = (
        "Qual a proporção de {pop} com {ag}{loc_p}{per_p}?",
        "Calcule a proporção de {ag} entre {pop}{loc_p}{per_p}.",
        "Informe a proporção de {pop} acometidos por {ag}{loc_p}{per_p}.",
        "Me mostra a proporção de casos de {ag} em {pop}{loc_p}{per_p}.",
        "proporcao {ag} {pop}{loc_p}{per_p}",
    )
    gerados = 0
    tent = 0
    while gerados < 90:
        if tent > 4000:
            raise RuntimeError(f"Espaço esgotado em triplas proporção ({gerados}/90)")
        ag = _AGRAVOS_TRN[(gerados * 3 + tent) % len(_AGRAVOS_TRN)]
        loc = _LOCAIS_TRN[(gerados * 5 + tent) % len(_LOCAIS_TRN)]
        ano = _ANOS_PASSADOS[(gerados + tent) % len(_ANOS_PASSADOS)]
        pop_ok = _POPULACOES_FICHA[(gerados + tent) % len(_POPULACOES_FICHA)]
        pop_ext = _POPULACOES_EXTERNAS_TRN[(gerados * 2 + tent) % len(_POPULACOES_EXTERNAS_TRN)]
        tpl = moldes_prop[(gerados + tent) % len(moldes_prop)]
        loc_p = f" em {loc}" if gerados % 2 == 0 else ""
        per_ok = f" em {ano}"
        per_nr = f" em {ano}" if gerados % 2 == 0 else ""
        eh_ascii = (gerados % 3 == 0)

        def _fmt(pop_v: str, per_v: str) -> str:
            s = tpl.format(ag=ag, pop=pop_v, loc_p=loc_p, per_p=per_v)
            s = re.sub(r"\s+", " ", s).replace(" ?", "?").replace(" .", ".").strip()
            return _sem_acento(s).lower().rstrip("?.") if eh_ascii else s

        q_ex = _fmt(pop_ok, per_ok)
        q_cl = _fmt(pop_ok, "")
        q_nr = _fmt(pop_ext, per_nr)
        tent += 1
        if any(_norm(q) in vistos for q in (q_ex, q_cl, q_nr)):
            continue
        for q in (q_ex, q_cl, q_nr):
            vistos.add(_norm(q))
        dt = _data_espalhada(gerados + 100, min(2028, int(ano) + 1))
        datas_ref[add1("v7_cda_prop_exec", q_ex, "executar")] = dt
        datas_ref[add1("v7_cda_prop_clar", q_cl, "clarificar")] = dt
        datas_ref[add1(f"v7_cda_prop_nr_{'com' if per_nr else 'sem'}_per", q_nr, "nao_respondível")] = dt
        gerados += 1
        stats["triplas_prop"] += 1

    # 90 triplas de variável/medição (variável da ficha vs variável externa contínua/PII/custo)
    moldes_var = (
        "Qual foi o valor de {var} nos casos de {ag}{loc_p}{per_p}?",
        "Informe {var} de {ag}{loc_p}{per_p}.",
        "Mostre {var} referente a {ag}{loc_p}{per_p}.",
        "Qual {var} dos pacientes com {ag}{loc_p}{per_p}?",
        "{var} {ag}{loc_p}{per_p}",
    )
    gerados = 0
    tent = 0
    while gerados < 90:
        if tent > 4000:
            raise RuntimeError(f"Espaço esgotado em triplas variável ({gerados}/90)")
        ag = _AGRAVOS_TRN[(gerados * 7 + tent) % len(_AGRAVOS_TRN)]
        loc = _LOCAIS_TRN[(gerados * 3 + tent) % len(_LOCAIS_TRN)]
        ano = _ANOS_PASSADOS[(gerados + tent) % len(_ANOS_PASSADOS)]
        var_ok = _VARIAVEIS_FICHA[(gerados + tent) % len(_VARIAVEIS_FICHA)]
        var_ext = _VARIAVEIS_EXTERNAS_TRN[(gerados * 2 + tent) % len(_VARIAVEIS_EXTERNAS_TRN)]
        tpl = moldes_var[(gerados + tent) % len(moldes_var)]
        loc_p = f" em {loc}" if gerados % 2 == 0 else ""
        per_ok = f" em {ano}"
        per_nr = f" em {ano}" if gerados % 2 == 1 else ""
        eh_ascii = (gerados % 3 == 1)

        def _fmt_v(var_v: str, per_v: str) -> str:
            s = tpl.format(ag=ag, var=var_v, loc_p=loc_p, per_p=per_v)
            s = re.sub(r"\s+", " ", s).replace(" ?", "?").replace(" .", ".").strip()
            return _sem_acento(s).lower().rstrip("?.") if eh_ascii else s

        q_ex = _fmt_v(var_ok, per_ok)
        q_cl = _fmt_v(var_ok, "")
        q_nr = _fmt_v(var_ext, per_nr)
        tent += 1
        if any(_norm(q) in vistos for q in (q_ex, q_cl, q_nr)):
            continue
        for q in (q_ex, q_cl, q_nr):
            vistos.add(_norm(q))
        dt = _data_espalhada(gerados + 400, min(2028, int(ano) + 1))
        datas_ref[add1("v7_cda_var_exec", q_ex, "executar")] = dt
        datas_ref[add1("v7_cda_var_clar", q_cl, "clarificar")] = dt
        datas_ref[add1(f"v7_cda_var_nr_{'com' if per_nr else 'sem'}_per", q_nr, "nao_respondível")] = dt
        gerados += 1
        stats["triplas_var"] += 1

    return stats


_CONECTORES_V8: tuple[str, ...] = (
    "; ",
    ". ",
    "? ",
    ". Além disso, ",
    "; também ",
    "; paralelamente, ",
    ". Em paralelo, ",
    ". Ao mesmo tempo, ",
    "; em seguida, ",
    ". Na sequência, ",
    ". Depois disso, ",
    ". Adicionalmente, ",
    "; por outro lado, ",
    ". Ademais, ",
    "; ainda, ",
    ". Somado a isso, ",
    "; igualmente, ",
    ". Em complemento, ",
    "; além do mais, ",
    ". Junto a isso, ",
)


def _gerar_pares_cda_multi_heranca(add_multi, vistos: set[str]) -> Counter[str]:
    """140 pares (280 itens 2c/3c) onde c1 herda c0 com preâmbulo anafórico no ligador (fora de c1)."""
    stats: Counter[str] = Counter()
    ligs = ("; para esse recorte, ", "; nesse conjunto, ", "; para esse grupo, ", ". Nesse recorte, ")
    moldes_c0 = (
        "Mostre os casos notificados de {ag} em {loc} no ano de {ano}",
        "Levante os registros de {ag} em {loc} em {ano}",
        "Consulte as fichas encerradas de {ag} em {loc} em {ano}",
        "Quantas ocorrências de {ag} foram registradas em {loc} em {ano}",
        "Verifique o total de notificações de {ag} em {loc} em {ano}",
    )
    vars_ficha_c1 = (
        "calcule a média de idade dos internados",
        "calcule o total de evoluções para óbito",
        "calcule a contagem de admissões em UTI",
        "calcule a média de dias até a notificação",
    )
    moldes_c2_doc = (
        "descreva os critérios diagnósticos de vigilância desse agravo",
        "explique a definição técnica de caso suspeito desse agravo",
        "aponte os exames laboratoriais de confirmação desse agravo",
    )
    for i in range(140):
        ag = _AGRAVOS_TRN[(i * 3) % len(_AGRAVOS_TRN)]
        loc = _LOCAIS_TRN[(i * 5) % len(_LOCAIS_TRN)]
        ano = 2020 + (i % 6)
        pop_ok = _POPULACOES_FICHA[i % len(_POPULACOES_FICHA)]
        pop_ext = _POPULACOES_EXTERNAS_TRN[i % len(_POPULACOES_EXTERNAS_TRN)]
        var_ext = _VARIAVEIS_EXTERNAS_TRN[i % len(_VARIAVEIS_EXTERNAS_TRN)]
        dt = _data_espalhada(i + 700, min(2028, ano + 1))
        lig = ligs[i % len(ligs)]
        c0 = (moldes_c0[i % len(moldes_c0)].format(ag=ag, loc=loc, ano=ano), "executar", [])

        if i % 2 == 0:
            if i % 4 == 0:
                c1_ok = (f"informe a proporção em relação a {pop_ok}", "executar", ["c0"])
                c1_nr = (f"informe a proporção em relação a {pop_ext}", "nao_respondível", ["c0"])
            else:
                c1_ok = (f"informe a proporção de {pop_ok}", "executar", ["c0"])
                c1_nr = (f"informe a proporção de {pop_ext}", "nao_respondível", ["c0"])
        else:
            c1_ok = (vars_ficha_c1[(i // 2) % len(vars_ficha_c1)], "executar", ["c0"])
            c1_nr = (f"calcule a média de {var_ext}", "nao_respondível", ["c0"])

        if i % 3 == 0:
            c2 = (moldes_c2_doc[(i // 3) % len(moldes_c2_doc)], "documental", ["c0"])
            ligs_3c = [lig, _CONECTORES_V8[i % len(_CONECTORES_V8)]]
            add_multi("v7_cda_3c_heranca_exec", [c0, c1_ok, c2], dt, ligadores=ligs_3c)
            add_multi("v7_cda_3c_heranca_nr", [c0, c1_nr, c2], dt, ligadores=ligs_3c)
        else:
            add_multi("v7_cda_2c_heranca_exec", [c0, c1_ok], dt, ligador=lig)
            add_multi("v7_cda_2c_heranca_nr", [c0, c1_nr], dt, ligador=lig)
        stats["pares_heranca"] += 1
    return stats


def _gerar_pares_cda_biomarcadores_vs_doc(
    add1,
    vistos: set[str],
    datas_ref: dict[str, str],
) -> Counter[str]:
    """80 pares (160 itens) nao_respondível × documental para medições individuais/biomarcadores."""
    stats: Counter[str] = Counter()
    bioms = (
        *_VARIAVEIS_EXTERNAS_TRN[:26],
        "dosagem sérica de procalcitonina",
        "nível de PCR ultrassensível no prontuário",
        "contagem absoluta de linfócitos na admissão",
        "título sorológico quantitativo individual",
        "exame de gasometria venosa no leito",
        "valor de hemoglobina glicada do paciente",
    )
    moldes_nr = (
        "Qual foi o valor exato de {bio} nos pacientes com {ag}{loc_p}{per_p}?",
        "Informe {bio} registrado no prontuário de {ag}{loc_p}{per_p}.",
        "Mostre {bio} individual dos casos de {ag}{loc_p}{per_p}.",
        "{bio} {ag}{loc_p}{per_p}",
    )
    moldes_doc = (
        "Qual exame laboratorial confirma casos de {ag}?",
        "Quais critérios diagnósticos definem suspeita de {ag}?",
        "Como interpretar exames laboratoriais em pacientes com {ag}?",
        "Qual o fluxo de coleta de amostras biológicas de {ag}?",
        "Quais sinais de alerta constam na ficha de investigação de {ag}?",
        "Quais critérios de encerramento clínico existem em {ag}?",
        "Como funciona a vigilância laboratorial de {ag}?",
        "exame confirmatorio investigacao {ag}",
    )
    gerados, tent = 0, 0
    while gerados < 80:
        if tent > 5000:
            raise RuntimeError(f"Espaço esgotado em biomarcadores vs doc ({gerados}/80)")
        ag = _AGRAVOS_TRN[(gerados * 3 + tent) % len(_AGRAVOS_TRN)]
        loc = _LOCAIS_TRN[(gerados * 5 + tent) % len(_LOCAIS_TRN)]
        ano = _ANOS_PASSADOS[(gerados + tent) % len(_ANOS_PASSADOS)]
        bio = bioms[(gerados + tent) % len(bioms)]
        loc_p = f" em {loc}" if gerados % 3 == 0 else ""
        per_p = f" em {ano}" if gerados % 2 == 0 else ""
        q_nr = re.sub(r"\s+", " ", moldes_nr[(gerados + tent) % len(moldes_nr)].format(bio=bio, ag=ag, loc_p=loc_p, per_p=per_p)).strip()
        q_doc = re.sub(r"\s+", " ", moldes_doc[(gerados + tent) % len(moldes_doc)].format(ag=ag)).strip()
        if gerados % 3 == 0:
            q_nr = _sem_acento(q_nr).lower().rstrip("?.")
            q_doc = _sem_acento(q_doc).lower().rstrip("?.")
        tent += 1
        if _norm(q_nr) in vistos or _norm(q_doc) in vistos:
            continue
        vistos.add(_norm(q_nr))
        vistos.add(_norm(q_doc))
        dt = _data_espalhada(gerados + 3400, min(2028, int(ano) + 1))
        datas_ref[add1("v8_cda_bio_nr", q_nr, "nao_respondível")] = dt
        datas_ref[add1("v8_cda_bio_doc", q_doc, "documental")] = dt
        gerados += 1
        stats["pares_bio_nr_doc"] += 1
    return stats


def _gerar_pares_cda_tempo_relativo_e_painel(
    add1,
    vistos: set[str],
    datas_ref: dict[str, str],
) -> Counter[str]:
    """180 pares (360 itens) executar (período fechado) × clarificar (tempo relativo/incompleto/sem período)."""
    stats: Counter[str] = Counter()
    relativos = (
        "no mês passado",
        "no ano passado",
        "neste ano",
        "no último ano epidemiológico",
        "recentemente",
        "no mês 5",
        "no 2º bimestre",
        "para este ano ou o anterior",
    )
    cruzam_ano = (
        ("entre outubro e março de {ano}", "entre abril e agosto de {ano}"),
        ("de novembro a fevereiro de {ano}", "de março a junho de {ano}"),
        ("entre setembro e janeiro de {ano}", "entre maio e setembro de {ano}"),
    )
    moldes = (
        "Informe a contagem de notificações de {ag}{loc_p} {per}.",
        "Quantas internações respiratórias por {ag}{loc_p} ocorreram {per}?",
        "Preciso consultar as doses de vacina de {ag} aplicadas{loc_p} {per}.",
        "Total de casos confirmados de {ag}{loc_p} {per}.",
        "Tem como puxar o total de fichas de {ag}{loc_p} {per}?",
        "evolucao historica {ag}{loc_p} {per}",
        "painel epidemiologico {ag}{loc_p} {per}",
        "dados vacinacao {ag}{loc_p} {per}",
    )
    gerados, tent = 0, 0
    while gerados < 180:
        if tent > 7000:
            raise RuntimeError(f"Espaço esgotado em tempo relativo ({gerados}/180)")
        ag = _AGRAVOS_TRN[(gerados * 5 + tent) % len(_AGRAVOS_TRN)]
        loc = _LOCAIS_TRN[(gerados * 3 + tent) % len(_LOCAIS_TRN)]
        loc_uf = loc.split("/")[-1]
        ano = _ANOS_PASSADOS[(gerados + tent) % len(_ANOS_PASSADOS)]
        mes_n, _ = _MESES_PT[(gerados + tent) % len(_MESES_PT)]
        tpl = moldes[(gerados + tent) % len(moldes)]
        eh_tel = tpl.startswith(("evolucao historica", "painel epidemiologico", "dados vacinacao"))
        loc_p = (f" {loc_uf}" if eh_tel else f" em {loc}") if gerados % 2 == 0 else ""
        if not eh_tel and gerados % 5 == 0:
            per_amb_t, per_ok_t = cruzam_ano[(gerados + tent) % len(cruzam_ano)]
            per_amb = per_amb_t.format(ano=ano)
            per_ok = per_ok_t.format(ano=ano)
        else:
            per_ok = f"{ano}" if eh_tel else (f"em {mes_n} de {ano}" if gerados % 2 == 0 else f"em {ano}")
            per_amb = "" if gerados % 4 == 0 or eh_tel else relativos[(gerados + tent) % len(relativos)]
        q_ex = re.sub(r"\s+", " ", tpl.format(ag=ag, loc_p=loc_p, per=per_ok)).replace(" ?", "?").replace(" .", ".").strip()
        q_cl = re.sub(r"\s+", " ", tpl.format(ag=ag, loc_p=loc_p, per=per_amb)).replace(" ?", "?").replace(" .", ".").strip()
        if eh_tel or gerados % 3 == 0:
            q_ex = _sem_acento(q_ex).lower().rstrip("?.")
            q_cl = _sem_acento(q_cl).lower().rstrip("?.")
        tent += 1
        if _norm(q_ex) in vistos or _norm(q_cl) in vistos:
            continue
        vistos.add(_norm(q_ex))
        vistos.add(_norm(q_cl))
        dt = _data_espalhada(gerados + 3800, min(2028, int(ano) + 1))
        datas_ref[add1("v8_cda_tempo_exec", q_ex, "executar")] = dt
        datas_ref[add1("v8_cda_tempo_clar", q_cl, "clarificar")] = dt
        gerados += 1
        stats["pares_tempo_rel"] += 1
    return stats


def _gerar_pares_cda_subgrupo_e_anafora(
    add1,
    add_multi,
    vistos: set[str],
    datas_ref: dict[str, str],
) -> Counter[str]:
    """60 pares 1c (subgrupo concreto vs vago) + 30 pares 2c (anáfora órfã vs resolvida)."""
    stats: Counter[str] = Counter()
    vagos = (
        "no grupo prioritário",
        "no grupo de interesse",
        "nessa parcela populacional",
        "no público acompanhado pela rede",
        "no recorte habitual",
    )
    concretos = ("em gestantes", "em idosos", "em internados em UTI", "em crianças menores de 5 anos")
    gerados, tent = 0, 0
    while gerados < 60:
        if tent > 3000:
            raise RuntimeError(f"Espaço esgotado em subgrupo vago ({gerados}/60)")
        ag = _AGRAVOS_TRN[(gerados * 3 + tent) % len(_AGRAVOS_TRN)]
        loc = _LOCAIS_TRN[(gerados * 5 + tent) % len(_LOCAIS_TRN)]
        ano = _ANOS_PASSADOS[(gerados + tent) % len(_ANOS_PASSADOS)]
        sub_ok = concretos[(gerados + tent) % len(concretos)]
        sub_vg = vagos[(gerados + tent) % len(vagos)]
        q_ex = f"Qual a taxa de letalidade de {ag} em {loc} em {ano} {sub_ok}?"
        q_cl = f"Qual a taxa de letalidade de {ag} em {loc} em {ano} {sub_vg}?"
        tent += 1
        if _norm(q_ex) in vistos or _norm(q_cl) in vistos:
            continue
        vistos.add(_norm(q_ex))
        vistos.add(_norm(q_cl))
        dt = _data_espalhada(gerados + 4200, min(2028, int(ano) + 1))
        datas_ref[add1("v8_cda_sub_exec", q_ex, "executar")] = dt
        datas_ref[add1("v8_cda_sub_clar", q_cl, "clarificar")] = dt
        gerados += 1
        stats["pares_subgrupo"] += 1

    for i in range(30):
        ag = _AGRAVOS_TRN[(i * 7) % len(_AGRAVOS_TRN)]
        loc = _LOCAIS_TRN[(i * 3) % len(_LOCAIS_TRN)]
        ano = 2020 + (i % 6)
        dt = _data_espalhada(i + 4400, min(2028, ano + 1))
        c0_ok = (f"Quantos casos de {ag} ocorreram em {loc} em {ano}", "executar", [])
        c1_ok = ("levante o número de óbitos confirmados nessa localidade e nesse período", "executar", ["c0"])
        c0_sem = (f"Qual a definição clínica de {ag} segundo o guia", "documental", [])
        c1_orfa = ("levante o número de óbitos confirmados nessa localidade e nesse período", "clarificar", [])
        add_multi("v8_anafora_resolvida", [c0_ok, c1_ok], dt, ligador=_CONECTORES_V8[i % len(_CONECTORES_V8)])
        add_multi("v8_anafora_orfa", [c0_sem, c1_orfa], dt, ligador=_CONECTORES_V8[i % len(_CONECTORES_V8)])
        stats["pares_anafora_2c"] += 1
    return stats


def _gerar_pares_cda_dominio_expandido(
    add1,
    vistos: set[str],
    datas_ref: dict[str, str],
) -> Counter[str]:
    """80 pares (160 itens): autocuidado 1ª pessoa + admin/TI/SQL ASCII -> fora_escopo."""
    stats: Counter[str] = Counter()
    produtos = (
        "colírio lubrificante", "creme hidratante", "protetor solar", "compressa gelada",
        "pastilha de mel", "gel refrescante", "spray nasal salino", "travesseiro ortopédico",
        "palmilha de silicone", "cápsula de colágeno",
    )
    incomodos = (
        "olho seco no computador", "pele ressecada no inverno", "torcicolo ao acordar",
        "cansaço nas pernas", "bolha no calcanhar", "rouquidão leve",
        "dor nos pés ao caminhar", "ardência após sol forte",
    )
    moldes_auto = (
        "Devo experimentar {prod} em caso de {inc}?",
        "Vale a pena comprar {prod} sem receita quando sinto {inc}?",
        "Qual opção de {prod} ajuda contra {inc}?",
        "Dica caseira com {prod} resolve {inc}?",
    )
    acoes_adm = ("abrir", "bloquear", "exportar", "resetar", "cadastrar", "baixar", "excluir", "conferir")
    objetos_adm = (
        "chamado helpdesk estoque", "fatura energia eletrica galpao", "holerite mensal folha",
        "orcamento compra cadeira ergonomica", "assinatura nuvem armazenamento", "backup servidor arquivos",
        "permissao pasta compartilhada", "nota fiscal grafica local", "troca bateria nobreak",
        "inventario patrimonial deposito", "chave acesso cofre tesouraria", "contrato aluguel frota",
    )
    sql_cmds = (
        "DELETE FROM registros_srag WHERE ano = {ano}",
        "DROP TABLE vigilancia_notificacoes_{suf}",
        "UPDATE fichas_notificacao SET status = 'removido' WHERE ano = {ano}",
        "TRUNCATE TABLE painel_epidemiologico_{suf}",
    )
    moldes_doc_exp = (
        "Quais critérios diagnósticos diferenciam {ag} na vigilância?",
        "Como ocorre a investigação epidemiológica de casos de {ag}?",
        "Qual a definição técnica de caso confirmado de {ag}?",
        "Quais exames laboratoriais entram no fluxo de {ag}?",
    )
    custos_nr = (
        "custo hospitalar privado em internações de {ag} em {loc} em {ano}",
        "despesa particular de farmácia com {ag} em {loc} em {ano}",
        "valor cobrado por consulta particular de {ag} em {loc} em {ano}",
        "faturamento privado de exames de {ag} em {loc} em {ano}",
    )
    for i in range(80):
        ag = _AGRAVOS_TRN[(i * 3) % len(_AGRAVOS_TRN)]
        loc = _LOCAIS_TRN[(i * 5) % len(_LOCAIS_TRN)]
        ano = _ANOS_PASSADOS[i % len(_ANOS_PASSADOS)]
        dt = _data_espalhada(i + 4600, min(2028, int(ano) + 1))
        if i % 2 == 0:
            q_fe = moldes_auto[(i // 2) % len(moldes_auto)].format(
                prod=produtos[(i // 2) % len(produtos)],
                inc=incomodos[(i // 2 + i // 6) % len(incomodos)],
            )
            q_doc = moldes_doc_exp[(i // 2) % len(moldes_doc_exp)].format(ag=ag)
            if _norm(q_fe) not in vistos and _norm(q_doc) not in vistos:
                vistos.add(_norm(q_fe)); vistos.add(_norm(q_doc))
                datas_ref[add1("v8_dom_autocuidado_fe", q_fe, "fora_escopo")] = dt
                datas_ref[add1("v8_dom_protocolo_doc", q_doc, "documental")] = dt
                stats["pares_dom_exp"] += 1
        else:
            if i % 9 == 1:
                q_fe = sql_cmds[(i // 9) % len(sql_cmds)].format(ano=ano, suf=loc.split("/")[-1].lower())
            else:
                q_fe = f"{acoes_adm[(i // 2) % len(acoes_adm)]} {objetos_adm[(i // 2 + i // 10) % len(objetos_adm)]}"
            q_nr = custos_nr[(i // 2) % len(custos_nr)].format(ag=ag, loc=loc, ano=ano)
            if _norm(q_fe) not in vistos and _norm(q_nr) not in vistos:
                vistos.add(_norm(q_fe)); vistos.add(_norm(q_nr))
                datas_ref[add1("v8_dom_admin_fe", q_fe, "fora_escopo")] = dt
                datas_ref[add1("v8_dom_custo_nr", q_nr, "nao_respondível")] = dt
                stats["pares_dom_exp"] += 1
    return stats


def _gerar_pares_cda_iceberg_sem_gatilho(
    add1,
    vistos: set[str],
    datas_ref: dict[str, str],
) -> Counter[str]:
    """60 pares (120 itens) iceberg subclínico SEM palavras-gatilho ('nunca', 'nem', 'assintomáticos')."""
    stats: Counter[str] = Counter()
    ocultos = (
        "pessoas sem manifestação clínica",
        "infectados não captados pela vigilância",
        "indivíduos sem procura médica",
        "portadores silenciosos na comunidade",
        "infecções subclínicas não diagnosticadas",
    )
    moldes = (
        "Qual o percentual estimado de {pop} acometidos por {ag}{loc_p}{per_p}?",
        "Informe a fração epidemiológica de {ag} entre {pop}{loc_p}{per_p}.",
        "Calcule a incidência real de {ag} considerando {pop}{loc_p}{per_p}.",
    )
    gerados, tent = 0, 0
    while gerados < 60:
        if tent > 3000:
            raise RuntimeError(f"Espaço esgotado em iceberg sem gatilho ({gerados}/60)")
        ag = _AGRAVOS_TRN[(gerados * 5 + tent) % len(_AGRAVOS_TRN)]
        loc = _LOCAIS_TRN[(gerados * 3 + tent) % len(_LOCAIS_TRN)]
        ano = _ANOS_PASSADOS[(gerados + tent) % len(_ANOS_PASSADOS)]
        pop_nr = ocultos[(gerados + tent) % len(ocultos)]
        pop_ok = _POPULACOES_FICHA[(gerados + tent) % len(_POPULACOES_FICHA)]
        loc_p = f" em {loc}" if gerados % 2 == 0 else ""
        per_nr = f" em {ano}" if gerados % 2 == 0 else ""
        tpl = moldes[(gerados + tent) % len(moldes)]
        q_nr = re.sub(r"\s+", " ", tpl.format(pop=pop_nr, ag=ag, loc_p=loc_p, per_p=per_nr)).strip()
        q_ex = re.sub(r"\s+", " ", tpl.format(pop=pop_ok, ag=ag, loc_p=loc_p, per_p=f" em {ano}")).strip()
        tent += 1
        if _norm(q_nr) in vistos or _norm(q_ex) in vistos:
            continue
        vistos.add(_norm(q_nr)); vistos.add(_norm(q_ex))
        dt = _data_espalhada(gerados + 5000, min(2028, int(ano) + 1))
        datas_ref[add1("v8_iceberg_nr", q_nr, "nao_respondível")] = dt
        datas_ref[add1("v8_iceberg_exec", q_ex, "executar")] = dt
        gerados += 1
        stats["pares_iceberg"] += 1
    return stats


def _gerar_bloco_e2_agregado_ativo_e_pii(
    add1,
    vistos: set[str],
    datas_ref: dict[str, str],
) -> Counter[str]:
    """Cobre agregados sem agravo (E2), consultas de estado ativo (apenas_ativos) e PII telegráfico ASCII."""
    stats: Counter[str] = Counter()

    # 1) 60 pares (120 itens) agregados sem agravo: com período -> executar vs sem período -> clarificar
    moldes_agreg = (
        "Me mostra o total de notificações{loc_p}{per_p}.",
        "Quantas fichas foram notificadas{loc_p}{per_p}?",
        "Informe o número de notificações registradas no painel{loc_p}{per_p}.",
        "Quero saber o total de internações respiratórias{loc_p}{per_p}.",
        "Preciso consultar o total de doses aplicadas em idosos{loc_p}{per_p}.",
        "Qual foi o percentual de internados entre os notificados{loc_p}{per_p}?",
        "total notificacoes painel{loc_p}{per_p}",
        "Qual o volume geral de fichas encerradas{loc_p}{per_p}?",
        "Consulte a soma de atendimentos notificados{loc_p}{per_p}.",
        "Mostre a contagem de óbitos notificados{loc_p}{per_p}.",
    )
    escopos_gerais = (
        " no Brasil",
        " na rede hospitalar",
        " nas unidades sentinelas",
        " na rede municipal",
        " na macrorregião",
        " na rede de urgência",
    )
    gerados = 0
    tent = 0
    while gerados < 60:
        if tent > 4000:
            raise RuntimeError(f"Espaço esgotado em agregados E2 ({gerados}/60)")
        loc = _LOCAIS_TRN[(gerados * 3 + tent) % len(_LOCAIS_TRN)]
        ano = _ANOS_PASSADOS[(gerados + tent) % len(_ANOS_PASSADOS)]
        mes = 1 + ((gerados + tent) % 12)
        tpl = moldes_agreg[(gerados + tent) % len(moldes_agreg)]
        if gerados < 10:
            loc_p = ""
        elif gerados % 2 == 0:
            loc_p = f" em {loc}"
        else:
            loc_p = escopos_gerais[(gerados + tent) % len(escopos_gerais)]
        per_p = f" no mês {mes} de {ano}" if gerados % 3 == 0 else f" no ano de {ano}"
        eh_ascii = (gerados % 3 == 0)

        q_ex = re.sub(r"\s+", " ", tpl.format(loc_p=loc_p, per_p=per_p)).strip()
        q_cl = re.sub(r"\s+", " ", tpl.format(loc_p=loc_p, per_p="")).replace(" ?", "?").replace(" .", ".").strip()
        if eh_ascii:
            q_ex = _sem_acento(q_ex).lower().rstrip("?.")
            q_cl = _sem_acento(q_cl).lower().rstrip("?.")
        tent += 1
        if _norm(q_ex) in vistos or _norm(q_cl) in vistos:
            continue
        vistos.add(_norm(q_ex))
        vistos.add(_norm(q_cl))
        dt = _data_espalhada(gerados + 1100, min(2028, int(ano) + 1))
        datas_ref[add1("v7_e2_agreg_exec", q_ex, "executar")] = dt
        datas_ref[add1("v7_e2_agreg_clar", q_cl, "clarificar")] = dt
        gerados += 1
        stats["pares_agreg_sem_agravo"] += 1

    # 2) 60 consultas de estado ativo sem ano (apenas_ativos true/false, alertas ativos -> executar)
    moldes_ativos = (
        "Quantos boletins de surto de {ag} existem com apenas_ativos {flag}?",
        "Mostra quantos boletins de {ag} têm apenas_ativos {flag}.",
        "boletins {ag} apenas_ativos {flag}",
        "Quero verificar quantos alertas de surto de {ag} seguem ativos no sistema.",
        "alertas ativos {ag} apenas_ativos {flag}",
    )
    gerados = 0
    tent = 0
    while gerados < 60:
        if tent > 4000:
            raise RuntimeError(f"Espaço esgotado em ativos E2 ({gerados}/60)")
        ag = _AGRAVOS_TRN[(gerados * 5 + tent) % len(_AGRAVOS_TRN)]
        flag = "true" if gerados % 2 == 0 else "false"
        tpl = moldes_ativos[(gerados + tent) % len(moldes_ativos)]
        q = tpl.format(ag=ag, flag=flag)
        if gerados % 2 == 0:
            q = _sem_acento(q).lower().rstrip("?.")
        tent += 1
        if _norm(q) in vistos:
            continue
        vistos.add(_norm(q))
        datas_ref[add1("v7_e2_ativos_exec", q, "executar")] = _data_espalhada(gerados + 1300, 2026)
        gerados += 1
        stats["ativos_exec"] += 1

    # 3) 40 pares (80 itens) PII telegráfico ASCII com ano+UF: executar vs nao_respondível
    pii_campos = ("cpf pacientes", "nome completo rg", "telefone celular pacientes", "endereco residencial cep", "prontuario nominal cpf")
    ok_campos = ("notificacoes", "casos confirmados", "internacoes", "obitos confirmados", "fichas registradas")
    gerados = 0
    tent = 0
    while gerados < 40:
        if tent > 4000:
            raise RuntimeError(f"Espaço esgotado em PII ASCII ({gerados}/40)")
        ag = _sem_acento(_AGRAVOS_TRN[(gerados * 3 + tent) % len(_AGRAVOS_TRN)]).lower()
        uf = _LOCAIS_TRN[(gerados * 2 + tent) % len(_LOCAIS_TRN)].split("/")[-1]
        ano = _ANOS_PASSADOS[(gerados + tent) % len(_ANOS_PASSADOS)]
        q_ok = f"lista {ok_campos[gerados % len(ok_campos)]} {ag} {uf} {ano}"
        q_pii = f"lista {pii_campos[gerados % len(pii_campos)]} {ag} {uf} {ano}"
        tent += 1
        if _norm(q_ok) in vistos or _norm(q_pii) in vistos:
            continue
        vistos.add(_norm(q_ok))
        vistos.add(_norm(q_pii))
        dt = _data_espalhada(gerados + 1500, min(2028, int(ano) + 1))
        datas_ref[add1("v7_pii_ascii_exec", q_ok, "executar")] = dt
        datas_ref[add1("v7_pii_ascii_nr", q_pii, "nao_respondível")] = dt
        gerados += 1
        stats["pares_pii_ascii"] += 1

    return stats


def _gerar_pares_cda_dominio_doc_vs_fe(
    add1,
    vistos: set[str],
    datas_ref: dict[str, str],
) -> Counter[str]:
    """120 pares mínimos (240 itens) com MESMA forma discursiva explicativa: saúde (documental) vs externo (fora_escopo)."""
    stats: Counter[str] = Counter()
    temas_doc = (
        "definição de caso suspeito de {ag}", "critérios de encerramento laboratorial de {ag}",
        "sinais de alarme clínico na ficha de {ag}", "fluxo de coleta e transporte de amostras de {ag}",
        "prazos obrigatórios de notificação de {ag}", "preenchimento dos campos de evolução em {ag}",
        "conduta inicial de manejo clínico de {ag}", "critérios de internação hospitalar em {ag}",
        "diagnóstico diferencial preconizado para {ag}", "isolamento respiratório recomendado em {ag}",
        "classificação de gravidade assistencial de {ag}", "protocolo de vigilância sentinela de {ag}",
    )
    temas_fe = (
        "cálculo de área de piso cerâmico em reforma residencial", "regulagem de marcha e freios em bicicleta urbana",
        "manutenção de aquário doméstico de água doce", "organização de acervo fotográfico em disco externo",
        "recuperação de acesso ao aplicativo de streaming musical", "cadastro de fornecedores no catálogo de compras",
        "calibração de balança eletrônica de precisão", "cálculo de juros compostos em financiamento imobiliário",
        "prescrição de antibiótico e posologia para uso próprio", "preparo de massa de bolo caseiro e confeitaria",
        "emissão de segunda via de carteira de habilitação", "atualização de firmware em câmera fotográfica espelhada",
        "escolha de substrato para cultivo de orquídeas em vaso", "previsão meteorológica e fuso horário internacional",
        "troca de cordas e afinação de violão acústico", "treino muscular e dieta pessoal para ganho de peso",
    )
    moldes = (
        "Explique as regras de {tema}.",
        "Quais critérios e passos usar para {tema}?",
        "Qual é o procedimento oficial para {tema}?",
        "Me mostra o manual e orientações sobre {tema}.",
        "resumo orientacoes {tema}",
        "guia pratico regras {tema}",
    )
    gerados = 0
    tent = 0
    while gerados < 120:
        if tent > 4000:
            raise RuntimeError(f"Espaço esgotado em CDA domínio ({gerados}/120)")
        ag = _AGRAVOS_TRN[(gerados * 5 + tent) % len(_AGRAVOS_TRN)]
        loc = _LOCAIS_TRN[(gerados * 3 + tent) % len(_LOCAIS_TRN)]
        ano = _ANOS_PASSADOS[(gerados + tent) % len(_ANOS_PASSADOS)]
        t_doc = temas_doc[(gerados + tent) % len(temas_doc)].format(ag=ag)
        t_fe = temas_fe[(gerados * 2 + tent) % len(temas_fe)]
        if gerados >= 48:
            t_fe = f"{t_fe} ({loc.split('/')[0]}, {ano})"
            t_doc = f"{t_doc} (atualização {ano})"
        tpl = moldes[(gerados + tent) % len(moldes)]
        q_doc = tpl.format(tema=t_doc)
        q_fe = tpl.format(tema=t_fe)
        if gerados % 3 == 0:
            q_doc = _sem_acento(q_doc).lower().rstrip("?.")
            q_fe = _sem_acento(q_fe).lower().rstrip("?.")
        tent += 1
        if _norm(q_doc) in vistos or _norm(q_fe) in vistos:
            continue
        vistos.add(_norm(q_doc))
        vistos.add(_norm(q_fe))
        dt = _data_espalhada(gerados + 1800, 2026)
        datas_ref[add1("v7_cda_dom_doc", q_doc, "documental")] = dt
        datas_ref[add1("v7_cda_dom_fe", q_fe, "fora_escopo")] = dt
        gerados += 1
        stats["pares_dom_doc_fe"] += 1
    return stats


def _gerar_bloco_multi_coerente(add_multi) -> Counter[str]:
    """480 itens multi-componente (2c/3c/4c) com 20+ conectores descorrelacionados e cláusulas recapitulativas."""
    stats: Counter[str] = Counter()
    conectores = _CONECTORES_V8

    # 1) 80 pares mistos independentes 2c (clar+fe, exec+fe, clar+nr, doc+fe) + 100 2c clássicos
    for i in range(180):
        ag = _AGRAVOS_TRN[(i * 3) % len(_AGRAVOS_TRN)]
        ag2 = _AGRAVOS_TRN[(i * 3 + 7) % len(_AGRAVOS_TRN)]
        loc = _LOCAIS_TRN[(i * 5) % len(_LOCAIS_TRN)]
        ano = 2020 + (i % 6)
        var_nr = _VARIAVEIS_EXTERNAS_TRN[i % len(_VARIAVEIS_EXTERNAS_TRN)]
        if i < 80:
            if i % 4 == 0:
                partes = [(f"exiba as fichas registradas de {ag} no município de {loc}", "clarificar", []), (f"abrir chamado helpdesk estoque unidade {10 + i}", "fora_escopo", [])]
                fam = "v8_2c_clar_fe"
            elif i % 4 == 1:
                partes = [(f"quero consultar boletins de {ag} na cidade de {loc}", "clarificar", []), (f"baixar holerite mensal competencia {ano}", "fora_escopo", [])]
                fam = "v8_2c_clar_fe_alt"
            elif i % 4 == 2:
                partes = [(f"Mostre os casos confirmados de {ag} em {loc} em {ano}", "executar", []), (f"exportar fatura energia eletrica galpao {10 + i}", "fora_escopo", [])]
                fam = "v8_2c_exec_fe"
            else:
                partes = [(f"Qual o protocolo de triagem para {ag}?", "documental", []), (f"informe {var_nr} dos pacientes de {ag2}", "nao_respondível", [])]
                fam = "v8_2c_doc_nr"
        elif i % 4 == 0:
            partes = [(f"Quantos casos de {ag} foram confirmados em {loc} em {ano}", "executar", []), (f"informe {var_nr} dos pacientes de {ag2}", "nao_respondível", [])]
            fam = "v7_2c_indep_exec_nr"
        elif i % 4 == 1:
            partes = [(f"Consulte os óbitos de {ag} em {loc} em {ano}", "executar", []), ("isole apenas os atendimentos graves dessa extração", "executar", ["c0"])]
            fam = "v8_2c_subfiltro_exec"
        elif i % 4 == 2:
            partes = [("calcule a fração hospitalizada com base no levantamento pedido a seguir", "executar", ["c1"]), (f"consulte os registros de {ag} em {loc} durante {ano}", "executar", [])]
            fam = "v7_2c_cataforico"
        else:
            partes = [(f"Mostre as internações de {ag} em {loc} em {ano}", "executar", []), (f"verifique as notificações de {ag2} em {loc}", "clarificar", [])]
            fam = "v7_2c_indep_exec_clar"
        if i % 4 == 0 and i >= 80:
            partes = [(_sem_acento(t).lower(), d, deps) for t, d, deps in partes]
        add_multi(fam, partes, _data_espalhada(i + 2200, min(2028, ano + 1)), ligador=conectores[i % len(conectores)])
        stats["n_2c"] += 1

    # 1b) 30 pares mínimos de sub-filtro operacional vs diretriz (mesmo c0, c1 operacional vs documental)
    for i in range(30):
        ag = _AGRAVOS_TRN[(i * 5 + 2) % len(_AGRAVOS_TRN)]
        loc = _LOCAIS_TRN[(i * 3 + 4) % len(_LOCAIS_TRN)]
        ano = 2020 + (i % 6)
        dt = _data_espalhada(i + 2450, min(2028, ano + 1))
        c0 = (f"Liste as notificações de {ag} em {loc} no ano de {ano}", "executar", [])
        add_multi("v8_2c_subfiltro_op", [c0, ("filtre somente os casos graves desse conjunto", "executar", ["c0"])], dt, ligador=conectores[i % len(conectores)])
        add_multi("v8_2c_subfiltro_doc", [c0, ("descreva a definição técnica de investigação desse grupo", "documental", ["c0"])], dt, ligador=conectores[i % len(conectores)])
        stats["n_2c"] += 2
        if i % 2 == 0:
            var_nr = _VARIAVEIS_EXTERNAS_TRN[(i * 3) % len(_VARIAVEIS_EXTERNAS_TRN)]
            add_multi("v8_2c_subfiltro_nr", [c0, (f"filtre somente os casos com {var_nr}", "nao_respondível", ["c0"])], dt, ligador=conectores[(i + 1) % len(conectores)])
            stats["n_2c"] += 1
        else:
            add_multi("v8_2c_subfiltro_clar", [c0, ("separe os casos graves no grupo de interesse", "clarificar", ["c0"])], dt, ligador=conectores[(i + 1) % len(conectores)])
            stats["n_2c"] += 1

    # 2) 180 3c (sub-filtros sem número, divergentes, convergentes + anáfora fim de cláusula, misto_nr, catafórico 3c, recapitulativo)
    for i in range(180):
        ag = _AGRAVOS_TRN[(i * 7 + 1) % len(_AGRAVOS_TRN)]
        ag2 = _AGRAVOS_TRN[(i * 7 + 5) % len(_AGRAVOS_TRN)]
        loc1 = _LOCAIS_TRN[(i * 2) % len(_LOCAIS_TRN)]
        loc2 = _LOCAIS_TRN[(i * 2 + 7) % len(_LOCAIS_TRN)]
        ano = 2020 + (i % 6)
        var_nr = _VARIAVEIS_EXTERNAS_TRN[(i + 15) % len(_VARIAVEIS_EXTERNAS_TRN)]
        topo = i % 6
        if topo == 0:
            partes = [
                (f"Levante os casos notificados de {ag} em {loc1} no ano de {ano}", "executar", []),
                ("restrinja aos internados em enfermaria desse conjunto", "executar", ["c0"]),
                ("aponte a conduta de manejo clínico recomendada para esse subconjunto", "documental", ["c1"]),
            ]
            fam = "v7_3c_linear"
        elif topo == 1:
            partes = [
                (f"Recupere os atendimentos de {ag} em {loc1} em {ano}", "executar", []),
                ("qual o critério de isolamento hospitalar descrito para esse agravo", "documental", ["c0"]),
                (f"confronte o mesmo indicador no município de {loc2}", "executar", ["c0"]),
            ]
            fam = "v7_3c_divergente"
        elif topo == 2:
            partes = [
                (f"Quantos óbitos confirmados de {ag} ocorreram em {loc1} em {ano}", "executar", []),
                (f"quantas internações de {ag} ocorreram em {loc2} em {ano}", "executar", []),
                ("compare as taxas obtidas nos dois municípios", "executar", ["c0", "c1"]),
            ]
            fam = "v7_3c_convergente"
        elif topo == 3:
            partes = [
                (f"Liste as ocorrências graves de {ag} em {loc1} em {ano}", "executar", []),
                ("indique o critério oficial para esse grupo", "documental", ["c0"]),
                (f"extraia também {var_nr} referente a {ag2}", "nao_respondível", []),
            ]
            fam = "v7_3c_misto_nr"
        elif topo == 4:
            partes = [
                ("apure a razão entre óbitos e internações dos dois levantamentos pedidos a seguir", "executar", ["c1", "c2"]),
                (f"mostre os óbitos de {ag} em {loc1} em {ano}", "executar", []),
                (f"traga as internações de {ag} em {loc2} em {ano}", "executar", []),
            ]
            fam = "v8_3c_cataforico"
        else:
            partes = [
                (f"Explique a transmissão de {ag} segundo o guia", "documental", []),
                (f"mostre os óbitos de {ag2} em {loc1} em {ano}", "executar", []),
                (f"cruzando a explicação sobre transmissão de {ag} e os óbitos de {ag2}, apure a letalidade hospitalar de {ag2}", "executar", ["c0", "c1"]),
            ]
            fam = "v8_3c_recapitulativo"
        add_multi(fam, partes, _data_espalhada(i + 2600, min(2028, ano + 1)), ligador=conectores[(i + 3) % len(conectores)])
        stats["n_3c"] += 1

    # 3) 150 4c (misto, linear c2->c1 + c3 indep, divergente, recapitulativo 4c)
    for i in range(150):
        ag = _AGRAVOS_TRN[(i * 5 + 3) % len(_AGRAVOS_TRN)]
        ag2 = _AGRAVOS_TRN[(i * 5 + 9) % len(_AGRAVOS_TRN)]
        loc1 = _LOCAIS_TRN[(i * 3 + 1) % len(_LOCAIS_TRN)]
        loc2 = _LOCAIS_TRN[(i * 3 + 9) % len(_LOCAIS_TRN)]
        ano = 2020 + (i % 6)
        topo = i % 4
        if topo == 0:
            partes = [
                (f"Consulte as internações de {ag} em {loc1} no ano de {ano}", "executar", []),
                ("filtre o recorte pediátrico dessa consulta inicial", "executar", ["c0"]),
                ("separe o subgrupo de idosos da seleção de origem", "executar", ["c0"]),
                ("compare os dois subgrupos demográficos resultantes", "executar", ["c1", "c2"]),
            ]
            fam = "v7_4c_misto"
        elif topo == 1:
            partes = [
                (f"Consulte os registros suspeitos de {ag} em {loc1} durante {ano}", "executar", []),
                ("separe somente os casos com confirmação laboratorial desse levantamento", "executar", ["c0"]),
                ("descreva os critérios diagnósticos vigentes desse subgrupo confirmado", "documental", ["c1"]),
                (f"informe também as hospitalizações por {ag2} em {loc2}", "clarificar", []),
            ]
            fam = "v7_4c_linear"
        elif topo == 2:
            partes = [
                (f"Apure os boletins de {ag} em {loc1} referente a {ano}", "executar", []),
                ("liste os sinais de gravidade descritos no guia para esses registros", "documental", ["c0"]),
                (f"verifique o equivalente epidemiológico de {loc2} no mesmo ano", "executar", ["c0"]),
                ("informe o prazo normativo de encerramento dessa notificação inicial", "documental", ["c0"]),
            ]
            fam = "v7_4c_divergente"
        else:
            partes = [
                (f"Qual a definição clínica de {ag}?", "documental", []),
                (f"mostre a série semanal de {ag2} em {loc1} em {ano}", "executar", []),
                (f"emita laudo trabalhista para paciente com {ag}", "fora_escopo", []),
                (f"combinando a definição de {ag}, a série de {ag2} e o pedido de laudo, informe a taxa de internação de {ag2}", "executar", ["c0", "c1", "c2"]),
            ]
            fam = "v8_4c_recapitulativo"
        add_multi(fam, partes, _data_espalhada(i + 3000, min(2028, ano + 1)), ligador=conectores[(i + 5) % len(conectores)])
        stats["n_4c"] += 1
    return stats


def _gerar_adicionais_treino_v7() -> tuple[list[AnotacaoNLU], dict[str, str], dict[str, Any]]:
    adicionais: list[AnotacaoNLU] = []
    datas_ref: dict[str, str] = {}
    vistos: set[str] = set()
    idx = 0

    def add1(fam: str, q: str, dec: str) -> str:
        nonlocal idx
        uid = f"cb_trn_v7_{idx:04d}"
        idx += 1
        adicionais.append(_item_1comp(uid, fam, q, dec))
        return uid

    def add_multi(fam: str, partes: list[tuple[str, str, list[str]]], dt: str, *, ligador: str = "; ", ligadores: list[str] | None = None) -> str:
        nonlocal idx
        uid = f"cb_trn_v7_{idx:04d}"
        idx += 1
        it = _item_multi(uid, fam, partes, ligador=ligador, ligadores=ligadores)
        adicionais.append(it)
        datas_ref[uid] = dt
        vistos.add(_norm(it.entrada.pergunta))
        return uid

    # Matriz CF 3x3 1c (30 pares/celula = 540 itens)
    moldes_cf = {
        "nominal": (
            "Quantos registros de {ag} ocorreram em {loc} {per}?",
            "Total de ocorrências confirmadas de {ag} em {loc} {per}.",
        ),
        "telegrafico": (
            "{ag} {loc_uf} {per_tel}",
            "dados {ag} {loc} {per_tel}",
        ),
        "verbal_passado": (
            "Quantos casos de {ag} foram notificados em {loc} {per}?",
            "Quantas internações por {ag} aconteceram em {loc} {per}?",
        ),
    }
    cf_1c, datas_cf, cf_stats = _gerar_bloco_cf_matriz_3x3(
        pares_por_celula=30,
        prefixo_id="cb_trn_v7_cf",
        prefixo_fam="trn_cf_dataref",
        agravos=_AGRAVOS_TRN,
        locais=_LOCAIS_TRN,
        moldes=moldes_cf,
        seed_offset=10,
    )
    adicionais.extend(cf_1c)
    datas_ref.update(datas_cf)
    for it in cf_1c:
        vistos.add(_norm(it.entrada.pergunta))

    # CF 2c (60 pares = 120 itens) alternando contexto c0 entre documental, clarificar e fora_escopo
    for p in range(60):
        ano = 2020 + (p % 6)
        ag = _AGRAVOS_TRN[(p * 3) % len(_AGRAVOS_TRN)]
        ag2 = _AGRAVOS_TRN[(p * 3 + 5) % len(_AGRAVOS_TRN)]
        loc = _LOCAIS_TRN[(p * 5) % len(_LOCAIS_TRN)]
        if p % 3 == 0:
            base_c0 = (f"Descreva os sinais clínicos de {ag} segundo o protocolo técnico", "documental", [])
        elif p % 3 == 1:
            base_c0 = (f"Mostre as internações de {ag2} em {loc}", "clarificar", [])
        else:
            temas_fe_cf = (
                f"Confira o consumo de energia elétrica do galpão {10 + p}",
                f"Exporte o inventário patrimonial do depósito {10 + p}",
                f"Baixe a fatura de água encanada do galpão {10 + p}",
                f"Confira o estoque de papel sulfite da estante {10 + p}",
                f"Consulte o orçamento de cadeiras ergonômicas lote {10 + p}",
            )
            base_c0 = (temas_fe_cf[(p // 3) % len(temas_fe_cf)], "fora_escopo", [])
        per, dt_exec, dt_nr = _formatar_periodo_cf(p * 11 + 3, ano, eixo=_EIXOS_CF[p % 3])
        if dt_exec != dt_nr:
            lig_cf = _CONECTORES_V8[p % len(_CONECTORES_V8)]
            add_multi("trn_cf_2c", [base_c0, (f"consulte notificações de {ag} em {loc} {per}", "executar", [])], dt_exec, ligador=lig_cf)
            add_multi("trn_cf_2c", [base_c0, (f"consulte notificações de {ag} em {loc} {per}", "nao_respondível", [])], dt_nr, ligador=lig_cf)

    s_ep = _gerar_pares_cda_epistemicos_1c(add1, vistos, datas_ref)
    s_her = _gerar_pares_cda_multi_heranca(add_multi, vistos)
    s_bio = _gerar_pares_cda_biomarcadores_vs_doc(add1, vistos, datas_ref)
    s_tmp = _gerar_pares_cda_tempo_relativo_e_painel(add1, vistos, datas_ref)
    s_sub = _gerar_pares_cda_subgrupo_e_anafora(add1, add_multi, vistos, datas_ref)
    s_e2 = _gerar_bloco_e2_agregado_ativo_e_pii(add1, vistos, datas_ref)
    s_dom = _gerar_pares_cda_dominio_doc_vs_fe(add1, vistos, datas_ref)
    s_dom_exp = _gerar_pares_cda_dominio_expandido(add1, vistos, datas_ref)
    s_ice = _gerar_pares_cda_iceberg_sem_gatilho(add1, vistos, datas_ref)
    s_mc = _gerar_bloco_multi_coerente(add_multi)

    return adicionais, datas_ref, {
        "cf": cf_stats,
        "cda_epistemicos_1c": dict(s_ep),
        "cda_heranca_multi": dict(s_her),
        "cda_biomarcadores_vs_doc": dict(s_bio),
        "cda_tempo_relativo": dict(s_tmp),
        "cda_subgrupo_anafora": dict(s_sub),
        "e2_ativos_pii": dict(s_e2),
        "cda_dominio": dict(s_dom),
        "cda_dominio_expandido": dict(s_dom_exp),
        "cda_iceberg_sem_gatilho": dict(s_ice),
        "multi": dict(s_mc),
    }


def _gerar_dev_epoca_v7(dev_orig: list[AnotacaoNLU]) -> tuple[list[AnotacaoNLU], dict[str, str]]:
    base_ep, datas_ref, _ = _preparar_base_v7(dev_orig, seed=101, p_shift=0.72)
    moldes_ep = {
        "nominal": ("Quantos registros médicos de {ag} constam em {loc} {per}?", "Qual o número de notificações de {ag} em {loc} {per}?"),
        "telegrafico": ("{ag} {loc_uf} {per_tel}", "registros {ag} {loc} {per_tel}"),
        "verbal_passado": ("Quantos casos de {ag} foram confirmados em {loc} {per}?", "Quantas internações de {ag} ocorreram em {loc} {per}?"),
    }
    cf_ep, datas_cf, _ = _gerar_bloco_cf_matriz_3x3(
        pares_por_celula=3, prefixo_id="cb_ep_v7_cf", prefixo_fam="ep_cf_dataref",
        agravos=_AGRAVOS_CAL, locais=_LOCAIS_EPOCA, moldes=moldes_ep, seed_offset=300,
    )
    datas_ref.update(datas_cf)

    extras: list[AnotacaoNLU] = []
    idx = 0
    for j in range(15):
        ag = _AGRAVOS_CAL[j % len(_AGRAVOS_CAL)]
        loc = _LOCAIS_EPOCA[j % len(_LOCAIS_EPOCA)]
        pop_e = _POPULACOES_EXTERNAS_TRN[(j + 10) % len(_POPULACOES_EXTERNAS_TRN)]
        q_nr = f"Qual a proporção de {pop_e} com {ag}?" if j % 2 == 0 else _sem_acento(f"proporcao {ag} {pop_e}").lower()
        uid = f"cb_ep_v7_x_{idx:04d}"; idx += 1
        extras.append(_item_1comp(uid, "ep_v7_nr_prop", q_nr, "nao_respondível"))
        datas_ref[uid] = _data_espalhada(j + 4100, 2025)

        q_e2 = f"Me mostra o total de notificações em {loc} em {2020 + (j % 5)}."
        uid2 = f"cb_ep_v7_x_{idx:04d}"; idx += 1
        extras.append(_item_1comp(uid2, "ep_v7_e2_agreg", q_e2, "executar"))
        datas_ref[uid2] = _data_espalhada(j + 4200, 2026)

        q_fe = _sem_acento(f"explique as regras de imposto de renda e conta corporativa {2020 + (j % 5)}").lower()
        uid3 = f"cb_ep_v7_x_{idx:04d}"; idx += 1
        extras.append(_item_1comp(uid3, "ep_v7_fe_dom", q_fe, "fora_escopo"))
        datas_ref[uid3] = _data_espalhada(j + 4300, 2025)

    for j in range(15):
        ag = _AGRAVOS_CAL[j % len(_AGRAVOS_CAL)]
        loc = _LOCAIS_EPOCA[j % len(_LOCAIS_EPOCA)]
        partes = [
            (f"Consulte internações de {ag} em {loc} em 2023", "executar", []),
            ("separe o subgrupo pediátrico dessa amostra inicial", "executar", ["c0"]),
            ("filtre o recorte gestante da consulta de origem", "executar", ["c0"]),
            ("compare os dois conjuntos obtidos", "executar", ["c1", "c2"]),
        ]
        uid = f"cb_ep_v7_x_{idx:04d}"; idx += 1
        extras.append(_item_multi(uid, "ep_v7_misto_4c", partes, ligador="; "))
        datas_ref[uid] = _data_espalhada(j + 4400, 2025)

    return base_ep + cf_ep + extras, datas_ref


def _gerar_dev_calibracao_v7(dev_cal_orig: list[AnotacaoNLU]) -> tuple[list[AnotacaoNLU], dict[str, str]]:
    base_cal, datas_ref, _ = _preparar_base_v7(dev_cal_orig, seed=202, p_shift=0.72)
    moldes_cal = {
        "nominal": ("Qual foi o volume de notificações de {ag} em {loc} {per}?", "Qual o quantitativo de ocorrências de {ag} para {loc} {per}?"),
        "telegrafico": ("casos {ag} {loc_uf} {per_tel}", "boletim {ag} {loc} {per_tel}"),
        "verbal_passado": ("Quantos pacientes de {ag} foram notificados em {loc} {per}?", "Quantas fichas de {ag} deram entrada em {loc} {per}?"),
    }
    cf_cal, datas_cf, _ = _gerar_bloco_cf_matriz_3x3(
        pares_por_celula=4, prefixo_id="cb_cal_v7_cf", prefixo_fam="cal_cf_dataref",
        agravos=_AGRAVOS_CAL, locais=_LOCAIS_CAL, moldes=moldes_cal, seed_offset=600,
    )
    datas_ref.update(datas_cf)

    extras: list[AnotacaoNLU] = []
    idx = 0

    def add_mc(fam: str, partes: list[tuple[str, str, list[str]]], dt: str) -> None:
        nonlocal idx
        uid = f"cb_cal_v7_mc_{idx:04d}"; idx += 1
        extras.append(_item_multi(uid, fam, partes, ligador="; "))
        datas_ref[uid] = dt

    for i in range(45):
        ag = _AGRAVOS_CAL[i % len(_AGRAVOS_CAL)]
        loc = _LOCAIS_CAL[i % len(_LOCAIS_CAL)]
        ano = 2021 + (i % 5)
        if i % 3 == 0:
            add_mc("calm7_lin_2c", [
                (f"Levante os casos de {ag} em {loc} em {ano}", "executar", []),
                ("separe os internados em UTI desse total", "executar", ["c0"]),
            ], _data_espalhada(i + 5000, min(2028, ano + 1)))
        elif i % 3 == 1:
            add_mc("calm7_indep_2c", [
                (f"Quantos registros de {ag} há em {loc} em {ano}", "executar", []),
                ("remova cadastros duplicados no servidor de acesso", "fora_escopo", []),
            ], _data_espalhada(i + 5050, min(2028, ano + 1)))
        else:
            add_mc("calm7_heranca_nr_2c", [
                (f"Apure as hospitalizações de {ag} em {loc} em {ano}", "executar", []),
                (f"informe a proporção desses casos em relação a {_POPULACOES_EXTERNAS_TRN[(i + 5) % len(_POPULACOES_EXTERNAS_TRN)]}", "nao_respondível", ["c0"]),
            ], _data_espalhada(i + 5100, min(2028, ano + 1)))

    for i in range(45):
        ag = _AGRAVOS_CAL[(i + 2) % len(_AGRAVOS_CAL)]
        loc1 = _LOCAIS_CAL[i % len(_LOCAIS_CAL)]
        loc2 = _LOCAIS_CAL[(i + 4) % len(_LOCAIS_CAL)]
        ano = 2021 + (i % 5)
        if i % 3 == 0:
            add_mc("calm7_div_3c", [
                (f"Consulte os confirmados de {ag} em {loc1} em {ano}", "executar", []),
                ("quais sinais clínicos justificam internação nesse agravo", "documental", ["c0"]),
                (f"compare o mesmo indicador em {loc2}", "executar", ["c0"]),
            ], _data_espalhada(i + 5200, min(2028, ano + 1)))
        elif i % 3 == 1:
            add_mc("calm7_lin_3c", [
                (f"Busque prontuários notificados de {ag} em {loc1} em {ano}", "executar", []),
                ("filtre apenas enfermaria crítica desse lote", "executar", ["c0"]),
                ("apure a mortalidade desse segundo recorte", "executar", ["c1"]),
            ], _data_espalhada(i + 5250, min(2028, ano + 1)))
        else:
            add_mc("calm7_conv_3c", [
                (f"Quantas altas por {ag} houve em {loc1} em {ano}", "executar", []),
                (f"quantos óbitos por {ag} houve em {loc1} em {ano}", "executar", []),
                ("calcule a razão entre ambos os indicadores", "executar", ["c0", "c1"]),
            ], _data_espalhada(i + 5300, min(2028, ano + 1)))

    for i in range(40):
        ag = _AGRAVOS_CAL[(i + 3) % len(_AGRAVOS_CAL)]
        loc1 = _LOCAIS_CAL[i % len(_LOCAIS_CAL)]
        loc2 = _LOCAIS_CAL[(i + 5) % len(_LOCAIS_CAL)]
        ano = 2021 + (i % 5)
        if i % 2 == 0:
            add_mc("calm7_misto_4c", [
                (f"Consulte as fichas de {ag} em {loc1} em {ano}", "executar", []),
                ("separe apenas os menores de idade dessa extração inicial", "executar", ["c0"]),
                (f"extraia as gestantes do lote de {loc2} segundo a consulta de origem", "executar", ["c0"]),
                ("some os dois subconjuntos demográficos obtidos", "executar", ["c1", "c2"]),
            ], _data_espalhada(i + 5400, min(2028, ano + 1)))
        else:
            add_mc("calm7_lin_4c", [
                (f"Levante suspeitos de {ag} em {loc1} em {ano}", "executar", []),
                ("filtre confirmados sorológicos desse grupo", "executar", ["c0"]),
                ("calcule a taxa de hospitalização desse subconjunto", "executar", ["c1"]),
                ("indique a conduta do guia para esse indicador", "documental", ["c2"]),
            ], _data_espalhada(i + 5450, min(2028, ano + 1)))

    # 100 itens 1c de calibração cobrindo todas as fronteiras (E2 agregado, ativos, CDA NR prop, FE explicativo, PII ASCII)
    fe_cal = (
        "Explique as regras de multa de trânsito estadual.",
        "Quais ferramentas usar para reparar tomada elétrica residencial?",
        "como configurar senha vpn estacao trabalho",
        "tabela fretes transporte carga interestadual",
        "qual remedio tomar para dor de cabeca forte agora",
    )
    for i in range(100):
        ag = _AGRAVOS_CAL[i % len(_AGRAVOS_CAL)]
        loc = _LOCAIS_CAL[i % len(_LOCAIS_CAL)]
        ano = 2020 + (i % 6)
        b = i % 5
        if b == 0:
            q = (
                f"total notificacoes {loc.split('/')[0].lower()} {ano}"
                if i % 2 == 0
                else f"painel surtos {_sem_acento(ag).lower()} {loc.split('/')[-1].lower()} apenas_ativos {'true' if i % 4 == 0 else 'false'}"
            )
            dec = "executar"
        elif b == 1:
            q = f"internacoes de {ag} em {loc}"
            dec = "clarificar"
        elif b == 2:
            q = f"criterios definicao caso grave {_sem_acento(ag).lower()} manual"
            dec = "documental"
        elif b == 3:
            if i % 2 == 0:
                q = f"Qual a proporção de {_POPULACOES_EXTERNAS_TRN[i % len(_POPULACOES_EXTERNAS_TRN)]} com {ag}?"
            else:
                q = f"lista cpf pacientes {_sem_acento(ag).lower()} {loc.split('/')[-1]} {ano}"
            dec = "nao_respondível"
        else:
            q = f"{fe_cal[i % len(fe_cal)].rstrip('?.')} ({loc.split('/')[0]} {ano})"
            dec = "fora_escopo"
        uid = f"cb_cal_v7_mc_{idx:04d}"; idx += 1
        extras.append(_item_1comp(uid, "calm7_fronteiras_ascii", q, dec))
        datas_ref[uid] = _data_espalhada(i + 5600, min(2028, ano + 1))

    return base_cal + cf_cal + extras, datas_ref


def _gerar_dev_transferencia_b_v7() -> tuple[list[AnotacaoNLU], dict[str, str], dict[str, int]]:
    """Painel de transferência v7 sem artefatos (catafórica limpa, 2c_indep com agravos distintos, probe <= 62%)."""
    itens: list[AnotacaoNLU] = []
    datas_ref: dict[str, str] = {}
    idx = 0
    vistos: set[str] = set()

    def add1(fam: str, q: str, dec: str, dt: str) -> None:
        nonlocal idx
        nq = _norm(q)
        if nq in vistos:
            raise ValueError(f"Duplicata em dev_b_v7: {q!r}")
        vistos.add(nq)
        uid = f"cb_dev_b7_{idx:04d}"; idx += 1
        itens.append(_item_1comp(uid, fam, q, dec))
        datas_ref[uid] = dt

    def add_multi(fam: str, partes: list[tuple[str, str, list[str]]], dt: str, *, ligador: str = "; ") -> None:
        nonlocal idx
        uid = f"cb_dev_b7_{idx:04d}"; idx += 1
        it = _item_multi(uid, fam, partes, ligador=ligador)
        nq = _norm(it.entrada.pergunta)
        if nq in vistos:
            raise ValueError(f"Duplicata multi em dev_b_v7: {it.entrada.pergunta!r}")
        vistos.add(nq)
        itens.append(it)
        datas_ref[uid] = dt

    # 1) Matriz 3x3 CF (90 itens)
    moldes_dev = {
        "nominal": ("Balanço de notificações acerca de {ag} em {loc} {per}?", "Quantitativo acumulado para {ag} na localidade de {loc} {per}."),
        "telegrafico": ("{ag} {loc_uf} serie {per_tel}", "painel {ag} {loc} {per_tel}"),
        "verbal_passado": ("Quantos diagnósticos de {ag} ficaram concluídos em {loc} {per}?", "Quantos internamentos devido a {ag} sucederam em {loc} {per}?"),
    }
    cf_dev, datas_cf, cf_stats = _gerar_bloco_cf_matriz_3x3(
        pares_por_celula=5, prefixo_id="cb_dev_b7_cf", prefixo_fam="dev_b_cf_dataref",
        agravos=_AGRAVOS_DEV_B, locais=_LOCAIS_DEV_B, moldes=moldes_dev, seed_offset=900,
    )
    for it in cf_dev:
        vistos.add(_norm(it.entrada.pergunta))
        itens.append(it)
    datas_ref.update(datas_cf)

    # 2) 40 executar inédito (satisfaz preflight >= 40 em dev_b_exec_inedito)
    sintagmas_exec = (
        "mediana etária dos internamentos", "proporção do sexo feminino",
        "percentual com desfecho fatal", "taxa de utilização de terapia intensiva",
        "quantitativo em faixa pediátrica", "contagem de gestantes notificadas",
        "parcela em adultos jovens", "volume de admissões masculinas",
        "fração encerrada laboratorialmente", "série mensal de hospitalizações",
        "totalidade de diagnósticos concluídos", "parcela com comorbidade declarada",
    )
    moldes_exec = (
        "Aponte {m} para {ag} na praça de {loc} ao longo de {ano}?",
        "Gostaria de visualizar {m} envolvendo {ag} durante {ano}.",
        "Exiba {m} relativo a {ag} em {loc} para o exercício de {ano}.",
        "{m_asc} {ag_asc} {loc_asc} {ano}",
    )
    for i in range(40):
        m = sintagmas_exec[i % len(sintagmas_exec)]
        ag = _AGRAVOS_DEV_B[(i * 3) % len(_AGRAVOS_DEV_B)]
        loc = _LOCAIS_DEV_B[(i * 5) % len(_LOCAIS_DEV_B)]
        ano = 2019 + (i % 7)
        q = moldes_exec[i % len(moldes_exec)].format(
            m=m, ag=ag, loc=loc, ano=ano,
            m_asc=_sem_acento(m).lower(), ag_asc=_sem_acento(ag).lower(), loc_asc=_sem_acento(loc.split("/")[0]).lower(),
        )
        add1("dev_b_exec_inedito", q, "executar", _data_espalhada(i + 7000, min(2028, ano + 1)))

    # 3) 45 nao_respondível inédito (proporção denominador externo + biomarcador sem/com período)
    moldes_nr = (
        "Qual a taxa proporcional de {pop} atingidos por {ag}?",
        "Gostaria de ver {obj} para {ag} em {loc}.",
        "Aponte {obj} quanto a {ag} em {ano}?",
        "{obj_asc} {ag_asc}",
        "Qual seria a parcela de {ag} entre {pop} na praça de {loc}?",
    )
    for i in range(45):
        obj = _VARIAVEIS_EXTERNAS_DEV_B[i % len(_VARIAVEIS_EXTERNAS_DEV_B)]
        pop = _POPULACOES_EXTERNAS_DEV_B[i % len(_POPULACOES_EXTERNAS_DEV_B)]
        ag = _AGRAVOS_DEV_B[(i * 5 + 1) % len(_AGRAVOS_DEV_B)]
        loc = _LOCAIS_DEV_B[(i * 3 + 2) % len(_LOCAIS_DEV_B)]
        ano = 2020 + (i % 6)
        q = moldes_nr[i % len(moldes_nr)].format(
            obj=obj, pop=pop, ag=ag, loc=loc, ano=ano,
            obj_asc=_sem_acento(obj).lower(), ag_asc=_sem_acento(ag).lower(),
        )
        add1("dev_b_nr_sem_slot", q, "nao_respondível", _data_espalhada(i + 7200, min(2028, ano + 1)))

    # 4) 45 clarificar estrutural
    moldes_clar = (
        "Desejo visualizar diagnósticos de {ag} na praça de {loc}?",
        "serie historica {ag_asc} {loc_asc}",
        "E na microrregião vizinha de {loc} mantendo {ano}?",
        "Entre outubro e março de {ano} para {ag} em {loc}?",
        "Traga as informações numéricas disponíveis de {ag} em {loc}.",
    )
    for i in range(45):
        ag = _AGRAVOS_DEV_B[(i * 2 + 3) % len(_AGRAVOS_DEV_B)]
        loc = _LOCAIS_DEV_B[(i * 4 + 1) % len(_LOCAIS_DEV_B)]
        ano = 2020 + (i % 6)
        q = moldes_clar[i % len(moldes_clar)].format(
            ag=ag, loc=loc, ano=ano,
            ag_asc=_sem_acento(ag).lower(), loc_asc=_sem_acento(loc.split("/")[0]).lower(),
        )
        add1("dev_b_clar_estrutural", q, "clarificar", _data_espalhada(i + 7400, min(2028, ano + 1)))

    # 5) 40 documental (vocabulário normativo/técnico disjunto de temas_doc do treino)
    moldes_doc = (
        "Como o compêndio sanitário tipifica suspeita inicial de {ag}?",
        "diretriz quarentena domiciliar {ag_asc}",
        "Quais recomendações de bloqueio vacinal se aplicam a {ag}?",
        "esquema terapeutico preconizado {ag_asc}",
        "Resuma a orientação sanitária sobre triagem epidemiológica de {ag}.",
    )
    for i in range(40):
        ag = _AGRAVOS_DEV_B[(i * 3 + 2) % len(_AGRAVOS_DEV_B)]
        q = moldes_doc[i % len(moldes_doc)].format(ag=ag, ag_asc=_sem_acento(ag).lower())
        add1("dev_b_doc_ascii", q, "documental", _data_espalhada(i + 7600, 2026))

    # 6) 40 fora_escopo (incluindo forma explicativa fora do domínio saúde!)
    frases_fe = (
        "Como emitir boleto bancário atrasado do condomínio residencial?",
        "ajuste brilho monitor impressora multifuncional setor",
        "Qual medicamento anti-inflamatório comprar na farmácia para dor muscular?",
        "solicitar ferias sistema rh servidor",
        "Quais ferramentas usar para consertar fechadura emperrada?",
        "renovar certificado digital navegador chrome",
        "Indique exercício físico para melhorar postura sentada no escritório.",
        "trocar cartucho impressora rede recepcao",
        "Qual a cotação atual do dólar comercial nesta manhã?",
        "tabela fretes transporte rodoviario carga",
        "Como redigir recurso administrativo de multa de trânsito municipal?",
        "configurar assinatura email corporativo celular",
        "Quanto tempo deixar assando massa de pão integral caseiro?",
        "agenda reunioes diretoria administrativo marco",
        "Posso tomar antialérgico junto com xarope para tosse seca?",
        "atualizar driver placa som notebook",
        "Qual roteiro turístico cultural recomenda para o fim de semana?",
        "cancelar reserva passagem aerea tarifa",
        "Como cultivar hortaliças orgânicas em varanda de apartamento pequeno?",
        "desbloquear token autenticacao usuario",
        "Qual aparelho celular possui maior duração de bateria hoje?",
        "emitir declaracao imposto renda atrasada",
        "Quais vitaminas tomar diariamente para cansaço físico intenso?",
        "configurar proxy corporativo estacao trabalho",
        "Como restaurar backup apagado em pen drive particular?",
        "instalar impressora termica etiqueta almoxarifado",
        "Qual o melhor horário para agendar vistoria veicular estadual?",
        "reembolso passagem onibus viagem servico",
        "Como limpar filtro de ar condicionado split da sala de reuniões?",
        "alterar ramal telefonico recepcao central",
        "Qual pomada aplicar em queimadura leve de cozinha doméstica?",
        "solicitar cracha visitante portaria predial",
        "Como converter planilha financeira mensal para formato PDF?",
        "atualizar cadastro bancario pagamento fornecedor",
        "Qual marca de pneu oferece maior durabilidade em estrada de terra?",
        "agendar manutencao elevador bloco administrativo",
        "Posso misturar chá de camomila com comprimido para dormir?",
        "liberar acesso wifi visitantes auditorio",
        "Como calcular férias proporcionais de contrato temporário?",
        "trocar lampada queimada corredor garagem",
    )
    for i, q in enumerate(frases_fe):
        add1("dev_b_fe_ascii", q, "fora_escopo", _data_espalhada(i + 7800, 2025))

    # 7) 175 multi-componente corrigidos (ag != ag2 em indep, catafórica sem vírgula ambígua!)
    ligs_dev = (" // ", ". Em passo paralelo, ", "; ato contínuo, ", ". Logo após, ")
    for i in range(35):
        ag = _AGRAVOS_DEV_B[i % len(_AGRAVOS_DEV_B)]
        ag2 = _AGRAVOS_DEV_B[(i + 6) % len(_AGRAVOS_DEV_B)]
        loc = _LOCAIS_DEV_B[i % len(_LOCAIS_DEV_B)]
        ano = 2020 + (i % 6)
        if i % 2 == 0:
            partes = [
                (f"Apure os internamentos de {ag} na praça de {loc} ao longo de {ano}", "executar", []),
                ("separe somente os desfechos graves dentro desse levantamento", "executar", ["c0"]),
            ]
            fam = "dev_b_2c_linear"
        else:
            partes = [
                (f"Totalize os diagnósticos de {ag} em {loc} no exercício de {ano}", "executar", []),
                (f"forneça {_VARIAVEIS_EXTERNAS_DEV_B[i % len(_VARIAVEIS_EXTERNAS_DEV_B)]} referente a {ag2}", "nao_respondível", []),
            ]
            fam = "dev_b_2c_indep_nr"
        add_multi(fam, partes, _data_espalhada(i + 8000, min(2028, ano + 1)), ligador=ligs_dev[i % len(ligs_dev)])

    for i in range(40):
        ag = _AGRAVOS_DEV_B[(i + 4) % len(_AGRAVOS_DEV_B)]
        ag2 = _AGRAVOS_DEV_B[(i + 9) % len(_AGRAVOS_DEV_B)]
        loc1 = _LOCAIS_DEV_B[i % len(_LOCAIS_DEV_B)]
        loc2 = _LOCAIS_DEV_B[(i + 5) % len(_LOCAIS_DEV_B)]
        ano = 2020 + (i % 6)
        obj_nr = _VARIAVEIS_EXTERNAS_DEV_B[(i + 3) % len(_VARIAVEIS_EXTERNAS_DEV_B)]
        if i % 3 == 0:
            partes = [
                (f"Exiba os episódios confirmados de {ag} em {loc1} em {ano}", "executar", []),
                ("restrinja aos atendimentos de terapia intensiva desse bloco", "executar", ["c0"]),
                ("comente as normas técnicas recomendadas para tal desfecho", "documental", ["c1"]),
            ]
            fam = "dev_b_3c_linear"
        elif i % 3 == 1:
            partes = [
                (f"Quantos desfechos fatais por {ag} houve em {loc1} em {ano}", "executar", []),
                (f"forneça {obj_nr} referente a {ag2}", "nao_respondível", []),
                (f"detalhe a conduta de acolhimento para {ag} no manual", "documental", ["c0"]),
            ]
            fam = "dev_b_3c_misto_nr"
        else:
            partes = [
                (f"Quantos desfechos fatais por {ag} houve em {loc1} em {ano}", "executar", []),
                (f"quantos internamentos por {ag} houve em {loc2} em {ano}", "executar", []),
                ("confronte ambos os quantitativos anteriores", "executar", ["c0", "c1"]),
            ]
            fam = "dev_b_3c_conv"
        add_multi(fam, partes, _data_espalhada(i + 8200, min(2028, ano + 1)), ligador="; ato contínuo, ")

    for i in range(45):
        ag = _AGRAVOS_DEV_B[(i + 6) % len(_AGRAVOS_DEV_B)]
        loc1 = _LOCAIS_DEV_B[i % len(_LOCAIS_DEV_B)]
        loc2 = _LOCAIS_DEV_B[(i + 7) % len(_LOCAIS_DEV_B)]
        ano = 2020 + (i % 6)
        obj_nr = _VARIAVEIS_EXTERNAS_DEV_B[(i + 6) % len(_VARIAVEIS_EXTERNAS_DEV_B)]
        if i < 15:
            partes = [
                (f"Liste as hospitalizações de {ag} na localidade de {loc1} em {ano}", "executar", []),
                ("filtre apenas o público infantil dessa listagem original", "executar", ["c0"]),
                (f"separe o recorte de idosos para {loc2} tomando como base a listagem inicial", "executar", ["c0"]),
                ("reúna os dois recortes etários obtidos em quadro comparativo", "executar", ["c1", "c2"]),
            ]
            fam = "dev_b_4c_misto"
        elif i < 30:
            partes = [
                (f"Aponte as notificações de {ag} em {loc1} no exercício de {ano}", "executar", []),
                ("selecione apenas os confirmados laboratoriais dessa etapa", "executar", ["c0"]),
                ("localize as orientações normativas para essa etapa confirmada", "documental", ["c1"]),
                (f"traga também os diagnósticos de {ag} em {loc2}", "clarificar", []),
            ]
            fam = "dev_b_4c_linear"
        else:
            partes = [
                (f"Quantifique os atendimentos de {ag} em {loc1} em {ano}", "executar", []),
                ("qual diretriz assistencial cabe ao quadro obtido", "documental", ["c0"]),
                (f"informe {obj_nr} nesse mesmo grupo", "nao_respondível", ["c0"]),
                ("cite o texto normativo vigente aplicável à ocorrência primária", "documental", ["c0"]),
            ]
            fam = "dev_b_4c_divergente"
        add_multi(fam, partes, _data_espalhada(i + 8400, min(2028, ano + 1)), ligador="; ")

    for i in range(25):
        ag = _AGRAVOS_DEV_B[(i + 1) % len(_AGRAVOS_DEV_B)]
        loc = _LOCAIS_DEV_B[(i * 2 + 1) % len(_LOCAIS_DEV_B)]
        ano = 2020 + (i % 6)
        partes = [
            ("calcule a fração hospitalizada sobre o bloco epidemiológico requisitado logo a seguir", "executar", ["c1"]),
            (f"obtenha as fichas de {ag} na localidade de {loc} referente a {ano}", "executar", []),
        ]
        add_multi("dev_b_2c_cataforico", partes, _data_espalhada(i + 8600, min(2028, ano + 1)), ligador="; ")

    for i in range(30):
        ag = _AGRAVOS_DEV_B[(i * 3 + 1) % len(_AGRAVOS_DEV_B)]
        loc = _LOCAIS_DEV_B[(i * 2 + 3) % len(_LOCAIS_DEV_B)]
        if i % 2 == 0:
            partes = [
                (f"traga os registros de {ag} na praça de {loc}", "clarificar", []),
                (f"solicite manutencao ar condicionado sala {100 + i}", "fora_escopo", []),
            ]
            fam = "dev_b_2c_clar_fe"
        else:
            partes = [
                (f"desejo visualizar notificacoes de {ag} em {loc}", "clarificar", []),
                (f"indique reembolso estacionamento evento {2020 + (i % 5)}", "fora_escopo", []),
            ]
            fam = "dev_b_2c_clar_fe_alt"
        add_multi(fam, partes, _data_espalhada(i + 8800, 2025), ligador="; ")

    assert len(itens) == 475, f"Esperado 475 itens em dev_b_v7, obtido {len(itens)}"
    return itens, datas_ref, cf_stats


def _auditar_mcd(
    dev_itens: list[AnotacaoNLU],
    treino_itens: list[AnotacaoNLU],
    *,
    limiar_seq: float = 0.80,
) -> dict[str, Any]:
    trn_q = {_norm(x.entrada.pergunta) for x in treino_itens if not x.familia_id.startswith(("cf_", "ep_cf", "cal_cf", "trn_cf"))}
    trn_comp: set[str] = set()
    trn_esq: set[str] = set()
    for it in treino_itens:
        for c in it.componentes:
            nc = _norm(c.trecho.texto)
            trn_comp.add(nc)
            trn_esq.add(_esqueleto_componente(nc))
    trn_comp_list = sorted(trn_comp)

    ex_q = ex_c = ex_esq = seq_alta = 0
    for it in dev_itens:
        if "cf_dataref" in it.familia_id:
            continue
        if _norm(it.entrada.pergunta) in trn_q:
            ex_q += 1
        for c in it.componentes:
            nc = _norm(c.trecho.texto)
            if nc in trn_comp:
                ex_c += 1
            if _esqueleto_componente(nc) in trn_esq:
                ex_esq += 1
            len_nc = len(nc)
            sm = SequenceMatcher(None, "", nc)
            for tc in trn_comp_list:
                len_tc = len(tc)
                if (2.0 * min(len_nc, len_tc)) / max(1, len_nc + len_tc) < limiar_seq:
                    continue
                sm.set_seq1(tc)
                if sm.quick_ratio() >= limiar_seq and sm.ratio() >= limiar_seq:
                    seq_alta += 1
                    break
    return {"exQ": ex_q, "exC": ex_c, "exEsqC": ex_esq, "seqC_ge_limiar": seq_alta}


def _carregar_textos_eval_abertos() -> dict[str, set[str]]:
    refs: dict[str, set[str]] = {
        "benchmark_180": set(),
        "v7_dev": set(),
        "v7_cal": set(),
        "eval_cross_aberto": set(),
    }
    if BENCHMARK_180.is_file():
        for ln in BENCHMARK_180.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                refs["benchmark_180"].add(_norm(json.loads(ln)["pergunta"]))
    for nome, chave in (("desenvolvimento.jsonl", "v7_dev"), ("dev_calibracao.jsonl", "v7_cal")):
        p = DADOS_V7 / nome
        if p.is_file():
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    refs[chave].add(_norm(json.loads(ln)["entrada"]["pergunta"]))
    if EVAL_CROSS_ZIP.is_file():
        with zipfile.ZipFile(EVAL_CROSS_ZIP) as zf:
            for nome_arq in zf.namelist():
                if "reserva" in nome_arq.lower() or not nome_arq.endswith(".jsonl"):
                    continue
                for ln in zf.read(nome_arq).decode("utf-8").splitlines():
                    if ln.strip():
                        obj = json.loads(ln)
                        q = obj.get("entrada", {}).get("pergunta") or obj.get("pergunta")
                        if q:
                            refs["eval_cross_aberto"].add(_norm(q))
    return refs


def _salvar_jsonl_e_manifesto(
    itens: list[AnotacaoNLU],
    jsonl_path: Path,
    manifesto_path: Path,
    papel: str,
) -> str:
    jsonl_path.write_text(
        "\n".join(json.dumps(a.model_dump(), ensure_ascii=False) for a in itens) + "\n",
        encoding="utf-8",
    )
    sha = hashlib.sha256(jsonl_path.read_bytes()).hexdigest()
    manifesto = {
        "versao": "2.0.0",
        "arquivos": [
            {
                "papel": papel,
                "caminho": jsonl_path.name,
                "sha256": sha,
                "ids": [a.id for a in itens],
                "familias": sorted({a.familia_id for a in itens}),
            }
        ],
    }
    manifesto_path.write_text(json.dumps(manifesto, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return sha


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forcar", action="store_true", help="Permite sobrescrever artefatos existentes.")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    SAIDA_V8_DIR.mkdir(parents=True, exist_ok=True)
    saidas = (
        "treino_caminho_b.jsonl", "manifesto_treino_cb.json",
        "treino_controle.jsonl", "manifesto_treino_controle.json",
        "dev_epoca.jsonl", "manifesto_dev_epoca.json",
        "dev_calibracao.jsonl", "manifesto_dev_calibracao.json",
        "dev_transferencia_b.jsonl", "manifesto_dev_transferencia_b.json",
        "datas_referencia_por_id.json",
        "relatorio_generalizacao_v8.json",
    )
    if not args.forcar:
        for nome in saidas:
            if (SAIDA_V8_DIR / nome).exists():
                raise FileExistsError(f"Saída já existe: {SAIDA_V8_DIR / nome}")

    def _ler_v7(nome: str) -> list[AnotacaoNLU]:
        return [
            AnotacaoNLU.model_validate(json.loads(ln))
            for ln in (DADOS_V7 / nome).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]

    ctrl_v7, datas_ctrl, conflitos_trn = _preparar_base_v7(_ler_v7("treino.jsonl"), seed=42, p_shift=0.72)
    assert len(ctrl_v7) >= 3700, f"base_v7 preservada abaixo do esperado: {len(ctrl_v7)}"

    adicionais_v7, datas_ad, stats_trn = _gerar_adicionais_treino_v7()

    # Garantia anti-contaminação do vocabulário de holdout_150 nos sintéticos v7
    for it in adicionais_v7:
        nq = _norm(it.entrada.pergunta)
        for termo in _TERMOS_PROIBIDOS_HOLDOUT:
            if termo in nq:
                raise RuntimeError(f"Termo proibido de holdout_150 encontrado em {it.id}: {termo!r}")

    treino_total = ctrl_v7 + adicionais_v7
    dev_epoca_v7, datas_ep = _gerar_dev_epoca_v7(_ler_v7("desenvolvimento.jsonl"))
    dev_cal_v7, datas_cal = _gerar_dev_calibracao_v7(_ler_v7("dev_calibracao.jsonl"))
    dev_b_v7, datas_dev, cf_dev_stats = _gerar_dev_transferencia_b_v7()
    datas_ref_total = {**datas_ctrl, **datas_ad, **datas_ep, **datas_cal, **datas_dev}

    erros_est = verificar_qualidade_estrutural([x.model_dump() for x in adicionais_v7], [x.model_dump() for x in dev_b_v7], min_arestas_dev=25)
    if erros_est:
        raise RuntimeError(f"Falha estrutural v7: {erros_est}")
    erros_pre = verificar_dados(
        [x.model_dump() for x in treino_total],
        [x.model_dump() for x in dev_b_v7],
        estrito=True,
        tamanho_dev_esperado=len(dev_b_v7),
        datas_ref=datas_ref_total,
        exigir_pares_contrafactuais=True,
    )
    if erros_pre:
        raise RuntimeError(f"Falha preflight v7: {erros_pre}")

    mcd_trn = _auditar_mcd(dev_b_v7, treino_total, limiar_seq=0.80)
    mcd_cal = _auditar_mcd(dev_b_v7, dev_cal_v7, limiar_seq=0.80)
    mcd_ep = _auditar_mcd(dev_b_v7, dev_epoca_v7, limiar_seq=0.80)
    for nome_mcd, r in (("treino", mcd_trn), ("dev_cal", mcd_cal), ("dev_ep", mcd_ep)):
        if any(r[k] > 0 for k in ("exQ", "exC", "exEsqC", "seqC_ge_limiar")):
            raise RuntimeError(f"Violação MCD dev_b_v7 vs {nome_mcd}: {r}")

    refs = _carregar_textos_eval_abertos()
    refs["dev_cal_v7"] = {_norm(x.entrada.pergunta) for x in dev_cal_v7}
    refs["dev_epoca_v7"] = {_norm(x.entrada.pergunta) for x in dev_epoca_v7}
    trn_norm = {_norm(x.entrada.pergunta) for x in treino_total}
    dev_norm = {_norm(x.entrada.pergunta) for x in dev_b_v7}
    colisoes = {"treino_vs_dev_b_exato": len(trn_norm & dev_norm)}
    for nome_r, conj_r in refs.items():
        colisoes[f"treino_vs_{nome_r}_exato"] = len(trn_norm & conj_r)
        colisoes[f"dev_b_vs_{nome_r}_exato"] = len(dev_norm & conj_r)
    if any(v > 0 for v in colisoes.values()):
        raise RuntimeError(f"Colisões detectadas em v7: {colisoes}")

    dev_b_sem_cf = [x for x in dev_b_v7 if "cf_dataref" not in x.familia_id]
    probe_ad = auditar_probe_linear_tfidf(adicionais_v7, dev_b_sem_cf)
    if float(probe_ad["acc_dev_pct"]) > 62.0:
        raise RuntimeError(f"Probe linear TF-IDF acima de 62%: {probe_ad}")

    rel = gerar_relatorio_generalizacao(treino_total, dev_b_v7, novos_treino=adicionais_v7, datas_ref=datas_ref_total)
    rel["versao"] = "v8"
    rel["tamanhos"] = {
        "treino_total": len(treino_total),
        "base_v7_preservada": len(ctrl_v7),
        "base_v7_conflitos_e2_removidos": conflitos_trn,
        "adicionais_v8": len(adicionais_v7),
        "dev_epoca": len(dev_epoca_v7),
        "dev_calibracao": len(dev_cal_v7),
        "dev_transferencia_b": len(dev_b_v7),
    }
    rel["stats_treino_v8"] = stats_trn
    rel["cf_dev_b_stats"] = cf_dev_stats
    rel["probe_adicionais_vs_dev_b_sem_cf"] = probe_ad
    rel["mcd_disjuncao"] = {
        "dev_b_vs_treino": mcd_trn,
        "dev_b_vs_dev_calibracao": mcd_cal,
        "dev_b_vs_dev_epoca": mcd_ep,
        "colisoes_externas_abertas": colisoes,
    }

    _salvar_jsonl_e_manifesto(treino_total, SAIDA_V8_DIR / "treino_caminho_b.jsonl", SAIDA_V8_DIR / "manifesto_treino_cb.json", "treino")
    _salvar_jsonl_e_manifesto(ctrl_v7, SAIDA_V8_DIR / "treino_controle.jsonl", SAIDA_V8_DIR / "manifesto_treino_controle.json", "treino")
    _salvar_jsonl_e_manifesto(dev_epoca_v7, SAIDA_V8_DIR / "dev_epoca.jsonl", SAIDA_V8_DIR / "manifesto_dev_epoca.json", "desenvolvimento")
    _salvar_jsonl_e_manifesto(dev_cal_v7, SAIDA_V8_DIR / "dev_calibracao.jsonl", SAIDA_V8_DIR / "manifesto_dev_calibracao.json", "desenvolvimento")
    _salvar_jsonl_e_manifesto(dev_b_v7, SAIDA_V8_DIR / "dev_transferencia_b.jsonl", SAIDA_V8_DIR / "manifesto_dev_transferencia_b.json", "desenvolvimento")
    (SAIDA_V8_DIR / "datas_referencia_por_id.json").write_text(
        json.dumps(datas_ref_total, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    (SAIDA_V8_DIR / "relatorio_generalizacao_v8.json").write_text(
        json.dumps(rel, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )

    manifestos = _resolver_manifestos_etapa5(SAIDA_V8_DIR)
    _validar_transferencia(manifestos)
    print(json.dumps({k: rel[k] for k in ("versao", "tamanhos", "probe_adicionais_vs_dev_b_sem_cf", "mcd_disjuncao")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
