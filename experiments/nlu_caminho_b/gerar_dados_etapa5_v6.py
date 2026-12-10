"""Gera o corpus Caminho B v6 (100% base_v7 preservada, desconfundimento ortogonal e MCD/probe rigorosos)."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import date, timedelta
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any
import unicodedata
import zipfile

from epidemai.nlu.canon_trecho_nlu import normalizar_trecho, trecho_canonico
from epidemai.nlu.contrato_nlu_unificado import (
    AnotacaoNLU,
    ComponenteNLU,
    EntradaNLU,
    Trecho,
    decisoes_para_versao,
    validar_anotacao,
)
from experiments.dataset_analitico.saneamento_nlu import sanear_anotacao_v6
from experiments.nlu_caminho_b.auditoria_generalizacao import (
    _extrair_ngrams,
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
SAIDA_V6_DIR = Path(__file__).resolve().parent / "dados_etapa5_v6"

_PONT_BORDA = ".,;:?!"
_RE_CONECTOR_INICIO = re.compile(r"^(?:e\s+tamb[eé]m|e\s+depois|e|ou|mas)\s+", flags=re.IGNORECASE)
_RE_ANO_TROCA = re.compile(r"\b(20\d{2})\b")
_RE_NUM = re.compile(r"\b\d+\b")
_RE_DATA = re.compile(r"\b\d{1,2}/\d{1,2}/20\d{2}\b")

_ESTILOS_CF = ("nominal", "telegrafico", "verbal_passado")
_EIXOS_CF = ("ano", "mes_se", "ddmm")
_DENSIDADES = ("completa", "sem_local", "sem_periodo", "sem_local_nem_periodo")
_REGISTROS = ("interrogativo_natural", "coloquial_whatsapp", "telegrafico_ascii", "analitico_direto")

_ANOS_PASSADOS_BPE = ("2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026")
_ANOS_FUTUROS_NR = ("2028", "2029", "2030", "2031")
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
            raise ValueError(f"Span não canônico após saneamento em {resultado.id}: {comp.trecho.texto!r}")
        if comp.trecho.texto[0] in _PONT_BORDA or comp.trecho.texto[-1] in _PONT_BORDA:
            raise ValueError(f"Pontuação residual na borda em {resultado.id}: {comp.trecho.texto!r}")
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
    ligador: str = " e ",
    ligadores: list[str] | None = None,
    historico: list[str] | None = None,
) -> AnotacaoNLU:
    if len(partes) < 2:
        raise ValueError("item multi-componente requer ao menos 2 partes")
    seps = ligadores if ligadores is not None else [ligador] * (len(partes) - 1)
    if len(seps) != len(partes) - 1:
        raise ValueError("quantidade de ligadores deve ser len(partes) - 1")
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


def _realinhar_base_v7_temporal(
    itens: list[AnotacaoNLU],
    *,
    seed: int,
    p_shift: float = 0.72,
) -> tuple[list[AnotacaoNLU], dict[str, str]]:
    """Realinha anos em base_v7 preservando integralmente todos os exemplos e offsets."""
    rng = random.Random(seed)
    saida: list[AnotacaoNLU] = []
    datas_ref: dict[str, str] = {}

    for idx, item in enumerate(itens):
        tem_nr_futuro = any(
            c.decisao == "nao_respondível" and ("2028" in c.trecho.texto or "2029" in c.trecho.texto)
            for c in item.componentes
        )
        tem_doc = any(c.decisao == "documental" for c in item.componentes)
        pergunta_orig = item.entrada.pergunta
        mapa: dict[str, str] = {}

        if tem_nr_futuro:
            ano_fut = _ANOS_FUTUROS_NR[idx % len(_ANOS_FUTUROS_NR)]
            mapa["2028"] = ano_fut
            ano_ref = int(ano_fut) - 1
            datas_ref[item.id] = f"{ano_ref}-{((idx % 8) + 2):02d}-{((idx % 17) + 10):02d}"
        elif (not tem_doc) and rng.random() < p_shift:
            for orig in ("2021", "2022", "2023", "2024"):
                if orig in pergunta_orig:
                    mapa[orig] = _ANOS_PASSADOS_BPE[(idx + int(orig)) % len(_ANOS_PASSADOS_BPE)]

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

        if item.id not in datas_ref:
            anos_q = [int(a) for a in _RE_ANO_TROCA.findall(item_novo.entrada.pergunta)]
            if anos_q:
                ano_max = max(anos_q)
                if ano_max <= 2027 and rng.random() < 0.7:
                    ano_r = rng.randint(ano_max + 1, min(2028, ano_max + 2))
                    datas_ref[item.id] = f"{ano_r:04d}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
                else:
                    datas_ref[item.id] = f"{ano_max:04d}-12-{rng.randint(15, 28):02d}"
            else:
                datas_ref[item.id] = f"{rng.randint(2020, 2027):04d}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        saida.append(item_novo)

    return saida, datas_ref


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
    forcar_ascii_telegrafico: bool = True,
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
                if est == "telegrafico" and forcar_ascii_telegrafico and (gerados % 2 == 0):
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


# Conceitos epistêmicos de fronteira DISJUNTOS de holdout_150 e benchmark_180 (<= 3 usos por item)
_CONCEITOS_NR_TRN: tuple[str, ...] = (
    # Eixo 1: parâmetros contínuos de beira-leito / exames laboratoriais fora da ficha
    "pressão arterial invasiva horária", "balanço hídrico acumulado de UTI",
    "lactato sérico arterial seriado", "pH venoso na admissão", "débito urinário por turno",
    "glicemia capilar de seis horas", "escore de SOFA evolutivo", "frequência cardíaca noturna",
    "pressão de platô ventilatória", "bilirrubina indireta plasmática", "ferritina sérica dosada",
    "amilase pancreática inicial", "fração excretada de ureia", "tempo de protrombina RNI",
    "depuração estimada de creatinina", "saturação venosa mista", "escala de coma de Glasgow",
    "albumina sérica na entrada", "nível de fibrinogênio basal", "sódio urinário coletado",
    "osmolaridade plasmática medida", "bicarbonato arterial de controle", "índice de oxigenação arterial",
    "pressão inspiratória máxima", "taxa de filtração glomerular estimada", "potássio sérico de retorno",
    "fósforo plasmático diário", "cálcio iônico corrigido", "creatina quinase muscular",
    "desidrogenase lática venosa", "plaquetometria horária de leito", "hematócrito capilar seriado",
    # Eixo 2: denominadores populacionais informais / sazonais / móveis externos à ficha
    "passageiros diários em terminais fluviais", "visitantes sem ingresso em feiras regionais",
    "hóspedes ocasionais sem cadastro oficial", "safristas sazonais em alojamentos rurais",
    "estudantes de passagem em alojamento aberto", "espectadores de torneios abertos municipais",
    "veranistas temporários em casas de temporada", "usuários flutuantes de linhas rodoviárias",
    "pescadores itinerantes em deslocamento costeiro", "romeiros de passagem pelo município",
    "ocupantes informais de áreas recém-ocupadas", "prestadores avulsos sem registro sindical",
    "moradores de passagem em abrigos provisórios", "visitantes noturnos de zonas portuárias",
    "trabalhadores temporários de colheita agrícola", "transeuntes de fronteira sem vínculo",
    # Eixo 3: iceberg subclínico / comunidade assintomática não notificada
    "moradores assintomáticos nunca testados", "portadores oligossintomáticos sem consulta",
    "quadros leves tratados apenas em domicílio", "infecções silenciosas fora da rede sentinela",
    "contactantes sem busca assistencial registrada", "expostos comunitários sem coleta diagnóstica",
    "episódios subclínicos não captados no território", "transmissão oculta sem passagem por serviço",
    "casos brandos sem procura ambulatorial", "reinfecções leves fora do radar assistencial",
    "adultos assintomáticos sem testagem laboratorial", "crianças com infecção subclínica domiciliar",
    "vizinhos expostos sem registro de atendimento", "portadores sem manifestação clínica formal",
    # Eixo 4: identificação nominal / sigilo / contato individual
    "nome da mãe do notificado", "telefone celular pessoal do acompanhante",
    "endereço residencial completo com CEP", "número de CPF do responsável legal",
    "código de prontuário nominal do leito", "documento de identidade civil do paciente",
    "contato pessoal de WhatsApp da família", "assinatura digitalizada do declarante",
    "placa do veículo da remoção privada", "e-mail particular cadastrado na recepção",
    # Eixo 5: custos financeiros / faturamento suplementar / insumos administrativos
    "valor de reembolso pago por plano privado", "gasto diário de refeição terceirizada",
    "glosa financeira aplicada ao convênio local", "preço de aquisição de gerador reserva",
    "custo de hora extra da equipe de limpeza", "tarifa bancária de repasse da unidade",
    "orçamento de manutenção predial do setor", "despesa mensal com lavanderia terceirizada",
    # Eixo 6 & 7: contrafactuais individuais / hábitos subjetivos
    "se o paciente teria alta antes caso mudasse de ala",
    "probabilidade individual de melhora com outro esquema",
    "marca de colchão utilizada na residência", "horas diárias de sono antes dos sintomas",
    "opinião subjetiva da família sobre o acolhimento", "frequência de viagens de lazer particulares",
)

_CONCEITOS_NR_DEV_B: tuple[str, ...] = (
    "eletroneuromiografia periférica evolutiva", "capnografia expiratória contínua",
    "osmolaridade urinária seriada", "peptídeo natriurético tipo B",
    "tempo de tromboplastina ativada", "magnésio ionizado plasmático",
    "tripulantes embarcações em escala portuária", "peregrinos em travessia intermunicipal",
    "comerciantes avulsos em eventos noturnos", "visitantes sazonais sem domicílio fixo",
    "portadores comunitários totalmente assintomáticos", "indivíduos subclínicos sem procura clínica",
    "contatos domiciliares sem registro assistencial", "filiação paterna nominal do paciente",
    "logradouro residencial exato com número", "fatura de internação de operadora suplementar",
    "taxa de remuneração médica do plantão privado", "se aquele caso evoluiria sem complicação com outra conduta",
    "preferência alimentar individual antes do episódio", "custo da hotelaria hospitalar particular",
)


def _formatar_densidade(tpl: str, *, obj: str, ag: str, loc: str, ano: str, densidade: str) -> str:
    if densidade == "completa":
        return tpl.format(obj=obj, ag=ag, loc_part=f" em {loc}", per_part=f" em {ano}", loc=loc, ano=ano)
    if densidade == "sem_local":
        return tpl.format(obj=obj, ag=ag, loc_part="", per_part=f" em {ano}", loc="", ano=ano)
    if densidade == "sem_periodo":
        return tpl.format(obj=obj, ag=ag, loc_part=f" em {loc}", per_part="", loc=loc, ano="")
    return tpl.format(obj=obj, ag=ag, loc_part="", per_part="", loc="", ano="")


def _gerar_bloco_ortogonal_1c(
    add1,
    vistos_norm: set[str],
    datas_ref: dict[str, str],
) -> Counter[str]:
    stats: Counter[str] = Counter()
    # Aberturas compartilhadas propositalmente entre múltiplas classes para evitar atalhos lexicais
    estruturas_nr = (
        "Qual foi o valor médio de {obj} para {ag}{loc_part}{per_part}?",
        "Me mostra os registros de {obj} em quadros de {ag}{loc_part}{per_part}.",
        "Preciso dos dados de {obj} referentes a {ag}{loc_part}{per_part}.",
        "Confira o indicador de {obj} envolvendo {ag}{loc_part}{per_part}.",
        "Quantos pacientes apresentaram {obj} em {ag}{loc_part}{per_part}?",
        "Qual é o índice de {obj} ligado a {ag}{loc_part}{per_part}?",
        "Me passa a relação de {obj} sobre {ag}{loc_part}{per_part}.",
        "Quero consultar {obj} junto aos episódios de {ag}{loc_part}{per_part}.",
    )
    estruturas_exec = (
        "Qual foi o total de {metrica} de {ag}{loc_part} em {ano}?",
        "Me mostra os registros de {metrica} em quadros de {ag}{loc_part} no ano de {ano}.",
        "Preciso dos dados de {metrica} referentes a {ag}{loc_part} durante {ano}.",
        "Confira o indicador de {metrica} envolvendo {ag}{loc_part} no ciclo de {ano}.",
        "Quantos pacientes tiveram {metrica} para {ag}{loc_part} em {ano}?",
        "Me passa a relação de {metrica} sobre {ag}{loc_part} em {ano}.",
        "Quero consultar o percentual de {metrica} para {ag}{loc_part} referente a {ano}.",
        "Informe a distribuição por faixa etária em {metrica} de {ag}{loc_part} em {ano}.",
    )
    metricas_exec = (
        "casos notificados", "internações hospitalares", "óbitos confirmados",
        "admissões em leito crítico", "exames encerrados", "notificações pediátricas",
        "evoluções com alta clínica", "registros em gestantes",
        "suspeitos descartados", "atendimentos masculinos", "encerramentos laboratoriais",
        "alertas ativos", "hospitalizações em idosos", "doses aplicadas",
    )
    estruturas_clar = (
        "Quantos casos de {ag}{loc_part} constam na base?",
        "Me passa a relação de óbitos de {ag}{loc_part}.",
        "Preciso dos dados de internações referentes a {ag}{loc_part}.",
        "Confira o total de notificações envolvendo {ag}{loc_part}.",
        "Me mostra os registros hospitalares de {ag}{loc_part}.",
        "Quero consultar os indicadores recentes de {ag} sem detalhar mês ou ano.",
        "E na região vizinha considerando o recorte anterior em {ano}?",
        "Qual foi o acumulado entre novembro e fevereiro de {ano} para {ag}{loc_part}?",
    )
    estruturas_doc = (
        "Qual é o critério oficial de encerramento para {ag}{doc_extra}?",
        "Me mostra a definição de caso suspeito para {ag}{doc_extra}.",
        "Preciso das orientações da ficha de notificação para {ag}{doc_extra}.",
        "Confira o protocolo de coleta e envio laboratorial em {ag}{doc_extra}.",
        "Qual o prazo preconizado no guia técnico para registrar {ag}{doc_extra}?",
        "Explique os sinais de alarme descritos no manual para {ag}{doc_extra}.",
        "Quais campos são obrigatórios no preenchimento da ocorrência de {ag}{doc_extra}?",
        "Como o protocolo vigente orienta a condução clínica inicial de {ag}{doc_extra}?",
    )
    estruturas_fe = (
        "Qual o procedimento para resetar minha senha de acesso ao sistema da unidade?",
        "Me passa uma receita médica de antibiótico para dor de garganta infantil.",
        "Preciso dos dados da minha folha salarial e saldo de férias deste mês.",
        "Confira a previsão meteorológica de chuvas para o feriado regional.",
        "Como configurar o roteador da recepção para imprimir etiquetas de setor?",
        "Qual posologia de analgésico adulto devo tomar antes de dormir hoje?",
        "Me mostra o passo a passo de um bolo caseiro simples para o café da equipe.",
        "Como aprovar o pagamento da conta de energia elétrica do prédio administrativo?",
        "Quais remédios controlarão minha pressão alta em casa sem consulta?",
        "Como instalar atualização do navegador e limpar cache da estação local?",
        "Qual o horário do ônibus intermunicipal saindo do centro no sábado?",
        "Como emitir segunda via da carteira de habilitação vencida neste ano?",
    )

    # 1) nao_respondível (260 itens, 50% sem período, ~50% sem local, >= 28% ASCII sem acento)
    gerados_nr = 0
    tent = 0
    while gerados_nr < 260:
        dens = _DENSIDADES[(gerados_nr + (1 if gerados_nr % 2 == 0 else 0)) % 4]
        if gerados_nr % 2 == 0 and dens in ("completa", "sem_local"):
            dens = "sem_periodo" if gerados_nr % 4 == 0 else "sem_local_nem_periodo"
        obj = _CONCEITOS_NR_TRN[(gerados_nr + tent * 3) % len(_CONCEITOS_NR_TRN)]
        ag = _AGRAVOS_TRN[(gerados_nr * 3 + tent) % len(_AGRAVOS_TRN)]
        loc = _LOCAIS_TRN[(gerados_nr * 5 + tent) % len(_LOCAIS_TRN)]
        ano = _ANOS_PASSADOS_BPE[(gerados_nr + tent) % len(_ANOS_PASSADOS_BPE)]
        tpl = estruturas_nr[(gerados_nr + tent) % len(estruturas_nr)]
        q = _formatar_densidade(tpl, obj=obj, ag=ag, loc=loc, ano=ano, densidade=dens)
        q = re.sub(r"\s+", " ", q).replace(" ?", "?").replace(" .", ".").strip()
        reg = _REGISTROS[(gerados_nr + tent) % len(_REGISTROS)]
        if reg == "telegrafico_ascii":
            q = _sem_acento(q).lower().rstrip("?.")
        elif reg == "coloquial_whatsapp" and "?" in q:
            q = q.lower()
        tent += 1
        nq = _norm(q)
        if nq in vistos_norm:
            continue
        vistos_norm.add(nq)
        uid = add1(f"v6_nr_ortog_{dens}", q, "nao_respondível")
        datas_ref[uid] = _data_espalhada(gerados_nr + 100, min(2028, int(ano) + 1))
        gerados_nr += 1
        stats[f"nr_{dens}"] += 1
        if reg == "telegrafico_ascii":
            stats["nr_ascii"] += 1

    # 2) executar (150 itens, completa e sem_local, >= 30% ASCII)
    gerados_ex = 0
    tent = 0
    while gerados_ex < 150:
        dens = "completa" if gerados_ex % 2 == 0 else "sem_local"
        met = metricas_exec[(gerados_ex + tent) % len(metricas_exec)]
        ag = _AGRAVOS_TRN[(gerados_ex * 5 + tent * 2) % len(_AGRAVOS_TRN)]
        loc = _LOCAIS_TRN[(gerados_ex * 3 + tent) % len(_LOCAIS_TRN)]
        ano = _ANOS_PASSADOS_BPE[(gerados_ex + tent) % len(_ANOS_PASSADOS_BPE)]
        tpl = estruturas_exec[(gerados_ex + tent) % len(estruturas_exec)]
        q = tpl.format(metrica=met, ag=ag, loc_part=(f" em {loc}" if dens == "completa" else ""), ano=ano)
        reg = _REGISTROS[(gerados_ex + tent) % len(_REGISTROS)]
        if reg == "telegrafico_ascii":
            q = _sem_acento(q).lower().rstrip("?.")
        elif reg == "coloquial_whatsapp":
            q = q.lower()
        tent += 1
        nq = _norm(q)
        if nq in vistos_norm:
            continue
        vistos_norm.add(nq)
        uid = add1(f"v6_exec_ortog_{dens}", q, "executar")
        datas_ref[uid] = _data_espalhada(gerados_ex + 500, min(2028, int(ano) + 1))
        gerados_ex += 1
        if reg == "telegrafico_ascii":
            stats["exec_ascii"] += 1

    # 3) clarificar (130 itens, sem período ou vago ou elipse ou intervalo invertido, >= 30% ASCII)
    gerados_cl = 0
    tent = 0
    while gerados_cl < 130:
        ag = _AGRAVOS_TRN[(gerados_cl * 7 + tent) % len(_AGRAVOS_TRN)]
        loc = _LOCAIS_TRN[(gerados_cl * 4 + tent) % len(_LOCAIS_TRN)]
        ano = _ANOS_PASSADOS_BPE[(gerados_cl + tent) % len(_ANOS_PASSADOS_BPE)]
        loc_part = f" em {loc}" if gerados_cl % 2 == 0 else ""
        tpl = estruturas_clar[(gerados_cl + tent) % len(estruturas_clar)]
        q = tpl.format(ag=ag, loc_part=loc_part, ano=ano)
        reg = _REGISTROS[(gerados_cl + tent) % len(_REGISTROS)]
        if reg == "telegrafico_ascii":
            q = _sem_acento(q).lower().rstrip("?.")
        tent += 1
        nq = _norm(q)
        if nq in vistos_norm:
            continue
        vistos_norm.add(nq)
        uid = add1("v6_clar_ortog", q, "clarificar")
        datas_ref[uid] = _data_espalhada(gerados_cl + 900, min(2028, int(ano) + 1))
        gerados_cl += 1
        if reg == "telegrafico_ascii":
            stats["clar_ascii"] += 1

    # 4) documental (110 itens, com e sem menção de ano/UF, >= 35% ASCII telegráfico)
    doc_extras = ("", " segundo a atualização de 2024", " na rede estadual", " em gestantes e idosos", "")
    gerados_dc = 0
    tent = 0
    while gerados_dc < 110:
        ag = _AGRAVOS_TRN[(gerados_dc * 3 + tent) % len(_AGRAVOS_TRN)]
        ext = doc_extras[(gerados_dc + tent) % len(doc_extras)]
        tpl = estruturas_doc[(gerados_dc + tent) % len(estruturas_doc)]
        q = tpl.format(ag=ag, doc_extra=ext)
        eh_ascii = (gerados_dc % 5 in (0, 2))
        if eh_ascii:
            q = _sem_acento(q).lower().rstrip("?.")
        tent += 1
        nq = _norm(q)
        if nq in vistos_norm:
            continue
        vistos_norm.add(nq)
        uid = add1("v6_doc_ortog", q, "documental")
        datas_ref[uid] = _data_espalhada(gerados_dc + 1200, 2026)
        gerados_dc += 1
        if eh_ascii:
            stats["doc_ascii"] += 1

    # 5) fora_escopo (110 itens variados, com e sem ano/local, >= 35% ASCII)
    fe_detalhes = (
        "na rede local de {loc}", "durante o expediente de {ano}", "no setor de protocolo em {loc}",
        "para a equipe do turno noturno em {ano}", "na rotina administrativa da unidade de {loc}",
        "sem acesso ao portal interno em {ano}", "na atualização cadastral de usuários de {loc}",
        "para atendimento particular residencial em {loc}", "na planilha financeira de {ano}",
        "para organização interna da sala em {loc}",
    )
    gerados_fe = 0
    tent = 0
    while gerados_fe < 110:
        if tent > 5000:
            raise RuntimeError(f"Espaço combinatório esgotado em fora_escopo ({gerados_fe}/110)")
        base_fe = estruturas_fe[(gerados_fe + tent) % len(estruturas_fe)]
        loc_fe = _LOCAIS_TRN[(gerados_fe * 3 + tent) % len(_LOCAIS_TRN)]
        ano_fe = _ANOS_PASSADOS_BPE[(gerados_fe + tent) % len(_ANOS_PASSADOS_BPE)]
        if gerados_fe >= 12 or gerados_fe % 2 == 1:
            det = fe_detalhes[(gerados_fe + tent) % len(fe_detalhes)].format(loc=loc_fe, ano=ano_fe)
            q = base_fe.rstrip("?.") + f" ({det})?"
        else:
            q = base_fe
        eh_ascii = (gerados_fe % 3 == 0)
        if eh_ascii:
            q = _sem_acento(q).lower().rstrip("?.")
        tent += 1
        nq = _norm(q)
        if nq in vistos_norm:
            continue
        vistos_norm.add(nq)
        uid = add1("v6_fe_ortog", q, "fora_escopo")
        datas_ref[uid] = _data_espalhada(gerados_fe + 1500, 2025)
        gerados_fe += 1
        if eh_ascii:
            stats["fe_ascii"] += 1

    return stats


def _gerar_bloco_multi_coerente(
    add_multi,
    vistos_norm: set[str],
) -> Counter[str]:
    stats: Counter[str] = Counter()
    conectores = (". ", "; ", ". Além disso, ", " e ", "; paralelamente, ")

    # 120 2c (independente com NR sem período/clar/doc/fe + linear)
    for i in range(120):
        ag = _AGRAVOS_TRN[(i * 3) % len(_AGRAVOS_TRN)]
        ag2 = _AGRAVOS_TRN[(i * 3 + 5) % len(_AGRAVOS_TRN)]
        loc = _LOCAIS_TRN[(i * 5) % len(_LOCAIS_TRN)]
        ano = 2020 + (i % 6)
        obj_nr = _CONCEITOS_NR_TRN[i % len(_CONCEITOS_NR_TRN)]
        ascii_mode = (i % 4 == 0)
        if i % 4 == 0:
            partes = [
                (f"Quantos casos de {ag} foram confirmados em {loc} em {ano}", "executar", []),
                (f"informe {obj_nr} dos pacientes de {ag2}", "nao_respondível", []),
            ]
            fam = "v6_2c_indep_exec_nr"
        elif i % 4 == 1:
            partes = [
                (f"Consulte os óbitos de {ag} em {loc} em {ano}", "executar", []),
                ("qual percentual evoluiu para internação crítica nesse recorte", "executar", ["c0"]),
            ]
            fam = "v6_2c_linear_exec"
        elif i % 4 == 2:
            partes = [
                (f"Explique a definição operacional de {ag} no guia vigente", "documental", []),
                (f"prescreva antibiótico domiciliar para {ag2}", "fora_escopo", []),
            ]
            fam = "v6_2c_indep_doc_fe"
        else:
            partes = [
                (f"Mostre as internações de {ag} em {loc} em {ano}", "executar", []),
                (f"verifique as notificações de {ag2} em {loc}", "clarificar", []),
            ]
            fam = "v6_2c_indep_exec_clar"
        if ascii_mode:
            partes = [(_sem_acento(t).lower(), d, deps) for t, d, deps in partes]
        lig = conectores[i % len(conectores)]
        add_multi(fam, partes, _data_espalhada(i + 2000, min(2028, ano + 1)), ligador=lig)
        stats["n_2c"] += 1

    # 120 3c (linear 2-hops, divergente, convergente, catafórico)
    for i in range(120):
        ag = _AGRAVOS_TRN[(i * 7 + 1) % len(_AGRAVOS_TRN)]
        loc1 = _LOCAIS_TRN[(i * 2) % len(_LOCAIS_TRN)]
        loc2 = _LOCAIS_TRN[(i * 2 + 7) % len(_LOCAIS_TRN)]
        ano = 2020 + (i % 6)
        obj_nr = _CONCEITOS_NR_TRN[(i + 20) % len(_CONCEITOS_NR_TRN)]
        topo = i % 4
        if topo == 0:  # linear 2 hops
            partes = [
                (f"Levante os casos notificados de {ag} em {loc1} no ano de {ano}", "executar", []),
                ("separe apenas os hospitalizados em enfermaria desse conjunto", "executar", ["c0"]),
                ("aponte a conduta de manejo clínico recomendada para esse subconjunto", "documental", ["c1"]),
            ]
            fam = "v6_3c_linear"
        elif topo == 1:  # divergente
            partes = [
                (f"Recupere os atendimentos de {ag} em {loc1} em {ano}", "executar", []),
                ("qual o critério de isolamento hospitalar descrito para esse agravo", "documental", ["c0"]),
                (f"confronte o mesmo indicador no município de {loc2}", "executar", ["c0"]),
            ]
            fam = "v6_3c_divergente"
        elif topo == 2:  # convergente
            partes = [
                (f"Quantos óbitos confirmados de {ag} ocorreram em {loc1} em {ano}", "executar", []),
                (f"quantas internações de {ag} ocorreram em {loc2} em {ano}", "executar", []),
                ("calcule a diferença proporcional entre ambos os levantamentos", "executar", ["c0", "c1"]),
            ]
            fam = "v6_3c_convergente"
        else:  # catafórico (aresta reversa c0 -> c1) ou misto com NR
            if i % 8 == 3:
                partes = [
                    ("considerando a extração principal citada adiante, calcule a proporção de gestantes", "executar", ["c1"]),
                    (f"consulte os registros de {ag} em {loc1} durante {ano}", "executar", []),
                    (f"informe ainda {obj_nr} nesse grupo", "nao_respondível", ["c1"]),
                ]
                fam = "v6_3c_cataforico"
            else:
                partes = [
                    (f"Liste as ocorrências graves de {ag} em {loc1} em {ano}", "executar", []),
                    ("indique o critério oficial para esse grupo", "documental", ["c0"]),
                    (f"extraia também {obj_nr}", "nao_respondível", []),
                ]
                fam = "v6_3c_misto_nr"
        if i % 5 == 0:
            partes = [(_sem_acento(t).lower(), d, deps) for t, d, deps in partes]
        add_multi(fam, partes, _data_espalhada(i + 2500, min(2028, ano + 1)), ligador="; ")
        stats["n_3c"] += 1

    # 120 4c (diamante misto UNÍVOCO + linear 3-hops + divergente 4c + catafórico 4c)
    for i in range(120):
        ag = _AGRAVOS_TRN[(i * 5 + 3) % len(_AGRAVOS_TRN)]
        loc1 = _LOCAIS_TRN[(i * 3 + 1) % len(_LOCAIS_TRN)]
        loc2 = _LOCAIS_TRN[(i * 3 + 9) % len(_LOCAIS_TRN)]
        ano = 2020 + (i % 6)
        topo = i % 3
        if topo == 0:  # diamante misto com anáfora 100% unívoca!
            partes = [
                (f"Consulte as internações de {ag} em {loc1} no ano de {ano}", "executar", []),
                ("filtre o recorte pediátrico dessa consulta inicial", "executar", ["c0"]),
                ("separe o subgrupo de idosos da seleção de origem", "executar", ["c0"]),
                ("compare os dois subgrupos demográficos resultantes", "executar", ["c1", "c2"]),
            ]
            fam = "v6_4c_misto"
        elif topo == 1:  # linear 3 hops
            partes = [
                (f"Busque os suspeitos de {ag} registrados em {loc1} em {ano}", "executar", []),
                ("filtre somente os casos confirmados dessa amostra", "executar", ["c0"]),
                ("calcule a taxa de mortalidade hospitalar desse subconjunto confirmado", "executar", ["c1"]),
                ("indique o capítulo do manual referente a esse indicador final", "documental", ["c2"]),
            ]
            fam = "v6_4c_linear"
        else:  # divergente 4c
            partes = [
                (f"Apure os boletins de {ag} em {loc1} referente a {ano}", "executar", []),
                ("liste os sinais de gravidade descritos no guia para esses registros", "documental", ["c0"]),
                (f"verifique o equivalente epidemiológico de {loc2} no mesmo ano", "executar", ["c0"]),
                ("informe o prazo normativo de encerramento dessa notificação inicial", "documental", ["c0"]),
            ]
            fam = "v6_4c_divergente"
        add_multi(fam, partes, _data_espalhada(i + 3000, min(2028, ano + 1)), ligador="; ")
        stats["n_4c"] += 1
    return stats


def _balancear_atalhos_aditivo(
    itens_base: list[AnotacaoNLU],
    add1,
    vistos_norm: set[str],
    datas_ref: dict[str, str],
) -> dict[str, Any]:
    """Neutraliza n-gramas unilaterais extremos adicionando contraexemplos rivais sem podar base_v7."""
    por_classe: dict[str, Counter[str]] = defaultdict(Counter)
    total_gram: Counter[str] = Counter()
    for it in itens_base:
        for comp in it.componentes:
            for g in _extrair_ngrams(comp.trecho.texto):
                por_classe[comp.decisao][g] += 1
                total_gram[g] += 1

    verbos_controle = ("determine", "recupere", "extraia", "verifique", "apure", "explique", "detalhe", "contabilize")
    rivais = {
        "executar": ("clarificar", "nao_respondível", "documental"),
        "nao_respondível": ("executar", "clarificar", "documental"),
        "documental": ("executar", "nao_respondível", "fora_escopo"),
        "fora_escopo": ("documental", "nao_respondível", "clarificar"),
        "clarificar": ("executar", "nao_respondível", "documental"),
    }
    templates_rivais = {
        "executar": (
            "{V} quantos casos confirmados de {ag} ocorreram em {loc} no ano de {ano}.",
            "{V} o total de óbitos de {ag} em {loc} referente a {ano}.",
        ),
        "clarificar": (
            "{V} os dados de {ag} em {loc} sem especificar período.",
            "{V} quantas internações de {ag} ocorreram em {loc}.",
        ),
        "nao_respondível": (
            "{V} o valor de {obj} entre casos de {ag} em {loc}.",
            "{V} os dados de {obj} ligados a {ag} em {ano}.",
        ),
        "documental": (
            "{V} o critério oficial de encerramento clínico para {ag} no guia vigente.",
            "{V} o prazo de notificação e coleta laboratorial descrito para {ag}.",
        ),
        "fora_escopo": (
            "{V} como redefinir a senha de acesso no terminal administrativo de {loc}.",
            "{V} a dose diária de analgésico indicada para quadro febril doméstico.",
        ),
    }

    adicionados = 0
    for idx_v, verbo in enumerate(verbos_controle):
        cnts = {c: por_classe[c].get(verbo, 0) for c in decisoes_para_versao("2.0.0")}
        tot = sum(cnts.values())
        cls_dom, n_dom = max(cnts.items(), key=lambda kv: kv[1])
        if tot >= 20 and n_dom / max(1, tot) < 0.72:
            continue
        for c_rival in rivais[cls_dom]:
            for rep in range(5):
                ag = _AGRAVOS_TRN[(idx_v * 3 + rep) % len(_AGRAVOS_TRN)]
                loc = _LOCAIS_TRN[(idx_v * 5 + rep) % len(_LOCAIS_TRN)]
                ano = _ANOS_PASSADOS_BPE[(idx_v + rep) % len(_ANOS_PASSADOS_BPE)]
                obj = _CONCEITOS_NR_TRN[(idx_v * 7 + rep + 40) % len(_CONCEITOS_NR_TRN)]
                tpl = templates_rivais[c_rival][rep % len(templates_rivais[c_rival])]
                q = tpl.format(V=verbo.capitalize(), ag=ag, loc=loc, ano=ano, obj=obj)
                if rep % 3 == 0:
                    q = _sem_acento(q).lower()
                nq = _norm(q)
                if nq in vistos_norm:
                    continue
                vistos_norm.add(nq)
                uid = add1(f"v6_bal_{verbo}_{c_rival}", q, c_rival)
                datas_ref[uid] = _data_espalhada(adicionados + 4000, min(2028, int(ano) + 1))
                adicionados += 1
    return {"adicionados_balanceamento": adicionados}


def _gerar_dev_epoca_v6(dev_orig: list[AnotacaoNLU]) -> tuple[list[AnotacaoNLU], dict[str, str]]:
    reais, datas_base = _realinhar_base_v7_temporal(dev_orig, seed=101, p_shift=0.72)
    base_ep: list[AnotacaoNLU] = []
    for it in reais:
        san = _sanear_100_canonico(it)
        if not verificar_qualidade_estrutural([san.model_dump()], [], min_arestas_dev=0):
            base_ep.append(san)
    datas_ref = {it.id: datas_base[it.id] for it in base_ep}

    moldes_ep = {
        "nominal": (
            "Quantos registros médicos de {ag} constam em {loc} {per}?",
            "Qual o número de notificações de {ag} em {loc} {per}?",
        ),
        "telegrafico": (
            "{ag} {loc_uf} {per_tel}",
            "registros {ag} {loc} {per_tel}",
        ),
        "verbal_passado": (
            "Quantos casos de {ag} foram confirmados em {loc} {per}?",
            "Quantas internações de {ag} ocorreram em {loc} {per}?",
        ),
    }
    cf_ep, datas_cf, _ = _gerar_bloco_cf_matriz_3x3(
        pares_por_celula=3,
        prefixo_id="cb_ep_v6_cf",
        prefixo_fam="ep_cf_dataref",
        agravos=_AGRAVOS_CAL,
        locais=_LOCAIS_EPOCA,
        moldes=moldes_ep,
        seed_offset=300,
    )
    datas_ref.update(datas_cf)

    extras_ep: list[AnotacaoNLU] = []
    idx_ex = 0
    for j in range(10):
        ag = _AGRAVOS_CAL[j % len(_AGRAVOS_CAL)]
        loc = _LOCAIS_EPOCA[j % len(_LOCAIS_EPOCA)]
        obj = _CONCEITOS_NR_TRN[(j + 55) % len(_CONCEITOS_NR_TRN)]
        q_nr = _sem_acento(f"mostre {obj} em {ag} {loc}").lower() if j % 2 == 0 else f"Qual o valor de {obj} para {ag}?"
        uid = f"cb_ep_v6_x_{idx_ex:04d}"
        idx_ex += 1
        extras_ep.append(_item_1comp(uid, "ep_v6_nr", q_nr, "nao_respondível"))
        datas_ref[uid] = _data_espalhada(j + 4100, 2025)

        q_doc = _sem_acento(f"criterios encerramento guia {ag}").lower()
        uid2 = f"cb_ep_v6_x_{idx_ex:04d}"
        idx_ex += 1
        extras_ep.append(_item_1comp(uid2, "ep_v6_doc", q_doc, "documental"))
        datas_ref[uid2] = _data_espalhada(j + 4200, 2026)

    for j in range(10):
        ag = _AGRAVOS_CAL[j % len(_AGRAVOS_CAL)]
        loc = _LOCAIS_EPOCA[j % len(_LOCAIS_EPOCA)]
        partes = [
            (f"Consulte internações de {ag} em {loc} em 2023", "executar", []),
            ("separe o subgrupo pediátrico dessa amostra inicial", "executar", ["c0"]),
            ("filtre o recorte gestante da consulta de origem", "executar", ["c0"]),
            ("compare os dois conjuntos obtidos", "executar", ["c1", "c2"]),
        ]
        uid = f"cb_ep_v6_x_{idx_ex:04d}"
        idx_ex += 1
        extras_ep.append(_item_multi(uid, "ep_v6_misto_4c", partes, ligador="; "))
        datas_ref[uid] = _data_espalhada(j + 4300, 2025)

    for j in range(10):
        q_fe = _sem_acento(f"como alterar senha portal sistema unidade {2020 + (j % 5)}").lower()
        uid = f"cb_ep_v6_x_{idx_ex:04d}"
        idx_ex += 1
        extras_ep.append(_item_1comp(uid, "ep_v6_fe", q_fe, "fora_escopo"))
        datas_ref[uid] = _data_espalhada(j + 4400, 2025)

    return base_ep + cf_ep + extras_ep, datas_ref


def _gerar_dev_calibracao_v6(dev_cal_orig: list[AnotacaoNLU]) -> tuple[list[AnotacaoNLU], dict[str, str]]:
    reais, datas_base = _realinhar_base_v7_temporal(dev_cal_orig, seed=202, p_shift=0.72)
    base_cal: list[AnotacaoNLU] = []
    for it in reais:
        san = _sanear_100_canonico(it)
        if not verificar_qualidade_estrutural([san.model_dump()], [], min_arestas_dev=0):
            base_cal.append(san)
    datas_ref = {it.id: datas_base[it.id] for it in base_cal}

    moldes_cal = {
        "nominal": (
            "Qual foi o volume de notificações de {ag} em {loc} {per}?",
            "Qual o quantitativo de ocorrências de {ag} para {loc} {per}?",
        ),
        "telegrafico": (
            "casos {ag} {loc_uf} {per_tel}",
            "boletim {ag} {loc} {per_tel}",
        ),
        "verbal_passado": (
            "Quantos pacientes de {ag} foram notificados em {loc} {per}?",
            "Quantas fichas de {ag} deram entrada em {loc} {per}?",
        ),
    }
    cf_cal, datas_cf, _ = _gerar_bloco_cf_matriz_3x3(
        pares_por_celula=4,
        prefixo_id="cb_cal_v6_cf",
        prefixo_fam="cal_cf_dataref",
        agravos=_AGRAVOS_CAL,
        locais=_LOCAIS_CAL,
        moldes=moldes_cal,
        seed_offset=600,
    )
    datas_ref.update(datas_cf)

    extras_cal: list[AnotacaoNLU] = []
    idx_c = 0

    def add_mc(fam: str, partes: list[tuple[str, str, list[str]]], dt: str, *, ligador: str = "; ") -> None:
        nonlocal idx_c
        uid = f"cb_cal_v6_mc_{idx_c:04d}"
        idx_c += 1
        extras_cal.append(_item_multi(uid, fam, partes, ligador=ligador))
        datas_ref[uid] = dt

    for i in range(45):
        ag = _AGRAVOS_CAL[i % len(_AGRAVOS_CAL)]
        loc = _LOCAIS_CAL[i % len(_LOCAIS_CAL)]
        ano = 2021 + (i % 5)
        if i % 3 == 0:
            partes = [
                (f"Levante os casos de {ag} em {loc} em {ano}", "executar", []),
                ("separe os internados em UTI desse total", "executar", ["c0"]),
            ]
            fam = "calm6_lin_2c"
        elif i % 3 == 1:
            partes = [
                (f"Quantos registros de {ag} há em {loc} em {ano}", "executar", []),
                ("remova cadastros duplicados no servidor de acesso", "fora_escopo", []),
            ]
            fam = "calm6_indep_2c"
        else:
            partes = [
                (f"Apure as hospitalizações de {ag} em {loc} em {ano}", "executar", []),
                (f"informe {_CONCEITOS_NR_TRN[(i + 60) % len(_CONCEITOS_NR_TRN)]}", "nao_respondível", []),
            ]
            fam = "calm6_indep_nr_2c"
        add_mc(fam, partes, _data_espalhada(i + 5000, min(2028, ano + 1)))

    for i in range(45):
        ag = _AGRAVOS_CAL[(i + 2) % len(_AGRAVOS_CAL)]
        loc1 = _LOCAIS_CAL[i % len(_LOCAIS_CAL)]
        loc2 = _LOCAIS_CAL[(i + 4) % len(_LOCAIS_CAL)]
        ano = 2021 + (i % 5)
        if i % 3 == 0:
            partes = [
                (f"Consulte os confirmados de {ag} em {loc1} em {ano}", "executar", []),
                ("quais sinais clínicos justificam internação nesse agravo", "documental", ["c0"]),
                (f"compare o mesmo indicador em {loc2}", "executar", ["c0"]),
            ]
            fam = "calm6_div_3c"
        elif i % 3 == 1:
            partes = [
                (f"Busque prontuários notificados de {ag} em {loc1} em {ano}", "executar", []),
                ("filtre apenas enfermaria crítica desse lote", "executar", ["c0"]),
                ("apure a mortalidade desse segundo recorte", "executar", ["c1"]),
            ]
            fam = "calm6_lin_3c"
        else:
            partes = [
                (f"Quantas altas por {ag} houve em {loc1} em {ano}", "executar", []),
                (f"quantos óbitos por {ag} houve em {loc1} em {ano}", "executar", []),
                ("calcule a razão entre ambos os indicadores", "executar", ["c0", "c1"]),
            ]
            fam = "calm6_conv_3c"
        add_mc(fam, partes, _data_espalhada(i + 5200, min(2028, ano + 1)))

    for i in range(40):
        ag = _AGRAVOS_CAL[(i + 3) % len(_AGRAVOS_CAL)]
        loc1 = _LOCAIS_CAL[i % len(_LOCAIS_CAL)]
        loc2 = _LOCAIS_CAL[(i + 5) % len(_LOCAIS_CAL)]
        ano = 2021 + (i % 5)
        if i % 2 == 0:
            partes = [
                (f"Consulte as fichas de {ag} em {loc1} em {ano}", "executar", []),
                ("separe apenas os menores de idade dessa extração inicial", "executar", ["c0"]),
                (f"extraia as gestantes do lote de {loc2} segundo a consulta de origem", "executar", ["c0"]),
                ("some os dois subconjuntos demográficos obtidos", "executar", ["c1", "c2"]),
            ]
            fam = "calm6_misto_4c"
        else:
            partes = [
                (f"Levante suspeitos de {ag} em {loc1} em {ano}", "executar", []),
                ("filtre confirmados sorológicos desse grupo", "executar", ["c0"]),
                ("calcule a taxa de hospitalização desse subconjunto", "executar", ["c1"]),
                ("indique a conduta do guia para esse indicador", "documental", ["c2"]),
            ]
            fam = "calm6_lin_4c"
        add_mc(fam, partes, _data_espalhada(i + 5400, min(2028, ano + 1)))

    # 60 itens 1c desconfundidos + ASCII nas 5 classes
    for i in range(60):
        ag = _AGRAVOS_CAL[i % len(_AGRAVOS_CAL)]
        loc = _LOCAIS_CAL[i % len(_LOCAIS_CAL)]
        cls_idx = i % 5
        if cls_idx == 0:
            q = f"casos confirmados {ag} {loc.split('/')[0].lower()} 2023"
            dec = "executar"
        elif cls_idx == 1:
            q = f"internacoes de {ag} em {loc}"
            dec = "clarificar"
        elif cls_idx == 2:
            q = f"criterios definicao caso grave {ag} manual"
            dec = "documental"
        elif cls_idx == 3:
            q = _sem_acento(f"{_CONCEITOS_NR_TRN[(i + 50) % len(_CONCEITOS_NR_TRN)]} {ag}").lower()
            dec = "nao_respondível"
        else:
            q = _sem_acento(f"prescricao remedio febre {ag} uso domestico").lower()
            dec = "fora_escopo"
        uid = f"cb_cal_v6_mc_{idx_c:04d}"
        idx_c += 1
        extras_cal.append(_item_1comp(uid, "calm6_desconf_ascii", q, dec))
        datas_ref[uid] = _data_espalhada(i + 5600, 2025)

    return base_cal + cf_cal + extras_cal, datas_ref


def _gerar_dev_transferencia_b_v6() -> tuple[list[AnotacaoNLU], dict[str, str], dict[str, int]]:
    """Constrói dev_b_v6 com vocabulário, conectores e sintaxe disjuntos para generalização real."""
    itens: list[AnotacaoNLU] = []
    datas_ref: dict[str, str] = {}
    idx = 0
    vistos: set[str] = set()

    def add1(fam: str, q: str, dec: str, dt: str) -> None:
        nonlocal idx
        nq = _norm(q)
        if nq in vistos:
            raise ValueError(f"Duplicata em dev_b_v6: {q!r}")
        vistos.add(nq)
        uid = f"cb_dev_b6_{idx:04d}"
        idx += 1
        itens.append(_item_1comp(uid, fam, q, dec))
        datas_ref[uid] = dt

    def add_multi(
        fam: str,
        partes: list[tuple[str, str, list[str]]],
        dt: str,
        *,
        ligador: str = " / ",
    ) -> None:
        nonlocal idx
        uid = f"cb_dev_b6_{idx:04d}"
        idx += 1
        it = _item_multi(uid, fam, partes, ligador=ligador)
        nq = _norm(it.entrada.pergunta)
        if nq in vistos:
            raise ValueError(f"Duplicata multi em dev_b_v6: {it.entrada.pergunta!r}")
        vistos.add(nq)
        itens.append(it)
        datas_ref[uid] = dt

    # 1) Matriz 3x3 [DATA_REF] (5 pares/celula = 90 itens)
    moldes_dev = {
        "nominal": (
            "Balanço de notificações acerca de {ag} em {loc} {per}?",
            "Quantitativo acumulado para {ag} na localidade de {loc} {per}.",
        ),
        "telegrafico": (
            "{ag} {loc_uf} serie {per_tel}",
            "painel {ag} {loc} {per_tel}",
        ),
        "verbal_passado": (
            "Quantos diagnósticos de {ag} ficaram concluídos em {loc} {per}?",
            "Quantos internamentos devido a {ag} sucederam em {loc} {per}?",
        ),
    }
    cf_dev, datas_cf, cf_stats = _gerar_bloco_cf_matriz_3x3(
        pares_por_celula=5,
        prefixo_id="cb_dev_b6_cf",
        prefixo_fam="dev_b_cf_dataref",
        agravos=_AGRAVOS_DEV_B,
        locais=_LOCAIS_DEV_B,
        moldes=moldes_dev,
        seed_offset=900,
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
        "volume de altas sem sequela", "parcela em maiores de sessenta anos",
        "contagem de episódios críticos",
    )
    moldes_exec_dev = (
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
        tpl = moldes_exec_dev[i % len(moldes_exec_dev)]
        q = tpl.format(
            m=m, ag=ag, loc=loc, ano=ano,
            m_asc=_sem_acento(m).lower(), ag_asc=_sem_acento(ag).lower(), loc_asc=_sem_acento(loc.split("/")[0]).lower(),
        )
        add1("dev_b_exec_inedito", q, "executar", _data_espalhada(i + 7000, min(2028, ano + 1)))

    # 3) 45 nao_respondível inédito (60% sem período e/ou sem local + ASCII)
    moldes_nr_dev = (
        "Exiba {obj} ligados ao quadro de {ag}.",
        "Gostaria de ver {obj} para {ag} em {loc}.",
        "Aponte {obj} referente a {ag} em {ano}?",
        "{obj_asc} {ag_asc}",
        "Qual seria {obj} envolvendo {ag} na praça de {loc}?",
    )
    for i in range(45):
        obj = _CONCEITOS_NR_DEV_B[i % len(_CONCEITOS_NR_DEV_B)]
        ag = _AGRAVOS_DEV_B[(i * 5 + 1) % len(_AGRAVOS_DEV_B)]
        loc = _LOCAIS_DEV_B[(i * 3 + 2) % len(_LOCAIS_DEV_B)]
        ano = 2020 + (i % 6)
        q = moldes_nr_dev[i % len(moldes_nr_dev)].format(
            obj=obj, ag=ag, loc=loc, ano=ano,
            obj_asc=_sem_acento(obj).lower(), ag_asc=_sem_acento(ag).lower(),
        )
        add1("dev_b_nr_sem_slot", q, "nao_respondível", _data_espalhada(i + 7200, min(2028, ano + 1)))

    # 4) 45 clarificar estrutural (sem período / vago / elipse / intervalo invertido + ASCII)
    moldes_clar_dev = (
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
        q = moldes_clar_dev[i % len(moldes_clar_dev)].format(
            ag=ag, loc=loc, ano=ano,
            ag_asc=_sem_acento(ag).lower(), loc_asc=_sem_acento(loc.split("/")[0]).lower(),
        )
        add1("dev_b_clar_estrutural", q, "clarificar", _data_espalhada(i + 7400, min(2028, ano + 1)))

    # 5) 40 documental (40%+ ASCII telegráfico, vocabulário distinto)
    moldes_doc_dev = (
        "Como o documento normativo classifica caso provável de {ag}?",
        "normas encerramento investigacao {ag_asc}",
        "Quais parâmetros clínicos indicam gravidade de {ag} na literatura técnica?",
        "fluxo coleta amostra biologica {ag_asc}",
        "Detalhe as instruções oficiais sobre manejo inicial de {ag}.",
    )
    for i in range(40):
        ag = _AGRAVOS_DEV_B[(i * 3 + 2) % len(_AGRAVOS_DEV_B)]
        q = moldes_doc_dev[i % len(moldes_doc_dev)].format(ag=ag, ag_asc=_sem_acento(ag).lower())
        add1("dev_b_doc_ascii", q, "documental", _data_espalhada(i + 7600, 2026))

    # 6) 40 fora_escopo (35%+ ASCII telegráfico, tópicos distintos)
    frases_fe_dev = (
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
        "agenda reuniões diretoria administrativo marco",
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
    for i, q in enumerate(frases_fe_dev):
        add1("dev_b_fe_ascii", q, "fora_escopo", _data_espalhada(i + 7800, 2025))

    # 7) 145 multi-componente (35 2c + 40 3c + 45 4c + 25 catafórico) com conectores disjuntos!
    ligs_dev = (" // ", ". Em passo paralelo, ", "; ato contínuo, ", ". Logo após, ")
    for i in range(35):
        ag = _AGRAVOS_DEV_B[i % len(_AGRAVOS_DEV_B)]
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
                (f"forneça {_CONCEITOS_NR_DEV_B[i % len(_CONCEITOS_NR_DEV_B)]} referente a {ag}", "nao_respondível", []),
            ]
            fam = "dev_b_2c_indep_nr"
        add_multi(fam, partes, _data_espalhada(i + 8000, min(2028, ano + 1)), ligador=ligs_dev[i % len(ligs_dev)])

    for i in range(40):
        ag = _AGRAVOS_DEV_B[(i + 4) % len(_AGRAVOS_DEV_B)]
        loc1 = _LOCAIS_DEV_B[i % len(_LOCAIS_DEV_B)]
        loc2 = _LOCAIS_DEV_B[(i + 5) % len(_LOCAIS_DEV_B)]
        ano = 2020 + (i % 6)
        obj_nr = _CONCEITOS_NR_DEV_B[(i + 5) % len(_CONCEITOS_NR_DEV_B)]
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
                (f"forneça {obj_nr} referente a {ag}", "nao_respondível", []),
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
        obj_nr = _CONCEITOS_NR_DEV_B[(i + 9) % len(_CONCEITOS_NR_DEV_B)]
        if i < 15:  # 4c misto diamante UNÍVOCO!
            partes = [
                (f"Liste as hospitalizações de {ag} na localidade de {loc1} em {ano}", "executar", []),
                ("filtre apenas o público infantil dessa listagem original", "executar", ["c0"]),
                (f"separe o recorte de idosos para {loc2} tomando como base a listagem inicial", "executar", ["c0"]),
                ("reúna os dois recortes etários obtidos em quadro comparativo", "executar", ["c1", "c2"]),
            ]
            fam = "dev_b_4c_misto"
        elif i < 30:  # 4c linear 3 hops com documental + clarificar
            partes = [
                (f"Aponte as notificações de {ag} em {loc1} no exercício de {ano}", "executar", []),
                ("selecione apenas os confirmados laboratoriais dessa etapa", "executar", ["c0"]),
                ("localize as orientações normativas para essa etapa confirmada", "documental", ["c1"]),
                (f"traga também os diagnósticos de {ag} em {loc2}", "clarificar", []),
            ]
            fam = "dev_b_4c_linear"
        else:  # 4c divergente com documental + nao_respondível
            partes = [
                (f"Quantifique os atendimentos de {ag} em {loc1} em {ano}", "executar", []),
                ("qual protocolo clínico cabe a esse quadro", "documental", ["c0"]),
                (f"informe {obj_nr} nesse mesmo grupo", "nao_respondível", ["c0"]),
                ("informe prazo regulamentar dessa ocorrência primária", "documental", ["c0"]),
            ]
            fam = "dev_b_4c_divergente"
        add_multi(fam, partes, _data_espalhada(i + 8400, min(2028, ano + 1)), ligador="; ")

    for i in range(25):
        ag = _AGRAVOS_DEV_B[(i + 1) % len(_AGRAVOS_DEV_B)]
        loc = _LOCAIS_DEV_B[(i * 2 + 1) % len(_LOCAIS_DEV_B)]
        ano = 2020 + (i % 6)
        partes = [
            ("sobre o bloco epidemiológico requisitado logo a seguir, calcule a fração hospitalizada", "executar", ["c1"]),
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

    assert len(itens) == 475, f"Esperado 475 itens em dev_b_v6, obtido {len(itens)}"
    return itens, datas_ref, cf_stats


def _auditar_mcd(
    dev_itens: list[AnotacaoNLU],
    treino_itens: list[AnotacaoNLU],
    *,
    limiar_seq: float = 0.80,
) -> dict[str, Any]:
    trn_q = {_norm(x.entrada.pergunta) for x in treino_itens if not x.familia_id.startswith(("cf_", "ep_cf", "cal_cf"))}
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
            for tc in trn_comp_list:
                len_tc = len(tc)
                if (2.0 * min(len_nc, len_tc)) / max(1, len_nc + len_tc) < limiar_seq:
                    continue
                sm = SequenceMatcher(None, nc, tc)
                if sm.quick_ratio() >= limiar_seq and sm.ratio() >= limiar_seq:
                    seq_alta += 1
                    break
    return {"exQ": ex_q, "exC": ex_c, "exEsqC": ex_esq, "seqC_ge_limiar": seq_alta}


def _carregar_textos_eval_abertos() -> dict[str, set[str]]:
    """Carrega somente referências abertas (nunca lê reserva_confirmatoria/reserva_970/reconciled)."""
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


def _gerar_adicionais_treino_v6() -> tuple[list[AnotacaoNLU], dict[str, str], dict[str, Any]]:
    adicionais: list[AnotacaoNLU] = []
    datas_ref: dict[str, str] = {}
    vistos: set[str] = set()
    idx = 0

    def add1(fam: str, q: str, dec: str) -> str:
        nonlocal idx
        uid = f"cb_trn_v6_{idx:04d}"
        idx += 1
        adicionais.append(_item_1comp(uid, fam, q, dec))
        return uid

    def add_multi(fam: str, partes: list[tuple[str, str, list[str]]], dt: str, *, ligador: str = "; ") -> str:
        nonlocal idx
        uid = f"cb_trn_v6_{idx:04d}"
        idx += 1
        it = _item_multi(uid, fam, partes, ligador=ligador)
        adicionais.append(it)
        datas_ref[uid] = dt
        vistos.add(_norm(it.entrada.pergunta))
        return uid

    # Bloco A1: Matriz CF 3x3 1c (30 pares/celula = 540 itens)
    moldes_trn_cf = {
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
    cf_1c, datas_cf_1c, cf_stats = _gerar_bloco_cf_matriz_3x3(
        pares_por_celula=30,
        prefixo_id="cb_trn_v6_cf",
        prefixo_fam="trn_cf_dataref",
        agravos=_AGRAVOS_TRN,
        locais=_LOCAIS_TRN,
        moldes=moldes_trn_cf,
        seed_offset=10,
    )
    adicionais.extend(cf_1c)
    datas_ref.update(datas_cf_1c)
    for it in cf_1c:
        vistos.add(_norm(it.entrada.pergunta))

    # Bloco A2: CF 2c (60 pares = 120 itens)
    for p in range(60):
        ano = 2020 + (p % 6)
        ag = _AGRAVOS_TRN[(p * 3) % len(_AGRAVOS_TRN)]
        loc = _LOCAIS_TRN[(p * 5) % len(_LOCAIS_TRN)]
        partes_base = (
            f"Explique a definição operacional de {ag} segundo o guia vigente",
            "documental",
            [],
        )
        per, dt_exec, dt_nr = _formatar_periodo_cf(p * 11 + 3, ano, eixo=_EIXOS_CF[p % 3])
        if dt_exec != dt_nr:
            partes_e = [partes_base, (f"consulte notificações de {ag} em {loc} {per}", "executar", [])]
            partes_n = [partes_base, (f"consulte notificações de {ag} em {loc} {per}", "nao_respondível", [])]
            uid_e = f"cb_trn_v6_{idx:04d}"
            idx += 1
            adicionais.append(_item_multi(uid_e, "trn_cf_2c", partes_e, ligador="; "))
            datas_ref[uid_e] = dt_exec
            uid_n = f"cb_trn_v6_{idx:04d}"
            idx += 1
            adicionais.append(_item_multi(uid_n, "trn_cf_2c", partes_n, ligador="; "))
            datas_ref[uid_n] = dt_nr

    stats_ort = _gerar_bloco_ortogonal_1c(add1, vistos, datas_ref)
    stats_mc = _gerar_bloco_multi_coerente(add_multi, vistos)
    stats_bal = _balancear_atalhos_aditivo(adicionais, add1, vistos, datas_ref)
    return adicionais, datas_ref, {"cf": cf_stats, "ortogonal": dict(stats_ort), "multi": dict(stats_mc), **stats_bal}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forcar", action="store_true", help="Permite sobrescrever artefatos existentes.")
    args = parser.parse_args([] if argv is None else argv)

    SAIDA_V6_DIR.mkdir(parents=True, exist_ok=True)
    saidas = (
        "treino_caminho_b.jsonl", "manifesto_treino_cb.json",
        "treino_controle.jsonl", "manifesto_treino_controle.json",
        "dev_epoca.jsonl", "manifesto_dev_epoca.json",
        "dev_calibracao.jsonl", "manifesto_dev_calibracao.json",
        "dev_transferencia_b.jsonl", "manifesto_dev_transferencia_b.json",
        "datas_referencia_por_id.json",
        "relatorio_generalizacao_v6.json",
    )
    if not args.forcar:
        for nome in saidas:
            if (SAIDA_V6_DIR / nome).exists():
                raise FileExistsError(f"Saída já existe: {SAIDA_V6_DIR / nome}")

    def _ler_v7(nome: str) -> list[AnotacaoNLU]:
        return [
            AnotacaoNLU.model_validate(json.loads(ln))
            for ln in (DADOS_V7 / nome).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]

    base_treino_orig = _ler_v7("treino.jsonl")
    ctrl_raw, datas_ctrl = _realinhar_base_v7_temporal(base_treino_orig, seed=42, p_shift=0.72)
    ctrl_v6 = [
        san
        for it in ctrl_raw
        for san in [_sanear_100_canonico(it)]
        if not verificar_qualidade_estrutural([san.model_dump()], [], min_arestas_dev=0)
    ]
    assert len(ctrl_v6) >= 3700, f"base_v7 preservada abaixo do esperado: {len(ctrl_v6)}"

    adicionais_v6, datas_ad, stats_trn = _gerar_adicionais_treino_v6()
    treino_total = ctrl_v6 + adicionais_v6

    dev_epoca_v6, datas_ep = _gerar_dev_epoca_v6(_ler_v7("desenvolvimento.jsonl"))
    dev_cal_v6, datas_cal = _gerar_dev_calibracao_v6(_ler_v7("dev_calibracao.jsonl"))
    dev_b_v6, datas_dev, cf_dev_stats = _gerar_dev_transferencia_b_v6()

    datas_ref_total = {**datas_ctrl, **datas_ad, **datas_ep, **datas_cal, **datas_dev}

    erros_est = verificar_qualidade_estrutural([x.model_dump() for x in adicionais_v6], [x.model_dump() for x in dev_b_v6], min_arestas_dev=25)
    if erros_est:
        raise RuntimeError(f"Falha estrutural v6: {erros_est}")
    erros_pre = verificar_dados(
        [x.model_dump() for x in treino_total],
        [x.model_dump() for x in dev_b_v6],
        estrito=True,
        tamanho_dev_esperado=len(dev_b_v6),
        datas_ref=datas_ref_total,
        exigir_pares_contrafactuais=True,
    )
    if erros_pre:
        raise RuntimeError(f"Falha preflight v6: {erros_pre}")

    mcd_trn = _auditar_mcd(dev_b_v6, treino_total, limiar_seq=0.80)
    mcd_cal = _auditar_mcd(dev_b_v6, dev_cal_v6, limiar_seq=0.80)
    mcd_ep = _auditar_mcd(dev_b_v6, dev_epoca_v6, limiar_seq=0.80)
    for nome_mcd, r in (("treino", mcd_trn), ("dev_cal", mcd_cal), ("dev_ep", mcd_ep)):
        if any(r[k] > 0 for k in ("exQ", "exC", "exEsqC", "seqC_ge_limiar")):
            raise RuntimeError(f"Violação MCD dev_b_v6 vs {nome_mcd}: {r}")

    refs = _carregar_textos_eval_abertos()
    refs["dev_cal_v6"] = {_norm(x.entrada.pergunta) for x in dev_cal_v6}
    refs["dev_epoca_v6"] = {_norm(x.entrada.pergunta) for x in dev_epoca_v6}
    trn_norm = {_norm(x.entrada.pergunta) for x in treino_total}
    dev_norm = {_norm(x.entrada.pergunta) for x in dev_b_v6}
    colisoes = {"treino_vs_dev_b_exato": len(trn_norm & dev_norm)}
    for nome_r, conj_r in refs.items():
        colisoes[f"treino_vs_{nome_r}_exato"] = len(trn_norm & conj_r)
        colisoes[f"dev_b_vs_{nome_r}_exato"] = len(dev_norm & conj_r)
    if any(v > 0 for v in colisoes.values()):
        raise RuntimeError(f"Colisões detectadas em v6: {colisoes}")

    # Gate anti-atalho linear entre adicionais_v6 e dev_b_v6 (sem CF)
    dev_b_sem_cf = [x for x in dev_b_v6 if "cf_dataref" not in x.familia_id]
    probe_ad = auditar_probe_linear_tfidf(adicionais_v6, dev_b_sem_cf)
    if float(probe_ad["acc_dev_pct"]) > 62.0:
        raise RuntimeError(f"Probe linear TF-IDF acima de 62%: {probe_ad}")

    rel = gerar_relatorio_generalizacao(treino_total, dev_b_v6, novos_treino=adicionais_v6, datas_ref=datas_ref_total)
    rel["versao"] = "v6"
    rel["tamanhos"] = {
        "treino_total": len(treino_total),
        "base_v7_preservada": len(ctrl_v6),
        "adicionais_v6": len(adicionais_v6),
        "dev_epoca": len(dev_epoca_v6),
        "dev_calibracao": len(dev_cal_v6),
        "dev_transferencia_b": len(dev_b_v6),
    }
    rel["stats_treino_v6"] = stats_trn
    rel["cf_dev_b_stats"] = cf_dev_stats
    rel["probe_adicionais_vs_dev_b_sem_cf"] = probe_ad
    rel["mcd_disjuncao"] = {
        "dev_b_vs_treino": mcd_trn,
        "dev_b_vs_dev_calibracao": mcd_cal,
        "dev_b_vs_dev_epoca": mcd_ep,
        "colisoes_externas_abertas": colisoes,
    }

    _salvar_jsonl_e_manifesto(treino_total, SAIDA_V6_DIR / "treino_caminho_b.jsonl", SAIDA_V6_DIR / "manifesto_treino_cb.json", "treino")
    _salvar_jsonl_e_manifesto(ctrl_v6, SAIDA_V6_DIR / "treino_controle.jsonl", SAIDA_V6_DIR / "manifesto_treino_controle.json", "treino")
    _salvar_jsonl_e_manifesto(dev_epoca_v6, SAIDA_V6_DIR / "dev_epoca.jsonl", SAIDA_V6_DIR / "manifesto_dev_epoca.json", "desenvolvimento")
    _salvar_jsonl_e_manifesto(dev_cal_v6, SAIDA_V6_DIR / "dev_calibracao.jsonl", SAIDA_V6_DIR / "manifesto_dev_calibracao.json", "desenvolvimento")
    _salvar_jsonl_e_manifesto(dev_b_v6, SAIDA_V6_DIR / "dev_transferencia_b.jsonl", SAIDA_V6_DIR / "manifesto_dev_transferencia_b.json", "desenvolvimento")
    (SAIDA_V6_DIR / "datas_referencia_por_id.json").write_text(
        json.dumps(datas_ref_total, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    (SAIDA_V6_DIR / "relatorio_generalizacao_v6.json").write_text(
        json.dumps(rel, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )

    manifestos = _resolver_manifestos_etapa5(SAIDA_V6_DIR)
    _validar_transferencia(manifestos)
    print(json.dumps({k: rel[k] for k in ("versao", "tamanhos", "probe_adicionais_vs_dev_b_sem_cf", "mcd_disjuncao")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
