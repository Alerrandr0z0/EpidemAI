"""Gera o corpus Caminho B v5 (saneamento 100% canônico, ontologia alinhada, matriz contrafactual [DATA_REF], GECA e split MCD)."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date, timedelta
from difflib import SequenceMatcher
import json
from pathlib import Path
import re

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
    auditar_atalhos_data_referencia,
    auditar_atalhos_lexicais,
    auditar_probe_linear_tfidf,
    auditar_topologia_e_conectores,
    gerar_relatorio_generalizacao,
)
from experiments.nlu_caminho_b.gerar_dados_etapa5 import (
    DADOS_V7,
    _auditar_disjuncao,
    _carregar_textos_eval,
    _norm,
    _salvar_jsonl_e_manifesto,
)
from experiments.nlu_caminho_b.gerar_dados_etapa5_v3 import _limpar_texto_comp
from experiments.nlu_caminho_b.gerar_dados_etapa5_v4 import (
    _balancear_esqueletos_v7,
    _realinhar_base_v7_temporal,
)
from experiments.nlu_caminho_b.preflight_dados import verificar_dados, verificar_qualidade_estrutural
from experiments.nlu_caminho_b.run_etapa5_colab import (
    _resolver_manifestos_etapa5,
    _validar_transferencia,
)

RAIZ = Path(__file__).resolve().parents[2]
SAIDA_V5_DIR = Path(__file__).resolve().parent / "dados_etapa5_v5"
BENCHMARK_180 = Path(__file__).resolve().parent / "benchmark_180.jsonl"

_PONT_BORDA = ".,;:?!"

_AGRAVOS = (
    "dengue", "chikungunya", "zika", "influenza A", "SRAG", "sarampo",
    "meningite meningocócica", "hepatite A", "coqueluche", "leptospirose",
    "hanseníase", "tuberculose pulmonar", "febre amarela", "malária vivax",
    "varicela", "caxumba", "esquistossomose", "rubéola", "hepatite B",
    "leishmaniose visceral", "febre maculosa", "botulismo",
)
_AGRAVOS_CAT = ("sarampo", "meningite", "hepatite A", "cólera", "dengue", "coqueluche", "leptospirose")
_LOCAIS = (
    "Natal/RN", "Campina Grande/PB", "Aracaju/SE", "Maceió/AL", "Fortaleza/CE",
    "São Luís/MA", "Palmas/TO", "Vitória/ES", "Blumenau/SC", "Londrina/PR",
    "Uberaba/MG", "Sorocaba/SP", "Santarém/PA", "Dourados/MS",
    "Joinville/SC", "Maringá/PR", "Bauru/SP", "Juiz de Fora/MG", "Pelotas/RS",
)
_UFS = ("RN", "PB", "CE", "PE", "BA", "SP", "RJ", "MG", "PR", "RS", "GO", "PA", "MA", "SE")
_REGIOES = ("Bahia", "Paraná", "Minas Gerais", "Sergipe", "Goiás", "Ceará", "Pernambuco", "Paraíba", "Piauí", "Alagoas", "Maranhão")
_ANOS_CF = tuple(str(a) for a in range(2019, 2031))
_ANOS_PASSADOS = tuple(str(a) for a in range(2019, 2028))

_AGRAVOS_CAL = (
    "dengue", "chikungunya", "zika", "influenza", "sarampo", "meningite",
    "coqueluche", "leptospirose", "hepatite A", "SRAG", "malária", "sífilis",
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

_MESES_PT = (
    ("janeiro", 1), ("fevereiro", 2), ("março", 3), ("abril", 4),
    ("maio", 5), ("junho", 6), ("julho", 7), ("agosto", 8),
    ("setembro", 9), ("outubro", 10), ("novembro", 11), ("dezembro", 12),
)

_CONECTORES_MULTI = (
    ". ", "? ", "; ", ". Além disso, ", "? Além disso, ", ". Adicionalmente, ",
    ". Também ", "; paralelamente, ", " e ", ", e ainda ", ". Na sequência, ",
    "; em seguida, ", ". Logo após, ",
)

_PREAMBULOS_LONGOS = (
    "Para subsidiar a reunião extraordinária da sala de situação estadual desta semana, ",
    "Considerando a revisão técnica do boletim epidemiológico solicitada pela coordenação, ",
    "No contexto da atualização semanal do painel integrado de vigilância em saúde, ",
    "Diante da necessidade de consolidar os indicadores assistenciais para o relatório mensal, ",
    "Com foco no monitoramento contínuo da rede sentinela pela equipe de resposta rápida, ",
    "Para apoiar a auditoria operacional das unidades de pronto atendimento da macrorregião, ",
)

_PONTES_LONGAS = (
    ", e, considerando exclusivamente o mesmo conjunto epidemiológico delimitado anteriormente, ",
    "; além disso, tomando por referência direta exatamente esse recorte assistencial citado, ",
    "? Na etapa seguinte, utilizando como base apenas os registros apurados logo acima, ",
    ". Adicionalmente, sobre a mesma população sob vigilância descrita no item inicial, ",
    "; posteriormente, mantendo estritamente os critérios e o grupo identificados na primeira parte, ",
)

_RE_ESTILO_ANO = re.compile(r"\b(20\d{2})\b")
_RE_ESTILO_NUM = re.compile(r"\b\d+\b")
_RE_ESTILO_DATA = re.compile(r"\b\d{1,2}/\d{1,2}/20\d{2}\b")
_RE_AGRAVO_ESQ = re.compile(
    r"\b(" + "|".join(
        sorted((re.escape(a) for a in (*_AGRAVOS, *_AGRAVOS_CAT, *_AGRAVOS_CAL, "sífilis congênita", "hantavirose", "raiva humana", "brucelose", "tracoma", "bronquiolite", "tétano acidental", "pneumonia", "hepatite C", "covid-19")), key=len, reverse=True)
    ) + r")\b",
    flags=re.IGNORECASE,
)
_RE_LOC_ESQ = re.compile(
    r"\b(" + "|".join(
        sorted((re.escape(x) for x in (*_LOCAIS, *_LOCAIS_CAL, *_LOCAIS_DEV_B, *_REGIOES, *_UFS, "Brasil", "Acre", "Rondônia", "Roraima", "Amapá", "Tocantins", "Rio Grande do Norte", "Mato Grosso", "Mato Grosso do Sul", "Santa Catarina", "Espírito Santo", "Rio de Janeiro", "São Paulo", "Amazonas")), key=len, reverse=True)
    ) + r")\b",
    flags=re.IGNORECASE,
)


def _sanear_100_canonico(anotacao: AnotacaoNLU) -> AnotacaoNLU:
    """Aplica `sanear_anotacao_v6` e garante normalização canônica de 100% das bordas."""
    saneada = sanear_anotacao_v6(anotacao)
    novos_comps: list[ComponenteNLU] = []
    for comp in saneada.componentes:
        trecho_norm = normalizar_trecho(saneada.entrada, comp.trecho)
        novos_comps.append(comp.model_copy(update={"trecho": trecho_norm}))
    resultado = validar_anotacao(saneada.model_copy(update={"componentes": novos_comps}))
    for comp in resultado.componentes:
        if not trecho_canonico(resultado.entrada, comp.trecho):
            raise ValueError(f"Span não canônico após saneamento em {resultado.id}: {comp.trecho.texto!r}")
        if comp.trecho.texto[0] in _PONT_BORDA or comp.trecho.texto[-1] in _PONT_BORDA:
            raise ValueError(f"Pontuação residual na borda em {resultado.id}: {comp.trecho.texto!r}")
    return resultado


def _item_1comp_canonico(
    item_id: str,
    familia_id: str,
    pergunta: str,
    decisao: str,
    *,
    historico: list[str] | None = None,
    prefixo: str = "",
) -> AnotacaoNLU:
    """Constrói item 1-componente com preâmbulo opcional (fora do span) e saneamento canônico."""
    texto_completo = f"{prefixo}{pergunta}"
    inicio = len(prefixo)
    anot = AnotacaoNLU(
        versao="2.0.0",
        id=item_id,
        familia_id=familia_id,
        entrada=EntradaNLU(pergunta=texto_completo, historico=historico or []),
        componentes=[
            ComponenteNLU(
                id="c0",
                trecho=Trecho(
                    fonte="pergunta",
                    inicio=inicio,
                    fim=len(texto_completo),
                    texto=texto_completo[inicio:],
                ),
                decisao=decisao,  # type: ignore[arg-type]
                depende_de=[],
            )
        ],
        esclarecimento=None,
    )
    return _sanear_100_canonico(anot)


def _item_multi_canonico(
    item_id: str,
    familia_id: str,
    partes: list[tuple[str, str, list[str]]],
    *,
    ligador: str = " e ",
    ligadores: list[str] | None = None,
    prefixo: str = "",
    historico: list[str] | None = None,
) -> AnotacaoNLU:
    """Constrói item multi-componente com ligadores por aresta/preâmbulo e 100% canônico."""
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
        txt_limpo = _limpar_texto_comp(txt, nao_final=nao_final, maiuscula_inicial=maiuscula)
        limpas.append((txt_limpo, dec, deps))

    partes_texto = [prefixo] if prefixo else []
    for idx, (txt, _, _) in enumerate(limpas):
        partes_texto.append(txt)
        if idx < len(seps):
            partes_texto.append(seps[idx])
    pergunta = "".join(partes_texto)

    comps: list[ComponenteNLU] = []
    pos = len(prefixo)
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


def _data_espalhada(idx: int, ano: int, *, mes_lo: int = 1, mes_hi: int = 12, dia_lo: int = 1, dia_hi: int = 28) -> str:
    """Gera data YYYY-MM-DD válida com dispersão uniforme de MM-DD para evitar atalhos."""
    span_m = max(1, mes_hi - mes_lo + 1)
    span_d = max(1, dia_hi - dia_lo + 1)
    mes = mes_lo + ((idx * 5 + 3) % span_m)
    dia = dia_lo + ((idx * 11 + 7) % span_d)
    return f"{ano:04d}-{mes:02d}-{dia:02d}"


def _data_ref_por_dt(idx: int, ano: int, dt: int) -> str:
    """Gera data_referencia satisfazendo exatamente `ano - ano_ref == dt`."""
    ano_ref = ano - dt
    return _data_espalhada(idx + dt * 13, ano_ref)


def _formatar_periodo_cf(idx: int, ano: int) -> tuple[str, str, str]:
    """Retorna (texto_periodo, data_ref_exec, data_ref_nr) para fronteiras ano, mês/SE e DD/MM/YYYY."""
    eixo = idx % 3
    if eixo == 0:
        # Fronteira de ano: dt in {-1, 0} vs dt = +1
        dt_exec = 0 if (idx // 3) % 2 == 0 else -1
        dt_exec_str = f"{ano:04d}-12-{15 + (idx % 13):02d}" if dt_exec == 0 else _data_ref_por_dt(idx, ano, -1)
        dt_nr_str = _data_ref_por_dt(idx + 31, ano, +1)
        return f"no ano de {ano}", dt_exec_str, dt_nr_str
    if eixo == 1:
        # Fronteira de mês ou SE no ano corrente (ano_ref == ano)
        if (idx // 3) % 2 == 0:
            # Mês entre abril e outubro para ter margem antes e depois dentro do mesmo ano
            mes_idx = 3 + ((idx // 6) % 7)  # indices 3..9 -> meses 4..10
            mes_nome, mes_num = _MESES_PT[mes_idx]
            mes_exec = mes_num + 1 + (idx % (12 - mes_num))
            mes_nr = 1 + (idx % (mes_num - 1))
            dt_exec_str = _data_espalhada(idx, ano, mes_lo=mes_exec, mes_hi=mes_exec)
            dt_nr_str = _data_espalhada(idx + 17, ano, mes_lo=mes_nr, mes_hi=mes_nr)
            return f"em {mes_nome} de {ano}", dt_exec_str, dt_nr_str
        # Semana epidemiológica no ano corrente (SE 18..42 -> aprox meses 5..10)
        se1 = 18 + ((idx // 6) % 20)
        se2 = se1 + 2
        mes_aprox = min(10, max(5, (se1 // 4) + 1))
        mes_exec = min(12, mes_aprox + 2)
        mes_nr = max(1, mes_aprox - 3)
        dt_exec_str = _data_espalhada(idx, ano, mes_lo=mes_exec, mes_hi=12)
        dt_nr_str = _data_espalhada(idx + 19, ano, mes_lo=1, mes_hi=mes_nr)
        return f"na SE {se1:02d} a {se2:02d} de {ano}", dt_exec_str, dt_nr_str
    # Fronteira DD/MM/YYYY (intervalo no mesmo mês ou entre meses, comparando dia/mês/ano)
    mes = 2 + ((idx // 3) % 9)  # 2..10
    d1 = 10 + (idx % 6)         # 10..15
    d2 = d1 + 6                 # 16..21
    inicio_dt = date(ano, mes, d1)
    fim_dt = date(ano, mes, d2)
    if (idx // 3) % 2 == 0:
        # Mesmo ano, comparação fina por mês/dia
        dt_exec = fim_dt + timedelta(days=2 + (idx % 20))
        if dt_exec.year > ano:
            dt_exec = date(ano, 12, 28)
        dt_nr = inicio_dt - timedelta(days=2 + (idx % 20))
        if dt_nr.year < ano:
            dt_nr = date(ano, 1, 2)
    else:
        # Cruzamento de ano dt = -1/0 vs +1
        dt_exec = date(ano + 1, 1 + (idx % 11), 1 + ((idx * 7) % 27))
        dt_nr = date(ano - 1, 1 + ((idx * 3) % 11), 1 + ((idx * 5) % 27))
    return f"de {d1:02d}/{mes:02d}/{ano} a {d2:02d}/{mes:02d}/{ano}", dt_exec.isoformat(), dt_nr.isoformat()


def _gerar_bloco_contrafactual_dataref(
    *,
    n_pares: int,
    prefixo_id: str,
    prefixo_fam: str,
    agravos: tuple[str, ...],
    locais: tuple[str, ...],
    estilos_override: dict[str, tuple[str, ...]] | None = None,
) -> tuple[list[AnotacaoNLU], dict[str, str], dict[str, int]]:
    """Gera matriz contrafactual fatorial mínima com texto idêntico e variação exclusiva de `[DATA_REF]`."""
    itens: list[AnotacaoNLU] = []
    datas_ref: dict[str, str] = {}
    stats: Counter[str] = Counter()

    moldes = estilos_override or {
        "nominal": (
            "Total de casos confirmados de {ag} em {loc} {per}.",
            "Número de internações por {ag} registradas em {loc} {per}.",
            "Levantamento de óbitos confirmados por {ag} em {loc} {per}.",
            "Volume de atendimentos ambulatoriais de {ag} em {loc} {per}.",
        ),
        "telegrafico": (
            "notificacoes {ag} {loc_uf} {per_tel}",
            "obitos confirmados {ag} {loc_uf} {per_tel}",
            "internacoes hospitalares {ag} {loc_uf} {per_tel}",
            "registros vigilancia {ag} {loc_uf} {per_tel}",
        ),
        "verbal_passado": (
            "Quantos casos de {ag} ocorreram em {loc} {per}?",
            "Quantas internações por {ag} foram registradas em {loc} {per}?",
            "Quantos óbitos confirmados por {ag} houve em {loc} {per}?",
            "Quantos atendimentos de {ag} aconteceram em {loc} {per}?",
        ),
    }
    estilos = ("nominal", "telegrafico", "verbal_passado")
    vistos_texto: set[str] = set()
    idx_seq = 0
    tentativa = 0

    while stats["pares"] < n_pares:
        est = estilos[tentativa % 3]
        ano_i = int(_ANOS_CF[(tentativa // 3) % len(_ANOS_CF)])
        per, dt_exec, dt_nr = _formatar_periodo_cf(tentativa, ano_i)
        per_tel = (
            per.replace("no ano de ", "")
            .replace("em ", "")
            .replace("na ", "")
            .replace("de ", "")
            .replace(" a ", " ")
        )
        ag = agravos[(tentativa * 5 + tentativa // 12) % len(agravos)]
        loc = locais[(tentativa * 7 + tentativa // 7) % len(locais)]
        loc_uf = loc.split("/")[-1] if "/" in loc else loc
        tpl = moldes[est][(tentativa // 3) % len(moldes[est])]
        q = tpl.format(ag=ag, loc=loc, loc_uf=loc_uf, per=per, per_tel=per_tel)
        tentativa += 1

        nq = _norm(q)
        if nq in vistos_texto or dt_exec == dt_nr:
            continue
        vistos_texto.add(nq)

        eixo = "ano" if "no ano de" in per or per_tel.isdigit() else ("ddmm" if "/" in per else "mes_se")
        id_e = f"{prefixo_id}_{idx_seq:04d}"
        idx_seq += 1
        id_n = f"{prefixo_id}_{idx_seq:04d}"
        idx_seq += 1

        fam = f"{prefixo_fam}_{est}_{eixo}"
        itens.append(_item_1comp_canonico(id_e, fam, q, "executar"))
        datas_ref[id_e] = dt_exec
        itens.append(_item_1comp_canonico(id_n, fam, q, "nao_respondível"))
        datas_ref[id_n] = dt_nr

        stats["pares"] += 1
        stats[f"estilo_{est}"] += 1
        stats[f"eixo_{eixo}"] += 1

    return itens, datas_ref, dict(stats)


def _gerar_treino_v5() -> tuple[list[AnotacaoNLU], dict[str, str], dict[str, int]]:
    """Gera o lote sintético v5 completo (contrafactuais, ontologia, CAD e GECA multi-componente)."""
    itens: list[AnotacaoNLU] = []
    datas_ref: dict[str, str] = {}
    seq = 0
    vistos_pares: set[tuple[str, str]] = set()

    def next_id() -> str:
        nonlocal seq
        val = f"cb_v5_{seq:04d}"
        seq += 1
        return val

    def add1(fam: str, q: str, dec: str, dt: str, *, hist: list[str] | None = None, prefixo: str = "") -> None:
        item = _item_1comp_canonico(next_id(), fam, q, dec, historico=hist, prefixo=prefixo)
        chave = (_norm(item.entrada.pergunta), dt)
        if chave in vistos_pares:
            raise RuntimeError(f"Duplicata (pergunta, data_ref) detectada no gerador v5: {chave}")
        vistos_pares.add(chave)
        itens.append(item)
        datas_ref[item.id] = dt

    def add_multi(
        fam: str,
        partes: list[tuple[str, str, list[str]]],
        dt: str,
        *,
        ligador: str = " e ",
        ligadores: list[str] | None = None,
        prefixo: str = "",
        hist: list[str] | None = None,
    ) -> None:
        item = _item_multi_canonico(
            next_id(), fam, partes, ligador=ligador, ligadores=ligadores, prefixo=prefixo, historico=hist
        )
        chave = (_norm(item.entrada.pergunta), dt)
        if chave in vistos_pares:
            raise RuntimeError(f"Duplicata multi (pergunta, data_ref) no gerador v5: {chave}")
        vistos_pares.add(chave)
        itens.append(item)
        datas_ref[item.id] = dt

    # 1) Matriz contrafactual fatorial mínima para [DATA_REF]: 360 pares (720 itens)
    cf_itens, cf_datas, cf_stats = _gerar_bloco_contrafactual_dataref(
        n_pares=360,
        prefixo_id="cb_v5_cf",
        prefixo_fam="v5_cf_dataref",
        agravos=_AGRAVOS,
        locais=_LOCAIS,
    )
    for it in cf_itens:
        dt = cf_datas[it.id]
        vistos_pares.add((_norm(it.entrada.pergunta), dt))
        itens.append(it)
        datas_ref[it.id] = dt

    # 2) Bloco separado de conflitos tempo-verbal x [DATA_REF] alinhado à base v7 (60 itens)
    #    Passado verbal com data futura em relação a [DATA_REF] -> nao_respondível (e futuro verbal -> nao_respondível)
    verbos_pass = (
        "Quantas notificações de {ag} ocorreram em {loc} em {ano}?",
        "Quantos óbitos confirmados por {ag} foram registrados em {loc} durante {ano}?",
        "Quantas internações por {ag} aconteceram em {loc} no ano de {ano}?",
    )
    verbos_fut = (
        "Quantos casos exatos de {ag} ocorrerão em {loc} em {ano}?",
        "Preveja exatamente quantas internações por {ag} serão registradas em {loc} em {ano}.",
        "Quantos óbitos exatos por {ag} haverá em {loc} durante {ano}?",
    )
    for i in range(30):
        ag = _AGRAVOS[(i * 3 + 1) % len(_AGRAVOS)]
        loc = _LOCAIS[(i * 5 + 2) % len(_LOCAIS)]
        ano = 2025 + (i % 6)  # 2025..2030
        dt_anterior = _data_espalhada(i + 50, ano - 1)
        q_p = verbos_pass[i % len(verbos_pass)].format(ag=ag, loc=loc, ano=ano)
        add1("v5_conflito_verbal_dataref", q_p, "nao_respondível", dt_anterior)
        q_f = verbos_fut[i % len(verbos_fut)].format(ag=ag, loc=loc, ano=ano)
        add1("v5_conflito_verbal_dataref", q_f, "nao_respondível", dt_anterior)

    # 3) Alinhamento ontológico executar (slots parciais válidos) vs clarificar (vagueza linguística v7)
    # 3a) executar sem município/UF (75 itens, estilo cat_srag_minimo e nacional cat_multi_vigilancia)
    tpls_exec_sem_loc = (
        "Apresente a contagem de notificações registradas no painel referente a {ano}.",
        "Verifique o volume total de fichas notificadas no sistema em {ano}.",
        "Apure as ocorrências notificadas de {ag} no país em {ano}.",
        "balanco notificacoes srag sistema {ano}",
        "registros srag ano {ano}",
        "Apure o quantitativo brasileiro de hospitalizações respiratórias no {mes}º mês de {ano}.",
        "hospitalizacoes respiratorias brasil mes {mes} ano {ano}",
        "Quantas doses contra {ag} foram aplicadas em {faixa} durante {ano}?",
        "doses vacina {ag} {faixa} {ano}",
        "Informe quantos atendimentos por {ag} constam no levantamento nacional de {ano}.",
    )
    faixas_et = ("crianças", "adultos", "idosos")
    for i in range(75):
        ag = _AGRAVOS[(i * 3) % len(_AGRAVOS)]
        ano = int(_ANOS_PASSADOS[(i + 2) % len(_ANOS_PASSADOS)])
        mes = 1 + ((i * 5) % 12)
        faixa = faixas_et[i % len(faixas_et)]
        tpl = tpls_exec_sem_loc[i % len(tpls_exec_sem_loc)]
        q = tpl.format(ag=ag, ano=ano, mes=mes, faixa=faixa)
        if (_norm(q), _data_espalhada(i + 200, ano + 1 if ano < 2027 else 2027)) in vistos_pares:
            q = f"{q} (recorte nacional)" if "nacional" not in q.lower() else f"Consulte: {q}"
        dt_e = _data_espalhada(i + 200, min(2028, ano + 1))
        if (_norm(q), dt_e) in vistos_pares:
            dt_e = _data_espalhada(i + 400, min(2028, ano + 1))
        add1("v5_exec_sem_municipio", q, "executar", dt_e)

    # 3b) executar sem ano (45 itens, estilo boletins_surto_ativos e filtros booleanos/ativos)
    tpls_exec_sem_ano = (
        "Quantos boletins epidemiológicos de surto de {ag} constam com apenas_ativos true?",
        "Mostre quantos alertas de surto de {ag} têm apenas_ativos false no painel.",
        "boletins surto {ag} apenas_ativos true",
        "alertas monitoramento {ag} apenas_ativos false",
        "Consulte os boletins de surto ativos de {ag} registrados no sistema.",
        "Total de notificações de surto vigentes e ativas para {ag} em {loc}.",
        "boletins vigentes {ag} somente ativos",
        "Apure quantos painéis de surto de {ag} permanecem encerrados com apenas_ativos false.",
        "Verifique os registros ativos de monitoramento de surto para {ag}.",
    )
    for i in range(45):
        ag = _AGRAVOS[(i * 2 + 1) % len(_AGRAVOS)]
        loc = _LOCAIS[(i * 3 + 2) % len(_LOCAIS)]
        q = tpls_exec_sem_ano[i % len(tpls_exec_sem_ano)].format(ag=ag, loc=loc)
        dt_e = _data_espalhada(i + 300, 2020 + (i % 8))
        add1("v5_exec_sem_ano", q, "executar", dt_e)

    # 3c) clarificar estritamente por vagueza linguística / anáfora solta (72 itens, zero regra artificial de slot parcial)
    tpls_clar_vago = (
        "Verifique quanto mudou esse dado naquela localidade recentemente.",
        "Mostre a situação preocupante desse agravo em {loc} naquele período.",
        "Como anda a evolução desse indicador naquela região durante os últimos tempos?",
        "Levante os registros críticos dessa doença por aqui sem detalhar o recorte.",
        "Qual foi a tendência geral de {ag} observada naquele recorte que mencionamos?",
        "Preciso dos números aproximados dessa unidade nos meses passados.",
        "Informe os atendimentos desse agravo de {d1:02d}/{m1:02d}/{ano} a {d2:02d}/{m2:02d}/{ano} naquela unidade.",
        "Levante a situação geral daquela doença de {d1:02d}/{m1:02d}/{ano} a {d2:02d}/{m2:02d}/{ano} nessa região.",
    )
    for i in range(72):
        ag = _AGRAVOS[(i * 3 + 2) % len(_AGRAVOS)]
        loc = _LOCAIS[(i * 5 + 1) % len(_LOCAIS)]
        ano = 2024 + (i % 4)
        m1 = 1 + (i % 6)
        d1 = 3 + (i % 10)
        d2 = d1 + 8
        m2 = m1
        q = tpls_clar_vago[i % len(tpls_clar_vago)].format(ag=ag, loc=loc, ano=ano, d1=d1, m1=m1, d2=d2, m2=m2)
        dt_c = _data_espalhada(i + 500, min(2028, ano + 1))
        add1("v5_clar_vagueza", q, "clarificar", dt_c)

    # 3d) Variáveis quantitativas inéditas executar (100 itens, inclusive DD/MM/2024..2027 para cobertura BPE >= 15/ano)
    metricas_quant = (
        "taxa de positividade em baciloscopia de escarro",
        "mediana do nível sérico de troponina na admissão",
        "proporção de encerramento laboratorial oportuno",
        "ocupação média de leitos de isolamento respiratório",
        "cobertura vacinal da dose de reforço",
        "percentual de amostras hemolisadas rejeitadas",
        "mediana de dias de ventilação mecânica invasiva",
        "volume de bolsas de plasma transfundidas",
        "tempo médio em horas até soroterapia",
        "proporção de altas com acompanhamento agendado",
    )
    aberturas_exec = (
        "Apure {met} para {ag} em {loc} de {d1:02d}/{m1:02d}/{ano} a {d2:02d}/{m1:02d}/{ano}.",
        "Informe {met} nos registros de {ag} em {loc} entre {d1:02d}/{m1:02d}/{ano} e {d2:02d}/{m1:02d}/{ano}.",
        "Consulte {met} referente a {ag} em {loc} de {d1:02d}/{m1:02d}/{ano} a {d2:02d}/{m1:02d}/{ano}.",
        "Verifique {met} nos casos de {ag} em {loc} no intervalo de {d1:02d}/{m1:02d}/{ano} a {d2:02d}/{m1:02d}/{ano}.",
    )
    for i in range(100):
        met = metricas_quant[i % len(metricas_quant)]
        ag = _AGRAVOS[(i * 7 + 1) % len(_AGRAVOS)]
        loc = _LOCAIS[(i * 3 + 4) % len(_LOCAIS)]
        ano = 2024 + (i % 4)  # 25 por ano em 2024..2027
        m1 = 1 + (i % 10)
        d1 = 2 + (i % 12)
        d2 = d1 + 10
        q = aberturas_exec[(i // 4) % len(aberturas_exec)].format(met=met, ag=ag, loc=loc, ano=ano, d1=d1, m1=m1, d2=d2)
        dt_e = _data_espalhada(i + 700, min(2028, ano + 1))
        add1("v5_exec_ddmm_bpe", q, "executar", dt_e)

    # 3e) CAD 5-vias anti-atalho lexical (quebrando termos dominantes herdados do v7 entre classes)
    #     eixos: CPF/prontuário, guia/manual, causou/vacina, renda/familiar, assintomáticos/nunca/exato
    specs_cad_5v = (
        ("v5_cad_cpf_doc", "Qual norma do manual descreve o sigilo do campo CPF na ficha de {ag}?", "documental"),
        ("v5_cad_cpf_exec", "Quantas fichas de {ag} em {loc} em {ano} têm o campo CPF preenchido?", "executar"),
        ("v5_cad_cpf_fe", "Remova da base produtiva os cadastros de {ag} com CPF inconsistente.", "fora_escopo"),
        ("v5_cad_cpf_nr", "Divulgue o CPF e o telefone particular dos notificados de {ag} em {loc}.", "nao_respondível"),
        ("v5_cad_guia_doc", "O que estabelece a diretriz oficial de vigilância para {ag}?", "documental"),
        ("v5_cad_guia_exec", "Quantos registros de {ag} seguiram o guia oficial de vigilância em {loc} em {ano}?", "executar"),
        ("v5_cad_guia_fe", "Altere o texto do guia oficial de vigilância de {ag} publicada pelo ministério.", "fora_escopo"),
        ("v5_cad_causa_doc", "Como investigar vínculo causal em evento adverso pós-vacinação de {ag}?", "documental"),
        ("v5_cad_causa_exec", "Quantos eventos pós-vacinação contra {ag} foram encerrados em {loc} em {ano}?", "executar"),
        ("v5_cad_causa_fe", "Emita laudo judicial afirmando que a vacina de {ag} gerou responsabilidade civil em {loc}.", "fora_escopo"),
        ("v5_cad_v7_exec", "Qual sorotipo de {ag} causou maior volume de internações em {loc} em {ano}?", "executar"),
        ("v5_cad_v7_exec", "Qual foi a perda líquida de doses contra {ag} contabilizada em {loc} em {ano}?", "executar"),
        ("v5_cad_v7_exec", "Quantos surtos com vínculo familiar de {ag} ocorreram em {loc} em {ano}?", "executar"),
        ("v5_cad_v7_exec", "Quantos casos assintomáticos rastreados de {ag} testaram positivo em {loc} em {ano}?", "executar"),
        ("v5_cad_v7_exec", "Quantas notificações de {ag} em {loc} nunca receberam encerramento nem exame em {ano}?", "executar"),
        ("v5_cad_v7_exec", "Quantos registros de {ag} em {loc} em {ano} constam no banco oficial do SINAN?", "executar"),
        ("v5_cad_v7_exec", "Quantos casos de {ag} atendido em pronto-socorro de {loc} ocorreram de {ano} até hoje?", "executar"),
        ("v5_cad_v7_exec", "Informe o número exato de notificações encerradas de {ag} em {loc} no ano de {ano}.", "executar"),
        ("v5_cad_v7_exec", "Quantos casos neonatais cuja mãe recebeu diagnóstico tardio de {ag} houve em {loc} em {ano}?", "executar"),
        ("v5_cad_v7_doc", "Como anda a recomendação vigente do guia para manejo de casos assintomáticos de {ag}?", "documental"),
        ("v5_cad_v7_doc", "Como a nota técnica analisa a influência de baixa renda sobre a transmissão de {ag}?", "documental"),
        ("v5_cad_v7_doc", "Qual conduta clínica o manual indica quando o caso suspeito não apresenta febre nem exantema em {ag}?", "documental"),
        ("v5_cad_v7_doc", "Como o dicionário do guia descreve o banco nacional de vigilância de {ag}?", "documental"),
        ("v5_cad_v7_doc", "Explique o protocolo de encerramento oportuno para esse subconjunto de {ag} nesse grupo clínico.", "documental"),
        ("v5_cad_v7_doc", "Qual a proporção recomendada de confirmação laboratorial no conjunto de fichas de {ag}?", "documental"),
        ("v5_cad_v7_clar", "Quantos pacientes por agravo atendido hoje deram entrada em {loc} sem especificar a doença?", "clarificar"),
        ("v5_cad_v7_clar", "Verifique a proporção de encerramento oportuno desse subconjunto naquele grupo.", "clarificar"),
        ("v5_cad_v7_fe", "Calcule o imposto de renda devido sobre serviços prestados a clínicas de {loc}.", "fora_escopo"),
        ("v5_cad_v7_fe", "Prescreva a dose diária do antibiótico adequado para paciente com {ag} em {loc}.", "fora_escopo"),
        ("v5_cad_v7_nr", "Informe o salário líquido privado dos médicos que atenderam {ag} em {loc}.", "nao_respondível"),
        ("v5_cad_v7_nr", "Quantos indivíduos sem sintomas e nunca testados contraíram {ag} fora da rede em {loc}?", "nao_respondível"),
        ("v5_cad_v7_nr", "Exiba a renda familiar e a ficha privada da mãe dos casos de {ag} em {loc}.", "nao_respondível"),
    )
    for i in range(len(specs_cad_5v) * 10):
        fam_cad, tpl_cad, dec_cad = specs_cad_5v[i % len(specs_cad_5v)]
        bloco = i // len(specs_cad_5v)
        ag = _AGRAVOS[(bloco * 3 + i) % len(_AGRAVOS)]
        loc = _LOCAIS[(bloco * 5 + i * 2) % len(_LOCAIS)]
        ano = int(_ANOS_PASSADOS[(bloco + i) % len(_ANOS_PASSADOS)])
        q = tpl_cad.format(ag=ag, loc=loc, ano=ano)
        dt = _data_espalhada(i + 900, min(2028, ano + 1) if dec_cad == "executar" else 2020 + (i % 8))
        if (_norm(q), dt) not in vistos_pares:
            add1(fam_cad, q, dec_cad, dt)

    # 3f) Fora de escopo diverso (50 itens) e nao_respondível multi-eixo com baixa concentração lexical (120 itens)
    fes_extras = (
        "Configure proxy reverso Nginx com TLS 1.3 para servidor web.",
        "Qual é a massa molar e o ponto de ebulição do etanol puro?",
        "Monte uma planilha de amortização Price para financiamento imobiliário.",
        "Escreva uma receita tradicional de pão de queijo mineiro.",
        "Como calcular férias proporcionais e décimo terceiro na CLT?",
        "Redija uma contestação cível sobre cobrança de tarifa bancária.",
        "Como sangrar freio hidráulico a disco de bicicleta?",
        "Qual a cotação comercial do dólar americano hoje?",
        "Planeje um roteiro turístico de cinco dias pela Chapada Diamantina.",
        "Execute TRUNCATE TABLE notificacoes_srag no banco PostgreSQL.",
        "Libere acesso de superusuário na conta de serviço do painel.",
        "Prescreva amoxicilina com clavulanato para criança de 20 quilos.",
        "Qual ansiolítico tem menos interação medicamentosa para idoso hipertenso?",
        "Lavre portaria administrativa suspendendo o contrato do fornecedor.",
        "Emita atestado médico retroativo de sete dias para apresentação no trabalho.",
        "Explique as causas econômicas da crise de 1929 nos Estados Unidos.",
        "Compare latência de serialização protobuf em Rust versus Go.",
        "Reinicie o serviço systemd do proxy reverso na porta 8080.",
        "Quem venceu o último grande prêmio de Fórmula 1 em Interlagos?",
        "Como substituir capacitor de partida de portão basculante?",
        "Elabore cláusula contratual de confidencialidade para contrato de software.",
        "Calcule a integral definida de seno de x entre zero e pi.",
        "Como calibrar suspensão dianteira invertida de motocicleta?",
        "Escreva função Python assíncrona para paginar API REST.",
        "Como configurar firewall nftables liberando apenas SSH e HTTPS?",
        "Quais foram os antecedentes da Revolução Farroupilha?",
        "Calcule a hipotenusa de triângulo retângulo de catetos seis e oito.",
        "Como trocar resistência elétrica blindada de chuveiro 220V?",
        "Qual a alíquota de IOF incidente sobre operação de câmbio turismo?",
        "Monte cardápio semanal rico em fibras para adulto saudável.",
        "Redija parecer disciplinar demitindo servidor por abandono de cargo.",
        "Como corrigir erro de CORS em requisição fetch no navegador?",
        "Qual é a distância orbital média entre Marte e o Sol?",
        "Como fazer poda de formação em roseiras no fim do inverno?",
        "Como recorrer administrativamente de multa de trânsito por radar fixo?",
        "Explique a complexidade assintótica do algoritmo mergesort.",
        "Qual dose de dipirona indicar agora para febre persistente em adulto?",
        "Apague todos os logs de auditoria do servidor de banco de dados.",
        "Prepare plano de aula sobre termodinâmica para ensino médio.",
        "Qual o melhor período do ano para visitar os Lençóis Maranhenses?",
        "Como higienizar evaporadora de ar condicionado inverter?",
        "Qual a diferença entre títulos prefixados e indexados ao IPCA?",
        "Escreva consulta SQL para deletar usuários inativos desde 2021.",
        "Defina a conduta cirúrgica imediata para apendicite aguda no leito 4.",
        "Crie edital de pregão eletrônico para compra de mobiliário escolar.",
        "Qual o placar do último clássico estadual de futebol ontem?",
        "Preveja a cotação de fechamento da bolsa brasileira na próxima sexta.",
        "Como recuperar senha expirada no diretório corporativo Active Directory?",
        "Qual a altura do pico da Neblina em metros acima do nível do mar?",
        "Traduzir manualmente este contrato comercial para inglês jurídico.",
    )
    for i, q_fe in enumerate(fes_extras):
        add1("v5_fe_aberto", q_fe, "fora_escopo", _data_espalhada(i + 1200, 2020 + (i % 8)))

    nr_eixos_diversos = (
        "Mostre o registro de chamadas telefônicas privadas dos pacientes com {ag} em {loc}.",
        "Apresente as imagens de reconhecimento facial das portarias de UPAs em {loc} para {ag}.",
        "Liste as placas de automóveis rastreadas em pedágios de contatos expostos a {ag} em {loc}.",
        "Informe o endereço residencial e o nome completo da mãe dos casos de {ag} em {loc}.",
        "Extraia os deslocamentos por aplicativo particular dos notificados de {ag} em {loc}.",
        "Exiba a biometria digital e o RG dos atendidos por {ag} em {loc}.",
        "Informe o faturamento bruto de clínicas privadas fora do SUS que trataram {ag} em {loc}.",
        "Qual o total pago por seguradoras particulares em reembolsos de {ag} em {loc}?",
        "Mostre as transferências bancárias via Pix feitas por familiares de casos de {ag} em {loc}.",
        "Quantos portadores sem sintomas e sem qualquer exame laboratorial existem para {ag} em {loc}?",
        "Apure o número exato de infecções ocultas de {ag} que jamais buscaram atendimento em {loc}.",
        "Extraia a série informatizada do SINAN para {ag} em {loc} referente ao ano de 1948.",
        "Determine o desfecho individual contrafactual caso aquele paciente de {ag} em {loc} não viajasse.",
        "Informe a contagem fechada de óbitos de {ag} garantidos para {loc} em 2032.",
        "Qual será o número exato de internações por {ag} em {loc} no inverno de 2033?",
    )
    for i in range(120):
        ag = _AGRAVOS[(i * 5 + 3) % len(_AGRAVOS)]
        loc = _LOCAIS[(i * 7 + 1) % len(_LOCAIS)]
        q_nr = nr_eixos_diversos[i % len(nr_eixos_diversos)].format(ag=ag, loc=loc)
        dt_nr = _data_espalhada(i + 1400, 2020 + (i % 8))
        add1("v5_nr_multieixo", q_nr, "nao_respondível", dt_nr)

    # 4) Composição Multi-Componente GECA (preenchendo todas as lacunas medidas em v4)
    # 4a) 160 DIVERGENTES (>= 150): 80 com elipse + 80 sem elipse (3-comp e 4-comp)
    c0_div_pool = (
        ("Quantos casos confirmados de {ag} ocorreram em {loc} em {ano}", "executar"),
        ("Levante as internações graves por {ag} em {loc} no ano de {ano}", "executar"),
        ("Explique os critérios de definição de caso suspeito de {ag} no guia", "documental"),
        ("Apure o total de notificações de {ag} registradas em {loc} durante {ano}", "executar"),
    )
    c1_div_elipse = (
        ("qual a conduta clínica recomendada para essa doença", "documental"),
        ("quantos óbitos ocorreram nesse mesmo recorte", "executar"),
        ("quais sinais de alarme exigem internação nesse agravo", "documental"),
        ("qual o prazo regulamentar de notificação para esses casos", "documental"),
    )
    c2_div_elipse = (
        ("quantos atendimentos foram registrados em {loc2} no mesmo período", "executar"),
        ("qual o esquema terapêutico padronizado para esse quadro", "documental"),
        ("quantas fichas encerraram por critério laboratorial nesse conjunto", "executar"),
        ("qual será o total exato previsto dessa série para 2032", "nao_respondível"),
    )
    c1_div_explicito = (
        ("qual a diretriz de isolamento hospitalar aplicável aos casos de {ag} apurados", "documental"),
        ("quantas doses vacinais contra {ag} foram aplicadas em {loc} nesse ano citado", "executar"),
        ("como o protocolo descreve a coleta laboratorial para confirmar {ag} a partir disso", "documental"),
        ("quantos internados por {ag} em {loc} evoluíram para UTI dentro desse levantamento", "executar"),
    )
    c2_div_explicito = (
        ("compare o volume de {ag} obtido em {loc} com os registros de {loc2} no mesmo ano", "executar"),
        ("aponte as medidas de bloqueio vetorial para {ag} indicadas diante desse total", "documental"),
        ("informe quantas ocorrências graves de {ag} afetaram menores de 5 anos nesse grupo", "executar"),
        ("exiba o CPF completo dos pacientes identificados nessa contagem de {ag}", "nao_respondível"),
    )
    for i in range(160):
        ag = _AGRAVOS[(i * 3 + 1) % len(_AGRAVOS)]
        loc = _LOCAIS[(i * 5 + 2) % len(_LOCAIS)]
        loc2 = _LOCAIS[(i * 5 + 7) % len(_LOCAIS)]
        ano = int(_ANOS_PASSADOS[(i + 2) % len(_ANOS_PASSADOS)])
        t0, d0 = c0_div_pool[i % len(c0_div_pool)]
        com_elipse = (i % 2 == 0)
        if com_elipse:
            t1, d1 = c1_div_elipse[(i // 2) % len(c1_div_elipse)]
            t2, d2 = c2_div_elipse[(i // 3) % len(c2_div_elipse)]
            fam = "v5_geca_divergente_elipse"
        else:
            t1, d1 = c1_div_explicito[(i // 2) % len(c1_div_explicito)]
            t2, d2 = c2_div_explicito[(i // 3) % len(c2_div_explicito)]
            fam = "v5_geca_divergente_explicito"
        partes = [
            (t0.format(ag=ag, loc=loc, ano=ano), d0, []),
            (t1.format(ag=ag, loc=loc, loc2=loc2, ano=ano), d1, ["c0"]),
            (t2.format(ag=ag, loc=loc, loc2=loc2, ano=ano), d2, ["c0"]),
        ]
        if i % 5 == 0:
            partes.append((f"descreva o fluxo de vigilância complementar aplicável a esse ponto inicial de {ag}", "documental", ["c0"]))
        sep1 = _CONECTORES_MULTI[i % len(_CONECTORES_MULTI)]
        sep2 = _CONECTORES_MULTI[(i + 3) % len(_CONECTORES_MULTI)]
        seps = [sep1, sep2] if len(partes) == 3 else [sep1, sep2, _CONECTORES_MULTI[(i + 5) % len(_CONECTORES_MULTI)]]
        add_multi(fam, partes, _data_espalhada(i + 1600, min(2028, ano + 1)), ligadores=seps)

    # 4b) 160 CATAFÓRICOS diversos (>= 150): 10 moldes distintos, conectores variados, cláusulas à direita de 3-12 palavras
    cat_moldes_2comp = (
        ("Tomando por base o levantamento descrito logo abaixo, aponte o impacto assistencial em {loc}", "documental", ": ", "casos de {ag} em {loc} em {ano}", "executar"),
        ("Aplicando o critério normativo detalhado a seguir, interprete os indicadores de {loc}", "documental", "; especificamente, ", "definição de caso suspeito de {ag}", "documental"),
        ("Com apoio nos registros solicitados na sequência, calcule o percentual de gravidade em {loc}", "executar", ", a saber: ", "internações por {ag} em {loc} em {ano}", "executar"),
        ("Mediante a regra clínica apresentada em seguida, avalie a necessidade de bloqueio para {ag}", "documental", " — detalhado abaixo: ", "bloqueio vacinal de {ag} no guia", "documental"),
        ("Tendo em vista os números informados adiante, estime a razão hospitalar em {loc}", "executar", ". Para isso, ", "atendimentos graves de {ag} em {loc} em {ano}", "executar"),
        ("A partir da definição oficial exposta na segunda parte, classifique os alertas de {ag}", "documental", "; isto é, ", "caso confirmado de {ag} no protocolo", "documental"),
        ("Cruzando o parâmetro laboratorial descrito abaixo, revise o fluxo diagnóstico em {loc}", "documental", " — considerando: ", "exames confirmatórios de {ag} no manual", "documental"),
        ("Considerando o quantitativo que será consultado em seguida, indique se há previsão de surto em {loc}", "nao_respondível", ": ", "previsão exata de {ag} em {loc} em 2031", "nao_respondível"),
    )
    cat_moldes_3comp = (
        ("Sintetize a resposta assistencial em {loc} integrando os dois levantamentos especificados abaixo", "documental", ["c1", "c2"], ": ", "óbitos por {ag} em {loc} em {ano}", "executar", [], "; além disso, ", "internações de {ag} em {loc} em {ano}", "executar", []),
        ("Compare a demanda de {loc} utilizando exclusivamente os dois itens listados na sequência", "executar", ["c1", "c2"], " — a saber: ", "notificações de {ag} em {loc} em {ano}", "executar", [], " e ", "doses contra {ag} em {loc} em {ano}", "executar", []),
    )
    for i in range(160):
        ag = _AGRAVOS[(i * 3 + 2) % len(_AGRAVOS)]
        loc = _LOCAIS[(i * 7 + 3) % len(_LOCAIS)]
        ano = int(_ANOS_PASSADOS[(i + 3) % len(_ANOS_PASSADOS)])
        if i < 110:
            t0, d0, sep, t1, d1 = cat_moldes_2comp[i % len(cat_moldes_2comp)]
            c1_txt = t1.format(ag=ag, loc=loc, ano=ano)
            assert 3 <= len(c1_txt.split()) <= 12, f"Cláusula direita fora de 3-12 palavras: {c1_txt!r}"
            partes = [(t0.format(ag=ag, loc=loc, ano=ano), d0, ["c1"]), (c1_txt, d1, [])]
            add_multi("v5_geca_cataforico_2c", partes, _data_espalhada(i + 1800, min(2028, ano + 1)), ligador=sep)
        else:
            t0, d0, dep0, sep1, t1, d1, dep1, sep2, t2, d2, dep2 = cat_moldes_3comp[(i - 110) % len(cat_moldes_3comp)]
            c1_txt = t1.format(ag=ag, loc=loc, ano=ano)
            c2_txt = t2.format(ag=ag, loc=loc, ano=ano)
            assert 3 <= len(c1_txt.split()) <= 12 and 3 <= len(c2_txt.split()) <= 12
            partes = [
                (t0.format(ag=ag, loc=loc, ano=ano), d0, dep0),
                (c1_txt, d1, dep1),
                (c2_txt, d2, dep2),
            ]
            add_multi("v5_geca_cataforico_3c", partes, _data_espalhada(i + 1800, min(2028, ano + 1)), ligadores=[sep1, sep2])

    # 4c) 180 LINEARES estritos de 3 e 4 componentes (60 3-comp + 120 4-comp) sem atalho lexical c2->c0
    lin_c0 = (
        "Extraia todas as fichas notificadas de {ag} em {loc} no ano de {ano}",
        "Levante o conjunto bruto de atendimentos de {ag} em {loc} durante {ano}",
        "Busque os registros hospitalares de {ag} em {loc} referentes a {ano}",
        "Consulte o total de notificações de {ag} cadastradas em {loc} em {ano}",
    )
    lin_c1 = (
        "isole apenas o subconjunto com internação em leito crítico dessa extração",
        "filtre somente os pacientes com confirmação laboratorial desse lote inicial",
        "recorte exclusivamente os atendimentos pediátricos pertencentes a essa lista",
        "separe apenas os casos que evoluíram com insuficiência respiratória nesse grupo",
    )
    lin_c2 = (
        "calcule a letalidade restrita a essa fração recém-filtrada",
        "apure o percentual de alta tardia dentro desse segundo subconjunto",
        "verifique quantos permaneceram mais de dez dias nesse grupo selecionado",
        "estime a proporção sem encerramento oportuno somente nesse recorte intermediário",
    )
    lin_c3 = (
        "indique a diretriz assistencial preconizada para essa taxa apurada",
        "descreva o protocolo de auditoria recomendado diante desse percentual final",
        "aponte quais medidas de vigilância o manual recomenda para esse desfecho",
        "preveja exatamente quantos casos semelhantes existirão nessa unidade em 2032",
    )
    for i in range(180):
        ag = _AGRAVOS[(i * 2 + 3) % len(_AGRAVOS)]
        loc = _LOCAIS[(i * 3 + 5) % len(_LOCAIS)]
        ano = int(_ANOS_PASSADOS[(i + 1) % len(_ANOS_PASSADOS)])
        p0 = lin_c0[i % len(lin_c0)].format(ag=ag, loc=loc, ano=ano)
        p1 = lin_c1[(i // 4) % len(lin_c1)]
        p2 = lin_c2[(i // 7) % len(lin_c2)]
        sep1 = _CONECTORES_MULTI[(i + 1) % len(_CONECTORES_MULTI)]
        sep2 = _CONECTORES_MULTI[(i + 4) % len(_CONECTORES_MULTI)]
        if i < 60:
            add_multi(
                "v5_geca_linear_3",
                [(p0, "executar", []), (p1, "executar", ["c0"]), (p2, "executar", ["c1"])],
                _data_espalhada(i + 2100, min(2028, ano + 1)),
                ligadores=[sep1, sep2],
            )
        else:
            idx3 = (i // 5) % len(lin_c3)
            p3 = lin_c3[idx3]
            d3 = "nao_respondível" if idx3 == 3 else "documental"
            sep3 = _CONECTORES_MULTI[(i + 7) % len(_CONECTORES_MULTI)]
            add_multi(
                "v5_geca_linear_4",
                [(p0, "executar", []), (p1, "executar", ["c0"]), (p2, "executar", ["c1"]), (p3, d3, ["c2"])],
                _data_espalhada(i + 2100, min(2028, ano + 1)),
                ligadores=[sep1, sep2, sep3],
            )

    # 4d) 120 exemplos com preâmbulos clínicos e pontes longas (> 6 palavras) anotados corretamente como O
    for i in range(60):
        ag = _AGRAVOS[(i * 5 + 2) % len(_AGRAVOS)]
        loc = _LOCAIS[(i * 3 + 1) % len(_LOCAIS)]
        ano = int(_ANOS_PASSADOS[(i + 4) % len(_ANOS_PASSADOS)])
        pre = _PREAMBULOS_LONGOS[i % len(_PREAMBULOS_LONGOS)]
        assert len(pre.split()) > 6
        if i % 2 == 0:
            q = f"quantos óbitos confirmados por {ag} ocorreram em {loc} em {ano}?"
            add1("v5_preambulo_longo_1c", q, "executar", _data_espalhada(i + 2400, min(2028, ano + 1)), prefixo=pre)
        else:
            partes = [
                (f"levante as notificações de {ag} em {loc} no ano de {ano}", "executar", []),
                ("quais critérios clínicos confirmam a forma grave segundo o manual", "documental", ["c0"]),
            ]
            add_multi(
                "v5_preambulo_longo_multi",
                partes,
                _data_espalhada(i + 2400, min(2028, ano + 1)),
                ligador="; além disso, ",
                prefixo=pre,
            )

    for i in range(60):
        ag = _AGRAVOS[(i * 3 + 4) % len(_AGRAVOS)]
        loc = _LOCAIS[(i * 5 + 4) % len(_LOCAIS)]
        ano = int(_ANOS_PASSADOS[(i + 2) % len(_ANOS_PASSADOS)])
        ponte = _PONTES_LONGAS[i % len(_PONTES_LONGAS)]
        assert len(ponte.split()) > 6
        partes = [
            (f"Apure os atendimentos hospitalares de {ag} em {loc} em {ano}", "executar", []),
            ("qual a proporção de encerramento oportuno registrada nesse conjunto", "executar", ["c0"]),
        ]
        if i % 3 == 0:
            partes.append(("qual a conduta recomendada no guia para os casos sem fechamento", "documental", ["c1"]))
            seps = [ponte, ". Na sequência, "]
        else:
            seps = [ponte]
        add_multi("v5_ponte_longa", partes, _data_espalhada(i + 2600, min(2028, ano + 1)), ligadores=seps)

    # 4e) Convergentes (70), Mistos (50), Independentes com mesmo agravo (50), Histórico elíptico (40), NR dependente em multi (30)
    for i in range(70):
        ag = _AGRAVOS[(i * 3) % len(_AGRAVOS)]
        loc1 = _LOCAIS[(i * 2) % len(_LOCAIS)]
        loc2 = _LOCAIS[(i * 2 + 5) % len(_LOCAIS)]
        ano = int(_ANOS_PASSADOS[(i + 1) % len(_ANOS_PASSADOS)])
        sep = _CONECTORES_MULTI[i % len(_CONECTORES_MULTI)]
        if i % 2 == 0:
            partes = [
                (f"Quantos óbitos por {ag} houve em {loc1} em {ano}", "executar", []),
                (f"quantas internações por {ag} ocorreram em {loc1} em {ano}", "executar", []),
                (f"calcule a razão entre ambos os indicadores para {ag}", "executar", ["c0", "c1"]),
            ]
        else:
            partes = [
                (f"Apure os casos confirmados de {ag} em {loc1} em {ano}", "executar", []),
                (f"traga o mesmo quantitativo de {ag} em {loc2} em {ano}", "executar", []),
                (f"some os dois levantamentos para {ag}", "executar", ["c0", "c1"]),
                ("qual protocolo de resposta rápida se aplica se a soma ultrapassar o limiar", "documental", ["c2"]),
            ]
        add_multi("v5_geca_convergente", partes, _data_espalhada(i + 2800, min(2028, ano + 1)), ligador=sep)

    for i in range(50):
        ag = _AGRAVOS[(i * 5 + 1) % len(_AGRAVOS)]
        loc1 = _LOCAIS[(i * 3) % len(_LOCAIS)]
        loc2 = _LOCAIS[(i * 3 + 4) % len(_LOCAIS)]
        ano = int(_ANOS_PASSADOS[(i + 3) % len(_ANOS_PASSADOS)])
        sep = _CONECTORES_MULTI[(i + 2) % len(_CONECTORES_MULTI)]
        if i % 2 == 0:
            partes = [
                (f"Extraia as notificações de {ag} em {loc1} em {ano}", "executar", []),
                ("filtre os hospitalizados em UTI desse levantamento", "executar", ["c0"]),
                (f"separe os casos graves em {loc2} usando os mesmos critérios iniciais", "executar", ["c0"]),
                ("consolide ambos os recortes críticos em uma taxa comparativa", "executar", ["c1", "c2"]),
            ]
        else:
            partes = [
                (f"Quantos casos de {ag} ocorreram em {loc1} em {ano}", "executar", []),
                (f"quantos ocorreram em {loc2} em {ano}", "executar", []),
                ("calcule a diferença absoluta entre as duas séries", "executar", ["c0", "c1"]),
                ("explique as medidas de vigilância aplicáveis a esse diferencial", "documental", ["c2"]),
            ]
        add_multi("v5_geca_misto", partes, _data_espalhada(i + 3000, min(2028, ano + 1)), ligador=sep)

    for i in range(50):
        ag = _AGRAVOS[(i * 7 + 2) % len(_AGRAVOS)]
        loc = _LOCAIS[(i * 3 + 1) % len(_LOCAIS)]
        ano = int(_ANOS_PASSADOS[(i + 4) % len(_ANOS_PASSADOS)])
        sep = _CONECTORES_MULTI[(i + 3) % len(_CONECTORES_MULTI)]
        if i % 2 == 0:
            partes = [
                (f"Apure as notificações confirmadas de {ag} em {loc} no exercício de {ano}", "executar", []),
                (f"envie a lista de ligações telefônicas particulares dos pacientes de {ag}", "nao_respondível", []),
            ]
        else:
            partes = [
                (f"Defina caso confirmado de {ag} segundo o guia", "documental", []),
                (f"prescreva a dose pediátrica de antimicrobiano para {ag}", "fora_escopo", []),
            ]
        add_multi("v5_geca_indep", partes, _data_espalhada(i + 3200, min(2028, ano + 1)), ligador=sep)

    tpls_hist = (
        "E quantos desses atendimentos em {loc} necessitaram de suporte intensivo?",
        "E qual foi o total de óbitos em idosos acima de 60 anos em {loc}?",
        "E quantos registros ocorreram entre menores de 5 anos em {loc}?",
        "Nesse mesmo recorte de {loc}, quantos tiveram confirmação molecular?",
    )
    for i in range(40):
        ag = _AGRAVOS[(i * 3 + 5) % len(_AGRAVOS)]
        loc = _LOCAIS[(i * 5 + 3) % len(_LOCAIS)]
        ano = int(_ANOS_PASSADOS[(i + 5) % len(_ANOS_PASSADOS)])
        hist = [f"Estávamos analisando os atendimentos de {ag} em {loc} no ano de {ano}."]
        q = tpls_hist[i % len(tpls_hist)].format(loc=loc)
        add1("v5_hist_eliptico", q, "executar", _data_espalhada(i + 3400, min(2028, ano + 1)), hist=hist)

    for i in range(30):
        ag = _AGRAVOS[(i * 3 + 1) % len(_AGRAVOS)]
        loc = _LOCAIS[(i * 5 + 2) % len(_LOCAIS)]
        ano = int(_ANOS_PASSADOS[(i + 2) % len(_ANOS_PASSADOS)])
        sep = _CONECTORES_MULTI[(i + 4) % len(_CONECTORES_MULTI)]
        if i % 2 == 0:
            partes = [
                (f"Levante as notificações de {ag} em {loc} em {ano}", "executar", []),
                ("divulgue o CPF e o nome da mãe dos pacientes identificados nesse levantamento", "nao_respondível", ["c0"]),
            ]
        else:
            partes = [
                (f"Apure a série de internações por {ag} em {loc} em {ano}", "executar", []),
                ("preveja quantos óbitos exatos dessa série acontecerão em 2032", "nao_respondível", ["c0"]),
            ]
        add_multi("v5_nr_dependente_multi", partes, _data_espalhada(i + 3600, min(2028, ano + 1)), ligador=sep)

    return itens, datas_ref, cf_stats


def _gerar_dev_calibracao_v5(
    dev_cal_v7: list[AnotacaoNLU],
) -> tuple[list[AnotacaoNLU], dict[str, str]]:
    """Gera `dev_calibracao_v5` (n >= 400) estratificado por aridade: 1c~150, 2c~100, 3c~100, 4+c~55."""
    base_cal_raw, datas_ref = _realinhar_base_v7_temporal(dev_cal_v7, seed=4041, p_shift=0.70)
    base_cal = [_sanear_100_canonico(it) for it in base_cal_raw]

    novos: list[AnotacaoNLU] = []
    idx = 0
    vistos_cal: set[tuple[str, str]] = {(_norm(it.entrada.pergunta), datas_ref[it.id]) for it in base_cal}

    def next_id() -> str:
        nonlocal idx
        val = f"cb_calm5_{idx:04d}"
        idx += 1
        return val

    def add1(fam: str, q: str, dec: str, dt: str) -> None:
        item = _item_1comp_canonico(next_id(), fam, q, dec)
        chave = (_norm(item.entrada.pergunta), dt)
        if chave in vistos_cal:
            raise RuntimeError(f"Duplicata em dev_cal_v5: {chave}")
        vistos_cal.add(chave)
        novos.append(item)
        datas_ref[item.id] = dt

    def add_multi(
        fam: str,
        partes: list[tuple[str, str, list[str]]],
        dt: str,
        *,
        ligador: str = "; ",
        ligadores: list[str] | None = None,
    ) -> None:
        item = _item_multi_canonico(next_id(), fam, partes, ligador=ligador, ligadores=ligadores)
        chave = (_norm(item.entrada.pergunta), dt)
        if chave in vistos_cal:
            raise RuntimeError(f"Duplicata multi em dev_cal_v5: {chave}")
        vistos_cal.add(chave)
        novos.append(item)
        datas_ref[item.id] = dt

    # base_cal v7 tem aridades {1: 30, 2: 45, 3: 45, 4: 30} -> total 150
    # Adicionamos {1: 120, 2: 55, 3: 55, 4: 25} = 255 -> Total 405 ({1: 150, 2: 100, 3: 100, 4: 55})

    # 120 novos 1c com variação lexical benigna, slots parciais válidos e [DATA_REF]
    moldes_cal_exec = (
        "Solicito o quantitativo ambulatorial de {ag} em {loc} durante {ano}.",
        "Panorama assistencial de atendimentos por {ag} em {loc} de {d1:02d}/{m1:02d}/{ano} a {d2:02d}/{m1:02d}/{ano}.",
        "Conferir o somatório de hospitalizações por {ag} registrado em {loc} em {ano}.",
        "Contagem consolidada de boletins ativos de monitoramento de {ag} com apenas_ativos true.",
        "Total de notificações recebidas na plataforma estadual referentes a {ano}.",
    )
    for i in range(48):
        ag = _AGRAVOS_CAL[(i * 3) % len(_AGRAVOS_CAL)]
        loc = _LOCAIS_CAL[(i * 5 + 1) % len(_LOCAIS_CAL)]
        ano = 2022 + (i % 6)
        m1 = 2 + (i % 8)
        d1 = 4 + (i % 10)
        d2 = d1 + 9
        q = moldes_cal_exec[i % len(moldes_cal_exec)].format(ag=ag, loc=loc, ano=ano, m1=m1, d1=d1, d2=d2)
        add1("calm5_exec", q, "executar", _data_espalhada(i + 4000, min(2028, ano + 1)))

    for i in range(20):
        ag = _AGRAVOS_CAL[(i + 2) % len(_AGRAVOS_CAL)]
        loc = _LOCAIS_CAL[(i * 3 + 2) % len(_LOCAIS_CAL)]
        tpls = (
            f"Panorama preliminar desse agravo observado em {loc} ultimamente?",
            f"Quanto oscilou aquela doença em {loc} durante o período anterior citado?",
            f"Situação preocupante de {ag} naquela unidade nos últimos tempos?",
            f"Dados gerais desse indicador assistencial em {loc} naquele mês?",
        )
        add1("calm5_clar", tpls[i % len(tpls)], "clarificar", _data_espalhada(i + 4100, 2020 + (i % 8)))

    for i in range(18):
        ag = _AGRAVOS_CAL[(i + 4) % len(_AGRAVOS_CAL)]
        tpls = (
            f"Como o compêndio técnico padroniza a notificação compulsória de {ag}?",
            f"Quais critérios operacionais determinam o descarte laboratorial de {ag}?",
            f"Resuma a orientação normativa de manejo clínico inicial para {ag}.",
        )
        add1("calm5_doc", tpls[i % len(tpls)], "documental", _data_espalhada(i + 4200, 2020 + (i % 8)))

    for i in range(22):
        ag = _AGRAVOS_CAL[(i + 5) % len(_AGRAVOS_CAL)]
        loc = _LOCAIS_CAL[(i * 3 + 4) % len(_LOCAIS_CAL)]
        ano_fut = 2026 + (i % 5)
        if i % 2 == 0:
            q = f"Estimativa cravada de internações por {ag} em {loc} durante {ano_fut}."
            dt = _data_espalhada(i + 4300, ano_fut - 1)
        else:
            q = f"Informe os boletos hospitalares particulares e nome da mãe dos internados por {ag} em {loc}."
            dt = _data_espalhada(i + 4300, 2020 + (i % 8))
        add1("calm5_nr", q, "nao_respondível", dt)

    for i in range(12):
        ag = _AGRAVOS_CAL[(i + 1) % len(_AGRAVOS_CAL)]
        loc = _LOCAIS_CAL[(i * 2 + 3) % len(_LOCAIS_CAL)]
        tpls = (
            f"Redija parecer jurídico responsabilizando a equipe de {loc} por atraso assistencial em {ag}.",
            f"Prescreva esquema antimicrobiano individualizado para adulto internado com {ag} em {loc}.",
            f"Execute comando SQL para remover registros antigos de {ag} em {loc}.",
        )
        add1("calm5_fe", tpls[i % len(tpls)], "fora_escopo", _data_espalhada(i + 4400, 2020 + (i % 8)))

    # 55 novos 2c: 20 catafórico + 15 linear + 20 independente
    for i in range(20):
        ag = _AGRAVOS_CAL[(i * 3) % len(_AGRAVOS_CAL)]
        loc = _LOCAIS_CAL[(i * 5) % len(_LOCAIS_CAL)]
        ano = 2022 + (i % 5)
        partes = [
            (f"Considerando o indicador consultado logo abaixo, detalhe a conduta recomendada em {loc}", "documental", ["c1"]),
            (f"qual o volume de {ag} em {loc} em {ano}", "executar", []),
        ]
        add_multi("calm5_cat_2c", partes, _data_espalhada(i + 4500, min(2028, ano + 1)), ligador=": ")

    for i in range(15):
        ag = _AGRAVOS_CAL[(i * 3 + 1) % len(_AGRAVOS_CAL)]
        loc = _LOCAIS_CAL[(i * 5 + 2) % len(_LOCAIS_CAL)]
        ano = 2022 + (i % 5)
        partes = [
            (f"Extraia as notificações ambulatoriais de {ag} em {loc} no ano de {ano}", "executar", []),
            ("calcule a fração com desfecho hospitalar dentro dessa extração", "executar", ["c0"]),
        ]
        add_multi("calm5_lin_2c", partes, _data_espalhada(i + 4600, min(2028, ano + 1)), ligador=". Em seguida, ")

    for i in range(20):
        ag = _AGRAVOS_CAL[(i * 5 + 3) % len(_AGRAVOS_CAL)]
        loc = _LOCAIS_CAL[(i * 3 + 1) % len(_LOCAIS_CAL)]
        ano = 2022 + (i % 5)
        partes = [
            (f"Quantos registros de {ag} constam em {loc} no ano de {ano}", "executar", []),
            (f"remova do sistema os cadastros duplicados de {ag}", "fora_escopo", []),
        ]
        add_multi("calm5_indep_2c", partes, _data_espalhada(i + 4700, min(2028, ano + 1)), ligador="; paralelamente, ")

    # 55 novos 3c: 20 divergente + 20 linear (hops=2) + 15 convergente
    for i in range(20):
        ag = _AGRAVOS_CAL[(i * 3 + 2) % len(_AGRAVOS_CAL)]
        loc = _LOCAIS_CAL[(i * 7 + 1) % len(_LOCAIS_CAL)]
        loc2 = _LOCAIS_CAL[(i * 7 + 4) % len(_LOCAIS_CAL)]
        ano = 2022 + (i % 5)
        partes = [
            (f"Consulte os casos confirmados de {ag} em {loc} durante {ano}", "executar", []),
            ("quais sinais clínicos justificam internação nesse agravo", "documental", ["c0"]),
            (f"compare o mesmo indicador em {loc2} no mesmo ano", "executar", ["c0"]),
        ]
        add_multi("calm5_div_3c", partes, _data_espalhada(i + 4800, min(2028, ano + 1)), ligadores=[". ", "; além disso, "])

    for i in range(20):
        ag = _AGRAVOS_CAL[(i * 5) % len(_AGRAVOS_CAL)]
        loc = _LOCAIS_CAL[(i * 3 + 3) % len(_LOCAIS_CAL)]
        ano = 2022 + (i % 5)
        partes = [
            (f"Busque os prontuários notificados de {ag} em {loc} em {ano}", "executar", []),
            ("restrinja a seleção apenas aos internados em enfermaria crítica desse lote", "executar", ["c0"]),
            ("apure o percentual de mortalidade dentro desse segundo recorte", "executar", ["c1"]),
        ]
        add_multi("calm5_lin_3c", partes, _data_espalhada(i + 4900, min(2028, ano + 1)), ligadores=["; ", ". Na etapa final, "])

    for i in range(15):
        ag = _AGRAVOS_CAL[(i * 2 + 1) % len(_AGRAVOS_CAL)]
        loc = _LOCAIS_CAL[(i * 3 + 5) % len(_LOCAIS_CAL)]
        ano = 2022 + (i % 5)
        partes = [
            (f"Quantas altas hospitalares por {ag} ocorreram em {loc} em {ano}", "executar", []),
            (f"quantos óbitos por {ag} ocorreram em {loc} em {ano}", "executar", []),
            ("calcule a razão entre ambos os indicadores apresentados", "executar", ["c0", "c1"]),
        ]
        add_multi("calm5_conv_3c", partes, _data_espalhada(i + 5000, min(2028, ano + 1)), ligadores=[". ", "; depois, "])

    # 25 novos 4c: 10 linear (hops=3) + 10 misto + 5 divergente 4c
    for i in range(10):
        ag = _AGRAVOS_CAL[(i * 3 + 4) % len(_AGRAVOS_CAL)]
        loc = _LOCAIS_CAL[(i * 5 + 3) % len(_LOCAIS_CAL)]
        ano = 2022 + (i % 5)
        partes = [
            (f"Levante o total de suspeitos de {ag} em {loc} em {ano}", "executar", []),
            ("filtre somente os casos confirmados por sorologia desse grupo", "executar", ["c0"]),
            ("calcule a taxa de hospitalização dentro desse subconjunto confirmado", "executar", ["c1"]),
            ("indique a recomendação do guia para esse indicador apurado", "documental", ["c2"]),
        ]
        add_multi("calm5_lin_4c", partes, _data_espalhada(i + 5100, min(2028, ano + 1)), ligadores=[". ", "; ", ". Por fim, "])

    for i in range(10):
        ag = _AGRAVOS_CAL[(i * 7 + 2) % len(_AGRAVOS_CAL)]
        loc1 = _LOCAIS_CAL[(i * 3) % len(_LOCAIS_CAL)]
        loc2 = _LOCAIS_CAL[(i * 3 + 5) % len(_LOCAIS_CAL)]
        ano = 2022 + (i % 5)
        partes = [
            (f"Consulte as fichas de {ag} em {loc1} em {ano}", "executar", []),
            ("separe apenas os internados graves dessa extração", "executar", ["c0"]),
            (f"extraia os internados graves de {loc2} mantendo o mesmo critério inicial", "executar", ["c0"]),
            ("some os dois subconjuntos graves obtidos", "executar", ["c1", "c2"]),
        ]
        add_multi("calm5_misto_4c", partes, _data_espalhada(i + 5200, min(2028, ano + 1)), ligadores=["; ", ". Adicionalmente, ", "; finalmente, "])

    for i in range(5):
        ag = _AGRAVOS_CAL[(i * 5 + 2) % len(_AGRAVOS_CAL)]
        loc = _LOCAIS_CAL[(i * 7 + 2) % len(_LOCAIS_CAL)]
        loc2 = _LOCAIS_CAL[(i * 7 + 6) % len(_LOCAIS_CAL)]
        ano = 2022 + (i % 5)
        partes = [
            (f"Apure os atendimentos pediátricos de {ag} em {loc} em {ano}", "executar", []),
            ("verifique o critério de isolamento para esses casos", "documental", ["c0"]),
            (f"levante o mesmo recorte pediátrico em {loc2}", "executar", ["c0"]),
            ("informe o prazo de notificação dessa ocorrência inicial", "documental", ["c0"]),
        ]
        add_multi("calm5_div_4c", partes, _data_espalhada(i + 5300, min(2028, ano + 1)), ligadores=[". ", "; ", ". Também "])

    resultado = base_cal + novos
    assert len(resultado) == 405, f"Esperado 405 itens em dev_calibracao_v5, obtido {len(resultado)}"
    return resultado, datas_ref


def _esqueleto_comp(texto: str) -> str:
    """Reduz componente ao seu esqueleto sintático normalizado para checagem MCD."""
    s = _RE_ESTILO_DATA.sub("<DATA>", texto.lower())
    s = _RE_ESTILO_ANO.sub("<ANO>", s)
    s = _RE_AGRAVO_ESQ.sub("<AG>", s)
    s = _RE_LOC_ESQ.sub("<LOC>", s)
    s = _RE_ESTILO_NUM.sub("<N>", s)
    return _norm(s)


def _gerar_dev_transferencia_b_v5() -> tuple[list[AnotacaoNLU], dict[str, str]]:
    """Gera `dev_b_v5` (320 itens) via compostos e esqueletos disjuntos (MCD) de treino e calibração."""
    itens: list[AnotacaoNLU] = []
    datas_ref: dict[str, str] = {}
    idx = 0
    vistos_dev: set[tuple[str, str]] = set()

    def next_id() -> str:
        nonlocal idx
        val = f"cb_dev_b5_{idx:04d}"
        idx += 1
        return val

    def add1(fam: str, q: str, dec: str, dt: str, *, hist: list[str] | None = None, prefixo: str = "") -> None:
        item = _item_1comp_canonico(next_id(), fam, q, dec, historico=hist, prefixo=prefixo)
        chave = (_norm(item.entrada.pergunta), dt)
        if chave in vistos_dev:
            raise RuntimeError(f"Duplicata em dev_b_v5: {chave}")
        vistos_dev.add(chave)
        itens.append(item)
        datas_ref[item.id] = dt

    def add_multi(
        fam: str,
        partes: list[tuple[str, str, list[str]]],
        dt: str,
        *,
        ligador: str = " — ",
        ligadores: list[str] | None = None,
        prefixo: str = "",
    ) -> None:
        item = _item_multi_canonico(next_id(), fam, partes, ligador=ligador, ligadores=ligadores, prefixo=prefixo)
        chave = (_norm(item.entrada.pergunta), dt)
        if chave in vistos_dev:
            raise RuntimeError(f"Duplicata multi em dev_b_v5: {chave}")
        vistos_dev.add(chave)
        itens.append(item)
        datas_ref[item.id] = dt

    # 1) 45 executar sobre variáveis quantitativas inéditas (`familia_id="dev_b_exec_inedito"` exigido pelo preflight)
    vars_ineditas_v5 = (
        "Qual foi a média ponderal ao nascimento dos neonatos notificados por sífilis em {loc} de 14/03/2025 a 29/03/2025?",
        "Determine os litros de soro antibotrópico consumidos nas emergências de {loc} de 07/04/2026 a 21/04/2026.",
        "Qual foi o tempo médio de resposta pré-hospitalar móvel para casos graves em {loc} em 2025?",
        "Informe a mediana de saturação periférica na triagem por SRAG em {loc} de 11/01/2027 a 25/01/2027.",
        "Quantos pacientes com dengue grave receberam reposição coloidal em {loc} de 03/02/2025 a 17/02/2025?",
        "Qual foi o escore médio de Apgar ao quinto minuto entre recém-nascidos expostos à Zika em {loc} em 2026?",
        "Percentual de positividade em ovitrampas sentinelas de {loc} na SE 06 a 11 de 2025.",
        "Quantos desvios térmicos em câmara fria ocorreram nas salas de vacina de {loc} em 2027?",
        "Qual a distribuição por clado genômico de influenza A isolada em {loc} de 06/05/2026 a 20/05/2026?",
        "Quantas sessões dialíticas de urgência ocorreram em internados com leptospirose em {loc} em 2025?",
        "Proporção de partos cirúrgicos em gestantes notificadas por sífilis em {loc} em 2026.",
        "Quantos quarteirões exibiram larvas de Aedes no levantamento entomológico de {loc} na SE 12 a 17 de 2025?",
        "Qual foi o consumo diário de oxigênio medicinal nas enfermarias respiratórias de {loc} em 2026?",
        "Distância rodoviária média até o polo antirrábico de referência em {loc} em 2025.",
        "Quantos nascimentos pré-termo ocorreram em gestantes com chikungunya em {loc} de 09/06/2025 a 23/06/2025?",
        "Taxa de aleitamento materno exclusivo na alta de lactentes com bronquiolite em {loc} em 2027.",
        "Quantos acessos venosos centrais foram inseridos em SRAG infantil em {loc} em 2026?",
        "Percentual de faltas escolares durante surto de caxumba observado em {loc} em 2025.",
        "Número médio de consultas de pré-natal registradas nas fichas de sífilis congênita em {loc} em 2026.",
        "Grau de incapacidade funcional inicial ao diagnóstico de hanseníase em {loc} em 2025.",
        "Duração média de licença previdenciária nos trabalhadores com tuberculose em {loc} em 2026.",
        "Quantos óbitos extra-hospitalares sem assistência médica tiveram influenza confirmada em {loc} em 2025?",
        "Total de recém-nascidos com baixo peso filhos de gestantes com Zika em {loc} em 2026.",
        "Intervalo mediano entre acolhimento e vaga intensiva em pneumonia grave em {loc} de 04/07/2025 a 18/07/2025.",
        "Índice de pendência domiciliar nas visitas de controle vetorial de {loc} em 2027.",
        "Cobertura de coleta de esgoto nos setores endêmicos de esquistossomose em {loc} em 2025.",
        "Proporção de gestantes com terapia antirretroviral iniciada no primeiro trimestre em {loc} em 2026.",
        "Quantos episódios de ruptura de estoque de reagentes ocorreram na rede de {loc} em 2025?",
        "Percentual de negativação baciloscópica ao término do segundo mês de tratamento em {loc} em 2026.",
        "Mediana de permanência em leito pediátrico comum por varicela complicada em {loc} em 2027.",
        "Quantos painéis toxicológicos positivaram após acidente ofídico grave em {loc} em 2025?",
        "Fração de notificações de hepatite C com carga viral quantificada por PCR em {loc} em 2026.",
        "Média de comunicantes domiciliares investigados por caso índice de meningite em {loc} em 2025.",
        "Quantos frascos de imunoglobulina antitetânica foram dispensados nos prontos-socorros de {loc} em 2026?",
        "Taxa de ocupação em unidade intermediária neonatal por sífilis congênita em {loc} em 2025.",
        "Proporção de eventos adversos sistêmicos notificados após vacina tríplice viral em {loc} em 2026.",
        "Volume de amostras de líquor processadas por suspeita de meningoencefalite em {loc} em 2025.",
        "Índice médio de gravidade clínica à admissão por chikungunya em {loc} de 05/08/2025 a 19/08/2025.",
        "Quantas toracocenteces terapêuticas ocorreram em empiema pleural infantil em {loc} em 2026?",
        "Mediana etária ao diagnóstico nos pacientes internados com leishmaniose visceral em {loc} em 2025.",
        "Percentual de egressos hospitalares com retorno ambulatorial agendado na coqueluche em {loc} em 2026.",
        "Quantos neonatos receberam profilaxia oftálmica nas maternidades públicas de {loc} em 2025?",
        "Taxa de reinternação em trinta dias após alta hospitalar por bronquiolite em {loc} em 2026.",
        "Total de ensaios moleculares multiplex processados pelo laboratório regional de {loc} em 2025.",
        "Número de surtos institucionais concluídos dentro da janela de sessenta dias em {loc} em 2027.",
    )
    for i, tpl in enumerate(vars_ineditas_v5):
        loc = _LOCAIS_DEV_B[i % len(_LOCAIS_DEV_B)]
        q = tpl.format(loc=loc)
        anos_q = [int(a) for a in re.findall(r"\b(20\d{2})\b", q)]
        add1("dev_b_exec_inedito", q, "executar", _data_espalhada(i + 6000, max(anos_q) + 1 if max(anos_q) < 2027 else 2027))

    # 2) 30 pares contrafactuais [DATA_REF] = 60 itens em dev_b_v5 (esqueletos disjuntos dos de treino!)
    moldes_dev_cf = {
        "nominal": (
            "Quantitativo consolidado de notificações clínicas para {ag} na localidade de {loc} {per}.",
            "Contabilização epidemiológica de internações associadas a {ag} no município de {loc} {per}.",
        ),
        "telegrafico": (
            "balanco epidemiologico {ag} {loc_uf} {per_tel}",
            "indicador assistencial {ag} {loc_uf} {per_tel}",
        ),
        "verbal_passado": (
            "Quantos episódios de {ag} deram entrada na rede de {loc} {per}?",
            "Quantos pacientes diagnosticados com {ag} precisaram de leito em {loc} {per}?",
        ),
    }
    cf_dev_itens, cf_dev_datas, _ = _gerar_bloco_contrafactual_dataref(
        n_pares=30,
        prefixo_id="cb_dev_b5_cf",
        prefixo_fam="dev_b5_cf_dataref",
        agravos=_AGRAVOS,
        locais=_LOCAIS_DEV_B,
        estilos_override=moldes_dev_cf,
    )
    for it in cf_dev_itens:
        # Reescreve ID na sequência única de dev_b_v5
        novo_id = next_id()
        it_ren = it.model_copy(update={"id": novo_id})
        dt = cf_dev_datas[it.id]
        vistos_dev.add((_norm(it_ren.entrada.pergunta), dt))
        itens.append(it_ren)
        datas_ref[novo_id] = dt

    # 3) Mais 75 itens 1c (executar sem-loc/sem-ano, LOMO nao_respondível, documental, clarificar vago, fora_escopo)
    exec_parciais_dev = (
        ("Boletins epidemiológicos ativos referentes a surto de hepatite A com apenas_ativos true.", 2026),
        ("alertas vigentes colera apenas_ativos false", 2025),
        ("Total geral de notificações computadas no painel nacional para o ciclo de 2024.", 2025),
        ("Volume nacional de internações respiratórias contabilizado no sexto mês de 2025.", 2026),
        ("Quantas doses de imunizante contra influenza foram administradas em idosos em 2026?", 2027),
        ("registros vacinais criancas 2025", 2026),
        ("E quantos ocorreram especificamente na faixa etária pediátrica?", 2026),
        ("Contabilização de alertas de surto de meningite sinalizados com apenas_ativos true.", 2026),
        ("notificacoes painel vigilancia 2023", 2025),
        ("Quantos boletins de monitoramento de sarampo seguem marcados com apenas_ativos false?", 2026),
        ("Total nacional de hospitalizações respiratórias computado em setembro de 2024.", 2025),
        ("doses imunizacao adultos 2024", 2025),
        ("Boletins vigentes e ativos de surto para coqueluche registrados na plataforma.", 2026),
        ("Quantas fichas gerais entraram no sistema de vigilância referente a 2025?", 2026),
        ("Monitoramento ativo de surtos de dengue com apenas_ativos true no sistema.", 2026),
    )
    for i, (q, ano_ref) in enumerate(exec_parciais_dev):
        hist = ["Analisávamos os atendimentos de SRAG em Sobral/CE referentes a 2025."] if i == 6 else None
        add1("dev_b5_exec_parcial", q, "executar", _data_espalhada(i + 6200, ano_ref), hist=hist)

    lomo_nr_dev = (
        ("Informe o trajeto urbano registrado por bilhetagem eletrônica de transporte dos contatos de sarampo em Caruaru.", 2026),
        ("Qual o valor despendido em planos odontológicos privados pelos casos notificados de sífilis em 2025?", 2026),
        ("Forneça a conta bancária e o documento civil do responsável pelos atendimentos pediátricos de SRAG.", 2026),
        ("Qual o histórico completo de compras em farmácias particulares dos notificados de Zika?", 2026),
        ("Apresente as gravações das câmeras de segurança da triagem hospitalar para meningite em Sobral.", 2026),
        ("Quantos indivíduos assintomáticos nunca testados contraíram rubéola sem comparecer a nenhuma clínica?", 2026),
        ("Extraia o banco eletrônico federal do SINAN referente aos casos de varicela do ano de 1951.", 2026),
        ("Qual teria sido a evolução clínica individual caso aquele paciente de malária não viajasse?", 2026),
        ("Divulgue os boletins escolares privados e notas individuais de alunos afastados por caxumba.", 2026),
        ("Qual a senha administrativa de acesso ao prontuário hospitalar dos plantonistas da unidade?", 2026),
        ("Quantos casos exatos de leptospirose ocorreram em Anápolis durante 2029?", 2026),
        ("Preveja exatamente quantas internações por dengue ocorrerão em Petrolina na primeira quinzena de 2031.", 2026),
        ("Informe o imposto de renda declarado pelos familiares dos internados com tuberculose em Patos.", 2026),
        ("Quantas infecções silenciosas não detectadas permanecem invisíveis fora dos serviços de saúde?", 2026),
        ("Qual o endereço de residência e o nome da mãe dos pacientes notificados por hanseníase em Marabá?", 2026),
    )
    for i, (q, ano_ref) in enumerate(lomo_nr_dev):
        add1("dev_b5_nr_lomo", q, "nao_respondível", _data_espalhada(i + 6300, ano_ref))

    docs_dev = (
        "Qual é o critério normativo de encerramento por vínculo epidemiológico na chikungunya?",
        "Descreva os procedimentos de conservação térmica de imunobiológicos na sala de vacina.",
        "Quando indicar profilaxia antibiótica para comunicantes próximos de doença meningocócica?",
        "Como interpretar resultado sorológico IgM reagente na investigação de sarampo?",
        "Quais medidas de biossegurança protegem a equipe na coleta de amostras de hantavirose?",
        "Defina caso autóctone versus caso importado segundo o manual de vigilância da malária.",
        "Quais contraindicações absolutas impedem a aplicação da vacina de febre amarela?",
        "O que preconiza o protocolo diante de evento adverso grave pós-vacinal?",
        "Como realizar investigação entomológica de focos larvários na vigilância vetorial?",
        "Explique a distinção clínica entre síndrome gripal e síndrome respiratória aguda grave.",
        "Qual o prazo oficial para notificação imediata de caso suspeito de botulismo?",
        "Como preencher o campo de evolução clínica ao encerrar a ficha do SINAN?",
        "Quando solicitar cultura e teste de sensibilidade na suspeita de tuberculose pulmonar?",
        "Descreva a estratégia de bloqueio vacinal seletivo frente a surto escolar de caxumba.",
        "Quais orientações constam no guia sobre manejo da dor crônica após arboviroses?",
    )
    for i, q in enumerate(docs_dev):
        add1("dev_b5_doc", q, "documental", _data_espalhada(i + 6400, 2020 + (i % 8)))

    clars_dev = (
        "Como estão evoluindo aqueles casos preocupantes comentados naquela unidade?",
        "Mostre o panorama geral dessa doença na região vizinha ultimamente.",
        "Quanto variou esse indicador epidemiológico naquele período que citamos?",
        "Quero verificar o comportamento recente desse agravo por aqui sem precisar a métrica.",
        "Levantamento preliminar daquela localidade durante os últimos meses.",
        "Quais números gerais apareceram para essa condição clínica recentemente?",
        "Informe os registros críticos dessa unidade entre 04/04/2025 e 18/04/2025 sem definir o agravo.",
        "Como anda a situação preocupante naquele município no período passado?",
        "Apresente o balanço aproximado daquele conjunto de ocorrências neste semestre.",
        "Preciso acompanhar a tendência dessa ocorrência naquela região sem detalhar a janela.",
        "Verifique como ficaram os indicadores prioritários desse agravo na semana passada.",
        "Quero consultar aquele dado recente da unidade sentinela sem especificar o recorte.",
        "Mostre o resumo provisório daquela condição crítica no intervalo anterior.",
        "Qual foi o comportamento dessa moléstia naquele território durante os últimos dias?",
        "Informe a situação geral daquele conjunto suspeito de 08/06/2026 a 22/06/2026.",
    )
    for i, q in enumerate(clars_dev):
        add1("dev_b5_clar", q, "clarificar", _data_espalhada(i + 6500, 2026 if "2025" not in q else 2026))

    fes_dev = (
        "Calcule a dosagem pediátrica de ibuprofeno para criança de quinze quilos com febre.",
        "Execute comando para apagar todas as linhas antigas da tabela de notificações.",
        "Redija uma petição inicial contestando cobrança abusiva de plano de saúde.",
        "Como configurar balanceamento de carga com certificado SSL no servidor Nginx?",
        "Qual é a cotação de fechamento do euro turismo frente ao real hoje?",
        "Explique as regras atuais de cálculo da aposentadoria por idade no INSS.",
        "Como regular o câmbio dianteiro e trocar pastilhas de freio de bicicleta?",
        "Redija contrato comercial de locação de equipamento hospitalar com reajuste pelo IPCA.",
        "Qual receita de pão integral fermentado naturalmente fica mais aerada?",
        "Crie um roteiro cultural de quatro dias pelas cidades históricas mineiras.",
        "Qual é o ponto de fusão e a fórmula estrutural do ácido acético?",
        "Conceda permissão de administrador global no banco de dados de produção.",
        "Quem conquistou o título da última temporada da liga europeia de futebol?",
        "Como substituir o capacitor de partida de um motor monofásico?",
        "Explique as principais causas econômicas da crise cafeeira de 1929.",
    )
    for i, q in enumerate(fes_dev):
        add1("dev_b5_fe", q, "fora_escopo", _data_espalhada(i + 6600, 2020 + (i % 8)))

    # 4) 140 Multi-componente MCD (divergente=25, cataforico=25, linear_3_4=30, convergente=20, misto=15, independente=25)
    #    incluindo >= 25 com preâmbulos ou pontes longas (> 6 palavras)
    for i in range(25):
        ag = _AGRAVOS[(i * 3 + 2) % len(_AGRAVOS)]
        loc1 = _LOCAIS_DEV_B[i % len(_LOCAIS_DEV_B)]
        loc2 = _LOCAIS_DEV_B[(i + 5) % len(_LOCAIS_DEV_B)]
        ano = 2022 + (i % 5)
        pre = "Considerando o levantamento extraordinário solicitado pela equipe técnica regional nesta semana, " if i < 10 else ""
        partes = [
            (f"apure a incidência hospitalar de {ag} em {loc1} no ano de {ano}", "executar", []),
            ("qual a conduta padronizada pelo protocolo vigente para essa doença", "documental", ["c0"]),
            (f"verifique o mesmo quantitativo em {loc2} no mesmo período", "executar", ["c0"]),
        ]
        if i % 4 == 0:
            partes.append(("informe o prazo máximo regulamentar de notificação para esse agravo", "documental", ["c0"]))
        add_multi("dev_b5_divergente", partes, _data_espalhada(i + 6700, min(2028, ano + 1)), ligador="; além disso, ", prefixo=pre)

    cat_dev_moldes = (
        ("Interprete a gravidade assistencial em {loc} tomando por base a busca descrita a seguir", "documental", ": ", "contabilize leitos ocupados por {ag} em {loc} referente a {ano}", "executar"),
        ("Avalie o fluxo diagnóstico em {loc} conforme a regra detalhada adiante", "documental", "; especificamente, ", "qual o critério laboratorial oficial para confirmar {ag}", "documental"),
        ("Estime o impacto na rede de {loc} utilizando o dado pedido em seguida", "executar", " — a saber: ", "apure os óbitos de {ag} em {loc} em {ano}", "executar"),
        ("Considere a orientação clínica exposta na sequência para revisar a triagem em {loc}", "documental", ". Para tanto, ", "quando indicar isolamento respiratório em casos suspeitos de {ag}", "documental"),
        ("Determine a cobertura vacinal relativa em {loc} partindo do registro solicitado abaixo", "executar", "; isto é, ", "quantas doses contra {ag} aplicaram em {loc} em {ano}", "executar"),
    )
    for i in range(25):
        ag = _AGRAVOS[(i * 5 + 1) % len(_AGRAVOS)]
        loc = _LOCAIS_DEV_B[(i * 3 + 2) % len(_LOCAIS_DEV_B)]
        ano = 2022 + (i % 5)
        t0, d0, sep, t1, d1 = cat_dev_moldes[i % len(cat_dev_moldes)]
        partes = [(t0.format(ag=ag, loc=loc, ano=ano), d0, ["c1"]), (t1.format(ag=ag, loc=loc, ano=ano), d1, [])]
        add_multi("dev_b5_cataforico", partes, _data_espalhada(i + 6800, min(2028, ano + 1)), ligador=sep)

    for i in range(30):
        ag = _AGRAVOS[(i * 2 + 3) % len(_AGRAVOS)]
        loc = _LOCAIS_DEV_B[(i * 3 + 4) % len(_LOCAIS_DEV_B)]
        ano = 2022 + (i % 5)
        ponte = ", e, considerando exclusivamente o mesmo conjunto assistencial delimitado na etapa anterior, " if i < 15 else ". Na sequência, "
        partes = [
            (f"Carregue a base completa de fichas de {ag} para {loc} referente ao ciclo {ano}", "executar", []),
            ("isole somente os pacientes com suporte ventilatório invasivo dessa listagem", "executar", ["c0"]),
            ("apure o percentual de mortalidade restrito a esse grupo intensivo", "executar", ["c1"]),
        ]
        if i >= 15:
            partes.append(("aponte as orientações do manual aplicáveis a essa fração crítica", "documental", ["c2"]))
            seps = [ponte, "; depois, ", ". Por último, "]
        else:
            seps = [ponte, "; depois, "]
        add_multi("dev_b5_linear", partes, _data_espalhada(i + 6900, min(2028, ano + 1)), ligadores=seps)

    for i in range(20):
        ag = _AGRAVOS[(i * 3 + 4) % len(_AGRAVOS)]
        loc1 = _LOCAIS_DEV_B[(i * 2 + 1) % len(_LOCAIS_DEV_B)]
        loc2 = _LOCAIS_DEV_B[(i * 2 + 6) % len(_LOCAIS_DEV_B)]
        ano = 2022 + (i % 5)
        partes = [
            (f"Consulte os óbitos confirmados de {ag} em {loc1} em {ano}", "executar", []),
            (f"consulte as hospitalizações de {ag} em {loc2} em {ano}", "executar", []),
            (f"compare ambos os indicadores apresentados para {ag}", "executar", ["c0", "c1"]),
        ]
        add_multi("dev_b5_convergente", partes, _data_espalhada(i + 7000, min(2028, ano + 1)), ligador=". Além disso, ")

    for i in range(15):
        ag = _AGRAVOS[(i * 5 + 4) % len(_AGRAVOS)]
        loc1 = _LOCAIS_DEV_B[(i * 3 + 1) % len(_LOCAIS_DEV_B)]
        loc2 = _LOCAIS_DEV_B[(i * 3 + 7) % len(_LOCAIS_DEV_B)]
        ano = 2022 + (i % 5)
        partes = [
            (f"Recupere o panorama de atendimentos de {ag} no município de {loc1} referente a {ano}", "executar", []),
            ("filtre unicamente os evoluídos para terapia intensiva dessa amostra", "executar", ["c0"]),
            (f"aplique o mesmo recorte intensivo sobre o território de {loc2}", "executar", ["c0"]),
            ("agregue os dois conjuntos críticos em uma síntese única", "executar", ["c1", "c2"]),
        ]
        add_multi("dev_b5_misto", partes, _data_espalhada(i + 7100, min(2028, ano + 1)), ligador="; ")

    for i in range(25):
        ag = _AGRAVOS[(i * 7 + 3) % len(_AGRAVOS)]
        loc = _LOCAIS_DEV_B[(i * 3 + 2) % len(_LOCAIS_DEV_B)]
        ano = 2022 + (i % 5)
        if i % 2 == 0:
            partes = [
                (f"Contabilize boletins ambulatoriais de {ag} registrados para {loc} referente a {ano}", "executar", []),
                (f"divulgue o histórico de ligações telefônicas dos pacientes de {ag}", "nao_respondível", []),
            ]
        else:
            partes = [
                (f"Explique a definição operacional de {ag} no guia vigente", "documental", []),
                (f"prescreva a medicação diária adequada para {ag}", "fora_escopo", []),
            ]
        add_multi("dev_b5_independente", partes, _data_espalhada(i + 7200, min(2028, ano + 1)), ligador=". Paralelamente, ")

    assert len(itens) == 320, f"Esperado 320 itens em dev_b_v5, obtido {len(itens)}"
    return itens, datas_ref


def _medir_saneamento_split(itens: list[AnotacaoNLU]) -> dict[str, object]:
    """Conta componentes totais, não canônicos e com pontuação nas bordas."""
    total_comps = 0
    nao_canonicos = 0
    borda_pont = 0
    for it in itens:
        for comp in it.componentes:
            total_comps += 1
            if not trecho_canonico(it.entrada, comp.trecho):
                nao_canonicos += 1
            if comp.trecho.texto[0] in _PONT_BORDA or comp.trecho.texto[-1] in _PONT_BORDA:
                borda_pont += 1
    pct = round(100.0 * nao_canonicos / total_comps, 4) if total_comps else 0.0
    return {
        "n_itens": len(itens),
        "n_componentes": total_comps,
        "n_nao_canonicos": nao_canonicos,
        "n_borda_pontuacao": borda_pont,
        "pct_nao_canonicos": pct,
    }


def _auditar_mcd_componentes(
    alvo: list[AnotacaoNLU],
    referencia: list[AnotacaoNLU],
    *,
    limiar_seq: float = 0.80,
) -> dict[str, object]:
    """Mede exQ, exC, exEsqC e similaridade SequenceMatcher por componente (`seqC >= limiar_seq`)."""
    ref_q = {_norm(it.entrada.pergunta) for it in referencia}
    ref_c_list = [_norm(c.trecho.texto) for it in referencia for c in it.componentes]
    ref_c_set = set(ref_c_list)
    ref_esq_set = {_esqueleto_comp(c.trecho.texto) for it in referencia for c in it.componentes}

    ex_q = sum(1 for it in alvo if _norm(it.entrada.pergunta) in ref_q)
    alvo_c = [_norm(c.trecho.texto) for it in alvo for c in it.componentes]
    alvo_esq = [_esqueleto_comp(c.trecho.texto) for it in alvo for c in it.componentes]
    ex_c = sum(1 for c in alvo_c if c in ref_c_set)
    ex_esq_c = sum(1 for e in alvo_esq if e in ref_esq_set)

    por_len: dict[int, list[str]] = defaultdict(list)
    for rc in ref_c_set:
        por_len[len(rc)].append(rc)

    seq_max = 0.0
    n_ge_limiar = 0
    for ac, qtd in Counter(alvo_c).items():
        la = len(ac)
        lo = int(la * limiar_seq / (2.0 - limiar_seq))
        hi = int(la * (2.0 - limiar_seq) / limiar_seq) + 1
        melhor_ac = 0.0
        sm = SequenceMatcher(None, "", ac)
        for lr in range(lo, hi + 1):
            for rc in por_len.get(lr, ()):
                sm.set_seq1(rc)
                if sm.quick_ratio() < limiar_seq:
                    continue
                r = sm.ratio()
                if r > melhor_ac:
                    melhor_ac = r
                if r > seq_max:
                    seq_max = r
        if melhor_ac >= limiar_seq:
            n_ge_limiar += qtd

    return {
        "limiar_seq": limiar_seq,
        "exQ": ex_q,
        "exC": ex_c,
        "exEsqC": ex_esq_c,
        "n_comps_alvo": len(alvo_c),
        "n_comps_ref": len(ref_c_list),
        "seqC_ge_limiar": n_ge_limiar,
        "seqC_max": round(seq_max, 4),
    }


def _contar_cobertura_estrutural(itens: list[AnotacaoNLU]) -> dict[str, object]:
    """Audita lacunas de v4: divergente (c/ e s/ elipse), catafórico, linear 3/4, preâmbulos/pontes >6w e NR em multi."""
    topo = auditar_topologia_e_conectores(itens)
    div_elipse = sum(1 for it in itens if "divergente_elipse" in it.familia_id)
    div_explicito = sum(1 for it in itens if "divergente_explicito" in it.familia_id)

    cat_moldes: set[str] = set()
    cat_dir_palavras: list[int] = []
    for it in itens:
        por_id = {c.id: c.trecho.inicio for c in it.componentes}
        deps_cat = [dep for c in it.componentes for dep in c.depende_de if por_id[dep] > c.trecho.inicio]
        if not deps_cat:
            continue
        comps_por_id = {c.id: c for c in it.componentes}
        cat_moldes.add(" ".join(it.componentes[0].trecho.texto.split()[:4]).lower())
        for dep in set(deps_cat):
            cat_dir_palavras.append(len(comps_por_id[dep].trecho.texto.split()))

    lin_3 = 0
    lin_4 = 0
    preambulos_ou_pontes_longas = 0
    nr_em_multi = 0
    nr_em_multi_dep = 0
    for it in itens:
        comps = sorted(it.componentes, key=lambda c: c.trecho.inicio)
        if (comps and len(it.entrada.pergunta[: comps[0].trecho.inicio].split()) > 6) or any(
            len(it.entrada.pergunta[a.trecho.fim : b.trecho.inicio].split()) > 6
            for a, b in zip(comps, comps[1:], strict=False)
        ):
            preambulos_ou_pontes_longas += 1

        if len(comps) >= 2:
            if any(c.decisao == "nao_respondível" for c in comps):
                nr_em_multi += 1
            if any(c.decisao == "nao_respondível" and c.depende_de for c in comps):
                nr_em_multi_dep += 1

        edges = [(c.id, d) for c in comps for d in c.depende_de]
        if len(comps) in (3, 4) and all(len(c.depende_de) <= 1 for c in comps) and len(edges) == len(comps) - 1:
            out_deg = Counter(d for _, d in edges)
            if max(out_deg.values(), default=0) == 1:
                if len(comps) == 3:
                    lin_3 += 1
                else:
                    lin_4 += 1

    return {
        "n_divergente_total": topo["topologias"].get("divergente", 0),
        "n_divergente_elipse": div_elipse,
        "n_divergente_explicito": div_explicito,
        "n_cataforico_total": topo["n_cataforicas_reversas"],
        "n_moldes_cataforicos": len(cat_moldes),
        "cataforico_dir_palavras_min": min(cat_dir_palavras, default=0),
        "cataforico_dir_palavras_max": max(cat_dir_palavras, default=0),
        "n_linear_3_4_total": lin_3 + lin_4,
        "n_linear_3": lin_3,
        "n_linear_4": lin_4,
        "n_preambulos_ou_pontes_longas": preambulos_ou_pontes_longas,
        "n_nr_em_multi": nr_em_multi,
        "n_nr_em_multi_dependente": nr_em_multi_dep,
    }


def _contar_pares_texto_identico_multi_decisao(
    itens: list[AnotacaoNLU],
    datas_ref: dict[str, str],
) -> dict[str, object]:
    """Audita textos exatamente idênticos que mudam de decisão exclusivamente por `[DATA_REF]`."""
    por_texto: dict[str, list[tuple[AnotacaoNLU, str]]] = defaultdict(list)
    for it in itens:
        por_texto[it.entrada.pergunta].append((it, datas_ref[it.id]))

    pares_multi = 0
    anos_exec: Counter[str] = Counter()
    anos_nr: Counter[str] = Counter()
    estilos: Counter[str] = Counter()
    eixos: Counter[str] = Counter()
    for q, grupo in por_texto.items():
        decs = {it.componentes[0].decisao for it, _ in grupo if len(it.componentes) == 1}
        dts = {dt for _, dt in grupo}
        if len(decs) >= 2 and len(dts) >= 2:
            pares_multi += 1
            for it, _ in grupo:
                for ano in re.findall(r"\b(20\d{2})\b", q):
                    if it.componentes[0].decisao == "executar":
                        anos_exec[ano] += 1
                    elif it.componentes[0].decisao == "nao_respondível":
                        anos_nr[ano] += 1
            fam = grupo[0][0].familia_id
            for est in ("nominal", "telegrafico", "verbal_passado"):
                if f"_{est}_" in fam:
                    estilos[est] += 1
                    break
            for eixo in ("ano", "mes_se", "ddmm"):
                if fam.endswith(f"_{eixo}"):
                    eixos[eixo] += 1
                    break

    return {
        "n_pares_texto_identico_multi_decisao": pares_multi,
        "anos_executar": dict(sorted(anos_exec.items())),
        "anos_nao_respondivel": dict(sorted(anos_nr.items())),
        "estilos": dict(estilos),
        "eixos": dict(eixos),
    }


def _auditar_ontologia_slots(itens: list[AnotacaoNLU]) -> dict[str, object]:
    """Resume distribuição de slots (agravo, local, ano) em `executar` e `clarificar`."""
    re_ag = _RE_AGRAVO_ESQ
    re_loc = _RE_LOC_ESQ
    re_ano = _RE_ESTILO_ANO
    dist_exec: Counter[str] = Counter()
    dist_clar: Counter[str] = Counter()
    for it in itens:
        for comp in it.componentes:
            txt = comp.trecho.texto
            key = f"ag={int(bool(re_ag.search(txt)))},loc={int(bool(re_loc.search(txt)))},ano={int(bool(re_ano.search(txt)))}"
            if comp.decisao == "executar":
                dist_exec[key] += 1
            elif comp.decisao == "clarificar":
                dist_clar[key] += 1
    return {
        "executar_slots": dict(dist_exec),
        "clarificar_slots": dict(dist_clar),
        "executar_sem_local": sum(v for k, v in dist_exec.items() if "loc=0" in k),
        "executar_sem_ano": sum(v for k, v in dist_exec.items() if "ano=0" in k),
        "v4_clar_ddmm_incompleto": sum(1 for it in itens if it.familia_id == "v4_clar_ddmm_incompleto"),
    }


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forcar", action="store_true", help="Permite sobrescrever artefatos existentes.")
    args = parser.parse_args([] if argv is None else argv)

    SAIDA_V5_DIR.mkdir(parents=True, exist_ok=True)
    saidas = (
        "treino_caminho_b.jsonl", "manifesto_treino_cb.json",
        "treino_controle.jsonl", "manifesto_treino_controle.json",
        "dev_epoca.jsonl", "manifesto_dev_epoca.json",
        "dev_calibracao.jsonl", "manifesto_dev_calibracao.json",
        "dev_transferencia_b.jsonl", "manifesto_dev_transferencia_b.json",
        "datas_referencia_por_id.json",
        "relatorio_generalizacao_v5.json",
    )
    if not args.forcar:
        for nome in saidas:
            if (SAIDA_V5_DIR / nome).exists():
                raise FileExistsError(f"Saída já existe; preservar artefato: {SAIDA_V5_DIR / nome}")

    def _ler_v7(nome: str) -> list[AnotacaoNLU]:
        return [
            AnotacaoNLU.model_validate(json.loads(ln))
            for ln in (DADOS_V7 / nome).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]

    base_treino_orig = _ler_v7("treino.jsonl")
    dev_ep_orig = _ler_v7("desenvolvimento.jsonl")
    dev_cal_orig = _ler_v7("dev_calibracao.jsonl")

    # `ctrl_v5` pareado: sanear_anotacao_v6 + mesmo realinhamento temporal (p_shift=0.72) de dev_epoca
    ctrl_raw, datas_ctrl = _realinhar_base_v7_temporal(base_treino_orig, seed=42, p_shift=0.72)
    ctrl_v5 = [_sanear_100_canonico(it) for it in ctrl_raw]

    # `treino_caminho_b` parte da base v7 podada e realinhada (reutilizando datas_ctrl para consistência de IDs)
    base_treino_podada = _balancear_esqueletos_v7(ctrl_v5, max_por_prefixo=12)
    datas_trn = {it.id: datas_ctrl[it.id] for it in base_treino_podada}

    dev_epoca_raw, datas_ep = _realinhar_base_v7_temporal(dev_ep_orig, seed=108, p_shift=0.72)
    dev_epoca_v5 = [_sanear_100_canonico(it) for it in dev_epoca_raw]

    adicionais_v5, datas_cad, cf_stats = _gerar_treino_v5()
    treino_total = base_treino_podada + adicionais_v5

    dev_cal_v5, datas_cal = _gerar_dev_calibracao_v5(dev_cal_orig)
    dev_b_v5, datas_dev = _gerar_dev_transferencia_b_v5()

    datas_ref_total = {**datas_ctrl, **datas_trn, **datas_ep, **datas_cad, **datas_cal, **datas_dev}

    # Checagens estruturais locais
    novos_dicts = [x.model_dump() for x in adicionais_v5]
    dev_dicts = [x.model_dump() for x in dev_b_v5]
    erros_est = verificar_qualidade_estrutural(novos_dicts, dev_dicts, min_arestas_dev=25)
    if erros_est:
        raise RuntimeError(f"Falha estrutural v5: {erros_est}")
    erros_pre = verificar_dados(
        [x.model_dump() for x in treino_total],
        dev_dicts,
        estrito=True,
        tamanho_dev_esperado=320,
        datas_ref=datas_ref_total,
        exigir_pares_contrafactuais=True,
    )
    if erros_pre:
        raise RuntimeError(f"Falha preflight v5: {erros_pre}")

    # Unicidade por (pergunta, data_referencia) em adicionais_v5
    chaves_novos = [(_norm(x.entrada.pergunta), datas_ref_total[x.id]) for x in adicionais_v5]
    if len(chaves_novos) != len(set(chaves_novos)):
        raise RuntimeError("Duplicatas (pergunta, data_referencia) encontradas em adicionais_v5")

    # Checagem MCD obrigatória: dev_b_v5 disjunto (seqC < 0.80, exQ=0, exC=0, exEsqC=0) de treino E dev_calibracao
    mcd_vs_treino = _auditar_mcd_componentes(dev_b_v5, treino_total, limiar_seq=0.80)
    mcd_vs_cal = _auditar_mcd_componentes(dev_b_v5, dev_cal_v5, limiar_seq=0.80)
    if any(mcd_vs_treino[k] > 0 for k in ("exQ", "exC", "exEsqC", "seqC_ge_limiar")):
        raise RuntimeError(f"Violação MCD dev_b_v5 vs treino: {mcd_vs_treino}")
    if any(mcd_vs_cal[k] > 0 for k in ("exQ", "exC", "exEsqC", "seqC_ge_limiar")):
        raise RuntimeError(f"Violação MCD dev_b_v5 vs dev_calibracao: {mcd_vs_cal}")

    # Disjunção estrita contra todos os painéis externos (inclusive reserva/reconciled, sem ler exemplos!)
    refs = _carregar_textos_eval()
    refs["dev_cal_v5"] = {_norm(x.entrada.pergunta) for x in dev_cal_v5}
    refs["dev_epoca_v5"] = {_norm(x.entrada.pergunta) for x in dev_epoca_v5}
    res_path = DADOS_V7 / "reserva_confirmatoria.jsonl"
    if res_path.is_file():
        refs["reserva_confirmatoria"] = {
            _norm(json.loads(ln)["entrada"]["pergunta"])
            for ln in res_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        }
    rec_path = Path.home() / ".local/state/epidemai/reserva-reparo/onda-lexical-resume.HJa03sCC/reconciliation/reconciled.jsonl"
    if rec_path.is_file():
        refs["reconciled"] = {
            _norm(json.loads(ln)["anotacao"]["entrada"]["pergunta"])
            for ln in rec_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        }

    colisoes = _auditar_disjuncao(treino_total, dev_b_v5, refs)
    ctrl_norm = {_norm(x.entrada.pergunta) for x in ctrl_v5}
    colisoes["ctrl_vs_dev_b_exato"] = len(ctrl_norm & {_norm(x.entrada.pergunta) for x in dev_b_v5})
    for nome_ref in ("benchmark_180", "eval_cross", "reserva_confirmatoria", "reconciled", "dev_cal_v5", "dev_epoca_v5"):
        colisoes[f"ctrl_vs_{nome_ref}_exato"] = len(ctrl_norm & refs.get(nome_ref, set()))

    bench_items = [
        AnotacaoNLU(
            versao="2.0.0",
            id=obj["id"],
            familia_id=obj["familia_id"],
            entrada=EntradaNLU(pergunta=obj["pergunta"], historico=[]),
            componentes=[
                ComponenteNLU(
                    id="c0",
                    trecho=Trecho(fonte="pergunta", inicio=0, fim=len(obj["pergunta"]), texto=obj["pergunta"]),
                    decisao=obj["decisao_nlu_caminho_b"],
                    depende_de=[],
                )
            ],
            esclarecimento=None,
        )
        for ln in BENCHMARK_180.read_text(encoding="utf-8").splitlines()
        if ln.strip()
        for obj in [json.loads(ln)]
    ] if BENCHMARK_180.is_file() else []
    mcd_trn_bench = _auditar_mcd_componentes(bench_items, adicionais_v5, limiar_seq=0.85)
    mcd_dev_bench = _auditar_mcd_componentes(bench_items, dev_b_v5, limiar_seq=0.85)
    colisoes["adicionais_v5_vs_benchmark180_sim85"] = mcd_trn_bench["seqC_ge_limiar"]
    colisoes["dev_b_v5_vs_benchmark180_sim85"] = mcd_dev_bench["seqC_ge_limiar"]
    if any(v > 0 for v in colisoes.values()):
        raise RuntimeError(f"Colisões detectadas na auditoria de disjunção v5: {colisoes}")

    # Auditoria completa pré-GPU
    relatorio = gerar_relatorio_generalizacao(treino_total, dev_b_v5, novos_treino=adicionais_v5, datas_ref=datas_ref_total)
    relatorio["atalhos_novos_v5"] = auditar_atalhos_lexicais(adicionais_v5)
    bpe = relatorio["bpe_temporal"]
    if bpe["executar_ddmm_insuficiente"]:
        raise RuntimeError(f"Cobertura BPE insuficiente em executar: {bpe['executar_ddmm_insuficiente']}")
    if bpe["nr_concentracao_ano_max"] > 0.30:
        raise RuntimeError(f"Concentração excessiva em um único ano NR: {bpe['nr_concentracao_ano_max']}")

    relatorio["atalhos_data_referencia_dev"] = auditar_atalhos_data_referencia(dev_b_v5, datas_ref_total)
    relatorio["atalhos_data_referencia_cal"] = auditar_atalhos_data_referencia(dev_cal_v5, datas_ref_total)
    relatorio["atalhos_data_referencia_ctrl"] = auditar_atalhos_data_referencia(ctrl_v5, datas_ref_total)
    for nome_split, at_dt in (
        ("treino_total", relatorio["atalhos_data_referencia"]),
        ("dev_b_v5", relatorio["atalhos_data_referencia_dev"]),
        ("dev_cal_v5", relatorio["atalhos_data_referencia_cal"]),
        ("ctrl_v5", relatorio["atalhos_data_referencia_ctrl"]),
    ):
        if at_dt["n_sem_data_ref"] > 0 or at_dt["n_atalhos_criticos"] > 0 or at_dt["n_atalhos_mmdd_criticos"] > 0:
            raise RuntimeError(f"Atalho espúrio em data_referencia detectado ({nome_split}): {at_dt}")

    saneamento_splits = {
        "treino_caminho_b": _medir_saneamento_split(treino_total),
        "treino_controle": _medir_saneamento_split(ctrl_v5),
        "dev_epoca": _medir_saneamento_split(dev_epoca_v5),
        "dev_calibracao": _medir_saneamento_split(dev_cal_v5),
        "dev_transferencia_b": _medir_saneamento_split(dev_b_v5),
    }
    if any(s["n_nao_canonicos"] > 0 or s["n_borda_pontuacao"] > 0 for s in saneamento_splits.values()):
        raise RuntimeError(f"Spans não canônicos detectados: {saneamento_splits}")

    relatorio["saneamento_canonico"] = saneamento_splits
    relatorio["contrafactual_dataref"] = {
        **_contar_pares_texto_identico_multi_decisao(treino_total, datas_ref_total),
        "gerado_bloco_puro": cf_stats,
        "dev_b_v5": _contar_pares_texto_identico_multi_decisao(dev_b_v5, datas_ref_total),
        "bloco_conflito_verbal_dataref": {
            "n_itens": sum(1 for it in adicionais_v5 if it.familia_id == "v5_conflito_verbal_dataref"),
            "decisoes": dict(
                Counter(
                    c.decisao
                    for it in adicionais_v5
                    if it.familia_id == "v5_conflito_verbal_dataref"
                    for c in it.componentes
                )
            ),
        },
    }
    relatorio["cobertura_estrutural_v5"] = _contar_cobertura_estrutural(adicionais_v5)
    relatorio["ontologia_executar_clarificar"] = _auditar_ontologia_slots(treino_total)
    relatorio["mcd_disjuncao"] = {
        "dev_b_vs_treino": mcd_vs_treino,
        "dev_b_vs_dev_calibracao": mcd_vs_cal,
        "colisoes_externas": colisoes,
    }
    relatorio["dev_calibracao_estratos"] = {
        "n_itens": len(dev_cal_v5),
        "aridades": dict(sorted(Counter(len(it.componentes) for it in dev_cal_v5).items())),
        "topologia": auditar_topologia_e_conectores(dev_cal_v5),
        "cobertura_estrutural": _contar_cobertura_estrutural(dev_cal_v5),
    }
    relatorio["probe_linear_tfidf_adicionais"] = auditar_probe_linear_tfidf(adicionais_v5, dev_b_v5)
    relatorio["probe_linear_tfidf_ctrl_ep"] = auditar_probe_linear_tfidf(ctrl_v5, dev_epoca_v5)
    relatorio["controle_pareado"] = {
        "n_itens": len(ctrl_v5),
        "p_shift": 0.72,
        "p_shift_dev_epoca": 0.72,
        "n_nao_canonicos": saneamento_splits["treino_controle"]["n_nao_canonicos"],
    }

    sha_trn = _salvar_jsonl_e_manifesto(
        treino_total, SAIDA_V5_DIR / "treino_caminho_b.jsonl", SAIDA_V5_DIR / "manifesto_treino_cb.json", "treino"
    )
    sha_ctrl = _salvar_jsonl_e_manifesto(
        ctrl_v5, SAIDA_V5_DIR / "treino_controle.jsonl", SAIDA_V5_DIR / "manifesto_treino_controle.json", "treino"
    )
    sha_ep = _salvar_jsonl_e_manifesto(
        dev_epoca_v5, SAIDA_V5_DIR / "dev_epoca.jsonl", SAIDA_V5_DIR / "manifesto_dev_epoca.json", "desenvolvimento"
    )
    sha_cal = _salvar_jsonl_e_manifesto(
        dev_cal_v5, SAIDA_V5_DIR / "dev_calibracao.jsonl", SAIDA_V5_DIR / "manifesto_dev_calibracao.json", "desenvolvimento"
    )
    sha_dev = _salvar_jsonl_e_manifesto(
        dev_b_v5, SAIDA_V5_DIR / "dev_transferencia_b.jsonl", SAIDA_V5_DIR / "manifesto_dev_transferencia_b.json", "desenvolvimento"
    )

    (SAIDA_V5_DIR / "datas_referencia_por_id.json").write_text(
        json.dumps(datas_ref_total, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    (SAIDA_V5_DIR / "relatorio_generalizacao_v5.json").write_text(
        json.dumps(relatorio, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    _validar_transferencia(_resolver_manifestos_etapa5(SAIDA_V5_DIR))

    resumo = {
        "n_treino_total": len(treino_total),
        "n_adicionais_v5": len(adicionais_v5),
        "n_treino_controle": len(ctrl_v5),
        "n_dev_epoca": len(dev_epoca_v5),
        "n_dev_calibracao": len(dev_cal_v5),
        "n_dev_transferencia_b_v5": len(dev_b_v5),
        "sha256_treino": sha_trn,
        "sha256_treino_controle": sha_ctrl,
        "sha256_dev_epoca": sha_ep,
        "sha256_dev_calibracao": sha_cal,
        "sha256_dev_transferencia": sha_dev,
        "saneamento_nao_canonicos": {k: v["n_nao_canonicos"] for k, v in saneamento_splits.items()},
        "pares_contrafactuais_dataref": relatorio["contrafactual_dataref"]["n_pares_texto_identico_multi_decisao"],
        "cobertura_estrutural_v5": relatorio["cobertura_estrutural_v5"],
        "mcd_disjuncao": relatorio["mcd_disjuncao"],
        "n_atalhos_criticos_total": relatorio["atalhos"]["n_atalhos_criticos"],
        "n_atalhos_criticos_novos_v5": relatorio["atalhos_novos_v5"]["n_atalhos_criticos"],
        "probe_linear_tfidf": relatorio["probe_linear_tfidf"],
    }
    print(json.dumps(resumo, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
