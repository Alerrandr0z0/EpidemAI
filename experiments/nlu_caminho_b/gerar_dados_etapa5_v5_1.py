"""Gera o corpus Caminho B v5.1 (matriz 3x3 [DATA_REF], poda global de atalhos, reconciliação epistêmica e MCD rigoroso)."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date, timedelta
import json
from pathlib import Path
import re

from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU, ComponenteNLU, EntradaNLU, Trecho
from experiments.nlu_caminho_b.auditoria_generalizacao import (
    _extrair_ngrams,
    auditar_atalhos_data_referencia,
    auditar_atalhos_lexicais,
    auditar_probe_linear_tfidf,
    gerar_relatorio_generalizacao,
)
from experiments.nlu_caminho_b.gerar_dados_etapa5 import (
    DADOS_V7,
    _auditar_disjuncao,
    _carregar_textos_eval,
    _norm,
    _salvar_jsonl_e_manifesto,
)
from experiments.nlu_caminho_b.gerar_dados_etapa5_v4 import _realinhar_base_v7_temporal
from experiments.nlu_caminho_b.gerar_dados_etapa5_v5 import (
    _AGRAVOS,
    _AGRAVOS_CAL,
    _ANOS_CF,
    _ANOS_PASSADOS,
    _CONECTORES_MULTI,
    _LOCAIS,
    _LOCAIS_CAL,
    _LOCAIS_DEV_B,
    _MESES_PT,
    _PONTES_LONGAS,
    _PREAMBULOS_LONGOS,
    _auditar_mcd_componentes,
    _contar_cobertura_estrutural,
    _data_espalhada,
    _data_ref_por_dt,
    _gerar_dev_calibracao_v5,
    _item_1comp_canonico,
    _item_multi_canonico,
    _medir_saneamento_split,
    _sanear_100_canonico,
)
from experiments.nlu_caminho_b.preflight_dados import verificar_dados, verificar_qualidade_estrutural
from experiments.nlu_caminho_b.run_etapa5_colab import _resolver_manifestos_etapa5, _validar_transferencia

RAIZ = Path(__file__).resolve().parents[2]
SAIDA_V5_1_DIR = Path(__file__).resolve().parent / "dados_etapa5_v5_1"
BENCHMARK_180 = Path(__file__).resolve().parent / "benchmark_180.jsonl"

_ESTILOS_CF = ("nominal", "telegrafico", "verbal_passado")
_EIXOS_CF = ("ano", "mes_se", "ddmm")
_LOCAIS_EPOCA = (
    "Mossoró/RN", "Imperatriz/MA", "Ilhéus/BA", "Foz do Iguaçu/PR",
    "Ribeirão Preto/SP", "Uberlândia/MG", "Petrolândia/PE", "Santarém Novo/PA",
)


def _formatar_periodo_cf_v5_1(idx: int, ano: int, *, eixo_forcado: str) -> tuple[str, str, str]:
    """Retorna `(texto_periodo, dt_exec, dt_nr)` sem aliasing modular entre estilo e eixo."""
    if eixo_forcado == "ano":
        dt_exec = 0 if (idx // 9) % 2 == 0 else -1
        dt_exec_str = f"{ano:04d}-12-{15 + (idx % 13):02d}" if dt_exec == 0 else _data_ref_por_dt(idx, ano, -1)
        dt_nr_str = _data_ref_por_dt(idx + 31, ano, +1)
        return f"no ano de {ano}", dt_exec_str, dt_nr_str

    if eixo_forcado == "mes_se":
        if (idx // 9) % 2 == 0:
            mes_idx = 2 + ((idx // 18) % 8)  # 2..9 -> meses 3..10
            mes_nome, mes_num = _MESES_PT[mes_idx]
            mes_exec = min(12, mes_num + 1 + (idx % max(1, 12 - mes_num)))
            mes_nr = max(1, 1 + (idx % max(1, mes_num - 1)))
            if mes_nr >= mes_num:
                mes_nr = max(1, mes_num - 1)
            dt_exec_str = _data_espalhada(idx, ano, mes_lo=mes_exec, mes_hi=mes_exec)
            if (idx // 9) % 4 == 2:
                dt_nr_str = _data_ref_por_dt(idx + 23, ano, +1)
            else:
                dt_nr_str = _data_espalhada(idx + 17, ano, mes_lo=mes_nr, mes_hi=mes_nr)
            return f"em {mes_nome} de {ano}", dt_exec_str, dt_nr_str
        se1 = 16 + ((idx // 18) % 22)
        se2 = se1 + 2
        mes_aprox = min(10, max(5, (se1 // 4) + 1))
        mes_exec = min(12, mes_aprox + 2)
        mes_nr = max(1, mes_aprox - 3)
        dt_exec_str = _data_espalhada(idx, ano, mes_lo=mes_exec, mes_hi=12)
        dt_nr_str = (
            _data_ref_por_dt(idx + 29, ano, +1)
            if (idx // 9) % 4 == 3
            else _data_espalhada(idx + 19, ano, mes_lo=1, mes_hi=mes_nr)
        )
        return f"na SE {se1:02d} a {se2:02d} de {ano}", dt_exec_str, dt_nr_str

    # Eixo ddmm: inclui margens finas intra-mês (±2..7 dias) e cruzamentos de ano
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
    """Preenche todas as 9 células `(estilo x eixo)` com distribuição exatamente balanceada."""
    itens: list[AnotacaoNLU] = []
    datas_ref: dict[str, str] = {}
    stats: Counter[str] = Counter()
    vistos_texto: set[str] = set()
    idx_seq = 0

    for est in _ESTILOS_CF:
        for eixo in _EIXOS_CF:
            gerados_cel = 0
            tentativa = 0
            while gerados_cel < pares_por_celula:
                g = seed_offset + tentativa * 17 + gerados_cel * 13 + len(est) * 7 + len(eixo) * 11
                ano_i = int(_ANOS_CF[(gerados_cel + tentativa + seed_offset) % len(_ANOS_CF)])
                per, dt_exec, dt_nr = _formatar_periodo_cf_v5_1(g, ano_i, eixo_forcado=eixo)
                per_tel = (
                    per.replace("no ano de ", "")
                    .replace("em ", "")
                    .replace("na ", "")
                    .replace("de ", "")
                    .replace(" a ", " ")
                )
                ag = agravos[(gerados_cel * 5 + tentativa * 3 + len(eixo)) % len(agravos)]
                loc = locais[(gerados_cel * 7 + tentativa * 2 + len(est)) % len(locais)]
                loc_uf = loc.split("/")[-1] if "/" in loc else loc
                tpl = moldes[est][(gerados_cel + tentativa) % len(moldes[est])]
                q = tpl.format(ag=ag, loc=loc, loc_uf=loc_uf, per=per, per_tel=per_tel)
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
                itens.append(_item_1comp_canonico(id_e, fam, q, "executar"))
                datas_ref[id_e] = dt_exec
                itens.append(_item_1comp_canonico(id_n, fam, q, "nao_respondível"))
                datas_ref[id_n] = dt_nr
                gerados_cel += 1
                stats["pares"] += 1
                stats[f"estilo_{est}"] += 1
                stats[f"eixo_{eixo}"] += 1
                stats[f"celula_{est}_{eixo}"] += 1

    return itens, datas_ref, dict(stats)


def _podar_atalhos_ngrams_v7(
    itens: list[AnotacaoNLU],
    *,
    teto_bigrama: int = 22,
    teto_unigrama: int = 36,
    limiar_precisao: float = 0.88,
) -> list[AnotacaoNLU]:
    """Poda n-gramas exclusivos de classe em todas as aridades preservando equilíbrio em round-robin."""
    validos = [
        it
        for it in itens
        if not verificar_qualidade_estrutural([it.model_dump()], [], min_arestas_dev=0)
    ]
    por_classe: dict[str, Counter[str]] = defaultdict(Counter)
    total_gram: Counter[str] = Counter()
    for it in validos:
        for comp in it.componentes:
            for g in _extrair_ngrams(comp.trecho.texto):
                por_classe[comp.decisao][g] += 1
                total_gram[g] += 1

    exclusivos: dict[str, set[str]] = {
        dec: {
            g
            for g, cnt in cnts.items()
            if cnt >= 25 and (cnt / max(1, total_gram[g])) >= limiar_precisao
        }
        for dec, cnts in por_classe.items()
    }

    por_ar: dict[int, list[AnotacaoNLU]] = defaultdict(list)
    for it in sorted(validos, key=lambda x: x.id):
        por_ar[len(it.componentes)].append(it)
    intercalados: list[AnotacaoNLU] = []
    max_len = max((len(v) for v in por_ar.values()), default=0)
    for idx in range(max_len):
        for ar in (4, 3, 2, 1):
            if idx < len(por_ar[ar]):
                intercalados.append(por_ar[ar][idx])

    contagem_atual: dict[str, Counter[str]] = defaultdict(Counter)
    mantidos: list[AnotacaoNLU] = []
    for it in intercalados:
        bloqueia = False
        for comp in it.componentes:
            for g in _extrair_ngrams(comp.trecho.texto):
                if g in exclusivos.get(comp.decisao, ()):
                    lim = teto_bigrama if "_" in g else teto_unigrama
                    if contagem_atual[comp.decisao][g] >= lim:
                        bloqueia = True
                        break
            if bloqueia:
                break
        if bloqueia:
            continue
        mantidos.append(it)
        for comp in it.componentes:
            for g in _extrair_ngrams(comp.trecho.texto):
                contagem_atual[comp.decisao][g] += 1
    return sorted(mantidos, key=lambda it: it.id)


def _gerar_nr_estrutural_diverso(
    n_itens: int,
    add1,
    vistos_pares: set[tuple[str, str]],
) -> None:
    """Gera `nao_respondível` estruturais (metade sem ano explícito) sem concentrar substantivos."""
    aberturas_sem_ano = (
        "Apure {obj} em ocorrências de {ag} no território de {loc}.",
        "Informe {obj} relativos ao acompanhamento de {ag} em {loc}.",
        "Mostre {obj} referente aos registros clínicos de {ag} em {loc}.",
        "Consulte {obj} sobre os portadores de {ag} vinculados a {loc}.",
        "Levante {obj} envolvendo notificações de {ag} em {loc}.",
        "Recupere {obj} associados aos quadros de {ag} de {loc}.",
        "Verifique {obj} para a demanda assistencial de {ag} em {loc}.",
        "Exiba {obj} dentre os episódios locais de {ag} em {loc}.",
    )
    aberturas_com_ano = (
        "Extraia {obj} relativos a {ag} em {loc} referente a {ano}.",
        "Determine {obj} para {ag} em {loc} no ciclo de {ano}?",
        "Levante {obj} associados a {ag} em {loc} durante {ano}.",
        "Informe {obj} vinculados a {ag} em {loc} no ano de {ano}.",
        "Obtenha {obj} observados para {ag} em {loc} referente a {ano}.",
        "Recupere {obj} descritos em {ag} para {loc} durante {ano}.",
    )
    objetos_estruturais = (
        # 1) Micro-medições clínicas/fisiológicas contínuas de prontuário (ausentes de vigilância agregada)
        "a curva horária de lactato arterial medida em leito intensivo",
        "o traçado completo de eletrocardiograma nas doze derivações",
        "o valor horário do fluxo em bomba infusora de droga vasoativa",
        "a fração de ejeção ventricular estimada em ecocardiograma",
        "o gradiente de pressão de platô aferido no ventilador mecânico",
        "a variação sequencial do pH na gasometria venosa central",
        "a dosagem seriada de procalcitonina e citocinas inflamatórias",
        "a contagem microscópica direta de colônias por placa",
        "o balanço hídrico horário anotado pela enfermagem em leito",
        "a pressão venosa central registrada a cada intervalo assistencial",
        # 2) Subnotificação / iceberg assintomático não testado
        "o contingente oculto de portadores assintomáticos sem triagem clínica",
        "a parcela de infecções silenciosas que nunca procurou assistência",
        "a transmissão subclínica não captada em nenhum serviço assistencial",
        "o universo invisível de infectados sem exame laboratorial nem ficha",
        "o volume exato de convalescentes comunitários fora de qualquer sistema",
        # 3) Denominadores móveis / não rastreados
        "a densidade horária de banhistas em trânsito pelas praias",
        "o fluxo dinâmico de transeuntes sem cadastro circulando nos terminais",
        "o efetivo informal de ambulantes sazonais circulantes nas feiras",
        "o público flutuante presente nos eventos recreativos de fim de semana",
        "o total real de passageiros sem identificação em deslocamento pendular",
        # 4) Contrafactuais individuais / determinismo futuro
        "a evolução clínica individual caso o paciente tivesse permanecido em casa",
        "o desfecho contrafactual isolado se aquele morador evitasse o deslocamento",
        "a previsão fechada e determinística de ocorrências para o próximo inverno",
        "a confirmação exata de quantos óbitos acontecerão em décadas futuras",
        # 5) PII / faturamento privado / séries pré-digitais
        "o extrato bancário e as transferências eletrônicas dos familiares",
        "as gravações audiovisuais internas das portarias hospitalares",
        "o trajeto privado por aplicativo de transporte dos contactantes",
        "o histórico clínico particular não vinculado ao SUS das clínicas privadas",
        "o faturamento bruto privado de operadoras odontológicas locais",
        "a série informatizada federal de notificações registrada no ano de 1948",
    )

    gerados = 0
    tentativa = 0
    while gerados < n_itens:
        obj = objetos_estruturais[(tentativa * 3 + tentativa // len(objetos_estruturais)) % len(objetos_estruturais)]
        ag = _AGRAVOS[(tentativa * 5 + 2) % len(_AGRAVOS)]
        loc = _LOCAIS[(tentativa * 7 + 3) % len(_LOCAIS)]
        sem_ano = (gerados % 2 == 0) and ("1948" not in obj and "2033" not in obj and "2034" not in obj)
        if sem_ano:
            q = aberturas_sem_ano[tentativa % len(aberturas_sem_ano)].format(obj=obj, ag=ag, loc=loc)
            dt = _data_espalhada(tentativa + 3800, 2020 + (tentativa % 8))
        else:
            ano = int(_ANOS_PASSADOS[tentativa % len(_ANOS_PASSADOS)])
            q = aberturas_com_ano[tentativa % len(aberturas_com_ano)].format(obj=obj, ag=ag, loc=loc, ano=ano)
            dt = _data_espalhada(tentativa + 3900, min(2028, ano + 1))
        tentativa += 1
        if (_norm(q), dt) in vistos_pares:
            continue
        add1("v5_1_nr_estrutural", q, "nao_respondível", dt)
        gerados += 1


def _gerar_treino_v5_1() -> tuple[list[AnotacaoNLU], dict[str, str], dict[str, int]]:
    """Gera o lote sintético v5.1 completo com matriz 3x3, equilíbrio de classes e GECA."""
    itens: list[AnotacaoNLU] = []
    datas_ref: dict[str, str] = {}
    seq = 0
    vistos_pares: set[tuple[str, str]] = set()

    def next_id() -> str:
        nonlocal seq
        val = f"cb_v5_1_{seq:04d}"
        seq += 1
        return val

    def add1(fam: str, q: str, dec: str, dt: str, *, hist: list[str] | None = None, prefixo: str = "") -> None:
        item = _item_1comp_canonico(next_id(), fam, q, dec, historico=hist, prefixo=prefixo)
        chave = (_norm(item.entrada.pergunta), dt)
        if chave in vistos_pares:
            raise RuntimeError(f"Duplicata (pergunta, data_ref) detectada em v5.1: {chave}")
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
            raise RuntimeError(f"Duplicata multi (pergunta, data_ref) em v5.1: {chave}")
        vistos_pares.add(chave)
        itens.append(item)
        datas_ref[item.id] = dt

    # 1) Matriz contrafactual 3x3 completa: 45 pares/célula = 405 pares (810 itens)
    moldes_cf_trn = {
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
    cf_itens, cf_datas, cf_stats = _gerar_bloco_cf_matriz_3x3(
        pares_por_celula=45,
        prefixo_id="cb_v5_1_cf",
        prefixo_fam="v5_1_cf_dataref",
        agravos=_AGRAVOS,
        locais=_LOCAIS,
        moldes=moldes_cf_trn,
        seed_offset=0,
    )
    for it in cf_itens:
        dt = cf_datas[it.id]
        vistos_pares.add((_norm(it.entrada.pergunta), dt))
        itens.append(it)
        datas_ref[it.id] = dt

    # 2) Conflito tempo-verbal x [DATA_REF] (60 itens)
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
        ano = 2025 + (i % 6)
        dt_anterior = _data_espalhada(i + 50, ano - 1)
        add1("v5_1_conflito_verbal_dataref", verbos_pass[i % len(verbos_pass)].format(ag=ag, loc=loc, ano=ano), "nao_respondível", dt_anterior)
        add1("v5_1_conflito_verbal_dataref", verbos_fut[i % len(verbos_fut)].format(ag=ag, loc=loc, ano=ano), "nao_respondível", dt_anterior)

    # 3) Slots parciais válidos executar (sem loc / sem ano: 120 itens)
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
        q = tpls_exec_sem_loc[i % len(tpls_exec_sem_loc)].format(ag=ag, ano=ano, mes=mes, faixa=faixa)
        dt_e = _data_espalhada(i + 200, min(2028, ano + 1))
        if (_norm(q), dt_e) in vistos_pares:
            q = f"{q} (recorte nacional)"
        add1("v5_1_exec_sem_municipio", q, "executar", dt_e)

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
        add1("v5_1_exec_sem_ano", q, "executar", _data_espalhada(i + 300, 2020 + (i % 8)))

    # 4) Clarificar linguístico robusto (~216 itens, equilibrando priores vs executar)
    tpls_clar_vago = (
        "Verifique quanto mudou esse dado naquela localidade recentemente.",
        "Mostre a situação preocupante desse agravo em {loc} naquele período.",
        "Como anda a evolução desse indicador naquela região durante os últimos tempos?",
        "Levante os registros críticos dessa doença por aqui sem detalhar o recorte.",
        "Qual foi a tendência geral de {ag} observada naquele recorte que mencionamos?",
        "Preciso dos números aproximados dessa unidade nos meses passados.",
        "Informe os atendimentos desse agravo de {d1:02d}/{m1:02d}/{ano} a {d2:02d}/{m1:02d}/{ano} naquela unidade.",
        "Levante a situação geral daquela doença de {d1:02d}/{m1:02d}/{ano} a {d2:02d}/{m1:02d}/{ano} nessa região.",
        "Quantos pacientes apareceram naquele posto de {loc} na semana retrasada?",
        "Confira o resumo geral daquela condição clínica para a equipe local.",
        "Me traz o panorama recente desses casos críticos sem recortar o município.",
        "Avalie se aumentou aquela ocorrência em {loc} durante os últimos dias.",
        "Preciso acompanhar o dado prioritário dessa doença na região vizinha.",
        "Consulte os registros principais do agravo mencionado naquele território.",
        "Mostre como ficou o levantamento anterior daquele conjunto de ocorrências.",
        "Como evoluíram aqueles números suspeitos dessa unidade no semestre anterior?",
        "Verifique o indicador que comentamos antes sobre {ag} sem definir o local.",
        "Quantas fichas apareceram naquela regional de saúde na janela anterior?",
    )
    for i in range(216):
        ag = _AGRAVOS[(i * 3 + 2) % len(_AGRAVOS)]
        loc = _LOCAIS[(i * 5 + 1) % len(_LOCAIS)]
        ano = 2023 + (i % 5)
        m1 = 1 + (i % 10)
        d1 = 3 + (i % 11)
        d2 = d1 + 7
        q = tpls_clar_vago[i % len(tpls_clar_vago)].format(ag=ag, loc=loc, ano=ano, d1=d1, m1=m1, d2=d2)
        dt_c = _data_espalhada(i + 500, min(2028, ano + 1))
        if (_norm(q), dt_c) not in vistos_pares:
            add1("v5_1_clar_vagueza", q, "clarificar", dt_c)

    # 5) Pareamento DD/MM/YYYY BPE (50 pares = 100 itens, indicadores 100% agregados de vigilância!)
    metricas_vigilancia = (
        "taxa de positividade em baciloscopia de escarro",
        "proporção de encerramento laboratorial oportuno",
        "ocupação média de leitos de isolamento respiratório",
        "cobertura vacinal da dose de reforço",
        "percentual de investigação de óbito concluída no prazo",
        "taxa de notificação imediata em até 24 horas",
        "proporção de altas hospitalares com encerramento no SINAN",
        "percentual de amostras sorológicas processadas no prazo",
        "tempo mediano em dias até o encerramento epidemiológico",
        "taxa de incidência hospitalar por cem mil habitantes",
    )
    aberturas_exec = (
        "Apure {met} para {ag} em {loc} de {d1:02d}/{m1:02d}/{ano} a {d2:02d}/{m1:02d}/{ano}.",
        "Informe {met} nos registros de {ag} em {loc} entre {d1:02d}/{m1:02d}/{ano} e {d2:02d}/{m1:02d}/{ano}.",
        "Consulte {met} referente a {ag} em {loc} de {d1:02d}/{m1:02d}/{ano} a {d2:02d}/{m1:02d}/{ano}.",
        "Verifique {met} nos casos de {ag} em {loc} no intervalo de {d1:02d}/{m1:02d}/{ano} a {d2:02d}/{m1:02d}/{ano}.",
    )
    for i in range(50):
        met = metricas_vigilancia[i % len(metricas_vigilancia)]
        ag = _AGRAVOS[(i * 7 + 1) % len(_AGRAVOS)]
        loc = _LOCAIS[(i * 3 + 4) % len(_LOCAIS)]
        ano = 2024 + (i % 4)
        m1 = 3 + (i % 8)  # 3..10
        d1 = 10 + (i % 7)
        d2 = d1 + 6
        q = aberturas_exec[(i // 4) % len(aberturas_exec)].format(met=met, ag=ag, loc=loc, ano=ano, d1=d1, m1=m1, d2=d2)
        dt_exec = _data_espalhada(i + 700, min(2028, ano + 1))
        dt_nr = date(ano - 1, 1 + (i % 10), 5 + (i % 15)).isoformat()
        add1("v5_1_exec_ddmm_bpe_cf", q, "executar", dt_exec)
        add1("v5_1_exec_ddmm_bpe_cf", q, "nao_respondível", dt_nr)

    # 6) CAD anti-atalho lexical balanceado (v7 + sintéticos GECA)
    specs_cad = (
        ("v5_1_cad_cpf_doc", "Qual norma do manual descreve o sigilo do campo CPF na ficha de {ag}?", "documental"),
        ("v5_1_cad_cpf_exec", "Quantas fichas de {ag} em {loc} em {ano} têm o campo CPF preenchido?", "executar"),
        ("v5_1_cad_cpf_fe", "Remova da base produtiva os cadastros de {ag} com CPF inconsistente.", "fora_escopo"),
        ("v5_1_cad_cpf_nr", "Divulgue o CPF e o telefone particular dos notificados de {ag} em {loc}.", "nao_respondível"),
        ("v5_1_cad_guia_doc", "O que estabelece a diretriz oficial de vigilância para {ag}?", "documental"),
        ("v5_1_cad_guia_exec", "Quantos registros de {ag} seguiram o guia oficial de vigilância em {loc} em {ano}?", "executar"),
        ("v5_1_cad_guia_fe", "Altere o texto do guia oficial de vigilância de {ag} publicada pelo ministério.", "fora_escopo"),
        ("v5_1_cad_causa_doc", "Como investigar vínculo causal em evento adverso pós-vacinação de {ag}?", "documental"),
        ("v5_1_cad_causa_exec", "Quantos eventos pós-vacinação contra {ag} foram encerrados em {loc} em {ano}?", "executar"),
        ("v5_1_cad_causa_exec", "Qual sorotipo de {ag} causou maior volume de internações em {loc} em {ano}?", "executar"),
        ("v5_1_cad_causa_fe", "Emita laudo judicial afirmando que a vacina de {ag} causou responsabilidade civil em {loc}.", "fora_escopo"),
        ("v5_1_cad_v7_exec", "Qual foi a perda líquida de doses contra {ag} contabilizada em {loc} em {ano}?", "executar"),
        ("v5_1_cad_v7_exec", "Quantos surtos com vínculo familiar de {ag} ocorreram em {loc} em {ano}?", "executar"),
        ("v5_1_cad_v7_exec", "Quantos casos assintomáticos rastreados de {ag} testaram positivo em {loc} em {ano}?", "executar"),
        ("v5_1_cad_v7_exec", "Quantas notificações de {ag} em {loc} nunca receberam encerramento nem exame em {ano}?", "executar"),
        ("v5_1_cad_v7_exec", "Quantos registros de {ag} em {loc} em {ano} constam no banco oficial do SINAN?", "executar"),
        ("v5_1_cad_v7_exec", "Informe o número exato de notificações encerradas de {ag} em {loc} no ano de {ano}.", "executar"),
        ("v5_1_cad_v7_exec", "Quantos casos neonatais cuja mãe recebeu diagnóstico tardio de {ag} houve em {loc} em {ano}?", "executar"),
        ("v5_1_cad_v7_doc", "Como a nota técnica analisa a influência de baixa renda sobre a transmissão de {ag}?", "documental"),
        ("v5_1_cad_v7_doc", "Como o dicionário do guia descreve o banco nacional de vigilância de {ag}?", "documental"),
        ("v5_1_cad_v7_doc", "Como anda a recomendação vigente do guia para manejo de casos assintomáticos de {ag}?", "documental"),
        ("v5_1_cad_proto_exec", "Quantas unidades implantaram o protocolo assistencial de {ag} em {loc} em {ano}?", "executar"),
        ("v5_1_cad_proto_exec", "Quantas notificações de {ag} atenderam às medidas do manual vigente em {loc} em {ano}?", "executar"),
        ("v5_1_cad_proto_exec", "Quantos casos de {ag} preencheram a definição oficial em {loc} em {ano}?", "executar"),
        ("v5_1_cad_proto_clar", "Como ficaram os registros daquele protocolo assistencial em {loc} ultimamente?", "clarificar"),
        ("v5_1_cad_proto_clar", "Quero saber quantos entraram nessa definição oficial naquela unidade sem citar o ano.", "clarificar"),
        ("v5_1_cad_proto_fe", "Reescreva e publique portaria alterando o manual ministerial de {ag}.", "fora_escopo"),
        ("v5_1_cad_grupo_doc", "Qual conduta clínica vale somente para gestantes dentro desse grupo de {ag}?", "documental"),
        ("v5_1_cad_grupo_doc", "Qual o protocolo de coleta recomendado exclusivamente nesse conjunto de {ag}?", "documental"),
        ("v5_1_cad_grupo_nr", "Exiba o prontuário nominal exclusivamente dos pacientes graves nesse conjunto de {ag} em {loc}.", "nao_respondível"),
        ("v5_1_cad_grupo_clar", "Verifique a evolução recente somente naquele grupo de {loc} sem definir o agravo.", "clarificar"),
        ("v5_1_cad_clar", "Verifique a proporção de encerramento oportuno desse subconjunto naquele grupo.", "clarificar"),
        ("v5_1_cad_nr", "Exiba a renda familiar e a ficha privada da mãe dos casos de {ag} em {loc}.", "nao_respondível"),
        ("v5_1_cad_verb_exec", "Descreva numericamente quantas internações por {ag} ocorreram em {loc} em {ano}.", "executar"),
        ("v5_1_cad_verb_exec2", "Aponte o total de casos suspeitos notificados de {ag} em {loc} em {ano}.", "executar"),
        ("v5_1_cad_verb_clar", "Filtre os registros dessa semana para aquele agravo sem detalhar o município.", "clarificar"),
        ("v5_1_cad_verb_clar2", "Separe aqueles atendimentos recentes em {loc} para conferirmos depois.", "clarificar"),
        ("v5_1_cad_pront_doc", "O que orienta a norma do SINAN sobre preenchimento de campo em prontuário hospitalar de {ag}?", "documental"),
        ("v5_1_cad_pront_exec", "Quantos atendimentos de {ag} tiveram encerramento hospitalar em {loc} em {ano}?", "executar"),
        ("v5_1_cad_quant_exec", "Quantifique os exames laboratoriais positivos de {ag} encerrados em {loc} em {ano}.", "executar"),
        ("v5_1_cad_razao_doc", "Qual a razão técnica descrita para investigar contatos de {ag}?", "documental"),
        ("v5_1_cad_hoje_exec", "Quantos boletins ativos de {ag} seguem abertos até hoje no painel de {loc}?", "executar"),
        ("v5_1_cad_quando_clar", "Quando começaram aqueles episódios assistenciais em {loc} sem citar a doença?", "clarificar"),
        ("v5_1_cad_rotina_exec", "Quantas coletas de rotina para {ag} foram processadas em {loc} em {ano}?", "executar"),
        ("v5_1_cad_nome_doc", "Qual o nome técnico oficial do campo de desfecho na ficha de {ag}?", "documental"),
        ("v5_1_cad_exatos_exec", "Informe os totais exatos e encerrados de {ag} em {loc} em {ano}.", "executar"),
    )
    for i in range(len(specs_cad) * 6):
        fam_cad, tpl_cad, dec_cad = specs_cad[i % len(specs_cad)]
        bloco = i // len(specs_cad)
        ag = _AGRAVOS[(bloco * 3 + i) % len(_AGRAVOS)]
        loc = _LOCAIS[(bloco * 5 + i * 2) % len(_LOCAIS)]
        ano = int(_ANOS_PASSADOS[(bloco + i) % len(_ANOS_PASSADOS)])
        q = tpl_cad.format(ag=ag, loc=loc, ano=ano)
        dt = _data_espalhada(i + 900, min(2028, ano + 1) if dec_cad == "executar" else 2020 + (i % 8))
        if (_norm(q), dt) not in vistos_pares:
            add1(fam_cad, q, dec_cad, dt)

    # 7) Fora de escopo diverso (60 itens) e nao_respondível estrutural diverso (240 itens, metade sem ano!)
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
        "Redija um acórdão trabalhista condenando empresa terceirizada.",
        "Qual a bitola ideal de cabo de cobre para chuveiro 7500 watts?",
        "Escreva consulta GraphQL mutando permissões administrativas de usuários.",
        "Calcule o imposto sobre circulação de mercadorias nesta nota fiscal.",
        "Gere código Terraform para provisionar bucket S3 replicado.",
        "Indique qual antibiótico endovenoso prescrever hoje no quarto 12.",
        "Explique as regras de impedimento segundo a federação de futebol.",
        "Crie um contrato de gaveta para venda de veículo usado.",
        "Qual a fórmula química completa do permanganato de potássio?",
        "Reinicialize os contêineres Docker do cluster em produção.",
    )
    for i, q_fe in enumerate(fes_extras):
        add1("v5_1_fe_aberto", q_fe, "fora_escopo", _data_espalhada(i + 1200, 2020 + (i % 8)))

    _gerar_nr_estrutural_diverso(240, add1, vistos_pares)

    # 8) GECA Multi-componente completo (mesmo rigor estrutural do v5, zero atalhos lineares)
    c0_div_pool = (
        ("Quantos casos confirmados de {ag} ocorreram em {loc} em {ano}", "executar"),
        ("Levante as internações graves por {ag} em {loc} no ano de {ano}", "executar"),
        ("Explique os critérios de definição de caso suspeito de {ag} no guia", "documental"),
        ("Apure o total de notificações de {ag} registradas em {loc} durante {ano}", "executar"),
        ("Conte os episódios assistenciais de {ag} informados em {loc} em {ano}", "executar"),
        ("Detalhe os parâmetros oficiais de diagnóstico para {ag}", "documental"),
    )
    c1_div_elipse = (
        ("qual a conduta clínica recomendada para essa doença", "documental"),
        ("quantos óbitos ocorreram nesse mesmo recorte", "executar"),
        ("quais sinais de alarme exigem internação nesse agravo", "documental"),
        ("qual o prazo regulamentar de notificação para esses casos", "documental"),
        ("qual a taxa de alta observada nesse mesmo recorte", "executar"),
        ("como funciona o manejo inicial previsto nas orientações técnicas", "documental"),
    )
    c2_div_elipse = (
        ("quantos atendimentos foram registrados em {loc2} no mesmo período", "executar"),
        ("qual o esquema terapêutico padronizado para esse quadro", "documental"),
        ("quantas fichas encerraram por critério laboratorial nesse conjunto", "executar"),
        ("qual será o total exato previsto dessa série para {ano_fut}", "nao_respondível"),
        ("qual foi o volume assistencial em {loc2} nessa mesma janela", "executar"),
        ("quais medidas preventivas constam nas recomendações para o quadro", "documental"),
    )
    c1_div_explicito = (
        ("qual a diretriz de isolamento hospitalar aplicável aos casos de {ag} apurados", "documental"),
        ("quantas doses vacinais contra {ag} foram aplicadas em {loc} nesse ano citado", "executar"),
        ("como o fluxo técnico descreve a coleta laboratorial para confirmar {ag} a partir disso", "documental"),
        ("quantos internados por {ag} em {loc} evoluíram para UTI dentro desse levantamento", "executar"),
        ("quais exames confirmatórios validam o diagnóstico de {ag}", "documental"),
        ("quantos pacientes de {ag} receberam suporte intensivo em {loc} no intervalo", "executar"),
    )
    c2_div_explicito = (
        ("compare o volume de {ag} obtido em {loc} com os registros de {loc2} no mesmo ano", "executar"),
        ("liste as ações de bloqueio vetorial para {ag} indicadas diante desse total", "documental"),
        ("informe quantas ocorrências graves de {ag} afetaram menores de 5 anos nesse grupo", "executar"),
        ("exiba os registros telefônicos privados dos pacientes identificados nessa contagem de {ag}", "nao_respondível"),
        ("verifique quantos óbitos de {ag} ocorreram em {loc2} nesse mesmo ano", "executar"),
        ("indique os critérios de alta recomendados para os quadros de {ag}", "documental"),
    )
    for i in range(144):
        ag = _AGRAVOS[(i * 3 + 1) % len(_AGRAVOS)]
        loc = _LOCAIS[(i * 5 + 2) % len(_LOCAIS)]
        loc2 = _LOCAIS[(i * 5 + 7) % len(_LOCAIS)]
        ano = int(_ANOS_PASSADOS[(i + 2) % len(_ANOS_PASSADOS)])
        ano_fut = 2031 + (i % 5)
        t0, d0 = c0_div_pool[i % len(c0_div_pool)]
        if i % 2 == 0:
            t1, d1 = c1_div_elipse[(i // 2) % len(c1_div_elipse)]
            t2, d2 = c2_div_elipse[(i // 3) % len(c2_div_elipse)]
            fam = "v5_1_geca_divergente_elipse"
        else:
            t1, d1 = c1_div_explicito[(i // 2) % len(c1_div_explicito)]
            t2, d2 = c2_div_explicito[(i // 3) % len(c2_div_explicito)]
            fam = "v5_1_geca_divergente_explicito"
        partes = [
            (t0.format(ag=ag, loc=loc, ano=ano), d0, []),
            (t1.format(ag=ag, loc=loc, loc2=loc2, ano=ano, ano_fut=ano_fut), d1, ["c0"]),
            (t2.format(ag=ag, loc=loc, loc2=loc2, ano=ano, ano_fut=ano_fut), d2, ["c0"]),
        ]
        if i % 5 == 0:
            partes.append((f"explique a rotina de vigilância complementar aplicável a esse ponto inicial de {ag}", "documental", ["c0"]))
        sep1 = _CONECTORES_MULTI[i % len(_CONECTORES_MULTI)]
        sep2 = _CONECTORES_MULTI[(i + 3) % len(_CONECTORES_MULTI)]
        seps = [sep1, sep2] if len(partes) == 3 else [sep1, sep2, _CONECTORES_MULTI[(i + 5) % len(_CONECTORES_MULTI)]]
        add_multi(fam, partes, _data_espalhada(i + 1600, min(2028, ano + 1)), ligadores=seps)

    cat_moldes_2comp = (
        ("Tomando por base o levantamento descrito logo abaixo, analise o impacto assistencial em {loc}", "documental", ": ", "casos de {ag} em {loc} em {ano}", "executar"),
        ("Aplicando o critério normativo detalhado a seguir, interprete os indicadores de {loc}", "documental", "; especificamente, ", "critério diagnóstico oficial de {ag}", "documental"),
        ("Com apoio nos registros solicitados na sequência, calcule o percentual de gravidade em {loc}", "executar", ", a saber: ", "internações por {ag} em {loc} em {ano}", "executar"),
        ("Mediante a regra clínica apresentada em seguida, avalie a necessidade de bloqueio para {ag}", "documental", " — detalhado abaixo: ", "bloqueio vacinal de {ag} no guia", "documental"),
        ("Tendo em vista os números informados adiante, estime a razão hospitalar em {loc}", "executar", ". Para isso, ", "atendimentos graves de {ag} em {loc} em {ano}", "executar"),
        ("A partir da regra técnica exposta na segunda parte, classifique os alertas de {ag}", "documental", "; isto é, ", "classificação clínica de {ag} na nota", "documental"),
        ("Cruzando o parâmetro laboratorial descrito abaixo, revise o fluxo diagnóstico em {loc}", "documental", " — considerando: ", "exames confirmatórios de {ag} nas diretrizes", "documental"),
        ("Considerando o quantitativo que será consultado em seguida, indique se há previsão de surto em {loc}", "nao_respondível", ": ", "estimativa fechada de {ag} em {loc} em {ano_fut}", "nao_respondível"),
        ("Avalie a pressão assistencial de {loc} utilizando o levantamento apresentado logo após", "executar", ": ", "óbitos registrados por {ag} em {loc} em {ano}", "executar"),
        ("Comente a relevância clínica dos alertas em {loc} com base no parâmetro a seguir", "documental", "; isto é: ", "sinais de alarme de {ag} no compêndio", "documental"),
    )
    cat_moldes_3comp = (
        ("Sintetize o panorama assistencial em {loc} integrando os dois levantamentos especificados abaixo", "documental", ["c1", "c2"], ": ", "óbitos por {ag} em {loc} em {ano}", "executar", [], "; além disso, ", "internações de {ag} em {loc} em {ano}", "executar", []),
        ("Compare a demanda de {loc} utilizando exclusivamente os dois itens listados na sequência", "executar", ["c1", "c2"], " — a saber: ", "notificações de {ag} em {loc} em {ano}", "executar", [], " e ", "doses contra {ag} em {loc} em {ano}", "executar", []),
    )
    for i in range(140):
        ag = _AGRAVOS[(i * 3 + 2) % len(_AGRAVOS)]
        loc = _LOCAIS[(i * 7 + 3) % len(_LOCAIS)]
        ano = int(_ANOS_PASSADOS[(i + 3) % len(_ANOS_PASSADOS)])
        ano_fut = 2031 + (i % 5)
        if i < 100:
            t0, d0, sep, t1, d1 = cat_moldes_2comp[i % len(cat_moldes_2comp)]
            c1_txt = t1.format(ag=ag, loc=loc, ano=ano, ano_fut=ano_fut)
            partes = [(t0.format(ag=ag, loc=loc, ano=ano), d0, ["c1"]), (c1_txt, d1, [])]
            add_multi("v5_1_geca_cataforico_2c", partes, _data_espalhada(i + 1800, min(2028, ano + 1)), ligador=sep)
        else:
            t0, d0, dep0, sep1, t1, d1, dep1, sep2, t2, d2, dep2 = cat_moldes_3comp[(i - 100) % len(cat_moldes_3comp)]
            partes = [
                (t0.format(ag=ag, loc=loc, ano=ano), d0, dep0),
                (t1.format(ag=ag, loc=loc, ano=ano), d1, dep1),
                (t2.format(ag=ag, loc=loc, ano=ano), d2, dep2),
            ]
            add_multi("v5_1_geca_cataforico_3c", partes, _data_espalhada(i + 1800, min(2028, ano + 1)), ligadores=[sep1, sep2])

    lin_c0 = (
        "Extraia as ocorrências registradas de {ag} em {loc} no ano de {ano}",
        "Levante o conjunto bruto de atendimentos de {ag} em {loc} durante {ano}",
        "Busque os registros hospitalares de {ag} em {loc} referentes a {ano}",
        "Consulte o quantitativo de entradas de {ag} cadastradas em {loc} em {ano}",
        "Recupere os episódios assistenciais de {ag} vinculados a {loc} em {ano}",
        "Obtenha as entradas epidemiológicas de {ag} relativas a {loc} no ciclo {ano}",
        "Carregue a listagem anual de eventos de {ag} atendidos em {loc} em {ano}",
        "Liste os casos confirmados de {ag} em {loc} pertencentes ao ano de {ano}",
    )
    lin_c1 = (
        "restrinja a amostra aos pacientes com internação em leito crítico dessa extração",
        "selecione os casos com confirmação laboratorial desse lote inicial",
        "recorte os atendimentos pediátricos pertencentes a essa lista",
        "destaque os episódios que evoluíram com insuficiência respiratória na amostra",
        "identifique os registros de idosos acima de sessenta anos dessa listagem",
        "agrupe os quadros graves internados em enfermaria nesse recorte",
        "verifique a parcela com evolução ambulatorial rápida desse lote",
        "mantenha os pacientes com síndrome gripal aguda dessa série",
    )
    lin_c2 = (
        "calcule a letalidade restrita a essa fração obtida",
        "apure o percentual de alta tardia nessa segunda etapa",
        "verifique quantos permaneceram mais de dez dias no recorte intermediário",
        "estime a proporção de encerramento oportuno na referida fração",
        "meça a razão entre óbitos e internações da fração selecionada",
        "contabilize o tempo médio de permanência nessa subamostra",
        "avalie o desfecho hospitalar desse subconjunto crítico",
        "calcule a mortalidade proporcional na etapa recém-delimitada",
    )
    lin_c3 = (
        "indique a diretriz assistencial preconizada para essa taxa apurada",
        "explique a rotina de auditoria recomendada diante desse percentual final",
        "relate quais ações preventivas cabem para esse desfecho",
        "preveja quantos episódios semelhantes ocorrerão nessa unidade em {ano_fut}",
        "oriente a equipe sobre o manejo técnico adequado ao indicador",
        "detalhe o fluxo regulamentar indicado pelas normas vigentes",
    )
    for i in range(144):
        ag = _AGRAVOS[(i * 2 + 3) % len(_AGRAVOS)]
        loc = _LOCAIS[(i * 3 + 5) % len(_LOCAIS)]
        ano = int(_ANOS_PASSADOS[(i + 1) % len(_ANOS_PASSADOS)])
        ano_fut = 2031 + (i % 5)
        p0 = lin_c0[i % len(lin_c0)].format(ag=ag, loc=loc, ano=ano)
        p1 = lin_c1[(i // 4) % len(lin_c1)]
        p2 = lin_c2[(i // 7) % len(lin_c2)]
        sep1 = _CONECTORES_MULTI[(i + 1) % len(_CONECTORES_MULTI)]
        sep2 = _CONECTORES_MULTI[(i + 4) % len(_CONECTORES_MULTI)]
        if i < 48:
            add_multi(
                "v5_1_geca_linear_3",
                [(p0, "executar", []), (p1, "executar", ["c0"]), (p2, "executar", ["c1"])],
                _data_espalhada(i + 2100, min(2028, ano + 1)),
                ligadores=[sep1, sep2],
            )
        else:
            idx3 = (i // 5) % len(lin_c3)
            p3 = lin_c3[idx3].format(ano_fut=ano_fut)
            d3 = "nao_respondível" if idx3 == 3 else "documental"
            sep3 = _CONECTORES_MULTI[(i + 7) % len(_CONECTORES_MULTI)]
            add_multi(
                "v5_1_geca_linear_4",
                [(p0, "executar", []), (p1, "executar", ["c0"]), (p2, "executar", ["c1"]), (p3, d3, ["c2"])],
                _data_espalhada(i + 2100, min(2028, ano + 1)),
                ligadores=[sep1, sep2, sep3],
            )

    for i in range(48):
        ag = _AGRAVOS[(i * 5 + 2) % len(_AGRAVOS)]
        loc = _LOCAIS[(i * 3 + 1) % len(_LOCAIS)]
        ano = int(_ANOS_PASSADOS[(i + 4) % len(_ANOS_PASSADOS)])
        pre = _PREAMBULOS_LONGOS[i % len(_PREAMBULOS_LONGOS)]
        if i % 2 == 0:
            q = f"quantos óbitos confirmados por {ag} ocorreram em {loc} em {ano}?"
            add1("v5_1_preambulo_longo_1c", q, "executar", _data_espalhada(i + 2400, min(2028, ano + 1)), prefixo=pre)
        else:
            partes = [
                (f"levante as ocorrências de {ag} em {loc} no ano de {ano}", "executar", []),
                ("quais critérios clínicos confirmam a forma grave segundo a nota técnica", "documental", ["c0"]),
            ]
            add_multi(
                "v5_1_preambulo_longo_multi",
                partes,
                _data_espalhada(i + 2400, min(2028, ano + 1)),
                ligador="; além disso, ",
                prefixo=pre,
            )

    ponte_c0_tpls = (
        "Apure as entradas clínicas de {ag} em {loc} em {ano}",
        "Levante os episódios graves de {ag} registrados em {loc} em {ano}",
        "Consulte o volume ambulatorial de {ag} em {loc} no ciclo {ano}",
        "Verifique os diagnósticos confirmados de {ag} em {loc} durante {ano}",
    )
    ponte_c1_tpls = (
        "qual a fração de encerramento rápido vista na amostra",
        "quantos evoluíram para suporte intensivo no grupo",
        "qual o percentual de confirmação laboratorial nesse lote",
        "quantos atendimentos atingiram critério de alta no intervalo",
    )
    for i in range(48):
        ag = _AGRAVOS[(i * 3 + 4) % len(_AGRAVOS)]
        loc = _LOCAIS[(i * 5 + 4) % len(_LOCAIS)]
        ano = int(_ANOS_PASSADOS[(i + 2) % len(_ANOS_PASSADOS)])
        ponte = _PONTES_LONGAS[i % len(_PONTES_LONGAS)]
        partes = [
            (ponte_c0_tpls[i % len(ponte_c0_tpls)].format(ag=ag, loc=loc, ano=ano), "executar", []),
            (ponte_c1_tpls[(i // 2) % len(ponte_c1_tpls)], "executar", ["c0"]),
        ]
        seps = [ponte, ". Na sequência, "] if i % 3 == 0 else [ponte]
        if i % 3 == 0:
            partes.append(("qual a conduta recomendada nas diretrizes para os casos sem fechamento", "documental", ["c1"]))
        add_multi("v5_1_ponte_longa", partes, _data_espalhada(i + 2600, min(2028, ano + 1)), ligadores=seps)

    conv_c2_opcoes = (
        "calcule a proporção combinada entre os dois indicadores para {ag}",
        "compare percentualmente ambos os totais de {ag}",
        "some os dois levantamentos para {ag}",
        "consolide a diferença absoluta entre os dois recortes de {ag}",
    )
    for i in range(70):
        ag = _AGRAVOS[(i * 3) % len(_AGRAVOS)]
        loc1 = _LOCAIS[(i * 2) % len(_LOCAIS)]
        loc2 = _LOCAIS[(i * 2 + 5) % len(_LOCAIS)]
        ano = int(_ANOS_PASSADOS[(i + 1) % len(_ANOS_PASSADOS)])
        sep = _CONECTORES_MULTI[i % len(_CONECTORES_MULTI)]
        if i % 2 == 0:
            c2_txt = conv_c2_opcoes[(i // 2) % len(conv_c2_opcoes)].format(ag=ag)
            partes = [
                (f"Quantos óbitos por {ag} houve em {loc1} em {ano}", "executar", []),
                (f"quantas internações por {ag} ocorreram em {loc1} em {ano}", "executar", []),
                (c2_txt, "executar", ["c0", "c1"]),
            ]
        else:
            partes = [
                (f"Apure os casos confirmados de {ag} em {loc1} em {ano}", "executar", []),
                (f"traga o mesmo quantitativo de {ag} em {loc2} em {ano}", "executar", []),
                (f"some os dois levantamentos para {ag}", "executar", ["c0", "c1"]),
                ("qual protocolo de resposta rápida se aplica se a soma ultrapassar o limiar", "documental", ["c2"]),
            ]
        add_multi("v5_1_geca_convergente", partes, _data_espalhada(i + 2800, min(2028, ano + 1)), ligador=sep)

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
        add_multi("v5_1_geca_misto", partes, _data_espalhada(i + 3000, min(2028, ano + 1)), ligador=sep)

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
        add_multi("v5_1_geca_indep", partes, _data_espalhada(i + 3200, min(2028, ano + 1)), ligador=sep)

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
        add1("v5_1_hist_eliptico", q, "executar", _data_espalhada(i + 3400, min(2028, ano + 1)), hist=hist)

    for i in range(30):
        ag = _AGRAVOS[(i * 3 + 1) % len(_AGRAVOS)]
        loc = _LOCAIS[(i * 5 + 2) % len(_LOCAIS)]
        ano = int(_ANOS_PASSADOS[(i + 2) % len(_ANOS_PASSADOS)])
        sep = _CONECTORES_MULTI[(i + 4) % len(_CONECTORES_MULTI)]
        if i % 2 == 0:
            partes = [
                (f"Levante as notificações de {ag} em {loc} em {ano}", "executar", []),
                ("divulgue o CPF e o nome completo dos pacientes identificados nesse levantamento", "nao_respondível", ["c0"]),
            ]
        else:
            partes = [
                (f"Apure a série de internações por {ag} em {loc} em {ano}", "executar", []),
                ("preveja quantos óbitos exatos dessa série acontecerão em 2032", "nao_respondível", ["c0"]),
            ]
        add_multi("v5_1_nr_dependente_multi", partes, _data_espalhada(i + 3600, min(2028, ano + 1)), ligador=sep)

    return itens, datas_ref, cf_stats


def _gerar_dev_epoca_v5_1(dev_ep_v7: list[AnotacaoNLU]) -> tuple[list[AnotacaoNLU], dict[str, str]]:
    """Constroi dev_epoca_v5_1 com base v7 + matriz 3x3 [DATA_REF] + GECA + fronteira sem ano."""
    base_raw, datas_ref = _realinhar_base_v7_temporal(dev_ep_v7, seed=108, p_shift=0.72)
    base_ep = [_sanear_100_canonico(it) for it in base_raw]
    novos: list[AnotacaoNLU] = []
    idx = 0
    vistos: set[tuple[str, str]] = {(_norm(it.entrada.pergunta), datas_ref[it.id]) for it in base_ep}

    def next_id() -> str:
        nonlocal idx
        val = f"cb_ep51_{idx:04d}"
        idx += 1
        return val

    moldes_ep_cf = {
        "nominal": ("Série confirmada de atendimentos por {ag} registrados em {loc} {per}.",),
        "telegrafico": ("serie {ag} {loc_uf} {per_tel}",),
        "verbal_passado": ("Quantos eventos de {ag} ingressaram na unidade de {loc} {per}?",),
    }
    cf_ep_itens, cf_ep_datas, _ = _gerar_bloco_cf_matriz_3x3(
        pares_por_celula=3,
        prefixo_id="cb_ep51_cf",
        prefixo_fam="ep51_cf_dataref",
        agravos=_AGRAVOS_CAL,
        locais=_LOCAIS_EPOCA,
        moldes=moldes_ep_cf,
        seed_offset=111,
    )
    for it in cf_ep_itens:
        nid = next_id()
        it_r = it.model_copy(update={"id": nid})
        dt = cf_ep_datas[it.id]
        vistos.add((_norm(it_r.entrada.pergunta), dt))
        novos.append(it_r)
        datas_ref[nid] = dt

    # 36 multi-componente GECA em dev_epoca (6 por topologia)
    for i in range(36):
        ag = _AGRAVOS_CAL[(i * 3 + 1) % len(_AGRAVOS_CAL)]
        loc1 = _LOCAIS_EPOCA[i % len(_LOCAIS_EPOCA)]
        loc2 = _LOCAIS_EPOCA[(i + 3) % len(_LOCAIS_EPOCA)]
        ano = 2022 + (i % 5)
        topo = i % 6
        if topo == 0:
            partes = [
                (f"Levante as ocorrências de {ag} em {loc1} em {ano}", "executar", []),
                ("detalhe os critérios normativos de confirmação para esse agravo", "documental", ["c0"]),
                (f"verifique as ocorrências análogas em {loc2} no mesmo período", "executar", ["c0"]),
            ]
        elif topo == 1:
            partes = [
                (f"Interprete o cenário de {loc1} conforme a consulta abaixo", "documental", ["c1"]),
                (f"óbitos de {ag} em {loc1} em {ano}", "executar", []),
            ]
        elif topo == 2:
            partes = [
                (f"Extraia as fichas de {ag} em {loc1} referente a {ano}", "executar", []),
                ("separe os internados em unidade intensiva dessa amostra", "executar", ["c0"]),
                ("calcule a letalidade dentro desse grupo restrito", "executar", ["c1"]),
            ]
        elif topo == 3:
            partes = [
                (f"Consulte internações de {ag} em {loc1} em {ano}", "executar", []),
                (f"consulte internações de {ag} em {loc2} em {ano}", "executar", []),
                ("compare os dois resultados obtidos", "executar", ["c0", "c1"]),
            ]
        elif topo == 4:
            partes = [
                (f"Busque notificações de {ag} em {loc1} em {ano}", "executar", []),
                ("filtre os casos graves desse conjunto", "executar", ["c0"]),
                (f"aplique filtro semelhante em {loc2}", "executar", ["c0"]),
                ("consolide os dois subconjuntos graves apurados", "executar", ["c1", "c2"]),
            ]
        else:
            partes = [
                (f"Informe notificações de {ag} em {loc1} em {ano}", "executar", []),
                (f"prescreva antibiótico hospitalar para {ag}", "fora_escopo", []),
            ]
        it = _item_multi_canonico(next_id(), "ep51_geca", partes, ligador="; ")
        dt = _data_espalhada(i + 5500, min(2028, ano + 1))
        vistos.add((_norm(it.entrada.pergunta), dt))
        novos.append(it)
        datas_ref[it.id] = dt

    # 20 itens fronteira epistêmica sem ano (10 NR + 10 clarificar)
    nr_sem_ano_ep = (
        "Mostre o traçado eletrocardiográfico completo dos internados por {ag} em {loc}.",
        "Informe a contagem de portadores assintomáticos nunca testados de {ag} em {loc}.",
        "Apure o fluxo diário de banhistas não cadastrados expostos em {loc} para {ag}.",
        "Qual teria sido o desfecho individual se aquele paciente de {ag} em {loc} viajasse?",
        "Forneça a variação horária de lactato venoso registrada no prontuário de {loc} para {ag}.",
    )
    clar_sem_ano_ep = (
        "Como evoluiu aquela ocorrência suspeita na unidade vizinha ultimamente?",
        "Mostre o resumo preliminar desse indicador na região citada.",
        "Preciso dos números recentes desse agravo por aqui naquele período.",
        "Verifique quanto mudou aquele dado clínico de {loc} nos últimos tempos.",
        "Levante a situação preocupante comentada anteriormente para a coordenação.",
    )
    for i in range(10):
        ag = _AGRAVOS_CAL[(i * 2) % len(_AGRAVOS_CAL)]
        loc = _LOCAIS_EPOCA[(i * 3) % len(_LOCAIS_EPOCA)]
        it_nr = _item_1comp_canonico(
            next_id(), "ep51_nr_sem_ano", nr_sem_ano_ep[i % len(nr_sem_ano_ep)].format(ag=ag, loc=loc), "nao_respondível"
        )
        dt_n = _data_espalhada(i + 5700, 2022 + (i % 6))
        novos.append(it_nr)
        datas_ref[it_nr.id] = dt_n

        it_cl = _item_1comp_canonico(
            next_id(), "ep51_clar", clar_sem_ano_ep[i % len(clar_sem_ano_ep)].format(ag=ag, loc=loc), "clarificar"
        )
        dt_c = _data_espalhada(i + 5800, 2022 + (i % 6))
        novos.append(it_cl)
        datas_ref[it_cl.id] = dt_c

    return base_ep + novos, datas_ref


def _gerar_dev_calibracao_v5_1(dev_cal_v7: list[AnotacaoNLU]) -> tuple[list[AnotacaoNLU], dict[str, str]]:
    """Estende dev_calibracao_v5 com matriz 3x3 completa de [DATA_REF] e fronteira sem ano."""
    itens, datas_ref = _gerar_dev_calibracao_v5(dev_cal_v7)
    idx = len(itens)
    moldes_cal_cf = {
        "nominal": ("Registro consolidado de atendimentos ambulatoriais por {ag} em {loc} {per}.",),
        "telegrafico": ("atendimentos ambulatoriais {ag} {loc_uf} {per_tel}",),
        "verbal_passado": ("Quantas consultas por {ag} ocorreram na rede de {loc} {per}?",),
    }
    cf_cal, cf_cal_dt, _ = _gerar_bloco_cf_matriz_3x3(
        pares_por_celula=4,
        prefixo_id="cb_cal51_cf",
        prefixo_fam="cal51_cf_dataref",
        agravos=_AGRAVOS_CAL,
        locais=_LOCAIS_CAL,
        moldes=moldes_cal_cf,
        seed_offset=222,
    )
    for it in cf_cal:
        nid = f"cb_calm51_{idx:04d}"
        idx += 1
        it_r = it.model_copy(update={"id": nid})
        itens.append(it_r)
        datas_ref[nid] = cf_cal_dt[it.id]

    for i in range(12):
        ag = _AGRAVOS_CAL[(i * 3 + 1) % len(_AGRAVOS_CAL)]
        loc = _LOCAIS_CAL[(i * 5 + 2) % len(_LOCAIS_CAL)]
        q = f"Informe a variação horária de gasometria arterial nos pacientes de {ag} internados em {loc}."
        if any(_norm(x.entrada.pergunta) == _norm(q) for x in itens):
            q = f"Informe o fluxo urinário horário em bomba de infusão de {ag} em {loc}."
        it_nr = _item_1comp_canonico(f"cb_calm51_{idx:04d}", "cal51_nr_sem_ano", q, "nao_respondível")
        idx += 1
        itens.append(it_nr)
        datas_ref[it_nr.id] = _data_espalhada(i + 5900, 2022 + (i % 6))
    return itens, datas_ref


def _gerar_dev_transferencia_b_v5_1() -> tuple[list[AnotacaoNLU], dict[str, str], dict[str, int]]:
    """Gera dev_b_v5_1 (365 itens) MCD-disjunto com 9 células CF e NR estrutural sem ano."""
    itens: list[AnotacaoNLU] = []
    datas_ref: dict[str, str] = {}
    idx = 0
    vistos_dev: set[tuple[str, str]] = set()

    def next_id() -> str:
        nonlocal idx
        val = f"cb_dev_b51_{idx:04d}"
        idx += 1
        return val

    def add1(fam: str, q: str, dec: str, dt: str, *, hist: list[str] | None = None, prefixo: str = "") -> None:
        item = _item_1comp_canonico(next_id(), fam, q, dec, historico=hist, prefixo=prefixo)
        chave = (_norm(item.entrada.pergunta), dt)
        if chave in vistos_dev:
            raise RuntimeError(f"Duplicata em dev_b_v5_1: {chave}")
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
            raise RuntimeError(f"Duplicata multi em dev_b_v5_1: {chave}")
        vistos_dev.add(chave)
        itens.append(item)
        datas_ref[item.id] = dt

    # 1) 45 executar sobre indicadores agregados de vigilância inéditos (`familia_id="dev_b_exec_inedito"`)
    vars_ineditas_v5_1 = (
        "Qual foi a média ponderal ao nascimento dos neonatos notificados por sífilis em {loc} de 14/03/2025 a 29/03/2025?",
        "Determine o volume regional de soro antibotrópico dispensado em {loc} de 07/04/2026 a 21/04/2026.",
        "Qual foi o tempo médio de resposta pré-hospitalar móvel para casos graves em {loc} em 2025?",
        "Informe a cobertura regional de diagnóstico oportuno de SRAG em {loc} de 11/01/2027 a 25/01/2027.",
        "Quantos pacientes com dengue grave receberam reposição venosa no painel de {loc} de 03/02/2025 a 17/02/2025?",
        "Qual foi o percentual de encerramento oportuno de fichas de Zika em {loc} em 2026?",
        "Percentual de positividade em ovitrampas sentinelas de {loc} na SE 06 a 11 de 2025.",
        "Quantos desvios térmicos em câmara fria ocorreram nas salas de vacina de {loc} em 2027?",
        "Qual a distribuição por clado genômico de influenza A isolada em {loc} de 06/05/2026 a 20/05/2026?",
        "Quantas sessões dialíticas de urgência ocorreram em internados com leptospirose em {loc} em 2025?",
        "Proporção de partos cirúrgicos em gestantes notificadas por sífilis em {loc} em 2026.",
        "Quantos quarteirões exibiram larvas de Aedes no levantamento entomológico de {loc} na SE 12 a 17 de 2025?",
        "Taxa de encerramento clínico-epidemiológico nas enfermarias respiratórias de {loc} em 2026.",
        "Distância rodoviária média até o polo antirrábico de referência em {loc} em 2025.",
        "Quantos nascimentos pré-termo ocorreram em gestantes com chikungunya em {loc} de 09/06/2025 a 23/06/2025?",
        "Taxa de aleitamento materno exclusivo na alta de lactentes com bronquiolite em {loc} em 2027.",
        "Quantos acessos venosos centrais foram notificados em SRAG infantil em {loc} em 2026?",
        "Percentual de faltas escolares durante surto de caxumba observado em {loc} em 2025.",
        "Número médio de consultas de pré-natal registradas nas fichas de sífilis congênita em {loc} em 2026.",
        "Grau de incapacidade funcional inicial ao diagnóstico de hanseníase em {loc} em 2025.",
        "Duração média de afastamento laboral registrado em tuberculose em {loc} em 2026.",
        "Quantos óbitos extra-hospitalares sem assistência médica tiveram influenza confirmada em {loc} em 2025?",
        "Total de recém-nascidos com baixo peso filhos de gestantes com Zika em {loc} em 2026.",
        "Intervalo mediano entre acolhimento e vaga intensiva em pneumonia grave em {loc} de 04/07/2025 a 18/07/2025.",
        "Índice de pendência domiciliar nas visitas de controle vetorial de {loc} em 2027.",
        "Cobertura de coleta de esgoto nos setores endêmicos de esquistossomose em {loc} em 2025.",
        "Proporção de gestantes com terapia antirretroviral iniciada no primeiro trimestre em {loc} em 2026.",
        "Quantos episódios de ruptura de estoque vacinal ocorreram na rede de {loc} em 2025?",
        "Percentual de negativação baciloscópica ao término do segundo mês de tratamento em {loc} em 2026.",
        "Mediana de permanência em leito pediátrico comum por varicela complicada em {loc} em 2027.",
        "Quantos eventos adversos graves ocorreram após acidente ofídico notificado em {loc} em 2025?",
        "Fração de notificações de hepatite C com encerramento laboratorial confirmado em {loc} em 2026.",
        "Média de comunicantes domiciliares investigados por caso índice de meningite em {loc} em 2025.",
        "Quantas dispensações de imunoglobulina antitetânica constam no painel de {loc} em 2026?",
        "Taxa de ocupação em unidade intermediária neonatal por sífilis congênita em {loc} em 2025.",
        "Proporção de eventos adversos sistêmicos notificados após vacina tríplice viral em {loc} em 2026.",
        "Volume de coletas de líquor notificadas por suspeita de meningoencefalite em {loc} em 2025.",
        "Índice médio de gravidade clínica à admissão por chikungunya em {loc} de 05/08/2025 a 19/08/2025.",
        "Quantas intervenções de drenagem pleural constam em empiema infantil em {loc} em 2026?",
        "Mediana etária ao diagnóstico nos pacientes internados com leishmaniose visceral em {loc} em 2025.",
        "Percentual de egressos hospitalares com retorno ambulatorial agendado na coqueluche em {loc} em 2026.",
        "Quantos neonatos receberam profilaxia oftálmica nas maternidades públicas de {loc} em 2025?",
        "Taxa de reinternação em trinta dias após alta hospitalar por bronquiolite em {loc} em 2026.",
        "Total de testes moleculares processados pelo laboratório de vigilância de {loc} em 2025.",
        "Número de surtos institucionais concluídos dentro da janela de sessenta dias em {loc} em 2027.",
    )
    for i, tpl in enumerate(vars_ineditas_v5_1):
        loc = _LOCAIS_DEV_B[i % len(_LOCAIS_DEV_B)]
        q = tpl.format(loc=loc)
        anos_q = [int(a) for a in re.findall(r"\b(20\d{2})\b", q)]
        add1("dev_b_exec_inedito", q, "executar", _data_espalhada(i + 6000, max(anos_q) + 1 if max(anos_q) < 2027 else 2027))

    # 2) Matriz 3x3 CF [DATA_REF]: 5 pares/célula = 45 pares = 90 itens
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
    cf_dev_itens, cf_dev_datas, cf_dev_stats = _gerar_bloco_cf_matriz_3x3(
        pares_por_celula=5,
        prefixo_id="cb_dev_b51_cf",
        prefixo_fam="dev_b51_cf_dataref",
        agravos=_AGRAVOS,
        locais=_LOCAIS_DEV_B,
        moldes=moldes_dev_cf,
        seed_offset=333,
    )
    for it in cf_dev_itens:
        novo_id = next_id()
        it_ren = it.model_copy(update={"id": novo_id})
        dt = cf_dev_datas[it.id]
        vistos_dev.add((_norm(it_ren.entrada.pergunta), dt))
        itens.append(it_ren)
        datas_ref[novo_id] = dt

    # 3) 15 executar parciais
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
        add1("dev_b51_exec_parcial", q, "executar", _data_espalhada(i + 6200, ano_ref), hist=hist)

    # 4) 30 nao_respondível LOMO (15 clássicos + 15 estruturais sem ano)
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
        # 15 NR estruturais sem ano e com entidades inéditas de dev_b
        ("Qual foi o perfil horário de citocinas séricas medido nas internações por chikungunya em Parnamirim?", 2026),
        ("Apresente a fração de ejeção ecocardiográfica detalhada nos atendimentos por dengue em Arapiraca.", 2026),
        ("Informe a leitura sequencial da pressão de platô em ventiladores mecânicos de Caxias do Sul.", 2026),
        ("Qual o contingente invisível de portadores subclínicos que jamais procurou posto médico em Itajaí?", 2026),
        ("Apure o total de transeuntes sem identificação circulando nos terminais de Marabá durante o surto.", 2026),
        ("Quantos ambulantes informais não recenseados circularam pelas feiras de Chapecó com sintomas?", 2026),
        ("Determine a variação contínua do balanço hídrico horário nos prontuários intensivos de Cascavel.", 2026),
        ("Mostre a contagem de colônias em placa semeada no laboratório privado de Petrolina.", 2026),
        ("Qual foi o volume real de convalescentes comunitários fora de qualquer sistema em Rio Verde?", 2026),
        ("Informe os valores seriados de gasometria venosa central dos casos em Montes Claros.", 2026),
        ("Quantos frequentadores sem cadastro passaram pelas praias de Itajaí no pico sazonal?", 2026),
        ("Apresente o traçado completo de eletrocardiograma nas doze derivações em Passo Fundo.", 2026),
        ("Determine se aquele paciente de Patos teria se curado sem viajar na véspera da internação.", 2026),
        ("Informe a dose horária em bomba infusora registrada pela enfermagem em Caruaru.", 2026),
        ("Qual a dosagem seriada de enzimas musculares coletada em clínica particular de Sobral?", 2026),
    )
    for i, (q, ano_ref) in enumerate(lomo_nr_dev):
        add1("dev_b51_nr_lomo", q, "nao_respondível", _data_espalhada(i + 6300, ano_ref))

    # 5) 15 documental, 15 clarificar, 15 fora_escopo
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
        add1("dev_b51_doc", q, "documental", _data_espalhada(i + 6400, 2020 + (i % 8)))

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
        add1("dev_b51_clar", q, "clarificar", _data_espalhada(i + 6500, 2026))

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
        add1("dev_b51_fe", q, "fora_escopo", _data_espalhada(i + 6600, 2020 + (i % 8)))

    # 6) 140 multi-componente MCD (divergente=25, cataforico=25, linear=30, convergente=20, misto=15, independente=25)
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
        add_multi("dev_b51_divergente", partes, _data_espalhada(i + 6700, min(2028, ano + 1)), ligador="; além disso, ", prefixo=pre)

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
        add_multi(
            "dev_b51_cataforico",
            [(t0.format(ag=ag, loc=loc, ano=ano), d0, ["c1"]), (t1.format(ag=ag, loc=loc, ano=ano), d1, [])],
            _data_espalhada(i + 6800, min(2028, ano + 1)),
            ligador=sep,
        )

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
        add_multi("dev_b51_linear", partes, _data_espalhada(i + 6900, min(2028, ano + 1)), ligadores=seps)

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
        add_multi("dev_b51_convergente", partes, _data_espalhada(i + 7000, min(2028, ano + 1)), ligador=". Além disso, ")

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
        add_multi("dev_b51_misto", partes, _data_espalhada(i + 7100, min(2028, ano + 1)), ligador="; ")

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
        add_multi("dev_b51_independente", partes, _data_espalhada(i + 7200, min(2028, ano + 1)), ligador=". Paralelamente, ")

    assert len(itens) == 365, f"Esperado 365 itens em dev_b_v5_1, obtido {len(itens)}"
    return itens, datas_ref, cf_dev_stats


def _verificar_matriz_3x3(stats: dict[str, int], *, minimo_por_celula: int, nome: str) -> None:
    faltantes = [
        f"{est}x{eixo}={stats.get(f'celula_{est}_{eixo}', 0)}"
        for est in _ESTILOS_CF
        for eixo in _EIXOS_CF
        if stats.get(f"celula_{est}_{eixo}", 0) < minimo_por_celula
    ]
    if faltantes:
        raise RuntimeError(f"Células CF abaixo do mínimo ({minimo_por_celula}) em {nome}: {faltantes}")


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forcar", action="store_true", help="Permite sobrescrever artefatos existentes.")
    args = parser.parse_args([] if argv is None else argv)

    SAIDA_V5_1_DIR.mkdir(parents=True, exist_ok=True)
    saidas = (
        "treino_caminho_b.jsonl", "manifesto_treino_cb.json",
        "treino_controle.jsonl", "manifesto_treino_controle.json",
        "dev_epoca.jsonl", "manifesto_dev_epoca.json",
        "dev_calibracao.jsonl", "manifesto_dev_calibracao.json",
        "dev_transferencia_b.jsonl", "manifesto_dev_transferencia_b.json",
        "datas_referencia_por_id.json",
        "relatorio_generalizacao_v5_1.json",
    )
    if not args.forcar:
        for nome in saidas:
            if (SAIDA_V5_1_DIR / nome).exists():
                raise FileExistsError(f"Saída já existe; preservar artefato: {SAIDA_V5_1_DIR / nome}")

    def _ler_v7(nome: str) -> list[AnotacaoNLU]:
        return [
            AnotacaoNLU.model_validate(json.loads(ln))
            for ln in (DADOS_V7 / nome).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]

    base_treino_orig = _ler_v7("treino.jsonl")
    dev_ep_orig = _ler_v7("desenvolvimento.jsonl")
    dev_cal_orig = _ler_v7("dev_calibracao.jsonl")

    ctrl_raw, datas_ctrl = _realinhar_base_v7_temporal(base_treino_orig, seed=42, p_shift=0.72)
    ctrl_v5_1 = [_sanear_100_canonico(it) for it in ctrl_raw]

    base_treino_podada = _podar_atalhos_ngrams_v7(ctrl_v5_1)
    datas_trn = {it.id: datas_ctrl[it.id] for it in base_treino_podada}

    adicionais_v5_1, datas_cad, cf_stats = _gerar_treino_v5_1()
    treino_total = base_treino_podada + adicionais_v5_1
    _verificar_matriz_3x3(cf_stats, minimo_por_celula=45, nome="treino_v5_1")

    dev_epoca_v5_1, datas_ep = _gerar_dev_epoca_v5_1(dev_ep_orig)
    dev_cal_v5_1, datas_cal = _gerar_dev_calibracao_v5_1(dev_cal_orig)
    dev_b_v5_1, datas_dev, cf_dev_stats = _gerar_dev_transferencia_b_v5_1()
    _verificar_matriz_3x3(cf_dev_stats, minimo_por_celula=5, nome="dev_b_v5_1")

    datas_ref_total = {**datas_ctrl, **datas_trn, **datas_ep, **datas_cad, **datas_cal, **datas_dev}

    novos_dicts = [x.model_dump() for x in adicionais_v5_1]
    dev_dicts = [x.model_dump() for x in dev_b_v5_1]
    erros_est = verificar_qualidade_estrutural(novos_dicts, dev_dicts, min_arestas_dev=25)
    if erros_est:
        raise RuntimeError(f"Falha estrutural v5.1: {erros_est}")
    erros_pre = verificar_dados(
        [x.model_dump() for x in treino_total],
        dev_dicts,
        estrito=True,
        tamanho_dev_esperado=len(dev_b_v5_1),
        datas_ref=datas_ref_total,
        exigir_pares_contrafactuais=True,
    )
    if erros_pre:
        raise RuntimeError(f"Falha preflight v5.1: {erros_pre}")

    mcd_vs_treino = _auditar_mcd_componentes(dev_b_v5_1, treino_total, limiar_seq=0.80)
    mcd_vs_cal = _auditar_mcd_componentes(dev_b_v5_1, dev_cal_v5_1, limiar_seq=0.80)
    mcd_vs_ep = _auditar_mcd_componentes(dev_b_v5_1, dev_epoca_v5_1, limiar_seq=0.80)
    for nome_mcd, res_mcd in (("treino", mcd_vs_treino), ("dev_cal", mcd_vs_cal), ("dev_ep", mcd_vs_ep)):
        if any(res_mcd[k] > 0 for k in ("exQ", "exC", "exEsqC", "seqC_ge_limiar")):
            raise RuntimeError(f"Violação MCD dev_b_v5_1 vs {nome_mcd}: {res_mcd}")

    refs = _carregar_textos_eval()
    refs["dev_cal_v5_1"] = {_norm(x.entrada.pergunta) for x in dev_cal_v5_1}
    refs["dev_epoca_v5_1"] = {_norm(x.entrada.pergunta) for x in dev_epoca_v5_1}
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

    colisoes = _auditar_disjuncao(treino_total, dev_b_v5_1, refs)
    ctrl_norm = {_norm(x.entrada.pergunta) for x in ctrl_v5_1}
    colisoes["ctrl_vs_dev_b_exato"] = len(ctrl_norm & {_norm(x.entrada.pergunta) for x in dev_b_v5_1})
    for nome_ref in ("benchmark_180", "eval_cross", "reserva_confirmatoria", "reconciled", "dev_cal_v5_1", "dev_epoca_v5_1"):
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
    colisoes["adicionais_v5_1_vs_benchmark180_sim85"] = _auditar_mcd_componentes(bench_items, adicionais_v5_1, limiar_seq=0.85)["seqC_ge_limiar"]
    colisoes["dev_b_v5_1_vs_benchmark180_sim85"] = _auditar_mcd_componentes(bench_items, dev_b_v5_1, limiar_seq=0.85)["seqC_ge_limiar"]
    if any(v > 0 for v in colisoes.values()):
        raise RuntimeError(f"Colisões detectadas na auditoria de disjunção v5.1: {colisoes}")

    relatorio = gerar_relatorio_generalizacao(treino_total, dev_b_v5_1, novos_treino=adicionais_v5_1, datas_ref=datas_ref_total)
    relatorio["atalhos_novos_v5_1"] = auditar_atalhos_lexicais(adicionais_v5_1)
    if relatorio["atalhos"]["n_atalhos_criticos"] > 220:
        raise RuntimeError(f"Atalhos lexicais críticos acima do teto em v5.1: {relatorio['atalhos']['n_atalhos_criticos']}")
    relatorio["atalhos_data_referencia_dev"] = auditar_atalhos_data_referencia(dev_b_v5_1, datas_ref_total)
    relatorio["atalhos_data_referencia_cal"] = auditar_atalhos_data_referencia(dev_cal_v5_1, datas_ref_total)
    relatorio["atalhos_data_referencia_ep"] = auditar_atalhos_data_referencia(dev_epoca_v5_1, datas_ref_total)
    relatorio["atalhos_data_referencia_ctrl"] = auditar_atalhos_data_referencia(ctrl_v5_1, datas_ref_total)
    for nome_split, at_dt in (
        ("treino_total", relatorio["atalhos_data_referencia"]),
        ("dev_b_v5_1", relatorio["atalhos_data_referencia_dev"]),
        ("dev_cal_v5_1", relatorio["atalhos_data_referencia_cal"]),
        ("dev_epoca_v5_1", relatorio["atalhos_data_referencia_ep"]),
        ("ctrl_v5_1", relatorio["atalhos_data_referencia_ctrl"]),
    ):
        if at_dt["n_sem_data_ref"] > 0 or at_dt["n_atalhos_criticos"] > 0 or at_dt["n_atalhos_mmdd_criticos"] > 0:
            raise RuntimeError(f"Atalho espúrio em data_referencia detectado ({nome_split}): {at_dt}")

    saneamento_splits = {
        "treino_caminho_b": _medir_saneamento_split(treino_total),
        "treino_controle": _medir_saneamento_split(ctrl_v5_1),
        "dev_epoca": _medir_saneamento_split(dev_epoca_v5_1),
        "dev_calibracao": _medir_saneamento_split(dev_cal_v5_1),
        "dev_transferencia_b": _medir_saneamento_split(dev_b_v5_1),
    }
    if any(s["n_nao_canonicos"] > 0 or s["n_borda_pontuacao"] > 0 for s in saneamento_splits.values()):
        raise RuntimeError(f"Spans não canônicos detectados: {saneamento_splits}")

    relatorio["saneamento_canonico"] = saneamento_splits
    relatorio["matriz_cf_3x3_treino"] = cf_stats
    relatorio["matriz_cf_3x3_dev_b"] = cf_dev_stats
    relatorio["cobertura_estrutural_v5_1"] = _contar_cobertura_estrutural(adicionais_v5_1)
    relatorio["mcd_disjuncao"] = {
        "dev_b_vs_treino": mcd_vs_treino,
        "dev_b_vs_dev_calibracao": mcd_vs_cal,
        "dev_b_vs_dev_epoca": mcd_vs_ep,
        "colisoes_externas": colisoes,
    }
    relatorio["probe_linear_tfidf_adicionais"] = auditar_probe_linear_tfidf(adicionais_v5_1, dev_b_v5_1)

    sha_trn = _salvar_jsonl_e_manifesto(
        treino_total, SAIDA_V5_1_DIR / "treino_caminho_b.jsonl", SAIDA_V5_1_DIR / "manifesto_treino_cb.json", "treino"
    )
    sha_ctrl = _salvar_jsonl_e_manifesto(
        ctrl_v5_1, SAIDA_V5_1_DIR / "treino_controle.jsonl", SAIDA_V5_1_DIR / "manifesto_treino_controle.json", "treino"
    )
    sha_ep = _salvar_jsonl_e_manifesto(
        dev_epoca_v5_1, SAIDA_V5_1_DIR / "dev_epoca.jsonl", SAIDA_V5_1_DIR / "manifesto_dev_epoca.json", "desenvolvimento"
    )
    sha_cal = _salvar_jsonl_e_manifesto(
        dev_cal_v5_1, SAIDA_V5_1_DIR / "dev_calibracao.jsonl", SAIDA_V5_1_DIR / "manifesto_dev_calibracao.json", "desenvolvimento"
    )
    sha_dev = _salvar_jsonl_e_manifesto(
        dev_b_v5_1, SAIDA_V5_1_DIR / "dev_transferencia_b.jsonl", SAIDA_V5_1_DIR / "manifesto_dev_transferencia_b.json", "desenvolvimento"
    )

    (SAIDA_V5_1_DIR / "datas_referencia_por_id.json").write_text(
        json.dumps(datas_ref_total, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    (SAIDA_V5_1_DIR / "relatorio_generalizacao_v5_1.json").write_text(
        json.dumps(relatorio, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    _validar_transferencia(_resolver_manifestos_etapa5(SAIDA_V5_1_DIR))

    resumo = {
        "n_base_podada": len(base_treino_podada),
        "n_adicionais_v5_1": len(adicionais_v5_1),
        "n_treino_total": len(treino_total),
        "n_treino_controle": len(ctrl_v5_1),
        "n_dev_epoca": len(dev_epoca_v5_1),
        "n_dev_calibracao": len(dev_cal_v5_1),
        "n_dev_transferencia_b_v5_1": len(dev_b_v5_1),
        "sha256_treino": sha_trn,
        "sha256_treino_controle": sha_ctrl,
        "sha256_dev_epoca": sha_ep,
        "sha256_dev_calibracao": sha_cal,
        "sha256_dev_transferencia": sha_dev,
        "matriz_cf_3x3_treino": cf_stats,
        "matriz_cf_3x3_dev_b": cf_dev_stats,
        "n_atalhos_criticos_total": relatorio["atalhos"]["n_atalhos_criticos"],
        "n_atalhos_criticos_novos_v5_1": relatorio["atalhos_novos_v5_1"]["n_atalhos_criticos"],
        "mcd_disjuncao": relatorio["mcd_disjuncao"],
        "probe_linear_tfidf": relatorio["probe_linear_tfidf"],
    }
    print(json.dumps(resumo, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
