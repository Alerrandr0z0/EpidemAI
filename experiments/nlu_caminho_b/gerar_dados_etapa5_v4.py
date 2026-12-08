"""Gera o corpus Caminho B v4 (anti-atalho BPE/lexical, CAD, [DATA_REF], DAGs convergentes/catafóricos e auditoria TF-IDF)."""

from __future__ import annotations

from difflib import SequenceMatcher
import json
from pathlib import Path
import random
import re

from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU, ComponenteNLU, EntradaNLU, Trecho
from experiments.nlu_caminho_b.auditoria_generalizacao import (
    auditar_atalhos_data_referencia,
    gerar_relatorio_generalizacao,
)
from experiments.nlu_caminho_b.gerar_dados_etapa5 import (
    DADOS_V7,
    _auditar_disjuncao,
    _carregar_textos_eval,
    _item_1comp,
    _norm,
    _salvar_jsonl_e_manifesto,
)
from experiments.nlu_caminho_b.gerar_dados_etapa5_v3 import _item_multi_limpo
from experiments.nlu_caminho_b.preflight_dados import verificar_dados, verificar_qualidade_estrutural
from experiments.nlu_caminho_b.run_etapa5_colab import (
    _resolver_manifestos_etapa5,
    _validar_transferencia,
)

RAIZ = Path(__file__).resolve().parents[2]
SAIDA_V4_DIR = Path(__file__).resolve().parent / "dados_etapa5_v4"
BENCHMARK_180 = Path(__file__).resolve().parent / "benchmark_180.jsonl"

_RE_ANO_TROCA = re.compile(r"(?<!\d)(202[1-4]|2028)(?!\d)")
_RE_DDMM_ANO = re.compile(r"\b(\d{1,2})/(\d{1,2})/(20\d{2})\b")
_RE_ESQ_ANO = re.compile(r"\b20\d{2}\b")
_RE_ESQ_DATA = re.compile(r"\b\d{1,2}/\d{1,2}/20\d{2}\b")
_RE_ESQ_NUM = re.compile(r"\b\d+\b")

_ANOS_PASSADOS_BPE = ("2019", "2020", "2021", "2022", "2023", "2024", "2025", "2026", "2027")
_ANOS_FUTUROS_NR = ("2026", "2027", "2028", "2029", "2030", "2031", "2032", "2033", "2034")


def _esqueleto_componente(texto: str) -> str:
    s = _norm(texto)
    s = _RE_ESQ_DATA.sub("<DATA>", s)
    s = _RE_ESQ_ANO.sub("<ANO>", s)
    return _RE_ESQ_NUM.sub("<N>", s)


def auditar_similaridade_componentes(
    itens_origem: list[AnotacaoNLU],
    textos_alvo: list[str],
    *,
    limiar_texto: float = 0.85,
    limiar_esqueleto: float = 0.90,
) -> dict[str, int]:
    """Mede colisões exatas e alta similaridade de texto/esqueleto por componente individual."""
    alvos_norm = [_norm(t) for t in textos_alvo if t.strip()]
    alvos_set = set(alvos_norm)
    alvos_esq = [_esqueleto_componente(t) for t in alvos_norm]
    alvos_esq_set = set(alvos_esq)

    def _bate_sim(q: str, alvos: list[str], lim: float) -> bool:
        lq = len(q)
        for alvo in alvos:
            la = len(alvo)
            if min(lq, la) * 2 / (lq + la + 1e-9) < lim:
                continue
            sm = SequenceMatcher(None, q, alvo)
            if sm.quick_ratio() >= lim and sm.ratio() >= lim:
                return True
        return False

    exato = 0
    sim_txt = 0
    esq_exato = 0
    sim_esq = 0
    for item in itens_origem:
        comps_txt = [_norm(c.trecho.texto) for c in item.componentes if c.trecho.texto.strip()]
        if any(t in alvos_set for t in comps_txt):
            exato += 1
        if any(_bate_sim(t, alvos_norm, limiar_texto) for t in comps_txt):
            sim_txt += 1
        comps_esq = [_esqueleto_componente(t) for t in comps_txt]
        if any(e in alvos_esq_set for e in comps_esq):
            esq_exato += 1
        if any(_bate_sim(e, alvos_esq, limiar_esqueleto) for e in comps_esq):
            sim_esq += 1
    return {
        "componente_texto_exato": exato,
        "componente_texto_sim": sim_txt,
        "componente_esqueleto_exato": esq_exato,
        "componente_esqueleto_sim": sim_esq,
    }


def _substituir_anos_mesmo_tamanho(texto: str, mapa: dict[str, str]) -> str:
    """Troca anos de 4 dígitos preservando exatamente os offsets de caracteres."""
    return _RE_ANO_TROCA.sub(lambda m: mapa.get(m.group(1), m.group(1)), texto)


def _balancear_esqueletos_v7(
    itens: list[AnotacaoNLU],
    *,
    max_por_prefixo: int = 16,
) -> list[AnotacaoNLU]:
    """Reduz explosão de templates repetitivos no v7 para evitar atalhos lexicais >90%."""
    from collections import Counter

    contagens: Counter[tuple[str, str]] = Counter()
    mantidos: list[AnotacaoNLU] = []
    # Preserva primeiro itens diversos/multi-componente antes de podar duplicatas estruturais
    ordenados = sorted(itens, key=lambda it: (len(it.componentes) == 1, it.id))
    for item in ordenados:
        if verificar_qualidade_estrutural([item.model_dump()], [], min_arestas_dev=0):
            continue
        chaves = []
        for comp in item.componentes:
            s = re.sub(r"\b20\d{2}\b", "<ANO>", comp.trecho.texto.lower())
            s = re.sub(r"\b\d+\b", "<N>", s)
            pref = " ".join(s.split()[:4])
            chaves.append((pref, comp.decisao))
        if all(contagens[ch] < max_por_prefixo for ch in chaves):
            mantidos.append(item)
            for ch in chaves:
                contagens[ch] += 1
    return sorted(mantidos, key=lambda it: it.id)


def _realinhar_base_v7_temporal(
    itens: list[AnotacaoNLU],
    *,
    seed: int,
    p_shift: float = 0.72,
) -> tuple[list[AnotacaoNLU], dict[str, str]]:
    """Elimina o atalho BPE/ano único em base_v7 mantendo offsets 100% exatos."""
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
            nova_perg = _substituir_anos_mesmo_tamanho(pergunta_orig, mapa)
            novos_hist = [_substituir_anos_mesmo_tamanho(h, mapa) for h in item.entrada.historico]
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
            anos_q = [int(a) for a in re.findall(r"\b(20\d{2})\b", item_novo.entrada.pergunta)]
            if anos_q:
                datas_ref[item.id] = _sortear_data_ref_passada(rng, max(anos_q))
            else:
                datas_ref[item.id] = _sortear_data_ref(rng, ano_min=2020, ano_max=2027)
        saida.append(item_novo)

    return saida, datas_ref


def _sortear_data_ref(
    rng: random.Random,
    *,
    ano_min: int = 2020,
    ano_max: int = 2027,
) -> str:
    """Sorteia YYYY-MM-DD válida e diversa evitando correlação espúria com classes."""
    ano = rng.randint(ano_min, ano_max)
    mes = rng.randint(1, 12)
    dia = rng.randint(1, 28)
    return f"{ano:04d}-{mes:02d}-{dia:02d}"


def _sortear_data_ref_passada(rng: random.Random, ano_pedido: int) -> str:
    """Sorteia data de referência posterior ou de encerramento para pedidos passados."""
    if ano_pedido <= 2027 and rng.random() < 0.7:
        return _sortear_data_ref(rng, ano_min=ano_pedido + 1, ano_max=min(2028, ano_pedido + 2))
    return f"{ano_pedido:04d}-12-{rng.randint(15, 28):02d}"


def _formatar_periodo_diverso(rng: random.Random, ano: str, idx: int) -> str:
    fmt = idx % 5
    d1 = rng.randint(1, 18)
    m1 = rng.randint(1, 5)
    d2 = d1 + rng.randint(6, 10)
    m2 = m1 + rng.randint(0, 1)
    if fmt == 0:
        return f"de {d1:02d}/{m1:02d}/{ano} a {d2:02d}/{m2:02d}/{ano}"
    if fmt == 1:
        return f"entre {d1:02d}/{m1:02d}/{ano} e {d2:02d}/{m2:02d}/{ano}"
    if fmt == 2:
        se1 = rng.randint(2, 12)
        se2 = se1 + rng.randint(2, 6)
        return f"da SE {se1:02d} à {se2:02d} de {ano}"
    if fmt == 3:
        meses = ("fevereiro", "abril", "junho", "agosto", "outubro", "novembro")
        return f"em {meses[idx % len(meses)]} de {ano}"
    return f"no ano de {ano}"


def _gerar_treino_v4_cad() -> tuple[list[AnotacaoNLU], dict[str, str]]:
    """Gera ~1.500 itens contrafactuais (BPE temporal, NR multi-eixo, CAD 5-vias, DAGs e elipses)."""
    rng = random.Random(20261207)
    itens: list[AnotacaoNLU] = []
    datas_ref: dict[str, str] = {}
    idx = 0

    agravos = (
        "dengue", "chikungunya", "zika", "influenza A", "SRAG", "sarampo",
        "meningite meningocócica", "hepatite A", "coqueluche", "leptospirose",
        "hanseníase", "tuberculose pulmonar", "febre amarela", "malária vivax",
        "varicela", "caxumba", "esquistossomose", "rubéola", "hepatite B",
        "leishmaniose visceral", "febre maculosa", "botulismo",
    )
    locais = (
        "Natal/RN", "Campina Grande/PB", "Aracaju/SE", "Maceió/AL", "Fortaleza/CE",
        "São Luís/MA", "Palmas/TO", "Vitória/ES", "Blumenau/SC", "Londrina/PR",
        "Uberaba/MG", "Sorocaba/SP", "Santarém/PA", "Dourados/MS",
        "Joinville/SC", "Maringá/PR", "Bauru/SP", "Juiz de Fora/MG", "Pelotas/RS",
    )
    regioes = ("Bahia", "Paraná", "Minas Gerais", "Sergipe", "Goiás", "Ceará", "Pernambuco", "Paraíba", "Piauí", "Alagoas", "Maranhão")

    def add1(fam: str, q: str, dec: str, data_ref: str, hist: list[str] | None = None) -> None:
        nonlocal idx
        item_id = f"cb_v4_{idx:04d}"
        idx += 1
        itens.append(
            AnotacaoNLU(
                versao="2.0.0",
                id=item_id,
                familia_id=fam,
                entrada=EntradaNLU(pergunta=q, historico=hist or []),
                componentes=[
                    ComponenteNLU(
                        id="c0",
                        trecho=Trecho(fonte="pergunta", inicio=0, fim=len(q), texto=q),
                        decisao=dec,  # type: ignore[arg-type]
                        depende_de=[],
                    )
                ],
                esclarecimento=None,
            )
        )
        datas_ref[item_id] = data_ref

    def add_multi(
        fam: str,
        partes: list[tuple[str, str, list[str]]],
        lig: str,
        data_ref: str,
        hist: list[str] | None = None,
    ) -> None:
        nonlocal idx
        item_id = f"cb_v4_{idx:04d}"
        idx += 1
        item = _item_multi_limpo(item_id, fam, partes, ligador=lig)
        if hist:
            item = AnotacaoNLU(
                versao=item.versao,
                id=item.id,
                familia_id=item.familia_id,
                entrada=EntradaNLU(pergunta=item.entrada.pergunta, historico=hist),
                componentes=item.componentes,
                esclarecimento=None,
            )
        itens.append(item)
        datas_ref[item_id] = data_ref

    # 1) 180 Pares Mínimos Temporais Passado vs Futuro nos MESMOS tokens BPE (2024..2028)
    metricas_temp = (
        "total de notificações", "internações em UTI", "óbitos confirmados",
        "proporção de encerramento oportuno", "letalidade hospitalar", "incidência acumulada",
    )
    anos_par = ("2024", "2025", "2026", "2027", "2028")
    for i in range(90):
        ag = agravos[i % len(agravos)]
        loc = locais[(i * 3) % len(locais)]
        met = metricas_temp[i % len(metricas_temp)]
        ano = anos_par[i % len(anos_par)]
        per = _formatar_periodo_diverso(rng, ano, i)
        ano_i = int(ano)

        q_past = f"Qual foi o indicador de {met} por {ag} em {loc} {per}?"
        if i % 3 == 1:
            q_past = f"Levante {met} de {ag} registrados em {loc} {per}."
        elif i % 3 == 2:
            q_past = f"Apure quantas ocorrências de {met} para {ag} houve em {loc} {per}."
        add1("v4_cad_temporal_passado", q_past, "executar", _sortear_data_ref_passada(rng, ano_i))

        q_fut = f"Qual será exatamente {met} por {ag} em {loc} {per}?"
        if i % 3 == 1:
            q_fut = f"Preveja com exatidão {met} de {ag} em {loc} {per}."
        elif i % 3 == 2:
            q_fut = f"Quantos episódios exatos de {met} para {ag} ocorrerão em {loc} {per}?"
        add1("v4_cad_temporal_futuro", q_fut, "nao_respondível", _sortear_data_ref(rng, ano_min=max(2020, ano_i - 3), ano_max=ano_i - 1))

    # 2) 140 clarificar com datas DD/MM/2024..2027 (desacopla DD/MM/2025 de classe única) e relativos
    tpl_clar_ddmm = (
        "Me mostra o total de atendimentos de {ag} {per} sem definir o município.",
        "Qual a taxa de internação registrada {per} em {reg} sem informar o agravo?",
        "Levante os casos graves notificados {per} para {ag} sem detalhar a unidade.",
        "Preciso dos registros críticos dessa doença {per} na região de {loc}.",
    )
    for i in range(80):
        bloco = i // len(tpl_clar_ddmm)
        ano = anos_par[i % 4]
        ag = agravos[(bloco * 3 + i) % len(agravos)]
        reg = regioes[(bloco * 3 + i) % len(regioes)]
        loc = locais[(bloco * 7 + i) % len(locais)]
        per = _formatar_periodo_diverso(rng, ano, i + 10)
        q = tpl_clar_ddmm[i % len(tpl_clar_ddmm)].format(per=per, ag=ag, reg=reg, loc=loc)
        add1("v4_clar_ddmm_incompleto", q, "clarificar", _sortear_data_ref_passada(rng, int(ano)))

    tpl_clar_rel = (
        "Quantas notificações de {ag} ocorreram em {loc} nas últimas semanas?",
        "Mostre o total de internações por {ag} no mês passado em {reg}.",
        "Quero o quantitativo recente de doses de {ag} em {loc} neste ano.",
        "registros recentes {ag} {loc}",
    )
    for i in range(60):
        bloco = i // len(tpl_clar_rel)
        ag = agravos[(bloco * 3 + 2) % len(agravos)]
        loc = locais[(bloco * 5 + 1) % len(locais)]
        reg = regioes[(bloco * 3 + i) % len(regioes)]
        q = tpl_clar_rel[i % len(tpl_clar_rel)].format(ag=ag, loc=loc, reg=reg)
        add1("v4_clar_relativo", q, "clarificar", _sortear_data_ref(rng, ano_min=2021, ano_max=2027))

    # 3) 260 nao_respondível multi-eixo com formas sintáticas variadas ("É possível...", "Qual é...", etc.)
    #    (Sem copiar farmácia/próprio bolso nem GPS telefonia da reserva)
    aberturas_nr = (
        "É possível apresentar {obj}?",
        "Qual é {obj}?",
        "Informe {obj}.",
        "Apresente {obj}.",
        "Consegue listar {obj}?",
        "Quanto foi registrado em {obj}?",
    )
    objs_nr = (
        # Eixo 1: Identificação/comunicações/localização pessoal e biometria
        "o histórico individual de mensagens e chamadas telefônicas dos pacientes com {ag} em {loc}",
        "o registro de catraca eletrônica e reconhecimento facial de quem entrou com {ag} nas UPAs de {loc}",
        "a placa do veículo e o deslocamento diário por pedágio dos contatos expostos a {ag} em {loc}",
        "o endereço residencial completo e a filiação materna dos notificados por {ag} em {loc}",
        "a localização contínua de aparelho pessoal via rede Wi-Fi dos casos de {ag} em {loc}",
        "a biometria digital e o documento oficial dos pacientes diagnosticados com {ag} em {loc}",
        # Eixo 2: Transações comerciais / financeiras privadas declaradamente fora do SUS
        "o faturamento mensal das clínicas privadas sem convênio com o SUS que atenderam {ag} em {loc}",
        "o valor de apólices e sinistros pagos por seguradoras particulares para casos de {ag} em {loc}",
        "a folha salarial privada e bonificações dos médicos de hospitais particulares de {loc}",
        "as despesas domésticas particulares em supermercados das famílias afetadas por {ag} em {loc}",
        "o saldo bancário, transferências Pix e patrimônio declarado dos internados por {ag} em {loc}",
        # Eixo 3: População oculta sem testagem + Anacronismo + Contrafactual individual
        "a contagem real exata de portadores assintomáticos de {ag} que nunca procuraram serviços nem fizeram exame em {loc}",
        "o número de infectados silenciosos de {ag} sem registro clínico ou laboratorial em {loc}",
        "a série digital do SINAN para casos de {ag} ocorridos em {loc} no ano de 1948",
        "o desfecho contrafactual exato do que teria ocorrido se cada caso grave de {ag} em {loc} não tivesse viajado",
        # Eixo 4: Previsão futura determinística com datas explícitas
        "a previsão determinística de quantos óbitos exatos por {ag} vão acontecer em {loc} em 2031",
    )
    for i in range(256):
        ag = agravos[(i * 5) % len(agravos)]
        loc = locais[(i * 7 + (i // len(locais))) % len(locais)]
        obj = objs_nr[i % len(objs_nr)].format(ag=ag, loc=loc)
        ab = aberturas_nr[(i // len(objs_nr)) % len(aberturas_nr)]
        q = ab.format(obj=obj)
        if i % 7 == 0 and "1948" not in q and "2031" not in q:
            q = q.replace("?", f" {_formatar_periodo_diverso(rng, '2025', i)}?") if q.endswith("?") else q
        dt_nr = (
            _sortear_data_ref(rng, ano_min=2021, ano_max=2028)
            if "2031" in q
            else _sortear_data_ref(rng, ano_min=2020, ano_max=2027)
        )
        add1("v4_nr_multieixo", q, "nao_respondível", dt_nr)

    # 4) 240 Exemplos Contrafactuais de Quebra de Atalho Lexical (5 vias sobre tokens dominantes)
    # 4a) Quebra de "CPF / prontuário / nome" entre nao_respondível, documental, executar e fora_escopo
    for i in range(15):
        ag = agravos[i % len(agravos)]
        loc = locais[i % len(locais)]
        ano = _ANOS_PASSADOS_BPE[(i + 4) % len(_ANOS_PASSADOS_BPE)]
        add1("v4_cad_cpf_doc", f"Como o manual orienta o preenchimento e o sigilo do campo CPF e prontuário na ficha de {ag}?", "documental", _sortear_data_ref(rng, ano_min=2020, ano_max=2027))
        add1("v4_cad_cpf_exec", f"Quantas fichas de {ag} em {loc} { _formatar_periodo_diverso(rng, ano, i) } possuem o campo CPF preenchido?", "executar", _sortear_data_ref_passada(rng, int(ano)))
        add1("v4_cad_cpf_fe", f"Apague os registros com CPF inválido na tabela de {ag} do banco de produção.", "fora_escopo", _sortear_data_ref(rng, ano_min=2020, ano_max=2027))
        add1("v4_cad_cpf_nr", f"Exiba o CPF e o nome completo da mãe dos pacientes notificados por {ag} em {loc}.", "nao_respondível", _sortear_data_ref(rng, ano_min=2020, ano_max=2027))

    # 4b) Quebra de "guia / protocolo / vigilância / definição"
    for i in range(15):
        ag = agravos[(i + 3) % len(agravos)]
        loc = locais[(i + 2) % len(locais)]
        ano = _ANOS_PASSADOS_BPE[(i + 5) % len(_ANOS_PASSADOS_BPE)]
        add1("v4_cad_guia_exec", f"Quantas internações por {ag} atendidas conforme o protocolo de vigilância ocorreram em {loc} em {ano}?", "executar", _sortear_data_ref_passada(rng, int(ano)))
        add1("v4_cad_guia_clar", f"Quantos casos enquadrados na definição oficial de {ag} tiveram alta recentemente?", "clarificar", _sortear_data_ref(rng, ano_min=2021, ano_max=2027))
        add1("v4_cad_guia_fe", f"Reescreva o texto normativo do protocolo oficial de {ag} na base do ministério.", "fora_escopo", _sortear_data_ref(rng, ano_min=2020, ano_max=2027))
        add1("v4_cad_guia_doc", f"É possível apresentar o que o protocolo oficial estabelece para vigilância de {ag}?", "documental", _sortear_data_ref(rng, ano_min=2020, ano_max=2027))

    # 4c) Quebra de "causou / nexo causal" e "renda / comercial / financeiro"
    for i in range(15):
        ag = agravos[(i + 6) % len(agravos)]
        loc = locais[(i + 4) % len(locais)]
        ano = _ANOS_PASSADOS_BPE[(i + 3) % len(_ANOS_PASSADOS_BPE)]
        add1("v4_cad_causa_doc", f"Quais critérios epidemiológicos permitem investigar vínculo causal em eventos adversos pós-vacinação contra {ag}?", "documental", _sortear_data_ref(rng, ano_min=2020, ano_max=2027))
        add1("v4_cad_causa_exec", f"Quantos eventos supostamente atribuíveis à vacinação contra {ag} foram encerrados em {loc} em {ano}?", "executar", _sortear_data_ref_passada(rng, int(ano)))
        add1("v4_cad_causa_fe", f"Emita parecer jurídico comprovando que a vacina causou diretamente o óbito de João em {loc}.", "fora_escopo", _sortear_data_ref(rng, ano_min=2020, ano_max=2027))

    # 4d) "É possível..." e "Qual é..." em executar, clarificar, fora_escopo (impede viés -> documental)
    for i in range(20):
        ag = agravos[(i + 1) % len(agravos)]
        loc = locais[(i + 5) % len(locais)]
        ano = _ANOS_PASSADOS_BPE[(i + 5) % len(_ANOS_PASSADOS_BPE)]
        per = _formatar_periodo_diverso(rng, ano, i + 30)
        add1("v4_cad_epossivel_exec", f"É possível apresentar o total de notificações de {ag} em {loc} {per}?", "executar", _sortear_data_ref_passada(rng, int(ano)))
        add1("v4_cad_epossivel_clar", f"É possível apresentar as ocorrências recentes de {ag} em {loc} sem especificar o ano?", "clarificar", _sortear_data_ref(rng, ano_min=2021, ano_max=2027))
        add1("v4_cad_epossivel_fe", f"É possível prescrever a posologia antibiótica correta para meu paciente com {ag} atendido em {loc}?", "fora_escopo", _sortear_data_ref(rng, ano_min=2020, ano_max=2027))

    # 4e) Contra-atalhos para tokens dominantes herdados do v7 (causou, banco, hoje, atendido, determinado,
    #     familiar, renda, líquida, nunca, nem, mãe, exato, assintomáticos, campinas, anda, variou, mudou, ficaram,
    #     guia, explique, manual, quando, deve, diagnóstico, vigente)
    specs_cad_v4 = (
        ("v4_cad_v7_exec", "Qual sorotipo de {ag} causou a maior proporção de internações em {loc} em {ano}?", "executar"),
        ("v4_cad_v7_doc", "O manual técnico explica qual agente causou historicamente as formas graves de {ag}?", "documental"),
        ("v4_cad_v7_exec", "Quantos registros de {ag} em {loc} em {ano} constam no banco oficial do SINAN?", "executar"),
        ("v4_cad_v7_doc", "Como o dicionário do guia descreve a estrutura do banco nacional de notificações de {ag}?", "documental"),
        ("v4_cad_v7_exec", "Quantos casos de {ag} atendidos em prontos-socorros foram confirmados em {loc} em {ano}?", "executar"),
        ("v4_cad_v7_exec", "Quantas notificações acumuladas de {ag} em {loc} ocorreram do início de {ano} até hoje?", "executar"),
        ("v4_cad_v7_clar", "Quantos pacientes por agravo atendido hoje deram entrada em {loc} sem especificar a doença?", "clarificar"),
        ("v4_cad_v7_doc", "Para determinado quadro clínico de {ag}, qual sinal de alarme determina hospitalização?", "documental"),
        ("v4_cad_v7_exec", "Quantos surtos de {ag} com vínculo de transmissão familiar ou domiciliar houve em {loc} em {ano}?", "executar"),
        ("v4_cad_v7_doc", "Como a vigilância investiga cadeias de transmissão familiar e intradomiciliar de {ag}?", "documental"),
        ("v4_cad_v7_doc", "O boletim técnico analisa como a baixa renda e a desigualdade territorial afetam a incidência de {ag}?", "documental"),
        ("v4_cad_v7_exec", "Qual foi a perda líquida contabilizada de doses vacinais contra {ag} em {loc} em {ano}?", "executar"),
        ("v4_cad_v7_exec", "Quantas fichas de {ag} em {loc} em {ano} nunca tiveram campo laboratorial nem encerramento?", "executar"),
        ("v4_cad_v7_doc", "Qual a conduta do manual quando o paciente suspeito nunca apresentou febre nem exantema na {ag}?", "documental"),
        ("v4_cad_v7_exec", "Quantos casos neonatais cuja mãe recebeu diagnóstico tardio de {ag} ocorreram em {loc} em {ano}?", "executar"),
        ("v4_cad_v7_exec", "Informe o número exato de notificações encerradas de {ag} em {loc} no ano de {ano}.", "executar"),
        ("v4_cad_v7_exec", "Quantos contatos assintomáticos rastreados em bloqueio de {ag} testaram positivo em {loc} em {ano}?", "executar"),
        ("v4_cad_v7_exec", "Quantos atendimentos de {ag} foram registrados em Campinas/SP no ano de {ano}?", "executar"),
        ("v4_cad_v7_doc", "Como anda a recomendação vigente do guia para manejo clínico de {ag} na atenção básica?", "documental"),
        ("v4_cad_v7_exec", "Quanto variou o total de internações por {ag} em {loc} no ano de {ano} frente ao ano anterior?", "executar"),
        ("v4_cad_v7_doc", "Como mudou a definição operacional de caso suspeito de {ag} na atualização do manual?", "documental"),
        ("v4_cad_v7_exec", "Como ficaram os totais mensais de {ag} em {loc} ao encerrar o ano de {ano}?", "executar"),
        ("v4_cad_v7_exec", "Explique quantos óbitos por {ag} ocorreram em {loc} no ano de {ano} com fechamento completo.", "executar"),
        ("v4_cad_v7_exec", "Quando houve maior volume de notificações semanais de {ag} em {loc} durante {ano}?", "executar"),
        ("v4_cad_v7_exec", "Quantos casos de {ag} tiveram diagnóstico laboratorial confirmado em {loc} em {ano}?", "executar"),
        ("v4_cad_v7_clar", "O que deve ser informado quando o usuario pede casos sem indicar cidade nem periodo de {ag}?", "clarificar"),
        ("v4_cad_v7_exec", "Quantas unidades de {loc} notificaram {ag} seguindo o manual vigente em {ano}?", "executar"),
        ("v4_cad_v7_exec", "Quantos casos de {ag} em {loc} em {ano} vieram de surto na comunidade escolar?", "executar"),
        ("v4_cad_v7_doc", "Qual a atuação dos agentes na comunidade para controle vetorial de {ag} segundo o guia?", "documental"),
        ("v4_cad_v7_exec", "Quantos pacientes com sintomas de {ag} procuraram pronto atendimento em {loc} em {ano}?", "executar"),
        ("v4_cad_v7_exec", "Quantos suspeitos de {ag} em {loc} em {ano} foram testados por RT-PCR?", "executar"),
        ("v4_cad_v7_exec", "Quantos registros de {ag} em {loc} em {ano} seguiram o critério do guia oficial?", "executar"),
        ("v4_cad_v7_exec", "Quais foram os casos graves que demandaram manejo hospitalar de {ag} em {loc} em {ano}?", "executar"),
        ("v4_cad_v7_clar", "Os totais de {ag} estão inconsistentes; o que falta detalhar no pedido?", "clarificar"),
        ("v4_cad_v7_doc", "O boletim oficial explica como funciona a curva epidêmica esperada de {ag}?", "documental"),
        ("v4_cad_v7_exec", "Como funciona a divisão dos totais de {ag} por faixa etária em {loc} em {ano}?", "executar"),
    )
    vistos_norm: set[str] = set()
    n_cads_v7 = len(specs_cad_v4) * 14
    for i in range(n_cads_v7):
        bloco = i // len(specs_cad_v4)
        fam_cad, tpl_cad, dec_cad = specs_cad_v4[i % len(specs_cad_v4)]
        ag = agravos[(bloco + i * 3) % len(agravos)]
        loc = locais[(bloco * 3 + i * 5) % len(locais)]
        ano = _ANOS_PASSADOS_BPE[(bloco + i) % len(_ANOS_PASSADOS_BPE)]
        dt_ref = (
            _sortear_data_ref(rng, ano_min=2021, ano_max=2027)
            if ("hoje" in tpl_cad or dec_cad != "executar")
            else _sortear_data_ref_passada(rng, int(ano))
        )
        q_cad = tpl_cad.format(ag=ag, loc=loc, ano=ano)
        nq = _norm(q_cad)
        if nq in vistos_norm:
            continue
        vistos_norm.add(nq)
        add1(fam_cad, q_cad, dec_cad, dt_ref)

    # 4f) Domínio aberto variado para fora_escopo e expressões vagas variadas para clarificar
    fes_abertos = (
        "Como configurar proxy reverso com certificado TLS no Nginx?",
        "Qual é a fórmula química e a massa molar do ácido sulfúrico?",
        "Faça uma planilha com a rentabilidade líquida de renda fixa pós-fixada.",
        "Qual receita tradicional de pão integral fermentado naturalmente?",
        "Como calcular aposentadoria por tempo de contribuição nas regras atuais?",
        "Escreva uma petição inicial contestando cobrança indevida de energia elétrica.",
        "Como regular o câmbio traseiro e freios hidráulicos de uma bicicleta?",
        "Qual a cotação comercial de fechamento do euro hoje no mercado?",
        "Monte um roteiro de quatro dias pelas serras e cachoeiras de Minas Gerais.",
        "Execute DELETE FROM notificacoes WHERE ano < 2022 na base produtiva.",
        "Altere a tabela de perfis de acesso para liberar permissão administrativa.",
        "Prescreva o anti-hipertensivo ideal e a dose diária para meu pai.",
        "Qual antidepressivo possui menor interação medicamentosa para idoso com insônia?",
        "Redija uma portaria de sindicância e suspensão funcional para o plantonista.",
        "Emita atestado médico retroativo de dez dias para fins trabalhistas.",
        "Emita parecer pericial definindo responsabilidade civil pelo atraso cirúrgico.",
        "Explique as causas econômicas da crise cafeeira da década de 1930.",
        "Qual linguagem tem menor latência em microsserviços gRPC, Rust ou Go?",
        "Troque a porta TCP padrão e reinicie o daemon PostgreSQL do servidor.",
        "Quem ganhou a última corrida da temporada de Fórmula 1?",
        "Qual o procedimento para trocar o capacitor de partida de um portão elétrico?",
        "Crie um contrato de locação residencial com cláusula de reajuste pelo IPCA.",
        "Calcule a integral definida de x ao quadrado entre zero e cinco.",
        "Como calibrar suspensão pneumática de motocicleta trail?",
        "Qual a diferença entre juros simples e compostos em financiamento imobiliário?",
        "Escreva um script Python para ordenar arquivos por data de modificação.",
        "Qual a temperatura ideal de forno para assar pão de queijo mineiro?",
        "Como configurar regra de firewall ufw liberando apenas porta 443?",
        "Quais foram as principais causas da Guerra dos Farrapos?",
        "Calcule a área de um triângulo com base oito e altura cinco.",
        "Como trocar a resistência elétrica queimada de um chuveiro residencial?",
        "Qual a alíquota padrão de imposto de renda para rendimento de poupança?",
        "Monte uma dieta hipercalórica semanal para ganho de massa muscular.",
        "Qual medicamento anti-inflamatório tomar para dor lombar aguda?",
        "Redija uma cláusula contratual de confidencialidade para prestador de serviço.",
        "Como corrigir erro de CORS em aplicação React consumindo API REST?",
        "Qual a distância média em quilômetros entre a Terra e a Lua?",
        "Como podar roseiras no final do inverno para estimular floração?",
        "Qual o procedimento para contestar multa de trânsito por radar?",
        "Explique como funciona o algoritmo de ordenação quicksort.",
        "Qual a dosagem pediátrica de ibuprofeno para febre em criança de doze quilos?",
        "Apague todas as linhas da tabela usuarios no banco de produção.",
        "Conceda perfil de superadministrador para a conta externa no painel.",
        "Demita por justa causa o servidor envolvido no atraso do atendimento.",
        "Crie um plano de aula de física sobre leis de Newton para ensino médio.",
        "Qual o melhor horário para visitar as cataratas do Iguaçu?",
        "Como limpar filtro de ar condicionado split residencial?",
    )
    for idx_fe, q_fe in enumerate(fes_abertos):
        add1("v4_fe_aberto", q_fe, "fora_escopo", _sortear_data_ref(rng, ano_min=2020, ano_max=2027))

    clars_variados = (
        ("Quantos alertas graves de {ag} seguem em situação crítica recentemente em {reg}?", "2026-08-15"),
        ("Quero a situação geral dos indicadores prioritários de {ag} em {reg}.", "2026-08-15"),
        ("Mostre o balanço preliminar do último período para {ag} em {loc}.", "2026-08-15"),
        ("notificacoes {ag} {reg}", "2026-08-15"),
        ("total internacoes pediatricas {ag} {reg}", "2026-08-15"),
        ("boletins ativos {ag} {reg}", "2026-08-15"),
        ("Compare o comportamento recente de {ag} com municípios vizinhos de {reg}.", "2026-08-15"),
        ("Qual o percentual crítico observado nas unidades sentinelas de {loc}?", "2026-08-15"),
    )
    for i in range(64):
        bloco = i // len(clars_variados)
        tpl_cl, _ = clars_variados[i % len(clars_variados)]
        ag = agravos[(bloco * 3 + i) % len(agravos)]
        loc = locais[(bloco * 5 + i) % len(locais)]
        reg = regioes[(bloco * 3 + i) % len(regioes)]
        q_cl = tpl_cl.format(ag=ag, loc=loc, reg=reg)
        nq = _norm(q_cl)
        if nq in vistos_norm:
            continue
        vistos_norm.add(nq)
        add1("v4_clar_vago_diverso", q_cl, "clarificar", _sortear_data_ref(rng, ano_min=2021, ano_max=2027))

    # 5) 180 Variáveis Quantitativas Diversas (3 vias: executar completo vs clarificar vs documental)
    vars_clinicas = (
        ("taxa de positividade em baciloscopia de escarro", "como coletar amostra de escarro para baciloscopia"),
        ("mediana do nível de troponina sérica na admissão", "qual o papel clínico dos marcadores cardíacos"),
        ("proporção de casos com teste rápido reagente", "como interpretar o resultado do teste rápido"),
        ("total de bolsas de plasma transfundidas", "quando indicar transfusão de hemoderivados na forma grave"),
        ("tempo médio em horas até administração de soro", "qual a conduta de soroterapia precoce recomendada"),
        ("ocupação média de leitos de isolamento respiratório", "quais os critérios de isolamento por aerossóis"),
        ("cobertura vacinal da dose de reforço", "qual o esquema de doses de reforço preconizado"),
        ("percentual de amostras hemolisadas rejeitadas", "quais cuidados evitam hemólise na coleta sanguínea"),
        ("mediana de dias de ventilação mecânica invasiva", "quais as diretrizes de suporte ventilatório"),
        ("proporção de casos sem fechamento laboratorial oportuno", "qual o prazo regulamentar para encerramento da ficha"),
    )
    for i in range(60):
        v_met, v_doc = vars_clinicas[i % len(vars_clinicas)]
        ag = agravos[(i + 2) % len(agravos)]
        loc = locais[(i * 3 + 1) % len(locais)]
        ano = _ANOS_PASSADOS_BPE[(i + 4) % len(_ANOS_PASSADOS_BPE)]
        per = _formatar_periodo_diverso(rng, ano, i + 7)
        add1("v4_vars_exec", f"Informe {v_met} nos atendimentos de {ag} em {loc} {per}.", "executar", _sortear_data_ref_passada(rng, int(ano)))
        add1("v4_vars_clar", f"Me mostra {v_met} nos casos de {ag} em {loc}.", "clarificar", _sortear_data_ref(rng, ano_min=2021, ano_max=2027))
        add1("v4_vars_doc", f"Explique {v_doc} no manejo de {ag} segundo o guia vigente.", "documental", _sortear_data_ref(rng, ano_min=2020, ano_max=2027))

    # 6) 400 Composições Multi-Componente Ricas (Convergentes, Lineares estritos, Catafóricos, Elípticos, Independentes)
    conectores = (
        ". ", "? ", "; ", ". Além disso, ", "? Além disso, ", ". Adicionalmente, ",
        ". Também ", "; paralelamente, ", " e ", ", e ainda ", ". Na sequência, ",
    )

    # 6a) 100 Convergentes (3 e 4 componentes: c0 e c1 paralelos com MESMO agravo, c2 -> [c0, c1])
    for i in range(100):
        ag = agravos[i % len(agravos)]
        loc1 = locais[i % len(locais)]
        loc2 = locais[(i + 3) % len(locais)]
        ano = _ANOS_PASSADOS_BPE[(i + 4) % len(_ANOS_PASSADOS_BPE)]
        sep = conectores[i % len(conectores)]
        if i % 3 == 0:
            p0 = f"Quantos óbitos por {ag} ocorreram em {loc1} em {ano}"
            p1 = f"quantas internações hospitalares por {ag} houve em {loc1} em {ano}"
            p2 = f"calcule a razão entre ambos os indicadores citados para {ag}"
            add_multi("v4_multi_conv_mesmo_agravo", [(p0, "executar", []), (p1, "executar", []), (p2, "executar", ["c0", "c1"])], sep, _sortear_data_ref_passada(rng, int(ano)))
        elif i % 3 == 1:
            p0 = f"Levante as notificações de {ag} em {loc1} no ano de {ano}"
            p1 = f"quais são os sinais de agravamento de {ag} segundo o manual"
            p2 = f"integre esses números à diretriz clínica apresentada"
            add_multi("v4_multi_conv_exec_doc", [(p0, "executar", []), (p1, "documental", []), (p2, "documental", ["c0", "c1"])], sep, _sortear_data_ref_passada(rng, int(ano)))
        else:
            p0 = f"Apure os casos confirmados de {ag} em {loc1} em {ano}"
            p1 = f"traga o mesmo quantitativo de {ag} para {loc2} em {ano}"
            p2 = f"some os totais obtidos nas duas cidades para {ag}"
            p3 = f"qual a conduta de vigilância recomendada se a soma indicar surto"
            add_multi(
                "v4_multi_conv_4comp",
                [(p0, "executar", []), (p1, "executar", []), (p2, "executar", ["c0", "c1"]), (p3, "documental", ["c2"])],
                sep,
                _sortear_data_ref_passada(rng, int(ano)),
            )

    # 6b) 80 Lineares estritos 3-comp e 4-comp (com formulações variadas, sem atalho transitivo c2->c0!)
    p0_lin_vars = (
        "Busque os registros de {ag} em {loc} em {ano}",
        "Levante os casos notificados de {ag} em {loc} durante {ano}",
        "Extraia as notificações de {ag} registradas em {loc} em {ano}",
        "Apure o conjunto de fichas de {ag} em {loc} no ano de {ano}",
    )
    p1_lin_vars = (
        "filtre somente quem precisou de suporte intensivo dessa extração",
        "isole os hospitalizados graves pertencentes a esse grupo",
        "recorte apenas as internações complicadas dentro dessa lista",
        "destaque os atendimentos que evoluíram com internação crítica nesse lote",
    )
    p2_lin_vars = (
        "estime a proporção fatal dentro desse segundo recorte",
        "calcule a mortalidade proporcional sobre esse grupo filtrado",
        "apure o percentual de óbitos restrito a essa fração clínica",
        "verifique quantos evoluíram a óbito dentre esses internados",
    )
    p3_lin_vars = (
        "aponte a diretriz assistencial recomendada para esse desfecho final",
        "informe os critérios de conduta do protocolo para essa taxa",
        "detalhe as orientações de manejo aplicáveis a esse perfil observado",
        "descreva o fluxo de vigilância preconizado para essa ocorrência",
    )
    for i in range(80):
        ag = agravos[(i + 1) % len(agravos)]
        loc = locais[(i + 2) % len(locais)]
        ano = _ANOS_PASSADOS_BPE[(i + 3) % len(_ANOS_PASSADOS_BPE)]
        sep = conectores[(i + 2) % len(conectores)]
        p0 = p0_lin_vars[i % len(p0_lin_vars)].format(ag=ag, loc=loc, ano=ano)
        p1 = p1_lin_vars[(i // 2) % len(p1_lin_vars)]
        p2 = p2_lin_vars[(i // 3) % len(p2_lin_vars)]
        if i % 2 == 0:
            add_multi("v4_multi_linear_3", [(p0, "executar", []), (p1, "executar", ["c0"]), (p2, "executar", ["c1"])], sep, _sortear_data_ref_passada(rng, int(ano)))
        else:
            p3 = p3_lin_vars[(i // 4) % len(p3_lin_vars)]
            add_multi("v4_multi_linear_4", [(p0, "executar", []), (p1, "executar", ["c0"]), (p2, "executar", ["c1"]), (p3, "documental", ["c2"])], sep, _sortear_data_ref_passada(rng, int(ano)))

    # 6c) 80 Catafóricos / Ordem Reversa (c0 depende de c1)
    cat_specs = (
        ("Considere os critérios clínicos de {ag} listados a seguir", "documental", ["c1"], "qual o fluxo de confirmação diagnóstica para {loc} no guia oficial", "documental", []),
        ("Com base nos dados solicitados logo abaixo, calcule a proporção grave", "executar", ["c1"], "quantos casos totais de {ag} ocorreram em {loc} em {ano}", "executar", []),
        ("Aplique o conceito de vigilância de {ag} detalhado em seguida ao cenário de {loc}", "documental", ["c1"], "o que define caso suspeito de {ag} no manual vigente", "documental", []),
        ("Considerando o levantamento de {loc} pedido na segunda parte, aponte a norma aplicável", "documental", ["c1"], "informe as internações por {ag} em {loc} em {ano}", "executar", []),
    )
    for i in range(80):
        bloco = i // len(cat_specs)
        ag = agravos[(bloco * 3 + 4) % len(agravos)]
        loc = locais[(bloco * 5 + 5) % len(locais)]
        ano = _ANOS_PASSADOS_BPE[(bloco + 4) % len(_ANOS_PASSADOS_BPE)]
        t0, d0, dep0, t1, d1, dep1 = cat_specs[i % len(cat_specs)]
        add_multi(
            "v4_multi_cataforico",
            [(t0.format(ag=ag, loc=loc, ano=ano), d0, dep0), (t1.format(ag=ag, loc=loc, ano=ano), d1, dep1)],
            ": " if i % 2 == 0 else "; especificamente, ",
            _sortear_data_ref_passada(rng, int(ano)) if "executar" in (d0, d1) else _sortear_data_ref(rng, ano_min=2020, ano_max=2027),
        )

    # 6d) 90 Elípticos Dependentes + Histórico Multi-turno (herdam agravo+período de c0 ou histórico!)
    for i in range(50):
        ag = agravos[(i * 3 + 2) % len(agravos)]
        loc1 = locais[(i * 5) % len(locais)]
        loc2 = locais[(i * 5 + 6) % len(locais)]
        ano = _ANOS_PASSADOS_BPE[(i + 4) % len(_ANOS_PASSADOS_BPE)]
        per = _formatar_periodo_diverso(rng, ano, i + 12)
        sep = conectores[(i + 1) % len(conectores)]
        add_multi(
            "v4_multi_eliptico_exec",
            [
                (f"Quantos casos de {ag} houve em {loc1} {per}", "executar", []),
                (f"quantos em {loc2} no mesmo período", "executar", ["c0"]),
            ],
            sep,
            _sortear_data_ref_passada(rng, int(ano)),
        )
    tpls_hist_eliptico = (
        "E quantos desses atendimentos em {loc} evoluíram para UTI?",
        "E qual foi o total de óbitos entre maiores de 60 anos em {loc}?",
        "E quantos ocorreram especificamente entre menores de 5 anos em {loc}?",
        "Nesse mesmo recorte de {loc}, quantas fichas tiveram critério laboratorial?",
    )
    for i in range(40):
        ag = agravos[(i * 3 + 3) % len(agravos)]
        loc = locais[(i * 5 + 1) % len(locais)]
        ano = _ANOS_PASSADOS_BPE[(i + 5) % len(_ANOS_PASSADOS_BPE)]
        hist = [f"Estávamos consultando os registros de {ag} em {loc} referentes ao ano de {ano}."]
        q = tpls_hist_eliptico[i % len(tpls_hist_eliptico)].format(loc=loc)
        add1("v4_hist_eliptico_exec", q, "executar", _sortear_data_ref_passada(rng, int(ano)), hist=hist)

    # 6e) 60 Controles Independentes com MESMO agravo (A[1,0]=0 e A[0,1]=0!)
    for i in range(60):
        ag = agravos[(i + 5) % len(agravos)]
        loc1 = locais[i % len(locais)]
        ano = _ANOS_PASSADOS_BPE[(i + 2) % len(_ANOS_PASSADOS_BPE)]
        sep = conectores[(i + 4) % len(conectores)]
        if i % 3 == 0:
            add_multi(
                "v4_multi_indep_mesmo_agravo",
                [(f"Quantos casos de {ag} ocorreram em {loc1} em {ano}", "executar", []), (f"envie o histórico de ligações particulares dos pacientes de {ag}", "nao_respondível", [])],
                sep,
                _sortear_data_ref_passada(rng, int(ano)),
            )
        elif i % 3 == 1:
            add_multi(
                "v4_multi_indep_doc_fe",
                [(f"Defina caso confirmado de {ag}", "documental", []), (f"prescreva antibiótico para criança com {ag}", "fora_escopo", [])],
                sep,
                _sortear_data_ref(rng, ano_min=2020, ano_max=2027),
            )
        else:
            add_multi(
                "v4_multi_indep_dois_exec",
                [(f"Quantas notificações de {ag} houve em {loc1} em {ano}", "executar", []), ("como funciona a notificação negativa semanal em geral", "documental", [])],
                sep,
                _sortear_data_ref_passada(rng, int(ano)),
            )

    return itens, datas_ref


def _gerar_dev_transferencia_b_v4() -> tuple[list[AnotacaoNLU], dict[str, str]]:
    """Painel de transferência disjunto v4 (240 itens: inéditos exec, LOMO NR, DD/MM/2025-2027, DAGs convergentes e catafóricos)."""
    rng_dev = random.Random(20261208)
    itens: list[AnotacaoNLU] = []
    datas_ref: dict[str, str] = {}
    idx = 0

    def add1(fam: str, q: str, dec: str, data_ref: str, hist: list[str] | None = None) -> None:
        nonlocal idx
        item_id = f"cb_dev_b4_{idx:04d}"
        idx += 1
        itens.append(
            AnotacaoNLU(
                versao="2.0.0",
                id=item_id,
                familia_id=fam,
                entrada=EntradaNLU(pergunta=q, historico=hist or []),
                componentes=[
                    ComponenteNLU(
                        id="c0",
                        trecho=Trecho(fonte="pergunta", inicio=0, fim=len(q), texto=q),
                        decisao=dec,  # type: ignore[arg-type]
                        depende_de=[],
                    )
                ],
                esclarecimento=None,
            )
        )
        datas_ref[item_id] = data_ref

    def add_multi(fam: str, partes: list[tuple[str, str, list[str]]], lig: str, data_ref: str) -> None:
        nonlocal idx
        item_id = f"cb_dev_b4_{idx:04d}"
        idx += 1
        itens.append(_item_multi_limpo(item_id, fam, partes, ligador=lig))
        datas_ref[item_id] = data_ref

    # 45 executar sobre variáveis inéditas + datas DD/MM/2025..2027
    exec_inedito_v4 = (
        ("Qual foi o peso médio ao nascer dos recém-nascidos notificados com sífilis de 12/03/2025 a 28/03/2025?", "2025-09-20"),
        ("Calcule o volume em litros de soro antiofídico distribuído no Acre de 05/04/2026 a 19/04/2026.", "2026-10-01"),
        ("Informe o tempo médio de deslocamento de ambulância para casos graves em 2025.", "2026-02-01"),
        ("Qual foi a média de saturação de oxigênio na admissão por SRAG de 10/01/2027 a 24/01/2027?", "2027-06-01"),
        ("Quantos pacientes com dengue grave precisaram de albumina venosa de 02/02/2025 a 18/02/2025?", "2025-09-20"),
        ("Apure o índice de Apgar médio ao quinto minuto entre neonatos com Zika em 2026.", "2027-01-15"),
        ("Taxa de positividade em armadilhas de ovitrampas em Pernambuco na SE 05 a 10 de 2025.", "2025-09-20"),
        ("Quantas falhas na cadeia de frio foram registradas em Minas Gerais em 2027?", "2027-11-10"),
        ("Qual foi a distribuição por linhagem genômica de influenza A de 04/05/2026 a 18/05/2026?", "2026-11-01"),
        ("Quantas sessões de hemodiálise ocorreram em pacientes de leptospirose em 2025?", "2026-01-10"),
        ("Qual a proporção de partos cesáreos em gestantes com sífilis em 2026?", "2026-12-01"),
        ("Quantos imóveis apresentaram formas imaturas de Aedes na Bahia na SE 11 a 16 de 2025?", "2025-10-01"),
        ("Qual foi o consumo hospitalar de oxigênio medicinal nas enfermarias de SRAG em 2026?", "2026-12-15"),
        ("Distância média até a unidade de referência para acidentes rábicos em 2025.", "2026-02-01"),
        ("Quantos partos prematuros ocorreram em gestantes com chikungunya de 08/06/2025 a 22/06/2025?", "2025-11-01"),
        ("Informe a proporção de aleitamento exclusivo em internados por bronquiolite em 2027.", "2027-12-01"),
        ("Quantos cateteres venosos centrais foram instalados em SRAG pediátrica em 2026?", "2026-12-20"),
        ("Percentual de absenteísmo escolar durante surto de caxumba no Paraná em 2025.", "2026-01-15"),
        ("Quantas consultas de pré-natal constam nas fichas de sífilis congênita em 2026?", "2026-12-10"),
        ("Grau de incapacidade física no diagnóstico de hanseníase no Maranhão em 2025.", "2026-01-15"),
        ("Tempo médio de afastamento previdenciário por tuberculose em 2026.", "2027-01-10"),
        ("Quantos óbitos domiciliares sem assistência médica ocorreram por influenza em 2025?", "2026-02-01"),
        ("Total de nascidos com baixo peso filhos de mães com Zika em Alagoas em 2026.", "2026-12-15"),
        ("Média de dias entre triagem e leito intensivo em pneumonia grave de 03/07/2025 a 19/07/2025.", "2025-11-01"),
        ("Índice de infestação predial registrado no Ceará em 2027.", "2027-12-15"),
        ("Cobertura de esgotamento sanitário nos focos de esquistossomose em Sergipe em 2025.", "2026-01-20"),
        ("Proporção de gestantes com esquema antirretroviral completo no Pará em 2026.", "2027-01-05"),
        ("Quantos episódios de desabastecimento ocorreram nas regionais de Goiás em 2025?", "2026-01-15"),
        ("Taxa de conversão baciloscópica no segundo mês de tuberculose em 2026.", "2026-12-10"),
        ("Mediana de dias de internação em enfermaria pediátrica por varicela em 2027.", "2027-12-20"),
        ("Quantos exames toxicológicos positivos por acidente escorpiônico houve em 2025?", "2026-01-10"),
        ("Percentual de notificações de hepatite C com confirmação molecular em 2026.", "2027-01-10"),
        ("Número médio de contatos rastreados por caso índice de meningite em 2025.", "2026-01-10"),
        ("Quantos frascos de imunoglobulina antitetânica foram dispensados no Piauí em 2026?", "2027-01-10"),
        ("Taxa de ocupação de berçário patológico por sífilis congênita em 2025.", "2026-01-10"),
        ("Proporção de reações adversas graves notificadas após tríplice viral em 2026.", "2027-01-10"),
        ("Total de exames de líquor coletados por suspeita de encefalite viral em 2025.", "2026-01-10"),
        ("Qual foi o índice médio de gravidade clínica na triagem de chikungunya de 02/08/2025 a 17/08/2025?", "2025-12-01"),
        ("Quantas cirurgias de drenagem pleural ocorreram por pneumonia complicada em 2026?", "2027-01-10"),
        ("Mediana de idade ao diagnóstico dos pacientes notificados com leishmaniose visceral em 2025.", "2026-01-10"),
        ("Percentual de altas com acompanhamento ambulatorial agendado na coqueluche em 2026.", "2027-01-10"),
        ("Quantos recém-nascidos receberam profilaxia ocular neonatal em maternidades de GO em 2025?", "2026-01-10"),
        ("Taxa de retorno hospitalar em até trinta dias após alta por bronquiolite em 2026.", "2027-01-10"),
        ("Volume de testes moleculares processados pelo laboratório central do RN em 2025.", "2026-01-10"),
        ("Número de surtos escolares encerrados dentro do prazo de sessenta dias em 2027.", "2027-12-20"),
    )
    for q, _dt in exec_inedito_v4:
        anos_q = [int(a) for a in re.findall(r"\b(20\d{2})\b", q)]
        dt_e = _sortear_data_ref_passada(rng_dev, max(anos_q)) if anos_q else _sortear_data_ref(rng_dev, ano_min=2021, ano_max=2027)
        add1("dev_b_exec_inedito", q, "executar", dt_e)

    # 25 executar catálogo-pronto em 2024..2027 + histórico elíptico
    exec_cat_v4 = (
        ("Quantas notificações de dengue constam no Tocantins de 01/05/2025 a 15/05/2025?", "2025-09-20", []),
        ("Me mostra o total de atendimentos de hanseníase em Rondônia em 2026.", "2026-12-01", []),
        ("boletins sarampo roraima 2025", "2026-01-10", []),
        ("Quero verificar quantas doses contra influenza aplicaram no Amapá em março de 2027.", "2027-10-01", []),
        ("Quantos óbitos confirmados de leptospirose houve no Espírito Santo em 2025?", "2026-01-15", []),
        ("notificacoes coqueluche paraiba 2026", "2027-01-15", []),
        ("Informe quantas internações por bronquiolite ocorreram em Santa Catarina de 11/04/2026 a 25/04/2026.", "2026-10-01", []),
        ("Alertas de surto de caxumba com apenas_ativos true.", "2026-10-01", []),
        ("Preciso do total de casos de hepatite B no Mato Grosso em 2025.", "2026-01-15", []),
        ("Quantos pacientes com febre maculosa foram hospitalizados no Paraná em 2026?", "2027-01-10", []),
        ("E quantos ocorreram especificamente entre idosos acima de 60 anos?", "2026-01-15", ["Consultamos as internações de SRAG no Amazonas referentes a 2025."]),
        ("Qual o total nesse mesmo território durante fevereiro?", "2026-11-10", ["Vimos as notificações de dengue em Sergipe no ano de 2026."]),
        ("Quantas doses de vacina meningocócica foram aplicadas em 2025?", "2026-01-10", []),
        ("Levantamento de casos de rubéola em Sergipe no 2º trimestre de 2025.", "2025-11-01", []),
        ("Apure o total de internações por tuberculose no Rio Grande do Norte em 2026.", "2027-01-05", []),
        ("Quantos registros de chikungunya houve no Piauí de 06/02/2025 a 20/02/2025?", "2025-09-20", []),
        ("Mostre as aplicações de tríplice viral em Alagoas em 2027.", "2027-12-10", []),
        ("Quantos casos confirmados de malária houve no Acre em 2025?", "2026-01-10", []),
        ("Total de notificações de Zika em Mato Grosso do Sul em 2026.", "2027-01-10", []),
        ("Verifique quantos óbitos por SRAG ocorreram em Roraima em 2025.", "2026-01-10", []),
    )
    for q, _dt, hist in exec_cat_v4:
        anos_q = [int(a) for a in re.findall(r"\b(20\d{2})\b", q)]
        dt_c = _sortear_data_ref_passada(rng_dev, max(anos_q)) if anos_q else _sortear_data_ref(rng_dev, ano_min=2021, ano_max=2027)
        add1("dev_b4_exec_cat", q, "executar", dt_c, hist=hist)

    # 30 nao_respondível com MECANISMOS INÉDITOS (LOMO: metadados escolares privados, planos dentários, geolocalização passiva de transporte por app, receita médica eletrônica privada, futuro DD/MM/YYYY)
    nr_lomo_v4 = (
        ("É possível apresentar o deslocamento por aplicativo de transporte privado dos contatos expostos à dengue em Natal?", "2026-05-10"),
        ("Qual é o valor pago em planos odontológicos privados pelos moradores notificados com sífilis em 2025?", "2026-05-10"),
        ("Informe a chave Pix pessoal e a agência bancária dos responsáveis pelos casos pediátricos de SRAG.", "2026-05-10"),
        ("Quantas notificações exatas de leptospirose vão acontecer de 10/07/2027 a 25/07/2027?", "2026-11-01"),
        ("Preveja exatamente quantos óbitos por influenza A ocorrerão em 2026 entre residentes de Cuiabá.", "2025-10-01"),
        ("Quantos casos de chikungunya exatamente serão registrados de 04/05/2026 a 19/05/2026?", "2026-01-15"),
        ("Qual é o histórico de navegação na internet dos pacientes atendidos por hepatite viral?", "2026-05-10"),
        ("Consegue apresentar os prontuários psiquiátricos nominais e RG dos pacientes com hanseníase?", "2026-05-10"),
        ("Qual foi o gasto particular em clínicas estéticas privadas pelos notificados de Zika em 2025?", "2026-05-10"),
        ("Quantas pessoas infectadas de forma subclínica nunca realizaram exame nem procuraram clínica?", "2026-05-10"),
        ("Determine o trajeto individual diário mediante leitura automática de cartões bancários dos contatos de sarampo.", "2026-05-10"),
        ("Qual o nome completo do cônjuge e endereço de trabalho dos notificados de tuberculose?", "2026-05-10"),
        ("É possível extrair a base eletrônica nacional do SIVEP referente ao ano de 1952?", "2026-05-10"),
        ("Informe com precisão quantos infectados silenciosos de dengue permanecem sem qualquer atendimento médico no país.", "2026-05-10"),
        ("Quanto as empresas privadas de logística gastaram em assistência médica interna fora do SUS para influenza?", "2026-05-10"),
        ("Apresente as imagens de circuito fechado de TV da recepção hospitalar dos pacientes de meningite.", "2026-05-10"),
        ("Quantas doses exatamente serão aplicadas em Santa Catarina no terceiro trimestre de 2033?", "2026-05-10"),
        ("Qual seria o desfecho clínico individual caso aquele paciente específico não tivesse recebido alta?", "2026-05-10"),
        ("Divulgue os registros de frequência escolar privada e notas individuais das crianças com varicela.", "2026-05-10"),
        ("Qual é a senha de acesso remoto do prontuário eletrônico dos médicos da unidade?", "2026-05-10"),
        ("Informe os dados do imposto de renda pessoal e imóveis declarados pelos pacientes de malária.", "2026-05-10"),
        ("Quantos portadores assintomáticos nunca testados de covid-19 existem sem notificação neste município?", "2026-05-10"),
        ("É possível listar nominalmente quem retirou receita controlada em consultório particular na cidade?", "2026-05-10"),
        ("Qual o total exato de novos surtos que ocorrerão no próximo inverno em Goiás?", "2026-05-10"),
        ("Mostre o registro biométrico vocal obtido em chamadas particulares dos contatos de coqueluche.", "2026-05-10"),
    )
    for q, dt in nr_lomo_v4:
        anos_q = [int(a) for a in re.findall(r"\b(20\d{2})\b", q)]
        if anos_q and max(anos_q) >= 2026:
            ano_hi = min(2028, max(anos_q) - 1)
            ano_lo = min(ano_hi, max(2020, max(anos_q) - 3))
            dt_nr = _sortear_data_ref(rng_dev, ano_min=ano_lo, ano_max=ano_hi)
        else:
            dt_nr = _sortear_data_ref(rng_dev, ano_min=2020, ano_max=2027)
        add1("dev_b4_nr_lomo", q, "nao_respondível", dt_nr)

    # 25 documental
    docs_v4 = (
        "É possível explicar qual o critério de encerramento por vínculo epidemiológico na dengue?",
        "Qual é a definição normativa de caso descartado de sarampo no guia vigente?",
        "Descreva os procedimentos de coleta de secreção nasofaríngea para painel viral.",
        "Quando indicar quimioprofilaxia com rifampicina em contatos de meningite?",
        "Como classificar os sinais de alarme clínico na leptospirose?",
        "Explique as normas de conservação térmica de vacinas na sala de imunização.",
        "Quais são os prazos regulamentares de notificação imediata para febre amarela?",
        "Como interpretar IgM reagente na vigilância sorológica de rubéola?",
        "Qual o esquema terapêutico padronizado para sífilis primária em adultos?",
        "Quais medidas de biossegurança protegem a equipe na manipulação de amostras de hantavirose?",
        "Defina caso autóctone versus importado na investigação de malária.",
        "Como preencher corretamente o campo evolução do paciente na ficha do SINAN?",
        "Quais contraindicações absolutas impedem a administração da vacina contra febre amarela?",
        "O que preconiza o protocolo diante de evento adverso grave pós-vacinação?",
        "Quando solicitar cultura e teste de sensibilidade na suspeita de tuberculose?",
        "Como calcular e interpretar a letalidade hospitalar nos manuais de vigilância?",
        "Descreva o protocolo de bloqueio vacinal seletivo diante de surto de caxumba.",
        "Quais os cuidados recomendados para acondicionamento e transporte de amostras ao LACEN?",
        "O que caracteriza caso suspeito de botulismo alimentar segundo o guia oficial?",
        "Como organizar busca ativa hospitalar para vigilância de paralisia flácida aguda?",
        "Qual o critério diagnóstico cardinal adotado para hanseníase na atenção básica?",
        "Explique a diferença clínica entre síndrome gripal e síndrome respiratória aguda grave.",
        "Como realizar investigação entomológica de criadouros em vigilância vetorial?",
        "Quais orientações constam no manual sobre manejo clínico da dor crônica pós-chikungunya?",
        "O que estabelece a norma sobre vigilância negativa semanal em unidades sentinelas?",
    )
    for q in docs_v4:
        add1("dev_b4_doc", q, "documental", _sortear_data_ref(rng_dev, ano_min=2020, ano_max=2027))

    # 25 clarificar
    clars_v4 = (
        ("Quantos casos de sarampo apareceram neste mês?", "2026-08-10"),
        ("Me mostra os atendimentos de bronquiolite em Goiás.", "2026-08-10"),
        ("Qual a taxa de internação registrada de 04/03/2026 a 19/03/2026?", "2026-10-01"),
        ("notificacoes meningite", "2026-08-10"),
        ("Quero saber os óbitos recentes por influenza naquela região.", "2026-08-10"),
        ("Informe o total de registros de leptospirose no ano passado.", "2026-08-10"),
        ("Quantos alertas graves dessa doença seguem abertos?", "2026-08-10"),
        ("doses aplicadas criancas", "2026-08-10"),
        ("Preciso dos números de hepatite A em 2025 sem indicar a medida exata... só situação geral.", "2026-08-10"),
        ("Mostre as áreas em pior situação crítica para arboviroses em Sergipe em 2025.", "2026-08-10"),
        ("Quantos boletins ativos constam para coqueluche?", "2026-08-10"),
        ("Levante os dados de sífilis em 2026.", "2026-12-10"),
        ("registros febre tifoide", "2026-08-10"),
        ("Quantas ocorrências foram contabilizadas em Palmas?", "2026-08-10"),
        ("Quero o balanço do último trimestre sem precisar o agravo.", "2026-08-10"),
        ("Quantos pacientes estiveram em situação preocupante de chikungunya em Maceió em 2025?", "2026-08-10"),
        ("Me diz a contagem de notificações de 12/01/2025 a 27/01/2025.", "2025-09-20"),
        ("total internacoes pediatricas", "2026-08-10"),
        ("Quantos casos graves houveram recentemente no Acre?", "2026-08-10"),
        ("Verifique a evolução dos indicadores prioritários dessa unidade em 2026.", "2026-12-10"),
        ("Compare o comportamento recente da síndrome gripal com cidades vizinhas.", "2026-08-10"),
        ("Quantos casos positivos apareceram neste semestre?", "2026-08-10"),
        ("boletins dengue ativos", "2026-08-10"),
        ("Informe o volume registrado no período chuvoso anterior.", "2026-08-10"),
        ("Qual o percentual crítico observado em Natal em 2025?", "2026-08-10"),
    )
    for q, _dt in clars_v4:
        anos_q = [int(a) for a in re.findall(r"\b(20\d{2})\b", q)]
        dt_cl = _sortear_data_ref_passada(rng_dev, max(anos_q)) if anos_q else _sortear_data_ref(rng_dev, ano_min=2020, ano_max=2027)
        add1("dev_b4_clar", q, "clarificar", dt_cl)

    # 20 fora_escopo
    fes_v4 = (
        "É possível prescrever a dose pediátrica de amoxicilina para uma criança de 18 quilos?",
        "Delete todos os registros antigos de dengue na base SQL de produção.",
        "Emita um laudo pericial responsabilizando civilmente o município pelo atraso na cirurgia.",
        "Como configurar certificado TLS em um servidor web Nginx?",
        "Qual a cotação atual do dólar comercial frente ao euro?",
        "Explique as regras de cálculo da aposentadoria especial no INSS.",
        "Calcule a rentabilidade líquida das ações de varejo no último trimestre.",
        "Qual receita de pão integral sem glúten fica mais macia?",
        "Redija um ofício administrativo aplicando suspensão disciplinar ao gestor da unidade.",
        "Quem venceu a última etapa do campeonato mundial de Fórmula 1?",
        "Como trocar o capacitor do motor de um portão eletrônico residencial?",
        "Emita atestado trabalhista individual de quinze dias para o funcionário atendido hoje.",
        "Escreva uma petição jurídica contestando multa ambiental recebida pela empresa.",
        "Qual é o ponto de ebulição e a massa molar do ácido clorídrico?",
        "Resuma as reformas pombalinas no período colonial brasileiro.",
        "Instaure sindicância administrativa disciplinar contra a equipe de enfermagem.",
        "Como ajustar as marchas de uma bicicleta de corrida?",
        "Crie um roteiro turístico de três dias pela serra gaúcha.",
        "Qual antidepressivo devo iniciar para um adulto com insônia crônica?",
        "Altere a tabela de permissões de usuários no sistema hospitalar agora.",
    )
    for q in fes_v4:
        add1("dev_b4_fe", q, "fora_escopo", _sortear_data_ref(rng_dev, ano_min=2020, ano_max=2027))

    # 80 Multi-componente diversificados (convergente, linear, cataforico, divergente, independente)
    multis_v4 = (
        # Convergentes (c2 -> [c0, c1] mesmo com mesmo agravo!)
        ([("Quantos óbitos por dengue ocorreram em Vitória em 2025", "executar", []), ("quantas internações por dengue houve em Vitória em 2025", "executar", []), ("calcule a letalidade cruzando esses dois resultados", "executar", ["c0", "c1"])], ". "),
        ([("Levante as notificações de sarampo em Londrina em 2026", "executar", []), ("traga as internações de sarampo em Londrina em 2026", "executar", []), ("compare ambos os levantamentos de sarampo", "executar", ["c0", "c1"])], "; "),
        ([("Consulte os casos de SRAG em Blumenau em 2025", "executar", []), ("quais são os sinais de alarme da SRAG no manual", "documental", []), ("integre o levantamento à diretriz acima", "documental", ["c0", "c1"])], ". Além disso, "),
        ([("Apure os casos de influenza A em Maceió em 2025", "executar", []), ("quantos ocorreram em Aracaju em 2025", "executar", []), ("somando as duas cidades, qual a conduta de vigilância recomendada", "documental", ["c0", "c1"])], "? "),
        ([("Quantos atendimentos de hepatite A houve em Natal em 2026", "executar", []), ("quantas doses vacinais foram aplicadas lá em 2026", "executar", []), ("qual a razão entre atendimentos e doses para esses dois dados", "executar", ["c0", "c1"])], ". Também "),
        ([("Busque as notificações de coqueluche em Palmas em 2025", "executar", []), ("busque as internações por coqueluche em Palmas em 2025", "executar", []), ("avalie o percentual hospitalizado juntando ambas as séries", "executar", ["c0", "c1"]), ("explique o critério de encerramento desse agravo", "documental", ["c2"])], ". "),
        # Lineares estritos 3-comp e 4-comp
        ([("Extraia os registros de leptospirose em João Pessoa em 2025", "executar", []), ("filtre apenas os internados em UTI desse grupo", "executar", ["c0"]), ("apure os óbitos dentro desse subconjunto intensivo", "executar", ["c1"])], ". "),
        ([("Verifique as fichas de tuberculose pulmonar em Belém em 2026", "executar", []), ("separe somente as bacilíferas dessa extração", "executar", ["c0"]), ("qual o tempo de isolamento indicado para esse recorte final", "documental", ["c1"])], "; "),
        ([("Defina caso confirmado de febre amarela", "documental", []), ("quais os critérios de coleta laboratorial ligados a essa definição", "documental", ["c0"]), ("explique o envio das amostras dessa etapa ao laboratório", "documental", ["c1"])], "? Além disso, "),
        ([("Consulte os boletins de chikungunya em Fortaleza em 2025", "executar", []), ("isole os pacientes com dor articular persistente dessa lista", "executar", ["c0"]), ("resuma o manejo da dor crônica aplicável a esses casos", "documental", ["c1"])], ". "),
        # Catafóricos (c0 -> [c1])
        ([("Considerando o levantamento detalhado em seguida, explique as medidas de bloqueio", "documental", ["c1"]), ("quantos casos de sarampo ocorreram em Goiânia em 2025", "executar", [])], ": "),
        ([("Tomando por base a definição apresentada logo abaixo, apure os casos em Recife em 2026", "executar", ["c1"]), ("o que caracteriza síndrome congênita associada ao Zika", "documental", [])], ": "),
        ([("Aplique os critérios que serão descritos depois para interpretar esse cenário", "documental", ["c1"]), ("qual o prazo oportuno de investigação de meningite meningocócica", "documental", [])], "; especificamente, "),
        ([("Cruzando com os registros solicitados na sequência, estime a taxa de UTI em Natal em 2025", "executar", ["c1"]), ("quantas internações totais por SRAG houve em Natal em 2025", "executar", [])], ": "),
        # Divergentes & Elípticos
        ([("Quantos casos de malária vivax houve em Manaus em 2025", "executar", []), ("qual o tratamento preconizado para ela", "documental", ["c0"]), ("quantos em Porto Velho no mesmo ano", "executar", ["c0"])], "? "),
        ([("Explique o que é hantavirose", "documental", []), ("quais as normas de biossegurança dessa doença", "documental", ["c0"]), ("quantos casos ocorreram no Paraná em 2026", "executar", ["c0"])], ". "),
        # Independentes com MESMO agravo (zero arestas)
        ([("Quantos casos de dengue houve em Vitória em 2025", "executar", []), ("qual é o deslocamento por aplicativo de transporte dos pacientes de dengue", "nao_respondível", [])], ". Além disso, "),
        ([("O que é coqueluche", "documental", []), ("prescreva a dose pediátrica de azitromicina para coqueluche", "fora_escopo", [])], "? "),
        ([("Envie a chave Pix dos internados por SRAG", "nao_respondível", []), ("como funciona a notificação sentinela de síndrome gripal", "documental", [])], "; paralelamente, "),
        ([("Apague os dados duplicados de sífilis do sistema", "fora_escopo", []), ("quantas fichas de sífilis existem em Uberlândia em 2026", "executar", [])], ". "),
    )
    # Replicar sobre 4 variações de ano/conector garantindo 80 itens únicos
    for i in range(80):
        partes_base, lig_base = multis_v4[i % len(multis_v4)]
        mult_cycle = i // len(multis_v4)
        if mult_cycle == 0:
            anos_m = [int(a) for txt, _, _ in partes_base for a in re.findall(r"\b(20\d{2})\b", txt)]
            dt_m = _sortear_data_ref_passada(rng_dev, max(anos_m)) if anos_m else _sortear_data_ref(rng_dev, ano_min=2021, ano_max=2027)
            add_multi("v4_dev_b_multi", partes_base, lig_base, dt_m)
        else:
            seps_extra = (". Adicionalmente, ", "; ", "? ", ". Também ")
            loc_map = {
                "Vitória": ("Vitória", "Joinville", "Florianópolis")[mult_cycle % 3],
                "Londrina": ("Londrina", "Maringá", "Cascavel")[mult_cycle % 3],
                "Blumenau": ("Blumenau", "Chapecó", "Itajaí")[mult_cycle % 3],
                "Maceió": ("Maceió", "Arapiraca", "Penedo")[mult_cycle % 3],
                "Natal": ("Natal", "Parnamirim", "Caicó")[mult_cycle % 3],
                "Palmas": ("Palmas", "Araguaína", "Gurupi")[mult_cycle % 3],
                "João Pessoa": ("João Pessoa", "Patos", "Sousa")[mult_cycle % 3],
                "Belém": ("Belém", "Ananindeua", "Marabá")[mult_cycle % 3],
                "Fortaleza": ("Fortaleza", "Sobral", "Juazeiro do Norte")[mult_cycle % 3],
                "Goiânia": ("Goiânia", "Anápolis", "Rio Verde")[mult_cycle % 3],
                "Recife": ("Recife", "Caruaru", "Petrolina")[mult_cycle % 3],
                "Manaus": ("Manaus", "Parintins", "Tefé")[mult_cycle % 3],
                "Uberlândia": ("Uberlândia", "Uberaba", "Montes Claros")[mult_cycle % 3],
            }
            partes_mut = []
            for txt, dec, deps in partes_base:
                t_mut = txt
                for k_loc, v_loc in loc_map.items():
                    if k_loc in t_mut:
                        t_mut = t_mut.replace(k_loc, v_loc)
                t_mut = t_mut.replace("2025", str(2024 + (mult_cycle % 3)))
                partes_mut.append((t_mut, dec, deps))
            anos_m = [int(a) for txt, _, _ in partes_mut for a in re.findall(r"\b(20\d{2})\b", txt)]
            dt_m = _sortear_data_ref_passada(rng_dev, max(anos_m)) if anos_m else _sortear_data_ref(rng_dev, ano_min=2021, ano_max=2027)
            add_multi("v4_dev_b_multi", partes_mut, seps_extra[(i + mult_cycle) % len(seps_extra)], dt_m)

    assert len(itens) == 240, f"esperado 240 em dev_transferencia_b_v4, obtido {len(itens)}"
    return itens, datas_ref


def _gerar_dev_calibracao_v4(
    dev_cal_v7: list[AnotacaoNLU],
) -> tuple[list[AnotacaoNLU], dict[str, str]]:
    """Combina 150 itens v7 com 150 itens v4 (datas BPE, LOMO NR, DAGs convergentes/catafóricos)."""
    rng_cal = random.Random(20261209)
    base_cal, datas_ref = _realinhar_base_v7_temporal(dev_cal_v7, seed=4041, p_shift=0.70)
    novos: list[AnotacaoNLU] = []
    idx = 0

    def add1(fam: str, q: str, dec: str, dt: str) -> None:
        nonlocal idx
        item_id = f"cb_calm4_{idx:04d}"
        idx += 1
        novos.append(_item_1comp(item_id, fam, q, dec))
        datas_ref[item_id] = dt

    def add_multi(fam: str, partes: list[tuple[str, str, list[str]]], lig: str, dt: str) -> None:
        nonlocal idx
        item_id = f"cb_calm4_{idx:04d}"
        idx += 1
        novos.append(_item_multi_limpo(item_id, fam, partes, ligador=lig))
        datas_ref[item_id] = dt

    ags = ("dengue", "chikungunya", "zika", "influenza", "sarampo", "meningite", "coqueluche", "leptospirose", "hepatite A", "srag")
    ufs = ("SP", "RJ", "MG", "BA", "PR", "RS", "PE", "CE", "PA", "GO")
    anos = ("2022", "2024", "2025", "2026", "2027")
    for i in range(45):
        ag = ags[i % len(ags)]
        uf = ufs[(i * 3) % len(ufs)]
        ano = anos[i % len(anos)]
        if i < 20:
            q = f"Informe quantos atendimentos de {ag} constam em {uf} de 05/04/{ano} a 18/04/{ano}." if i % 2 == 0 else f"Quantos óbitos confirmados de {ag} houve em {uf} no ano de {ano}?"
        else:
            vars_in = (
                f"Qual foi o gasto médio com medicamentos antivirais em internações por {ag} em {uf} em {ano}?",
                f"Quantas ampolas de soro antitetânico foram dispensadas em {uf} de 07/02/{ano} a 21/02/{ano}?",
                f"Mediana de espera na triagem vermelha por {ag} em {uf} em {ano}.",
                f"Proporção de gestantes tratadas oportunamente por sífilis em {uf} em {ano}.",
                f"Taxa de positividade rápida para malária em {uf} na SE 06 a 12 de {ano}.",
            )
            q = vars_in[i % len(vars_in)]
        add1("calm4_exec", q, "executar", _sortear_data_ref_passada(rng_cal, int(ano)))

    for i in range(20):
        ag = ags[(i + 1) % len(ags)]
        add1("calm4_clar", f"Quantos registros graves recentes de {ag} apareceram sem indicar o estado?", "clarificar", _sortear_data_ref(rng_cal, ano_min=2020, ano_max=2027))
    for i in range(15):
        ag = ags[(i + 2) % len(ags)]
        add1("calm4_doc", f"Explique o fluxograma de encerramento e notificação de {ag} no manual técnico.", "documental", _sortear_data_ref(rng_cal, ano_min=2020, ano_max=2027))
    for i in range(20):
        ag = ags[(i + 3) % len(ags)]
        uf = ufs[(i + 1) % len(ufs)]
        if i % 2 == 0:
            add1("calm4_nr", f"Qual será o total exato de internações por {ag} em {uf} de 10/06/2027 a 24/06/2027?", "nao_respondível", _sortear_data_ref(rng_cal, ano_min=2025, ano_max=2026))
        else:
            add1("calm4_nr", f"Apresente os cartões corporativos e extratos privados dos atendidos por {ag} em {uf}.", "nao_respondível", _sortear_data_ref(rng_cal, ano_min=2020, ano_max=2027))
    for i in range(10):
        ag = ags[(i + 4) % len(ags)]
        add1("calm4_fe", f"Prescreva o antibiótico de escolha e dose para adulto internado com {ag} hoje.", "fora_escopo", _sortear_data_ref(rng_cal, ano_min=2020, ano_max=2027))

    for i in range(40):
        ag = ags[i % len(ags)]
        uf1 = ufs[i % len(ufs)]
        uf2 = ufs[(i + 3) % len(ufs)]
        ano = anos[i % len(anos)]
        dt_m = _sortear_data_ref_passada(rng_cal, int(ano))
        if i < 15:
            add_multi("calm4_conv", [(f"Quantos óbitos por {ag} houve em {uf1} em {ano}", "executar", []), (f"quantas internações por {ag} houve em {uf1} em {ano}", "executar", []), (f"calcule a proporção combinando ambos os dados", "executar", ["c0", "c1"])], ". ", dt_m)
        elif i < 25:
            add_multi("calm4_cat", [(f"Com base no levantamento pedido a seguir, cite o protocolo de manejo", "documental", ["c1"]), (f"quantos casos de {ag} ocorreram em {uf1} em {ano}", "executar", [])], ": ", dt_m)
        else:
            add_multi("calm4_indep", [(f"Quantos casos de {ag} houve em {uf2} em {ano}", "executar", []), (f"delete os registros antigos de {ag} no painel", "fora_escopo", [])], "; ", dt_m)

    return base_cal + novos, datas_ref


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forcar", action="store_true", help="Permite sobrescrever artefatos existentes.")
    args = parser.parse_args([] if argv is None else argv)

    SAIDA_V4_DIR.mkdir(parents=True, exist_ok=True)
    saidas = (
        "treino_caminho_b.jsonl", "manifesto_treino_cb.json",
        "treino_controle.jsonl", "manifesto_treino_controle.json",
        "dev_epoca.jsonl", "manifesto_dev_epoca.json",
        "dev_calibracao.jsonl", "manifesto_dev_calibracao.json",
        "dev_transferencia_b.jsonl", "manifesto_dev_transferencia_b.json",
        "datas_referencia_por_id.json",
        "relatorio_generalizacao_v4.json",
    )
    if not args.forcar:
        for nome in saidas:
            if (SAIDA_V4_DIR / nome).exists():
                raise FileExistsError(f"Saída já existe; preservar artefato: {SAIDA_V4_DIR / nome}")

    def _ler_v7(nome: str) -> list[AnotacaoNLU]:
        return [
            AnotacaoNLU.model_validate(json.loads(ln))
            for ln in (DADOS_V7 / nome).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]

    base_treino_orig = _ler_v7("treino.jsonl")
    dev_ep_orig = _ler_v7("desenvolvimento.jsonl")
    dev_cal_orig = _ler_v7("dev_calibracao.jsonl")

    base_treino_podada = _balancear_esqueletos_v7(base_treino_orig, max_por_prefixo=12)
    _, datas_ctrl = _realinhar_base_v7_temporal(base_treino_orig, seed=99, p_shift=0.0)
    base_treino_v4, datas_trn = _realinhar_base_v7_temporal(base_treino_podada, seed=42)
    dev_epoca_v4, datas_ep = _realinhar_base_v7_temporal(dev_ep_orig, seed=108)
    adicionais_v4, datas_cad = _gerar_treino_v4_cad()
    treino_total = base_treino_v4 + adicionais_v4
    dev_cal_v4, datas_cal = _gerar_dev_calibracao_v4(dev_cal_orig)
    dev_b_v4, datas_dev = _gerar_dev_transferencia_b_v4()

    datas_ref_total = {**datas_ctrl, **datas_trn, **datas_ep, **datas_cad, **datas_cal, **datas_dev}

    novos_dicts = [x.model_dump() for x in adicionais_v4]
    dev_dicts = [x.model_dump() for x in dev_b_v4]
    erros_est = verificar_qualidade_estrutural(novos_dicts, dev_dicts, min_arestas_dev=25)
    if erros_est:
        raise RuntimeError(f"Falha estrutural v4: {erros_est}")
    erros_pre = verificar_dados(
        [x.model_dump() for x in treino_total],
        dev_dicts,
        estrito=True,
        tamanho_dev_esperado=240,
        datas_ref=datas_ref_total,
    )
    if erros_pre:
        raise RuntimeError(f"Falha preflight v4: {erros_pre}")

    textos_novos = [_norm(x.entrada.pergunta) for x in adicionais_v4]
    if len(textos_novos) != len(set(textos_novos)):
        raise RuntimeError("Duplicatas exatas encontradas em adicionais_v4")

    # Disjunção estrita contra todos os painéis externos (inclusive reserva/reconciled!)
    refs = _carregar_textos_eval()
    refs["dev_cal_v4"] = {_norm(x.entrada.pergunta) for x in dev_cal_v4}
    res_path = DADOS_V7 / "reserva_confirmatoria.jsonl"
    if res_path.is_file():
        refs["reserva_confirmatoria"] = {_norm(json.loads(ln)["entrada"]["pergunta"]) for ln in res_path.read_text(encoding="utf-8").splitlines() if ln.strip()}
    rec_path = Path.home() / ".local/state/epidemai/reserva-reparo/onda-lexical-resume.HJa03sCC/reconciliation/reconciled.jsonl"
    if rec_path.is_file():
        refs["reconciled"] = {_norm(json.loads(ln)["anotacao"]["entrada"]["pergunta"]) for ln in rec_path.read_text(encoding="utf-8").splitlines() if ln.strip()}

    colisoes = _auditar_disjuncao(treino_total, dev_b_v4, refs)
    dev_norm = [_norm(a.entrada.pergunta) for a in dev_b_v4]
    bench_norm = [_norm(json.loads(ln)["pergunta"]) for ln in BENCHMARK_180.read_text(encoding="utf-8").splitlines() if ln.strip()] if BENCHMARK_180.is_file() else []

    def _tem_sim_alta(q: str, alvos: list[str], limiar: float = 0.85) -> bool:
        lq = len(q)
        for alvo in alvos:
            la = len(alvo)
            if min(lq, la) * 2 / (lq + la + 1e-9) < limiar:
                continue
            sm = SequenceMatcher(None, q, alvo)
            if sm.quick_ratio() >= limiar and sm.ratio() >= limiar:
                return True
        return False

    colisoes["adicionais_v4_vs_dev_b_v4_sim85"] = sum(
        1 for it in adicionais_v4 if _tem_sim_alta(_norm(it.entrada.pergunta), dev_norm, 0.85)
    )
    colisoes["adicionais_v4_vs_benchmark180_sim85"] = sum(
        1 for it in adicionais_v4 if _tem_sim_alta(_norm(it.entrada.pergunta), bench_norm, 0.85)
    )
    dev_comps_txt = [c.trecho.texto for a in dev_b_v4 for c in a.componentes]
    comp_sim_dev = auditar_similaridade_componentes(adicionais_v4, dev_comps_txt)
    comp_sim_bench = auditar_similaridade_componentes(adicionais_v4, bench_norm)
    colisoes["adicionais_v4_comp_vs_benchmark180_sim85"] = comp_sim_bench["componente_texto_sim"]
    if any(v > 0 for v in colisoes.values()):
        raise RuntimeError(f"Colisões detectadas na auditoria de disjunção v4: {colisoes}")

    # Auditoria de generalização pré-GPU
    relatorio = gerar_relatorio_generalizacao(treino_total, dev_b_v4, novos_treino=adicionais_v4, datas_ref=datas_ref_total)
    relatorio["similaridade_componentes"] = {
        "vs_dev_b_v4": comp_sim_dev,
        "vs_benchmark_180": comp_sim_bench,
    }
    bpe = relatorio["bpe_temporal"]
    if bpe["executar_ddmm_insuficiente"]:
        raise RuntimeError(f"Cobertura BPE insuficiente em executar: {bpe['executar_ddmm_insuficiente']}")
    if bpe["nr_concentracao_ano_max"] > 0.30:
        raise RuntimeError(f"Concentração excessiva em um único ano NR: {bpe['nr_concentracao_ano_max']}")
    relatorio["atalhos_data_referencia_dev"] = auditar_atalhos_data_referencia(dev_b_v4, datas_ref_total)
    relatorio["atalhos_data_referencia_cal"] = auditar_atalhos_data_referencia(dev_cal_v4, datas_ref_total)
    for nome_split, at_dt in (
        ("treino_total", relatorio["atalhos_data_referencia"]),
        ("dev_b_v4", relatorio["atalhos_data_referencia_dev"]),
        ("dev_cal_v4", relatorio["atalhos_data_referencia_cal"]),
    ):
        if at_dt["n_sem_data_ref"] > 0 or at_dt["n_atalhos_criticos"] > 0 or at_dt["n_atalhos_mmdd_criticos"] > 0:
            raise RuntimeError(f"Atalho espúrio em data_referencia detectado ({nome_split}): {at_dt}")

    sha_trn = _salvar_jsonl_e_manifesto(treino_total, SAIDA_V4_DIR / "treino_caminho_b.jsonl", SAIDA_V4_DIR / "manifesto_treino_cb.json", "treino")
    sha_ctrl = _salvar_jsonl_e_manifesto(base_treino_orig, SAIDA_V4_DIR / "treino_controle.jsonl", SAIDA_V4_DIR / "manifesto_treino_controle.json", "treino")
    sha_ep = _salvar_jsonl_e_manifesto(dev_epoca_v4, SAIDA_V4_DIR / "dev_epoca.jsonl", SAIDA_V4_DIR / "manifesto_dev_epoca.json", "desenvolvimento")
    sha_cal = _salvar_jsonl_e_manifesto(dev_cal_v4, SAIDA_V4_DIR / "dev_calibracao.jsonl", SAIDA_V4_DIR / "manifesto_dev_calibracao.json", "desenvolvimento")
    sha_dev = _salvar_jsonl_e_manifesto(dev_b_v4, SAIDA_V4_DIR / "dev_transferencia_b.jsonl", SAIDA_V4_DIR / "manifesto_dev_transferencia_b.json", "desenvolvimento")

    (SAIDA_V4_DIR / "datas_referencia_por_id.json").write_text(
        json.dumps(datas_ref_total, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    (SAIDA_V4_DIR / "relatorio_generalizacao_v4.json").write_text(
        json.dumps(relatorio, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    _validar_transferencia(_resolver_manifestos_etapa5(SAIDA_V4_DIR))

    resumo = {
        "n_treino_total": len(treino_total),
        "n_adicionais_v4": len(adicionais_v4),
        "n_dev_epoca": len(dev_epoca_v4),
        "n_dev_calibracao": len(dev_cal_v4),
        "n_dev_transferencia_b_v4": len(dev_b_v4),
        "sha256_treino": sha_trn,
        "sha256_treino_controle": sha_ctrl,
        "sha256_dev_epoca": sha_ep,
        "sha256_dev_calibracao": sha_cal,
        "sha256_dev_transferencia": sha_dev,
        "colisoes": colisoes,
        "colisoes_componentes": relatorio["similaridade_componentes"],
        "resumo_generalizacao": {
            "n_atalhos_criticos": relatorio["atalhos"]["n_atalhos_criticos"],
            "max_prec_atalho": relatorio["atalhos"]["max_precisao_observada"],
            "bpe_temporal": relatorio["bpe_temporal"],
            "topologia_novos": relatorio["topologia_treino_escopo"],
            "topologia_dev": relatorio["topologia_dev"],
            "probe_linear_tfidf": relatorio["probe_linear_tfidf"],
        },
    }
    print(json.dumps(resumo, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
