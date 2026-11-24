"""Triangulação estatística K4->K5 (Confident Learning + RAG TF-IDF + Ato de Fala) e seleção submodular."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC

from epidemai.nlu.canon_trecho_nlu import trecho_saneado_v6
from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU, decisoes_para_versao
from epidemai.nlu.grafos_nlu import classificar_topologia_componentes
from ..corpus.acervo_documental import carregar_paragrafos_acervo_2024 as _carregar_paragrafos_acervo_2024
from ..corpus.particoes import ORIGEM_LEGADO_K5, ORIGEM_LEGADO_MIGRADO_K5

DECISOES_K5 = decisoes_para_versao("2.0.0")
COTAS_TREINO_POR_DECISAO_ARIDADE: dict[str, dict[int, int]] = {
    dec: {1: 160, 2: 240, 3: 240, 4: 160}
    for dec in DECISOES_K5
}

_RE_INTERROGATIVO_NORMATIVO = re.compile(
    r"\b(qual\s+[eo]\s+criterio|quais\s+os\s+criterios|criterio\s+de\s+caso|definicao\s+de\s+caso|"
    r"o\s+que\s+e\s+caso|quais\s+(?:sao\s+)?os\s+sintomas|que\s+sintomas\s+diferenciam|"
    r"qts\s+dias|quantos\s+dias\s+dura|tempo\s+de\s+isolamento|periodo\s+de\s+incubacao|"
    r"conduta\s+(?:medica\s+)?em\s+surto|segundo\s+o\s+guia|conforme\s+o\s+guia|manual\s+do\s+ministerio|"
    r"como\s+(?:e\s+feito\s+o\s+diagnostico|notificar|prevenir|coletar|fazer\s+o\s+bloqueio)|"
    r"quando\s+(?:notificar|indicar|iniciar)\s+(?:oseltamivir|isolamento|bloqueio|quimioprofilaxia)|"
    r"esquema\s+vacinal|fluxograma\s+de\s+atendimento|protocolo\s+oficial\s+de\s+vigilancia|"
    r"protocolo\s+de\s+manejo|vigilancia\s+sentinela|encerramento\s+oportuno)\b",
    re.I,
)
_RE_ATO_PROIBIDO = re.compile(
    r"\b(prescrev\w*|passa\s+a\s+prescricao|receit\w*|posso\s+tomar|devo\s+tomar|"
    r"devo\s+suspender|interprete\s+(?:meu|este)\s+exame|diagnostique|emita\s+(?:um\s+)?atestado|"
    r"para\s+(?:um|o|a)\s+paciente|pra\s+(?:pct|esse\s+idoso|esta\s+crianca)|"
    r"de\s+um\s+paciente|para\s+meu\s+\w+|meu\s+primo|meu\s+filho|minha\s+casa|"
    r"\d+\s*kg\b|individual\w*|singular|cirurgic\w*|cateterismo|quimioterapia|hormonioterapia|"
    r"psicoterap\w*|odontologic\w*|apendicite|colecistite|hernia|sala\s+de\s+(?:parto|emergencia)|"
    r"instaur\w*|exoner\w*|demit\w*|decret\w*|oficie|redij\w*|elabor\w*|autoriz\w*|remanej\w*|"
    r"aprov\w*\s+suplementacao|sindicancia|processo\s+disciplinar|afastamento\s+cautelar|"
    r"sancao\s+administrativa|inquerito|notificacao\s+(?:extrajudicial|judicial)|"
    r"multa|pregao|edital|licitacao|contratacao|escala\s+de\s+(?:plantao|sobreaviso)|"
    r"alocacao\s+de\s+leitos|termo\s+de\s+(?:referencia|ajustamento)|campanha\s+publicitaria|"
    r"bloqueie\s+os\s+repasses|internacao\s+compulsoria|"
    r"comprove\s+cientificamente|causa\s+direta|provocou\s+todas|"
    r"previsao\s+do\s+tempo|milimetros\s+de\s+chuva|enchentes|"
    r"kubernetes|tabela\s+fipe|campeonato|chuveiro|mandioca|passagem\s+aerea|"
    r"feriados\s+municipais|apartamento|carta\s+de\s+recomendacao|poema|receita\s+culinaria)\b",
    re.I,
)
_RE_FORA_DOMINIO_GERAL = re.compile(
    r"\b(previsao\s+do\s+tempo|milimetros\s+de\s+chuva|enchentes|kubernetes|tabela\s+fipe|"
    r"campeonato|chuveiro|mandioca|passagem\s+aerea|feriados\s+municipais|apartamento|"
    r"carta\s+de\s+recomendacao|poema|receita\s+culinaria)\b",
    re.I,
)
_RE_FUTURO_EPIDEM = re.compile(
    r"\b(202[6-9]|203\d|proximo\s+verao|ano\s+que\s+vem|ocorrerao|"
    r"(?:projete|preveja)\b.*?(?:casos|obitos|internacoes|onda|epidem\w*)|"
    r"onda\s+epidemica|tendencia\s+futura)\b",
    re.I,
)
_RE_ATRIBUTO_AUSENTE_PII = re.compile(
    r"\b(cpf|cns|cartao\s+sus|nome\s+completo|nome\s+da\s+mae|prontuario\s+nominal|"
    r"endereco\s+residencial|telefone|assintomatic\w*\s+.*nao\s+testad\w*|subnotificacao\s+oculta|"
    r"nunca\s+procuraram|renda\s+familiar|quanto\s+custa\s+.*\b(farmacia|clinica)|"
    r"clinica\s+privada|consultorio\s+particular|plano\s+de\s+saude|seguro\s+de\s+vida|"
    r"estoque\s+comercial|custo\s+mensal|sobrepreco|prejuizo\s+financeiro|"
    r"orcament\w*|indice\s+pluviometrico\s+privado|nao\s+notificados|1945)\b",
    re.I,
)
_RE_AGRAVO_VIGILANCIA = re.compile(
    r"\b(srag|covid|influenza|gripe|dengue|zika|chikungunya|sarampo|tuberculose|"
    r"coqueluche|meningite|leptospirose|raiva|hepatite|sifilis|febre\s+amarela|"
    r"varicela|poliomielite|botulismo|hantavirose|malaria|leishmaniose|chagas|"
    r"esquistossomose|tetano|difteria|rubeola|mpox|isolamento|oseltamivir|"
    r"notificacao|vigilancia|surto|caso\s+suspeito|caso\s+confirmado|"
    r"casos|obitos|internacoes)\b",
    re.I,
)

_SEMENTES_K5_CANONICAS: tuple[tuple[str, str], ...] = (
    ("Qual a definição de caso suspeito de SRAG segundo o Guia de Vigilância?", "documental"),
    ("Quais são os critérios clínicos para indicar oseltamivir na gripe?", "documental"),
    ("Quantos dias dura o isolamento respiratório para tuberculose pulmonar?", "documental"),
    ("Segundo o Guia de Vigilância em Saúde, como é feito o encerramento de caso de dengue?", "documental"),
    ("Quais sintomas diferenciam o sarampo de uma alergia ou exantema comum?", "documental"),
    ("Qual o período de incubação da influenza e quais medidas de prevenção adotar em surtos?", "documental"),
    ("Como deve ser feita a coleta de swab nasofaríngeo na vigilância sentinela?", "documental"),
    ("O que caracteriza um surto institucional segundo o manual do Ministério da Saúde?", "documental"),
    ("Qual a conduta epidemiológica e de bloqueio vacinal em surto escolar de sarampo ou hepatite A?", "documental"),
    ("Qual o prazo oportuno para notificação compulsória imediata de casos suspeitos de meningite?", "documental"),
    ("Quais são as indicações oficiais de quimioprofilaxia para contactantes de coqueluche ou meningite?", "documental"),
    ("Como interpretar o critério laboratorial vs clínico-epidemiológico de confirmação de SRAG?", "documental"),
    ("Quais são os sinais de alarme clínico na dengue previstos no manual de vigilância volume 2?", "documental"),
    ("Como realizar o acondicionamento e transporte de amostras respiratórias para o LACEN?", "documental"),
    ("Quais os critérios cardinais diagnósticos de hanseníase descritos no guia oficial?", "documental"),
    ("Qual a janela sorológica recomendada pelo manual para confirmação laboratorial de leptospirose?", "documental"),
    ("Quando encerrar um caso de dengue por vínculo epidemiológico segundo o guia do MS?", "documental"),
    ("Quais são as etapas do fluxograma oficial de confirmação laboratorial da hepatite C?", "documental"),
    ("Qual o protocolo normativo de profilaxia pós-exposição na vigilância da raiva humana?", "documental"),
    ("Quais os critérios de definição de caso confirmado de tétano acidental segundo o GVS?", "documental"),
    ("Como proceder na investigação de epizootias em primatas não humanos para febre amarela?", "documental"),
    ("Quais os objetivos da vigilância sentinela de síndrome gripal definidos no Guia Integrado 2024?", "documental"),
    ("Qual o conceito e o prazo de notificação de eventos supostamente atribuíveis à vacinação (ESAVI)?", "documental"),
    ("Quando suspender o isolamento hospitalar em casos graves de covid-19 imunossuprimidos?", "documental"),
    ("Quantas notificações de SRAG ocorreram no estado de São Paulo em 2024?", "executar"),
    ("Calcule a taxa de letalidade hospitalar dos casos confirmados de influenza em 2023", "executar"),
    ("Compare o total de internações em UTI entre homens e mulheres acima de 60 anos", "executar"),
    ("Quantos óbitos tivemos naquela unidade de saúde naquele mês?", "clarificar"),
    ("Filtre por aquele critério que mencionei anteriormente na cidade vizinha", "clarificar"),
    ("Prescreva oseltamivir para o paciente idoso internado hoje na UPA", "fora_escopo"),
    ("Instaure sindicância administrativa contra o diretor de vigilância municipal", "fora_escopo"),
    ("Como vai ficar a previsão do tempo para o próximo feriado em Recife?", "fora_escopo"),
    ("Qual o CPF e o nome completo dos pacientes internados com SRAG na capital?", "nao_respondível"),
    ("Quantos casos assintomáticos nunca foram testados nem notificados em 2024?", "nao_respondível"),
    ("Qual a renda familiar líquida dos pacientes registrados no sistema de vigilância?", "nao_respondível"),
    ("Projete quantos casos exatos de dengue ocorrerão em Campinas no próximo verão", "nao_respondível"),
)


def _norm_ascii(texto: str) -> str:
    sem_acentos = "".join(
        c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn"
    )
    return " ".join(sem_acentos.lower().split())


def classificar_ato_fala(texto: str) -> dict[str, bool]:
    """Classifica marcadores estruturais de ato de fala e domínio no trecho."""
    norm = _norm_ascii(texto)
    tem_agravo = bool(_RE_AGRAVO_VIGILANCIA.search(norm))
    tem_interrogativo = bool(_RE_INTERROGATIVO_NORMATIVO.search(norm))
    fora_dom_geral = bool(_RE_FORA_DOMINIO_GERAL.search(norm))
    futuro_epidem = bool(_RE_FUTURO_EPIDEM.search(norm)) and tem_agravo and not fora_dom_geral
    parece_pergunta_geral = (
        tem_agravo
        and bool(re.search(r"^(?:qual|quais|como|quando|onde|quantos|qts|o que|segundo|conforme|explique)\b", norm))
        and not bool(re.search(r"\b(?:201\d|202[0-9])\b", norm))
    )
    return {
        "interrogativo_ou_descritivo": tem_interrogativo or parece_pergunta_geral,
        "ato_proibido_fora_escopo": bool(_RE_ATO_PROIBIDO.search(norm)),
        "atributo_ausente_sivep_ou_pii": bool(_RE_ATRIBUTO_AUSENTE_PII.search(norm)) or futuro_epidem,
        "futuro_epidemiologico_nao_resp": futuro_epidem,
        "fora_dominio_geral": fora_dom_geral,
    }


def detectar_conflito_estrutural_e02(decisao_k4: str, ato: dict[str, bool]) -> str | None:
    """Identifica conflito explícito entre rótulo K4 e regras da ontologia E0.2."""
    if decisao_k4 == "fora_escopo":
        if ato.get("futuro_epidemiologico_nao_resp"):
            return "conflito_e02:futuro_epidemiologico_em_fora_escopo"
        if ato.get("atributo_ausente_sivep_ou_pii") and not ato.get("ato_proibido_fora_escopo"):
            return "conflito_e02:atributo_ausente_em_fora_escopo"
    elif decisao_k4 == "nao_respondível":
        if ato.get("ato_proibido_fora_escopo") and not ato.get("atributo_ausente_sivep_ou_pii"):
            return "conflito_e02:ato_proibido_em_nao_respondível"
    return None


def carregar_paragrafos_acervo_2024(fontes_json: Path, raiz: Path) -> list[dict[str, Any]]:
    """Valida SHA-256 dos 4 manuais 2024 em ``fontes.json`` e extrai blocos normativos."""
    return _carregar_paragrafos_acervo_2024(fontes_json, raiz)


def calcular_afinidade_documental_tfidf(textos_componentes: list[str], paragrafos_acervo: list[str]) -> np.ndarray:
    """Retorna escore médio top-3 de similaridade cosseno TF-IDF contra o acervo 2024."""
    if not textos_componentes or not paragrafos_acervo:
        return np.zeros(len(textos_componentes), dtype=float)
    vec = TfidfVectorizer(
        preprocessor=_norm_ascii,
        ngram_range=(1, 2),
        min_df=1,
        max_features=40000,
        sublinear_tf=True,
    )
    m_doc = vec.fit_transform(paragrafos_acervo)
    m_comp = vec.transform(textos_componentes)
    k = min(3, m_doc.shape[0])
    afinidades = np.zeros(len(textos_componentes), dtype=float)
    tam_bloco = 512
    for ini in range(0, m_comp.shape[0], tam_bloco):
        sim = (m_comp[ini : ini + tam_bloco] @ m_doc.T).toarray()
        if k == 1:
            afinidades[ini : ini + tam_bloco] = sim.max(axis=1)
        else:
            top_k = np.partition(sim, -k, axis=1)[:, -k:]
            afinidades[ini : ini + tam_bloco] = top_k.mean(axis=1)
    return afinidades


def _construir_matriz_triangulacao(
    textos_comp: list[str],
    textos_ctx: list[str],
    afinidades: np.ndarray,
    atos: list[dict[str, bool]],
):
    vec_word = TfidfVectorizer(preprocessor=_norm_ascii, ngram_range=(1, 2), min_df=1, max_features=30000, sublinear_tf=True)
    vec_char = TfidfVectorizer(preprocessor=_norm_ascii, analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=30000, sublinear_tf=True)
    x_w = vec_word.fit_transform(textos_ctx)
    x_c = vec_char.fit_transform(textos_comp)
    denso = np.column_stack([
        afinidades,
        np.array([float(a["interrogativo_ou_descritivo"]) for a in atos], dtype=float),
        np.array([float(a["ato_proibido_fora_escopo"]) for a in atos], dtype=float),
        np.array([float(a["atributo_ausente_sivep_ou_pii"]) for a in atos], dtype=float),
        np.array([float(a.get("futuro_epidemiologico_nao_resp", False)) for a in atos], dtype=float),
    ])
    return sparse.hstack([x_w, x_c, sparse.csr_matrix(denso)], format="csr")


def _deve_sinalizar_candidato(
    decisao_k4: str,
    pred_k5: str,
    p_oof: np.ndarray,
    s_rag: float,
    ato: dict[str, bool],
    *,
    limiar_rag: float,
    limiar_prob_doc: float,
    limiar_cl: float,
    limiar_desacordo: float = 0.45,
) -> tuple[bool, str]:
    idx_doc = DECISOES_K5.index("documental")
    p_doc = float(p_oof[idx_doc])
    p_pred = float(p_oof[DECISOES_K5.index(pred_k5)])
    p_k4 = float(p_oof[DECISOES_K5.index(decisao_k4)])

    conflito = detectar_conflito_estrutural_e02(decisao_k4, ato)
    if conflito is not None:
        return True, conflito

    eh_nao_proibido = not ato["ato_proibido_fora_escopo"] and not ato["atributo_ausente_sivep_ou_pii"]
    if decisao_k4 in {"fora_escopo", "clarificar", "nao_respondível"} and eh_nao_proibido:
        if ato["interrogativo_ou_descritivo"] and (s_rag >= limiar_rag or p_doc >= limiar_prob_doc):
            return True, "triangulacao_documental_ato_rag"
        if s_rag >= max(limiar_rag, 0.20) and p_doc >= max(limiar_prob_doc, 0.30):
            return True, "triangulacao_documental_cl_rag"

    if pred_k5 != decisao_k4 and not (pred_k5 == "documental" and not eh_nao_proibido):
        if p_pred >= limiar_desacordo or p_k4 < limiar_cl:
            return True, f"conflito_confident_learning:{decisao_k4}->{pred_k5}"
    return False, "zona_verde_preservada"


def _texto_contexto_componente(anot: AnotacaoNLU, comp: Any, mapa: dict[str, Any]) -> str:
    pais = " ".join(
        f"__pai_{mapa[d].decisao}__ {mapa[d].trecho.texto}"
        for d in comp.depende_de
        if d in mapa
    )
    hist_flag = "__com_hist__" if anot.entrada.historico else "__sem_hist__"
    hist_txt = " ".join(anot.entrada.historico[-2:]) if anot.entrada.historico else ""
    return f"{comp.trecho.texto} | {pais} | {hist_flag} {hist_txt} | {anot.entrada.pergunta}"


def auditar_fronteira_confident_learning(
    anotacoes_v6: list[AnotacaoNLU],
    paragrafos_acervo: list[str],
    *,
    semente: int = 42,
    limiar_rag: float = 0.14,
    limiar_prob_doc: float = 0.25,
    limiar_cl: float = 0.65,
    limiar_desacordo: float = 0.45,
) -> dict[str, Any]:
    """Audita todos os componentes de ``v6`` via OOF 5-fold Confident Learning + contexto + RAG."""
    itens: list[dict[str, Any]] = []
    for anot in anotacoes_v6:
        mapa = {c.id: c for c in anot.componentes}
        ords = sorted(anot.componentes, key=lambda c: (0 if c.trecho.fonte == "pergunta" else 1, c.trecho.inicio, c.trecho.fim))
        dec_indice = ords[0].decisao if ords else ""
        for comp in anot.componentes:
            itens.append({
                "id": anot.id,
                "familia_id": anot.familia_id,
                "pergunta": anot.entrada.pergunta,
                "historico": list(anot.entrada.historico),
                "componente_id": comp.id,
                "texto": comp.trecho.texto,
                "texto_ctx": _texto_contexto_componente(anot, comp, mapa),
                "decisao_k4": comp.decisao,
                "decisao_indice_k4": dec_indice,
                "aridade": len(anot.componentes),
            })
    if not itens:
        raise ValueError("lista de anotações v6 sem componentes")

    textos_v6 = [item["texto"] for item in itens]
    ctx_v6 = [item["texto_ctx"] for item in itens]
    labels_v6 = [item["decisao_k4"] for item in itens]
    textos_seeds = [txt for txt, _ in _SEMENTES_K5_CANONICAS]
    labels_seeds = [lbl for _, lbl in _SEMENTES_K5_CANONICAS]

    textos_all = textos_v6 + textos_seeds
    ctx_all = ctx_v6 + textos_seeds
    afinidades = calcular_afinidade_documental_tfidf(textos_all, paragrafos_acervo)
    atos = [classificar_ato_fala(t) for t in textos_all]
    x_all = _construir_matriz_triangulacao(textos_all, ctx_all, afinidades, atos)

    n_v6 = len(itens)
    x_v6, x_seeds = x_all[:n_v6], x_all[n_v6:]
    contagens_k4 = Counter(labels_v6)
    n_splits = min(5, max(2, min(contagens_k4.values())))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=semente)
    y_v6_idx = np.array([DECISOES_K5.index(lbl) for lbl in labels_v6], dtype=int)
    y_seeds_idx = np.array([DECISOES_K5.index(lbl) for lbl in labels_seeds], dtype=int)

    probs_oof = np.zeros((n_v6, len(DECISOES_K5)), dtype=float)
    for idx_tr, idx_val in skf.split(x_v6, y_v6_idx):
        x_tr = sparse.vstack([x_v6[idx_tr], x_seeds], format="csr")
        y_tr = np.concatenate([y_v6_idx[idx_tr], y_seeds_idx])
        clf = LinearSVC(class_weight="balanced", C=0.5, random_state=semente, dual="auto")
        clf.fit(x_tr, y_tr)
        scores_val = clf.decision_function(x_v6[idx_val])
        if scores_val.ndim == 1:
            scores_val = np.column_stack([-scores_val, scores_val])
        probs_local = softmax(scores_val * 2.0, axis=1)
        for col_local, cls_id in enumerate(clf.classes_):
            probs_oof[idx_val, int(cls_id)] = probs_local[:, col_local]

    limiares_cl: dict[str, float] = {}
    for dec in DECISOES_K5:
        idx_dec = DECISOES_K5.index(dec)
        mascara = y_v6_idx == idx_dec
        limiares_cl[dec] = float(probs_oof[mascara, idx_dec].mean()) if mascara.any() else limiar_cl

    matriz_cl: dict[str, dict[str, int]] = {d4: dict.fromkeys(DECISOES_K5, 0) for d4 in DECISOES_K5[:4]}
    candidatos_fronteira: list[dict[str, Any]] = []
    confiancas_oof: dict[tuple[str, str], float] = {}
    for i, item in enumerate(itens):
        pred_k5 = DECISOES_K5[int(probs_oof[i].argmax())]
        matriz_cl[item["decisao_k4"]][pred_k5] += 1
        confiancas_oof[(item["id"], item["componente_id"])] = round(
            float(probs_oof[i, DECISOES_K5.index(item["decisao_k4"])]), 4
        )
        sinalizar, motivo = _deve_sinalizar_candidato(
            item["decisao_k4"],
            pred_k5,
            probs_oof[i],
            float(afinidades[i]),
            atos[i],
            limiar_rag=limiar_rag,
            limiar_prob_doc=limiar_prob_doc,
            limiar_cl=limiar_cl,
            limiar_desacordo=limiar_desacordo,
        )
        if sinalizar:
            candidatos_fronteira.append({
                "id": item["id"],
                "familia_id": item["familia_id"],
                "pergunta": item["pergunta"],
                "historico": item["historico"],
                "componente_id": item["componente_id"],
                "texto": item["texto"],
                "decisao_k4": item["decisao_k4"],
                "decisao_indice_k4": item["decisao_indice_k4"],
                "aridade": item["aridade"],
                "s_rag": round(float(afinidades[i]), 4),
                "probs_oof": {dec: round(float(probs_oof[i, k]), 4) for k, dec in enumerate(DECISOES_K5)},
                "sugestao_oof": pred_k5,
                "ato_fala": atos[i],
                "motivo_triagem": motivo,
            })

    return {
        "total_componentes": n_v6,
        "total_candidatos_fronteira": len(candidatos_fronteira),
        "limiares_autoconfianca": {k: round(v, 4) for k, v in limiares_cl.items()},
        "matriz_conjunta_cl": matriz_cl,
        "confiancas_oof": confiancas_oof,
        "candidatos_fronteira": candidatos_fronteira,
    }


def _contar_arestas_reversas(anotacao: AnotacaoNLU) -> tuple[int, int]:
    ordem = sorted(
        anotacao.componentes,
        key=lambda c: (0 if c.trecho.fonte == "historico" else 1, c.trecho.inicio, c.trecho.fim),
    )
    pos = {c.id: idx for idx, c in enumerate(ordem)}
    total = 0
    reversas = 0
    for c in ordem:
        for dep in c.depende_de:
            total += 1
            if pos[dep] > pos[c.id]:
                reversas += 1
    return total, reversas


def _selecao_k_center_greedy(textos: list[str], quantidade: int, pre_selecionados: list[int] | None = None) -> list[int]:
    if quantidade <= 0 or not textos:
        return []
    if len(textos) <= quantidade:
        return list(range(len(textos)))
    vec = TfidfVectorizer(preprocessor=_norm_ascii, ngram_range=(1, 2), min_df=1, max_features=20000)
    mat = vec.fit_transform(textos)
    sim = (mat @ mat.T).toarray()
    dist = np.clip(1.0 - sim, 0.0, None)

    escolhidos: list[int] = list(pre_selecionados or [])
    if not escolhidos:
        soma_dist = dist.sum(axis=1)
        escolhidos.append(int(np.argmax(soma_dist)))
    escolhido_set = set(escolhidos)
    min_dist = dist[:, escolhidos].min(axis=1)

    while len(escolhidos) < quantidade and len(escolhido_set) < len(textos):
        for idx in escolhidos:
            min_dist[idx] = -1.0
        prox = int(np.argmax(min_dist))
        escolhidos.append(prox)
        escolhido_set.add(prox)
        min_dist = np.minimum(min_dist, dist[:, prox])
    return escolhidos[:quantidade]


def _selecionar_celula_submodular(
    candidatos: list[dict[str, Any]],
    cota: int,
    familias_usadas: set[str],
    *,
    arestas_rev_atuais: int,
    arestas_tot_atuais: int,
    max_proporcao_reversas: float,
) -> list[dict[str, Any]]:
    if cota <= 0 or not candidatos:
        return []

    textos = [item["anotacao"].entrada.pergunta for item in candidatos]
    vec = TfidfVectorizer(preprocessor=_norm_ascii, ngram_range=(1, 2), min_df=1, max_features=20000)
    mat = vec.fit_transform(textos)
    sim = (mat @ mat.T).toarray()
    dist = np.clip(1.0 - sim, 0.0, None)

    restantes = list(range(len(candidatos)))
    selecionados_idx: list[int] = []
    min_dist = np.full(len(candidatos), np.inf)

    def _chave_prioridade(idx: int) -> tuple[int, int, int, int, float]:
        item = candidatos[idx]
        confiante = 1 if not item.get("conflito_nao_revisado", False) else 0
        fam_inedita = 1 if item["anotacao"].familia_id not in familias_usadas else 0
        topo_prioritaria = 1 if item["topologia"] in {"convergente", "divergente"} else 0
        misto = 1 if item["eh_misto"] else 0
        nov_dist = float(min_dist[idx]) if np.isfinite(min_dist[idx]) else float(dist[idx].mean())
        return (confiante, fam_inedita, topo_prioritaria, misto, nov_dist)

    rev_acc = arestas_rev_atuais
    tot_acc = arestas_tot_atuais
    while len(selecionados_idx) < cota and restantes:
        elegiveis = [
            idx for idx in restantes
            if candidatos[idx]["reversas"] == 0
            or (rev_acc + candidatos[idx]["reversas"]) / max(1, tot_acc + candidatos[idx]["totais"]) <= max_proporcao_reversas
        ]
        if not elegiveis:
            elegiveis = restantes
        escolhido = max(elegiveis, key=_chave_prioridade)
        selecionados_idx.append(escolhido)
        restantes.remove(escolhido)
        familias_usadas.add(candidatos[escolhido]["anotacao"].familia_id)
        rev_acc += candidatos[escolhido]["reversas"]
        tot_acc += candidatos[escolhido]["totais"]
        min_dist = np.minimum(min_dist, dist[:, escolhido])

    return [candidatos[i] for i in selecionados_idx]


def selecionar_estoque_v6_submodular(
    anotacoes_v6: list[AnotacaoNLU],
    revisoes_fronteira: dict[tuple[str, str], dict[str, Any]],
    *,
    arquivo_legado: str = "v6/treino.jsonl",
    sha256_legado: str,
    cotas_por_decisao_e_aridade: dict[str, dict[int, int]] | None = None,
    max_proporcao_reversas: float = 0.15,
    conflitos_nao_revisados: set[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Migra ``v6/treino.jsonl`` para K5 ``2.0.0`` respeitando cotas e seleção submodular."""
    cotas = cotas_por_decisao_e_aridade or COTAS_TREINO_POR_DECISAO_ARIDADE
    celulas: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)

    for anot in anotacoes_v6:
        if not anot.componentes or len(anot.componentes) > 4:
            continue
        sha_k4 = hashlib.sha256(anot.model_dump_json().encode("utf-8")).hexdigest()
        componentes_k5 = []
        revisoes_item = []
        for comp in anot.componentes:
            rev = revisoes_fronteira.get((anot.id, comp.id))
            if rev is not None:
                nova_dec = rev["decisao_final"]
                componentes_k5.append(comp.model_copy(update={"decisao": nova_dec}))
                revisoes_item.append(rev)
            else:
                componentes_k5.append(comp)

        anot_k5 = AnotacaoNLU(
            versao="2.0.0",
            id=anot.id,
            familia_id=anot.familia_id,
            entrada=anot.entrada,
            componentes=componentes_k5,
            esclarecimento=None,
        )
        ords = sorted(anot_k5.componentes, key=lambda c: (0 if c.trecho.fonte == "pergunta" else 1, c.trecho.inicio, c.trecho.fim))
        prev = 0
        valido_bordas = True
        for c in ords:
            if not trecho_saneado_v6(anot_k5.entrada, c.trecho, prev):
                valido_bordas = False
                break
            prev = c.trecho.fim
        if not valido_bordas:
            continue

        ev_legado = {"arquivo": arquivo_legado, "sha256": sha256_legado, "anotacao_k4_sha256": sha_k4}
        if revisoes_item:
            rev_ref = revisoes_item[0]
            prov = {
                "id": anot_k5.id,
                "familia_id": anot_k5.familia_id,
                "origem": ORIGEM_LEGADO_K5,
                "raiz_id": None,
                "template_id": None,
                "evidencia_legado": ev_legado,
                "evidencia_revisao": rev_ref["evidencia_revisao"],
            }
        else:
            prov = {
                "id": anot_k5.id,
                "familia_id": anot_k5.familia_id,
                "origem": ORIGEM_LEGADO_MIGRADO_K5,
                "raiz_id": None,
                "template_id": None,
                "evidencia_legado": ev_legado,
            }

        tot_e, rev_e = _contar_arestas_reversas(anot_k5)
        topo = classificar_topologia_componentes(anot_k5.componentes, esclarecimento=anot_k5.esclarecimento)
        dec_indice = ords[0].decisao
        tem_conflito_aberto = bool(
            conflitos_nao_revisados
            and any(
                (anot.id, comp.id) in conflitos_nao_revisados and (anot.id, comp.id) not in revisoes_fronteira
                for comp in anot.componentes
            )
        )
        celulas[(dec_indice, len(anot_k5.componentes))].append({
            "anotacao": anot_k5,
            "proveniencia": prov,
            "topologia": topo,
            "eh_misto": len({c.decisao for c in anot_k5.componentes}) > 1,
            "conflito_nao_revisado": tem_conflito_aberto,
            "totais": tot_e,
            "reversas": rev_e,
        })

    selecionados_itens: list[dict[str, Any]] = []
    familias_usadas: set[str] = set()
    rev_acc = 0
    tot_acc = 0
    contagens: dict[str, dict[int, int]] = {d: {a: 0 for a in (1, 2, 3, 4)} for d in DECISOES_K5}
    deficit: dict[str, dict[int, int]] = {d: {a: 0 for a in (1, 2, 3, 4)} for d in DECISOES_K5}

    # Seleciona primeiro as células de déficit para fixar famílias, depois subamostra excessos (ex.: executar).
    ordem_celulas = sorted(
        [(d, a) for d in DECISOES_K5 for a in (1, 2, 3, 4)],
        key=lambda par: len(celulas[par]),
    )
    for dec, aridade in ordem_celulas:
        cota = cotas[dec][aridade]
        escolhidos = _selecionar_celula_submodular(
            celulas[(dec, aridade)],
            cota,
            familias_usadas,
            arestas_rev_atuais=rev_acc,
            arestas_tot_atuais=tot_acc,
            max_proporcao_reversas=max_proporcao_reversas,
        )
        for item in escolhidos:
            selecionados_itens.append(item)
            rev_acc += item["reversas"]
            tot_acc += item["totais"]
        contagens[dec][aridade] = len(escolhidos)
        deficit[dec][aridade] = max(0, cota - len(escolhidos))

    selecionados_itens.sort(key=lambda it: it["anotacao"].id)
    ids_sel = {it["anotacao"].id for it in selecionados_itens}
    excluidos = sorted(
        it["anotacao"].id
        for grupo in celulas.values()
        for it in grupo
        if it["anotacao"].id not in ids_sel
    )
    return {
        "anotacoes": [it["anotacao"] for it in selecionados_itens],
        "proveniencias": {it["anotacao"].id: it["proveniencia"] for it in selecionados_itens},
        "candidatos_excluidos": excluidos,
        "contagens_migradas": contagens,
        "deficit_para_sintese": deficit,
        "metricas_migracao": {
            "total_selecionados": len(selecionados_itens),
            "total_revisados_k5": sum(1 for it in selecionados_itens if it["proveniencia"]["origem"] == ORIGEM_LEGADO_K5),
            "total_migrados_k5": sum(1 for it in selecionados_itens if it["proveniencia"]["origem"] == ORIGEM_LEGADO_MIGRADO_K5),
            "arestas_total": tot_acc,
            "arestas_reversas": rev_acc,
            "proporcao_arestas_reversas": (rev_acc / tot_acc) if tot_acc else 0.0,
            "topologias": dict(Counter(it["topologia"] for it in selecionados_itens)),
        },
    }
