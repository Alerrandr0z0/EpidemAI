"""Auditoria adversarial de generalização para datasets NLU Caminho B (atalhos, BPE temporal, TF-IDF e DAGs)."""

from __future__ import annotations

from collections import Counter, defaultdict
import re
from typing import Any

from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU, decisoes_para_versao

_RE_PALAVRA = re.compile(r"[a-záàâãéêíóôõúç0-9_]+")
_RE_DD_MM_ANO = re.compile(r"\b\d{1,2}/\d{1,2}/(20\d{2})\b")
_RE_ANO = re.compile(r"\b(20\d{2})\b")

_STOPWORDS_PT = frozenset({
    "a", "o", "as", "os", "de", "do", "da", "dos", "das", "em", "no", "na", "nos", "nas",
    "e", "ou", "um", "uma", "por", "para", "com", "que", "se", "ao", "aos", "à", "às",
})


def _extrair_ngrams(texto: str) -> set[str]:
    palavras = [p for p in _RE_PALAVRA.findall(texto.lower()) if p not in _STOPWORDS_PT]
    unigramas = set(palavras)
    bigramas = {f"{a}_{b}" for a, b in zip(palavras, palavras[1:])}
    return unigramas | bigramas


def auditar_atalhos_lexicais(
    itens: list[AnotacaoNLU],
    *,
    min_suporte: int = 25,
    limiar_precisao: float = 0.88,
) -> dict[str, Any]:
    """Identifica unigramas/bigramas que funcionam como atalhos espúrios (precisão marginal extrema)."""
    por_classe: dict[str, Counter[str]] = defaultdict(Counter)
    total_gram: Counter[str] = Counter()
    total_classe: Counter[str] = Counter()

    for item in itens:
        for comp in item.componentes:
            dec = comp.decisao
            total_classe[dec] += 1
            for gram in _extrair_ngrams(comp.trecho.texto):
                por_classe[dec][gram] += 1
                total_gram[gram] += 1

    top_por_classe: dict[str, list[dict[str, Any]]] = {}
    atalhos_criticos: list[dict[str, Any]] = []
    max_prec = 0.0

    for dec in decisoes_para_versao("2.0.0"):
        candidatos: list[dict[str, Any]] = []
        for gram, cnt in por_classe[dec].items():
            if cnt < min_suporte:
                continue
            tot = total_gram[gram]
            prec = cnt / tot
            candidatos.append({
                "ngram": gram,
                "classe": dec,
                "contagem": cnt,
                "total": tot,
                "precisao": round(prec, 4),
            })
        candidatos.sort(key=lambda r: (-r["precisao"], -r["contagem"], r["ngram"]))
        top_por_classe[dec] = candidatos[:10]
        for cand in candidatos:
            if cand["precisao"] > max_prec:
                max_prec = cand["precisao"]
            if cand["precisao"] >= limiar_precisao:
                atalhos_criticos.append(cand)

    atalhos_criticos.sort(key=lambda r: (-r["precisao"], -r["contagem"], r["ngram"]))
    return {
        "min_suporte": min_suporte,
        "limiar_precisao": limiar_precisao,
        "n_atalhos_criticos": len(atalhos_criticos),
        "max_precisao_observada": round(max_prec, 4),
        "atalhos_criticos": atalhos_criticos[:40],
        "top_por_classe": top_por_classe,
    }


def auditar_cobertura_temporal_bpe(
    itens: list[AnotacaoNLU],
    *,
    anos_bpe_criticos: tuple[str, ...] = ("2024", "2025", "2026", "2027"),
) -> dict[str, Any]:
    """Verifica cobertura de datas DD/MM/YYYY e ausência de colapso temporal em um único ano."""
    ddmm_por_classe: dict[str, Counter[str]] = defaultdict(Counter)
    anos_por_classe: dict[str, Counter[str]] = defaultdict(Counter)

    for item in itens:
        for comp in item.componentes:
            txt = comp.trecho.texto
            for ano in _RE_DD_MM_ANO.findall(txt):
                ddmm_por_classe[comp.decisao][ano] += 1
            for ano in _RE_ANO.findall(txt):
                anos_por_classe[comp.decisao][ano] += 1

    nr_anos = anos_por_classe["nao_respondível"]
    tot_nr_anos = sum(nr_anos.values())
    max_nr_ano = max(nr_anos.values(), default=0)
    conc_nr_ano = round(max_nr_ano / tot_nr_anos, 4) if tot_nr_anos else 0.0

    exec_ddmm = {ano: ddmm_por_classe["executar"].get(ano, 0) for ano in anos_bpe_criticos}
    clar_ddmm = {ano: ddmm_por_classe["clarificar"].get(ano, 0) for ano in anos_bpe_criticos}
    faltantes_exec = [ano for ano, n in exec_ddmm.items() if n < 15]

    return {
        "executar_ddmm_anos_criticos": exec_ddmm,
        "clarificar_ddmm_anos_criticos": clar_ddmm,
        "nr_anos_dist": dict(sorted(nr_anos.items())),
        "nr_concentracao_ano_max": conc_nr_ano,
        "executar_ddmm_insuficiente": faltantes_exec,
    }


def auditar_topologia_e_conectores(itens: list[AnotacaoNLU]) -> dict[str, Any]:
    """Mede topologias DAG, ordem catafórica/reversa e diversidade de conectores."""
    topologias: Counter[str] = Counter()
    cataforicas = 0
    conectores: Counter[str] = Counter()

    for item in itens:
        comps = item.componentes
        n = len(comps)
        if n <= 1:
            topologias["unico"] += 1
            continue
        edges = [(c.id, dep) for c in comps for dep in c.depende_de]
        if not edges:
            topologias["independente"] += 1
        else:
            in_deg = {c.id: len(c.depende_de) for c in comps}
            out_deg: Counter[str] = Counter(dep for _, dep in edges)
            if max(in_deg.values()) >= 2 and all(len(c.depende_de) in (0, max(in_deg.values())) for c in comps):
                topologias["convergente"] += 1
            elif max(out_deg.values(), default=0) >= 2 and all(len(c.depende_de) <= 1 for c in comps) and len(edges) == n - 1:
                topologias["divergente"] += 1
            elif all(len(c.depende_de) <= 1 for c in comps) and len(edges) == n - 1:
                topologias["linear"] += 1
            else:
                topologias["misto"] += 1

        por_id = {c.id: c.trecho.inicio for c in comps}
        if any(por_id[dep] > c.trecho.inicio for c in comps for dep in c.depende_de):
            cataforicas += 1

        ordenados = sorted(comps, key=lambda c: c.trecho.inicio)
        q = item.entrada.pergunta
        for c1, c2 in zip(ordenados, ordenados[1:]):
            gap = q[c1.trecho.fim : c2.trecho.inicio].strip().lower()
            conectores[gap] += 1

    return {
        "n_itens": len(itens),
        "topologias": dict(topologias),
        "n_cataforicas_reversas": cataforicas,
        "n_conectores_distintos": len(conectores),
        "top5_conectores": conectores.most_common(5),
    }


def auditar_probe_linear_tfidf(
    treino: list[AnotacaoNLU],
    dev: list[AnotacaoNLU],
    *,
    semente: int = 42,
) -> dict[str, Any]:
    """Mede separabilidade superficial (TF-IDF + LogisticRegression) entre treino e dev."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, recall_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    x_trn = [c.trecho.texto for item in treino for c in item.componentes]
    y_trn = [c.decisao for item in treino for c in item.componentes]
    x_dev = [c.trecho.texto for item in dev for c in item.componentes]
    y_dev = [c.decisao for item in dev for c in item.componentes]

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=15000, sublinear_tf=True)
    mat_trn = vec.fit_transform(x_trn)
    mat_dev = vec.transform(x_dev)

    clf = LogisticRegression(max_iter=1000, C=1.5, random_state=semente)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=semente)
    preds_cv = cross_val_predict(clf, mat_trn, y_trn, cv=skf)
    acc_cv = float(accuracy_score(y_trn, preds_cv))

    clf.fit(mat_trn, y_trn)
    preds_dev = clf.predict(mat_dev)
    acc_dev = float(accuracy_score(y_dev, preds_dev))

    classes = list(clf.classes_)
    recalls_dev = {
        cls: round(100.0 * float(r), 2)
        for cls, r in zip(classes, recall_score(y_dev, preds_dev, labels=classes, average=None, zero_division=0), strict=True)
    }
    return {
        "n_comps_treino": len(x_trn),
        "n_comps_dev": len(x_dev),
        "acc_treino_cv_pct": round(100.0 * acc_cv, 2),
        "acc_dev_pct": round(100.0 * acc_dev, 2),
        "queda_linear_pp": round(100.0 * (acc_cv - acc_dev), 2),
        "recalls_lineares_dev_pct": recalls_dev,
    }


def auditar_atalhos_data_referencia(
    itens: list[AnotacaoNLU],
    datas_ref: dict[str, str],
    *,
    min_suporte: int = 20,
    limiar_precisao: float = 0.80,
) -> dict[str, Any]:
    """Detecta correlação espúria entre ``data_referencia`` (ou sufixo MM-DD) e classes."""
    por_data: dict[str, Counter[str]] = defaultdict(Counter)
    por_mmdd: dict[str, Counter[str]] = defaultdict(Counter)
    n_sem_data_ref = 0

    for item in itens:
        dt = datas_ref.get(item.id)
        if not dt:
            n_sem_data_ref += 1
            continue
        mmdd = dt[5:10] if len(dt) >= 10 else dt
        for comp in item.componentes:
            por_data[dt][comp.decisao] += 1
            por_mmdd[mmdd][comp.decisao] += 1

    def _filtrar_atalhos(mapa: dict[str, Counter[str]], chave_nome: str) -> tuple[list[dict[str, Any]], float]:
        achados: list[dict[str, Any]] = []
        max_prec = 0.0
        for chave, cnt in mapa.items():
            tot = sum(cnt.values())
            if tot < min_suporte:
                continue
            cls_dom, n_dom = cnt.most_common(1)[0]
            prec = n_dom / tot
            if prec > max_prec:
                max_prec = prec
            if prec >= limiar_precisao:
                achados.append(
                    {
                        chave_nome: chave,
                        "classe": cls_dom,
                        "contagem": n_dom,
                        "total": tot,
                        "precisao": round(prec, 4),
                    }
                )
        achados.sort(key=lambda x: (-x["precisao"], -x["total"], x[chave_nome]))
        return achados, round(max_prec, 4)

    atalhos_data, max_prec_data = _filtrar_atalhos(por_data, "data_referencia")
    atalhos_mmdd, max_prec_mmdd = _filtrar_atalhos(por_mmdd, "mmdd")
    return {
        "n_sem_data_ref": n_sem_data_ref,
        "n_atalhos_criticos": len(atalhos_data),
        "n_atalhos_mmdd_criticos": len(atalhos_mmdd),
        "max_precisao_data": max_prec_data,
        "max_precisao_mmdd": max_prec_mmdd,
        "atalhos_data": atalhos_data[:20],
        "atalhos_mmdd": atalhos_mmdd[:20],
    }


def gerar_relatorio_generalizacao(
    treino: list[AnotacaoNLU],
    dev: list[AnotacaoNLU],
    *,
    novos_treino: list[AnotacaoNLU] | None = None,
    datas_ref: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Consolida auditoria completa pré-GPU de generalização, atalhos, BPE e topologia."""
    atalhos = auditar_atalhos_lexicais(treino)
    bpe = auditar_cobertura_temporal_bpe(treino)
    topo_treino = auditar_topologia_e_conectores(novos_treino if novos_treino is not None else treino)
    topo_dev = auditar_topologia_e_conectores(dev)
    probe = auditar_probe_linear_tfidf(treino, dev)
    relatorio: dict[str, Any] = {
        "atalhos": atalhos,
        "bpe_temporal": bpe,
        "topologia_treino_escopo": topo_treino,
        "topologia_dev": topo_dev,
        "probe_linear_tfidf": probe,
    }
    if datas_ref is not None:
        relatorio["atalhos_data_referencia"] = auditar_atalhos_data_referencia(treino, datas_ref)
    return relatorio
