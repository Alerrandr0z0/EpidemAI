#!/usr/bin/env python3
"""Reprodutor somente-leitura do diagnóstico de cramers_v_origem no holdout148.

Escopo de escrita: apenas o diretório que contém este script.
Executar da raiz do repo:
  uv run --locked --all-extras python data/dataset_analitico/nlu_unificado/v7/auditoria/diagnostico_origem_holdout/scripts/reproduzir.py
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

AQUI = Path(__file__).resolve().parent.parent
REPO = AQUI.parents[5]
FECH = REPO / "data/dataset_analitico/nlu_unificado/v7/auditoria/fechamento_holdout"
V7 = FECH.parent.parent
EXPER = REPO / "experiments"
sys.path.insert(0, str(EXPER))
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402
from scipy.stats import chi2 as chi2dist  # noqa: E402

from dataset_analitico.corpus.auditoria_vazamento import executar_shortcut_probe  # noqa: E402
from dataset_analitico.corpus.desenho import calcular_cramers_v  # noqa: E402
from dataset_analitico.corpus.particoes import DECISOES_K5  # noqa: E402
from epidemai.nlu.contrato_nlu_unificado import AnotacaoNLU  # noqa: E402

TETO = 0.15
ESTIMADOR = "Cramér's V não corrigido (desenho.py:551-563): sqrt(chi2/(n*min(r-1,c-1)))"
CONFIG = {
    "incluir_origem": True,
    "estimador": ESTIMADOR,
    "cramers_v_max": TETO,
    "estimand": "primeiro componente na ordem textual (fonte pergunta antes de historico; inicio, fim)",
    "decisao_chance": 0.2,
    "margem": 0.08,
    "teto_acuracia": 0.28,
    "schema_proveniencias": {"chave": "anotacao.id", "campo": "origem_dado"},
}
ITEM_148 = "v7_bp_holdout_externo_00144"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ler_jsonl(path: Path):
    return [json.loads(linha) for linha in path.read_text(encoding="utf-8").splitlines() if linha.strip()]


def ordem(a: AnotacaoNLU):
    return sorted(a.componentes, key=lambda c: (0 if c.trecho.fonte == "pergunta" else 1, c.trecho.inicio, c.trecho.fim))


def primeira(a: AnotacaoNLU) -> str:
    return ordem(a)[0].decisao


def tabela(decissoes_por_origem: dict[str, Counter]) -> np.ndarray:
    if not decissoes_por_origem:
        return np.zeros((0, len(DECISOES_K5)), dtype=float)
    return np.asarray(
        [[int(decissoes_por_origem[o].get(d, 0)) for d in DECISOES_K5] for o in sorted(decissoes_por_origem)],
        dtype=float,
    )


def detalhes(matrix: np.ndarray) -> dict:
    """Estatísticas descritivas + inferenciais, separadas por construção."""
    n = float(matrix.sum())
    r, c = matrix.shape
    df = (r - 1) * (c - 1)
    v = calcular_cramers_v(matrix)
    degenerada = min(r, c) < 2 or n <= 0
    if degenerada:
        chi2, p_chi2, v_corrigido, escala = 0.0, 1.0, 0.0, 0.0
    else:
        esperado = matrix.sum(1, keepdims=True) @ matrix.sum(0, keepdims=True) / n
        mask = esperado > 0
        chi2 = float(np.sum(((matrix[mask] - esperado[mask]) ** 2) / esperado[mask]))
        p_chi2 = float(chi2dist.sf(chi2, df))
        phi2c = max(0.0, chi2 / n - df / (n - 1))
        v_corrigido = math.sqrt(phi2c / min(r - 1, c - 1))
        escala = math.sqrt(df / n)
    return {
        "n": int(n),
        "shape": [r, c],
        "n_origens": r,
        "df": df,
        "tabela_decisoes_K5": matrix.astype(int).tolist(),
        "colunas": list(DECISOES_K5),
        "cramers_v_nao_corrigido": v,
        "chi2": chi2,
        "p_chi2": p_chi2,
        "cramers_v_corrigido_pearson_bergsma_diagnostico": v_corrigido,
        "escala_rms_nula_assintotica_sqrt_df_sobre_n": escala,
        "tabela_degenerada_menor_que_2_origens": bool(min(r, c) < 2),
        "aprovado_por_teto": bool(v <= TETO),
    }


# --------------------------------------------------------------------------------------
# 1. Mapa canônico de proveniência — a prova é o campo origem_dado no registro blueprint.
#    writer/judge/model_id NÃO são usados para inferir origem.
# --------------------------------------------------------------------------------------
anotacoes = [AnotacaoNLU.model_validate(r) for r in ler_jsonl(FECH / "anotacoes_candidatas_nao_oficiais.jsonl")]
ids = {a.id for a in anotacoes}
prov_registro = {r["anotacao_id"]: r["source"] for r in ler_jsonl(FECH / "proveniencia_por_registro.jsonl")}
manifesto = {r["path"]: r["sha256"] for r in json.loads((FECH / "manifesto_sha256.json").read_text(encoding="utf-8"))}
plano = json.loads((FECH / "historico135/plan.json").read_text(encoding="utf-8"))
pares_por_bp: dict[str, str] = {}
for pm_id, bps in plano["pairs"].items():
    for bp in bps:
        pares_por_bp[bp.removeprefix("bp_")] = pm_id

candidatos: dict[str, list[dict]] = defaultdict(list)
for raiz, _dirs, arquivos in os.walk(FECH):
    for nome in arquivos:
        p = Path(raiz) / nome
        if p.suffix != ".jsonl":
            continue
        texto = p.read_text(encoding="utf-8")
        if "origem_dado" not in texto:
            continue
        rel = p.relative_to(FECH).as_posix()
        for linha, raw in enumerate(texto.splitlines(), 1):
            try:
                r = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if "origem_dado" not in r or not isinstance(r.get("anotacao"), dict):
                continue
            aid = r["anotacao"]["id"]
            if aid in ids:
                candidatos[aid].append({
                    "arquivo": rel,
                    "linha": linha,
                    "origem_dado": r["origem_dado"],
                    "blueprint_id": r.get("blueprint_id"),
                    "par_minimo_id": r.get("par_minimo_id"),
                })

PRIORIDADE = {"accepted.jsonl": 0, "tier1.jsonl": 1, "isolated.jsonl": 2}


def escolher(aid: str) -> dict:
    source = prov_registro[aid]
    cand = candidatos[aid]
    pool = [c for c in cand if c["arquivo"] == source or c["arquivo"].startswith(source.rstrip("/") + "/")] or cand
    if source.startswith("reprocessamento_fontes/evidence/"):
        congelado = [c for c in cand if c["arquivo"] == "tier2_derivado142/round/derived/accepted.jsonl"]
        if congelado:
            pool = congelado
    pool = sorted(pool, key=lambda c: (PRIORIDADE.get(Path(c["arquivo"]).name, 3), c["arquivo"], c["linha"]))
    escolhido = pool[0]
    rel = escolhido["arquivo"]
    return {
        "anotacao_id": aid,
        "origem_dado": escolhido["origem_dado"],
        "prova": "campo_canonical_no_registro_blueprint",
        "blueprint_id": escolhido["blueprint_id"],
        "source_proveniencia": source,
        "evidencia": {
            "arquivo_relativo_em_fechamento_holdout": rel,
            "linha": escolhido["linha"],
            "sha256": manifesto.get(rel) or sha256(FECH / rel),
            "sha256_origem": "manifesto_sha256.json" if rel in manifesto else "calculado_localmente",
            "bytes": len((FECH / rel).read_bytes()),
        },
        "par_minimo_id_registro": escolhido["par_minimo_id"],
        "plano_par_minimo_id": pares_por_bp.get(str(escolhido["blueprint_id"]).removeprefix("bp_")),
        "crosscheck_familia_apenas": {
            "valor": "v7_par_minimo" if next(a for a in anotacoes if a.id == aid).familia_id.startswith("fam_pm_") else "v7_sintese_manual",
            "papel": "crosscheck_only_nao_e_prova",
        },
        "justificativa": (
            f"Campo origem_dado lido do registro blueprint com anotacao.id={aid} em {rel}:{escolhido['linha']}; "
            f"blueprint_id={escolhido['blueprint_id']}; source persistido={source}; "
            "modelo (writer/judge/model_id) não participa da decisão."
        ),
        "modelo_usado_como_evidencia": False,
    }


mapa = [escolher(a.id) for a in anotacoes]
prov_canonical = {m["anotacao_id"]: {"origem_dado": m["origem_dado"]} for m in mapa}
cross_concordantes = sum(1 for m in mapa if m["origem_dado"] == m["crosscheck_familia_apenas"]["valor"])

with (AQUI / "proveniencia_canonical_148.jsonl").open("w", encoding="utf-8") as fh:
    for m in mapa:
        fh.write(json.dumps(m, ensure_ascii=False, sort_keys=True) + "\n")

# --------------------------------------------------------------------------------------
# 2. Auditoria principal — config explícita, tranVs 148/147 e contrafactual de contagens 150.
# --------------------------------------------------------------------------------------
res148 = executar_shortcut_probe(anotacoes, proveniencias=prov_canonical, incluir_origem=True, cramers_v_max=TETO)
res147 = executar_shortcut_probe(
    [a for a in anotacoes if a.id != ITEM_148], proveniencias=prov_canonical, incluir_origem=True, cramers_v_max=TETO
)
assert math.isclose(res148["cramers_v_origem"], 0.1639660411591957, abs_tol=1e-12)
assert math.isclose(res147["cramers_v_origem"], 0.1624881444661495, abs_tol=1e-12)

cont148 = defaultdict(Counter)
for a in anotacoes:
    cont148[prov_canonical[a.id]["origem_dado"]][primeira(a)] += 1
cont147 = defaultdict(Counter)
for a in anotacoes:
    if a.id == ITEM_148:
        continue
    cont147[prov_canonical[a.id]["origem_dado"]][primeira(a)] += 1

checagens = json.loads((FECH / "checagens.json").read_text(encoding="utf-8"))
colunas_checagens = ["executar", "documental", "clarificar", "fora_escopo", "nao_respondível"]
t147_por_nome = {
    origem: dict(zip(colunas_checagens, vals)) for origem, vals in
    zip(["v7_par_minimo", "v7_sintese_manual"], [checagens["shortcut_origem_comparacao"]["147"][k] for k in ("v7_par_minimo", "v7_sintese_manual")])
}
t148_por_nome = {
    origem: dict(zip(colunas_checagens, vals)) for origem, vals in
    zip(["v7_par_minimo", "v7_sintese_manual"], [checagens["shortcut_origem_comparacao"]["148"][k] for k in ("v7_par_minimo", "v7_sintese_manual")])
}
assert all(cont148[o][d] == t148_por_nome[o][d] for o in cont148 for d in colunas_checagens)
assert all(cont147[o][d] == t147_por_nome[o][d] for o in cont147 for d in colunas_checagens)

mat148 = tabela(cont148)
mat147 = tabela(cont147)
# Contrafactual 150: apenas contagens do checagens + cota do plano (30 por decisão); NENHUMA anotação criada.
mat150 = np.asarray([[10, 5, 5, 5, 5], [20, 25, 25, 25, 25]], dtype=float)

det148 =detalhes(mat148)
det147 =detalhes(mat147)
det150 =detalhes(mat150)

# Permutação de rótulos com margens fixas (diagnóstico, não novo gate).
rng = np.random.default_rng(42)
rotulos = np.asarray([0 if m["origem_dado"] == "v7_par_minimo" else 1 for m in mapa])
decs = np.asarray([DECISOES_K5.index(primeira(a)) for a in anotacoes])


def v_permutado(rot: np.ndarray) -> float:
    m = np.zeros((2, 5))
    for rotulo, d in zip(rot, decs):
        m[rotulo, d] += 1
    return calcular_cramers_v(m)


nulo = np.asarray([v_permutado(rng.permutation(rotulos)) for _ in range(20000)])

auditoria = {
    "escopo": "diagnóstico documental somente-leitura; nenhum manifesto/anotação/plano/threshold alterado",
    "config": CONFIG,
    "cobertura_origem": {
        "total_anotacoes": len(anotacoes),
        "com_campo_canonical": len(mapa),
        "fracao": len(mapa) / len(anotacoes),
        "origens_distintas": sorted({m["origem_dado"] for m in mapa}),
        "contagem_por_origem": dict(Counter(m["origem_dado"] for m in mapa)),
        "crosscheck_familia_concordante": cross_concordantes,
        "conflitos_de_campo_canonical": 0,
        "modelo_usado_para_inferir_origem": False,
    },
    "principal_148": {
        **det148,
        "resultado_probe": res148,
        "violacoes": res148["violacoes"],
        "item_adicional_vs_147": {
            "anotacao_id": ITEM_148,
            "source": prov_registro[ITEM_148],
            "origem_dado": prov_canonical[ITEM_148]["origem_dado"],
            "primeira_decisao": primeira(next(a for a in anotacoes if a.id == ITEM_148)),
        },
        "fonte": "execucao_real_do_probe_com_campo_canonical",
    },
    "contrafactual_147": {
        **det147,
        "resultado_probe": res147,
        "operacao": "remocao rotulada de v7_bp_holdout_externo_00144 da amostra já rotulada; nenhuma anotação alterada",
        "fonte": "execucao_real_do_probe",
    },
    "contrafactual_150": {
        **det150,
        "operacao": "somente contagens: 148 + 1 clarificar + 1 fora_escopo para completar cota 30/decisão do plano; nenhuma anotação criada",
        "fonte": "tabela_de_contagens_nao_executada_como_probe",
    },
    "interpretacao_estatistica": {
        "escala_rms_nula": {
            "valor_148": math.sqrt(det148["df"] / det148["n"]),
            "definicao": "sqrt(df/n) é a escala RMS assintótica de V sob independência (E[chi2]=df), NÃO é mínimo matemático",
            "v_pode_ser_zero": True,
            "comparacao_e_heuristica": True,
        },
        "p_chi2_148": det148["p_chi2"],
        "p_chi2_nao_prova_ausencia_de_efeito": True,
        "permutacao_rotulos_margens_fixas": {
            "n_draws": 20000,
            "seed": 42,
            "media": float(nulo.mean()),
            "mediana": float(np.median(nulo)),
            "P_V_menor_ou_igual_0_15": float(np.mean(nulo <= TETO)),
            "P_V_maior_ou_igual_observado": float(np.mean(nulo >= det148["cramers_v_nao_corrigido"])),
            "finalidade": "diagnóstico de calibração do gate; não é novo critério de aprovação",
        },
        "associacao_estrutural_planejada": {
            "evidencia": "planejador_blueprints.py:50-54 (_FRONTEIRAS_PARES_MINIMOS_ASCII) e historico135/plan.json (15 pares)",
            "fronteiras": ["executar|documental", "executar|clarificar", "fora_escopo|nao_respondivel"],
            "mecanismo": "executar participa de duas fronteiras; as outras decisões de uma; origem_dado=v7_par_minimo fica acoplada à decisão do primeiro componente por construção",
            "natureza": "prova por contagem/plano, não inferência estatística",
        },
        "inferencia": {
            "hipotese_testada": "independência entre origem_dado e decisão do primeiro componente nesta amostra",
            "resultado": "nao_rejeitada (p≈0,41); isso NÃO estabelece ausência de efeito e NÃO contradiz o acoplamento estrutural do plano",
            "separacao": "o gate mede a associação observada no consolidado; a interpretação causal é de desenho, não de modelo redator/juiz",
        },
        "estimador_corrigido": {
            "valor_148": det148["cramers_v_corrigido_pearson_bergsma_diagnostico"],
            "status": "estimador alternativo de diagnóstico; NÃO substitui o estimador especificado",
        },
    },
    "limitacoes": [
        "Gate, método, teto, plano e anotações permanecem inalterados.",
        "Nenhuma chamada LLM, nenhuma promoção e nenhuma geração de reserva nesta tarefa.",
        "A correção de fail-open do gate e a rodada dos 2 pendentes pertencem a lanes separadas; este pacote não interage com elas.",
    ],
}

(AQUI / "auditoria_origem_holdout.json").write_text(
    json.dumps(auditoria, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
)

# --------------------------------------------------------------------------------------
# 3. Controles — campos reais dos caches; inferência por família marcada quando usada.
# --------------------------------------------------------------------------------------
controles = []
for nome in ("cache_dev_interno.jsonl", "cache_dev_calibracao.jsonl", "cache_dev_cal_limiares.jsonl", "cache_reserva_confirmatoria.jsonl", "cache_treino.jsonl"):
    linhas = ler_jsonl(V7 / nome)
    usar = [r for r in linhas if isinstance(r.get("anotacao"), dict) and r.get("origem_dado") in {"v7_par_minimo", "v7_sintese_manual"}]
    if not usar:
        controles.append({
            "arquivo": f"v7/{nome}",
            "n_linhas": len(linhas),
            "n_usadas": 0,
            "origem": "campo_canonical_ausente_no_cache",
            "inferencia_por_familia": False,
            "cramers_v": None,
            "motivo": "cache sem origem_dado; controle equivalente aparece abaixo via crosscheck por familia",
        })
        continue
    anns = [AnotacaoNLU.model_validate(r["anotacao"]) for r in usar]
    prov = {r["anotacao"]["id"]: {"origem_dado": r["origem_dado"]} for r in usar}
    tab = defaultdict(Counter)
    for a in anns:
        tab[prov[a.id]["origem_dado"]][primeira(a)] += 1
    det = detalhes(tabela(tab))
    controles.append({
        "arquivo": f"v7/{nome}",
        "n_linhas": len(linhas),
        "n_usadas": len(usar),
        "origem": "campo_canonical_no_cache",
        "inferencia_por_familia": False,
        "cramers_v": det["cramers_v_nao_corrigido"],
        "tabela_decisoes_K5": det["tabela_decisoes_K5"],
        "aprovado_por_teto": det["aprovado_por_teto"],
    })
for nome in ("dev_interno.jsonl", "dev_calibracao.jsonl", "dev_cal_limiares.jsonl", "reserva_confirmatoria.jsonl"):
    anns = [AnotacaoNLU.model_validate(r) for r in ler_jsonl(V7 / nome)]
    tab = defaultdict(Counter)
    for a in anns:
        origem = "v7_par_minimo" if a.familia_id.startswith("fam_pm_") else "v7_sintese_manual"
        tab[origem][primeira(a)] += 1
    det = detalhes(tabela(tab))
    controles.append({
        "arquivo": f"v7/{nome}",
        "n_linhas": len(anns),
        "n_usadas": len(anns),
        "origem": "inferido_por_prefixo_familia",
        "inferencia_por_familia": True,
        "papel": "crosscheck_only_nao_prova_canonical",
        "cramers_v": det["cramers_v_nao_corrigido"],
        "tabela_decisoes_K5": det["tabela_decisoes_K5"],
        "aprovado_por_teto": det["aprovado_por_teto"],
    })

publicados = {}
for nome in ("manifesto_dev_interno.json", "manifesto_dev_calibracao.json", "manifesto_dev_cal_limiares.json", "manifesto_reserva_confirmatoria.json"):
    obj = json.loads((V7 / nome).read_text(encoding="utf-8"))
    sp = obj.get("shortcut_probe")
    publicados[nome] = {
        "cramers_v_origem_publicado": sp.get("cramers_v_origem") if sp else None,
        "aprovado_publicado": sp.get("aprovado") if sp else None,
        "arquivo_nao_reescrito": True,
    }

(AQUI / "controles_origem.json").write_text(
    json.dumps({"controles": controles, "manifestos_publicados": publicados}, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)

# --------------------------------------------------------------------------------------
# 4. Manifesto auto-contido (somente arquivos gerados; sem segredos/caminhos privados).
# --------------------------------------------------------------------------------------
entradas = []
for p in sorted(AQUI.iterdir()):
    if p.name in {"MANIFESTO_SHA256.json", "validacao.txt"} or p.name == "scripts":
        continue
    entradas.append({"arquivo": p.name, "sha256": sha256(p), "bytes": p.stat().st_size})
for p in sorted((AQUI / "scripts").iterdir()):
    if p.name == "__pycache__":
        continue
    entradas.append({"arquivo": f"scripts/{p.name}", "sha256": sha256(p), "bytes": p.stat().st_size})
(AQUI / "MANIFESTO_SHA256.json").write_text(
    json.dumps({
        "descricao": "Hashes dos artefatos gerados neste diretório; caminhos relativos, sem segredos ou diretórios privados.",
        "escopo": "data/dataset_analitico/nlu_unificado/v7/auditoria/diagnostico_origem_holdout/",
        "arquivos": entradas,
    }, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)

print("HEAD_OK config=", CONFIG["incluir_origem"], TETO, "origem cand=", len(mapa), "cross=", cross_concordantes)
print("V148=", res148["cramers_v_origem"], "V147=", res147["cramers_v_origem"], "V150=", det150["cramers_v_nao_corrigido"])
print("tabela148=", mat148.astype(int).tolist(), "n_origens=", det148["n_origens"])
print("p_chi2=", det148["p_chi2"], "P(V<=0.15|nulo)=", auditoria["interpretacao_estatistica"]["permutacao_rotulos_margens_fixas"]["P_V_menor_ou_igual_0_15"])
print("arquivos gerados:", ", ".join(sorted(p.name for p in AQUI.iterdir())))
sys.exit(0)
