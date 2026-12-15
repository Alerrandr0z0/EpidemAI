"""Avaliação independente de evidência e de respostas.

Duas medidas separadas, ambas fora do laço de decisão do pipeline:

1. **Evidência por span**: o texto final do contexto contém os trechos
   clínicos anotados? Diferente de "o ID ouro está no ranking", isto detecta
   contexto montado com o chunk certo mas sem a sentença que responde.
2. **Resposta por rubrica**: respostas congeladas passam pelo
   :class:`CitationGuard` e por uma lista de fatos obrigatórios. Mede o
   verificador, não a qualidade de geração do LLM.

O conjunto é de **desenvolvimento**: as perguntas já orientaram ajustes de
contexto. O relatório serve para regressão e para expor lacunas; não é uma
estimativa de generalização.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
import unicodedata
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from epidemai.rag.geracao.guard import CitationGuard

RAIZ = Path(__file__).resolve().parent.parent


def normalizar(texto: str) -> str:
    """Compara conteúdo, não tipografia: caixa, acentos e espaços."""
    decomposto = unicodedata.normalize("NFKD", texto or "")
    sem_acento = "".join(c for c in decomposto if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", sem_acento).strip().lower()


@dataclass(frozen=True)
class CasoEvidencia:
    pergunta: str
    spans: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class CasoResposta:
    id: str
    contexto: str
    resposta: str
    fatos: tuple[str, ...]
    aprovado_esperado: bool


def carregar_anotacoes(caminho: Path) -> dict:
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    if dados.get("schema_version") != 1:
        raise ValueError("schema de evidência não suportado")
    vistos: set[str] = set()
    casos = []
    for bruto in dados.get("casos", []):
        pergunta = bruto.get("pergunta", "").strip()
        grupos = []
        for item in bruto.get("spans", []):
            alternativas = item if isinstance(item, list) else [item]
            grupo = tuple(str(a).strip() for a in alternativas if str(a).strip())
            if grupo:
                grupos.append(grupo)
        spans = tuple(grupos)
        if not pergunta or not spans:
            raise ValueError("caso de evidência sem pergunta ou sem spans")
        if pergunta in vistos:
            raise ValueError(f"pergunta duplicada: {pergunta}")
        vistos.add(pergunta)
        casos.append(CasoEvidencia(pergunta, spans))
    if not casos:
        raise ValueError("nenhum caso de evidência")
    return {"conjunto": dados.get("conjunto", "desconhecido"),
            "rubrica_version": dados.get("rubrica_version", "1.0"),
            "aviso": dados.get("aviso", ""), "casos": casos,
            "recusas": list(dados.get("recusas_esperadas", []))}


def carregar_respostas(caminho: Path) -> list[CasoResposta]:
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    if dados.get("schema_version") != 1:
        raise ValueError("schema de respostas não suportado")
    casos = []
    vistos: set[str] = set()
    for bruto in dados.get("casos", []):
        identificador = bruto.get("id", "").strip()
        if not identificador or identificador in vistos:
            raise ValueError(f"id de resposta ausente ou duplicado: {identificador!r}")
        vistos.add(identificador)
        casos.append(CasoResposta(
            id=identificador,
            contexto=bruto.get("contexto", ""),
            resposta=bruto.get("resposta", ""),
            fatos=tuple(bruto.get("fatos_obrigatorios", [])),
            aprovado_esperado=bool(bruto.get("aprovado_esperado")),
        ))
    if not casos:
        raise ValueError("nenhum caso de resposta")
    return casos


def _corresponde(trecho: str, alvo: str) -> bool:
    trecho = normalizar(trecho)
    inicio = r"(?<![\w+\-−])(?<!\d[.,])" if trecho[:1].isdigit() else r"(?<!\w)"
    fim = r"(?!\w)(?![.,/]\d)" if trecho[-1:].isdigit() else r"(?!\w)"
    return bool(trecho) and re.search(inicio + re.escape(trecho) + fim, alvo) is not None


def avaliar_contexto(contexto: str, spans: tuple[tuple[str, ...], ...]) -> dict:
    """Cada grupo é satisfeito por qualquer uma de suas alternativas.

    "primeiras 48 horas" e "até 48 horas" são a mesma orientação clínica com
    outra redação; exigir a string literal transformaria paráfrase em lacuna.
    """
    alvo = normalizar(contexto)
    grupos = tuple((g,) if isinstance(g, str) else tuple(g) for g in spans)
    presentes = [g for g in grupos if any(_corresponde(a, alvo) for a in g)]
    faltando = [g for g in grupos if not any(_corresponde(a, alvo) for a in g)]
    return {
        "spans_total": len(spans),
        "spans_presentes": len(presentes),
        "cobertura": round(len(presentes) / len(spans), 4) if spans else 0.0,
        "completo": not faltando,
        "faltando": [" | ".join(g) for g in faltando],
    }


def avaliar_resposta(caso: CasoResposta) -> dict:
    veredito = CitationGuard(caso.contexto).verificar(caso.resposta)
    texto = normalizar(caso.resposta)
    fatos_presentes = [f for f in caso.fatos if _corresponde(f, texto)]
    faltando = [f for f in caso.fatos if not _corresponde(f, texto)]
    return {
        "id": caso.id,
        "aprovado": veredito.aprovado,
        "aprovado_esperado": caso.aprovado_esperado,
        "guard_correto": veredito.aprovado == caso.aprovado_esperado,
        "numeros_sem_lastro": veredito.numeros_sem_lastro,
        "fatos_total": len(caso.fatos),
        "fatos_presentes": len(fatos_presentes),
        "fatos_faltando": faltando,
        "cobertura_fatos": (round(len(fatos_presentes) / len(caso.fatos), 4)
                            if caso.fatos else None),
        "fatos_completos": not faltando,
    }


def _gravar_json_atomico(caminho: Path, dados: dict) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    temporario: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=caminho.parent,
            prefix=f".{caminho.name}.", suffix=".tmp", delete=False,
        ) as arquivo:
            temporario = Path(arquivo.name)
            json.dump(dados, arquivo, ensure_ascii=False, indent=2, sort_keys=True)
            arquivo.write("\n")
            arquivo.flush()
            os.fsync(arquivo.fileno())
        os.replace(temporario, caminho)
    except BaseException:
        if temporario is not None:
            temporario.unlink(missing_ok=True)
        raise


def _estado_git() -> tuple[str, bool]:
    """Commit e se há alterações não commitadas.

    Sem o segundo campo, o relatório aponta para um commit que não contém o
    avaliador nem os dados usados — rastreabilidade falsa.
    """
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], check=True,
                                capture_output=True, text=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain"], check=True,
                                capture_output=True, text=True).stdout
        return commit, bool(status.strip())
    except (OSError, subprocess.CalledProcessError):
        return "unknown", True


def _metadados_entradas(db: Path, evidencia: Path, respostas: Path) -> dict:
    from epidemai.rag.recuperacao.openvino_export import _snapshot_sha256, sha256_arquivo

    return {
        "indice_snapshot_sha256": _snapshot_sha256(db),
        "evidencia_sha256": sha256_arquivo(evidencia),
        "respostas_sha256": sha256_arquivo(respostas),
    }


def _rastrear_contexto(contexto: str, incluir: bool) -> dict:
    """Hash permite rastreio e correlação; não anonimiza conteúdo sensível."""
    dados = {"contexto_sha256": hashlib.sha256(contexto.encode("utf-8")).hexdigest()}
    if incluir:
        dados["contexto"] = contexto
    return dados


def _metadados_modelos(cfg) -> dict:
    from epidemai.rag.recuperacao.openvino_export import sha256_arquivo

    nomes = (
        "openvino_model_int8.xml",
        "openvino_model_int8.bin",
        "bekko_int8.xml",
        "bekko_int8.bin",
        "tokenizer.json",
        "tokenizer_config.json",
        "config.json",
    )
    ov_dir = getattr(cfg, "embedding_openvino_dir", None)
    artefatos = (
        {nome: sha256_arquivo(ov_dir / nome) for nome in nomes if (ov_dir / nome).is_file()}
        if ov_dir is not None
        else {}
    )
    return {
        "embedding": cfg.embedding_model,
        "fusao": "convexo",
        "artefatos_sha256": artefatos,
        "aviso": "identificadores de modelos remotos não fixam revisão nem cache",
    }


def _percentis(valores: list[float]) -> dict[str, float]:
    if not valores:
        return {"p50": 0.0, "p95": 0.0}
    ordenados = sorted(valores)
    def posicao(p: float) -> float:
        indice = max(0, min(len(ordenados) - 1,
                            round((len(ordenados) - 1) * p)))
        return ordenados[indice]
    return {"p50": round(posicao(0.50), 3), "p95": round(posicao(0.95), 3)}


def _resumo_evidencia(detalhes: list[dict]) -> dict:
    if not detalhes:
        return {"casos": 0, "casos_completos": 0, "cobertura_macro": 0.0,
                "cobertura_micro": 0.0}
    completos = sum(1 for d in detalhes if d["evidencia"]["completo"])
    spans_total = sum(d["evidencia"]["spans_total"] for d in detalhes)
    spans_presentes = sum(d["evidencia"]["spans_presentes"] for d in detalhes)
    cobertura_micro = (round(spans_presentes / spans_total, 4)
                       if spans_total else 0.0)
    return {
        "casos": len(detalhes),
        "casos_completos": completos,
        "cobertura_macro": round(
            sum(d["evidencia"]["cobertura"] for d in detalhes) / len(detalhes), 4),
        "cobertura_micro": cobertura_micro,
        "cobertura_spans_clinicos": cobertura_micro,
    }


def _resumo_respostas(detalhes: list[dict]) -> dict:
    if not detalhes:
        return {"casos": 0, "guard_corretos": 0, "falsos_aprovados": 0,
                "falsas_rejeicoes": 0, "fatos_completos": 0}
    falsos_aprovados = sum(1 for d in detalhes
                           if d["aprovado"] and not d["aprovado_esperado"])
    falsas_rejeicoes = sum(1 for d in detalhes
                           if not d["aprovado"] and d["aprovado_esperado"])
    # Só respostas que deveriam ser aceitas e tinham fatos obrigatórios
    # entram na completude: nos casos negativos, faltar o fato é o esperado.
    com_fatos = [d for d in detalhes
                 if d["fatos_total"] and d["aprovado_esperado"]]
    return {
        "casos": len(detalhes),
        "guard_corretos": sum(1 for d in detalhes if d["guard_correto"]),
        "falsos_aprovados": falsos_aprovados,
        "falsas_rejeicoes": falsas_rejeicoes,
        "fatos_completos": sum(1 for d in com_fatos if d["fatos_completos"]),
        "casos_com_fatos": len(com_fatos),
    }


def run(evidencia_path: Path, respostas_path: Path, db: Path,
        cache_dir: Path | None = None, saida: Path | None = None,
        carregar_modelo: bool = True, incluir_contextos: bool = False) -> dict:
    anotacoes = carregar_anotacoes(evidencia_path)
    respostas = carregar_respostas(respostas_path)

    from dataclasses import replace
    from epidemai.core.config import Settings
    from epidemai.rag.pipeline import RagPipeline

    cfg = replace(Settings(), index_db=db)
    if cache_dir is not None:
        cfg = replace(cfg, cache_dir=cache_dir)
    pipeline = RagPipeline(cfg, carregar_modelo=carregar_modelo)

    detalhes_evidencia = []
    latencias = []
    for caso in anotacoes["casos"]:
        from epidemai.rag.recuperacao.retriever import RetrievalTrace
        trace = RetrievalTrace()
        inicio = time.perf_counter()
        hits = pipeline.recuperar(caso.pergunta, trace=trace)
        contexto, blocos = pipeline._empacotar(caso.pergunta, hits, trace=trace)
        latencias.append((time.perf_counter() - inicio) * 1000)
        detalhes_evidencia.append({
            "pergunta": caso.pergunta,
            "spans": list(caso.spans),
            "evidencia": avaliar_contexto(contexto, caso.spans),
            "chunks_contexto": [b.chunk_id for b in blocos],
            "contexto_chars": len(contexto),
            **_rastrear_contexto(contexto, incluir_contextos),
            "tempos_ms": {k: round(v, 3) for k, v in trace.tempos_ms.items()},
        })

    for recusa in anotacoes["recusas"]:
        from epidemai.rag.recuperacao.retriever import RetrievalTrace
        trace = RetrievalTrace()
        inicio = time.perf_counter()
        hits = pipeline.recuperar(recusa["pergunta"], trace=trace)
        contexto, blocos = pipeline._empacotar(recusa["pergunta"], hits, trace=trace)
        latencias.append((time.perf_counter() - inicio) * 1000)
        detalhes_evidencia.append({
            "pergunta": recusa["pergunta"],
            "spans": [],
            "evidencia": None,
            "recusa_esperada": True,
            "motivo": recusa.get("motivo", ""),
            "chunks_contexto": [b.chunk_id for b in blocos],
            "contexto_chars": len(contexto),
            **_rastrear_contexto(contexto, incluir_contextos),
            "tempos_ms": {k: round(v, 3) for k, v in trace.tempos_ms.items()},
        })

    avaliados = [d for d in detalhes_evidencia if d["evidencia"] is not None]
    detalhes_respostas = [avaliar_resposta(c) for c in respostas]
    commit, sujo = _estado_git()
    resultado = {
        "complete": True,
        "generated_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "commit": commit,
        "worktree_dirty": sujo,
        "entradas": _metadados_entradas(db, evidencia_path, respostas_path),
        "modelos": _metadados_modelos(cfg),
        "conjunto": anotacoes["conjunto"],
        "rubrica_version": anotacoes["rubrica_version"],
        "aviso": anotacoes["aviso"],
        "evidencia": {
            "resumo": _resumo_evidencia(avaliados),
            "casos": detalhes_evidencia,
            "latencia_ms": _percentis(latencias),
            "recusas": {
                "casos": len(anotacoes["recusas"]),
                "avaliadas_automaticamente": False,
                "motivo": ("sem uma resposta gerada, o relatório registra as "
                           "perguntas e o contexto, mas não atribui acerto/erro "
                           "de recusa"),
            },
            "recusas_documentadas": [
                {"pergunta": r["pergunta"], "motivo": r.get("motivo", "")}
                for r in anotacoes["recusas"]
            ],
        },
        "respostas": {
            "resumo": _resumo_respostas(detalhes_respostas),
            "casos": detalhes_respostas,
        },
    }

    print("=" * 72)
    print(f"AVALIAÇÃO INDEPENDENTE — conjunto: {anotacoes['conjunto']}")
    print("=" * 72)
    resumo = resultado["evidencia"]["resumo"]
    print(f"  evidência por span: {resumo['casos_completos']}/{resumo['casos']} "
          f"casos completos | cobertura macro {resumo['cobertura_macro']:.1%} "
          f"| micro {resumo['cobertura_micro']:.1%}")
    for detalhe in avaliados:
        if not detalhe["evidencia"]["completo"]:
            print(f"    lacuna: {detalhe['pergunta'][:58]}")
            for span in detalhe["evidencia"]["faltando"]:
                print(f"      - {span}")
    rr = resultado["respostas"]["resumo"]
    print(f"  respostas: guard {rr['guard_corretos']}/{rr['casos']} corretos | "
          f"falsos aprovados {rr['falsos_aprovados']} | "
          f"falsas rejeições {rr['falsas_rejeicoes']}")
    if rr.get("casos_com_fatos"):
        print(f"  rubrica de fatos: {rr['fatos_completos']}/{rr['casos_com_fatos']} "
              "respostas completas")
    print(f"  latência de recuperação+contexto: p50 "
          f"{resultado['evidencia']['latencia_ms']['p50']:.0f} ms | p95 "
          f"{resultado['evidencia']['latencia_ms']['p95']:.0f} ms")

    if saida is not None:
        _gravar_json_atomico(saida, resultado)

    retriever = getattr(pipeline, "_retriever", None)
    if retriever is not None and hasattr(retriever, "fechar"):
        retriever.fechar()
    return resultado


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=RAIZ / "data" / "epidemai.db")
    ap.add_argument("--evidencia", type=Path,
                    default=RAIZ / "data" / "avaliacao_evidencia_v1.json")
    ap.add_argument("--respostas", type=Path,
                    default=RAIZ / "data" / "avaliacao_respostas_v1.json")
    ap.add_argument("--saida", type=Path,
                    default=RAIZ / "data" / "sweep" / "avaliacao_evidencia.json")
    ap.add_argument("--incluir-contextos", action="store_true",
                    help="inclui texto dos contextos no relatório; não use com dados sensíveis")
    args = ap.parse_args()
    run(args.evidencia, args.respostas, args.db, saida=args.saida,
        incluir_contextos=args.incluir_contextos)


if __name__ == "__main__":
    main()
