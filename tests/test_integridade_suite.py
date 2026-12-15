from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parent.parent
MANIFESTO_MIGRACOES = Path("docs/superpowers/reports/desacoplamento-migracoes-testes.json")
CAMINHOS_MIGRAVEIS = frozenset({
    "tests/test_api_analitico.py",
    "tests/test_avaliacao_nlu_unificado.py",
    "tests/test_avaliar.py",
    "tests/test_ciclo_nlu.py",
    "tests/test_config.py",
    "tests/test_context.py",
    "tests/test_decodificacao_nlu.py",
    "tests/test_guard.py",
    "tests/test_imports_publicos.py",
    "tests/test_integracao_nlu.py",
    "tests/test_llm_client.py",
    "tests/test_llm_tipagem_regressao.py",
    "tests/test_modelo_nlu.py",
    "tests/test_modelo_nlu_v5.py",
    "tests/test_openvino.py",
    "tests/test_pendencias_revisao.py",
    "tests/test_pipeline.py",
    "tests/test_retrieval.py",
    "tests/test_retrieval_pool_batch.py",
    "tests/test_telemetria.py",
})
CAMINHOS_LEGADO_DESCARTADOS = frozenset({
    "tests/test_agregacao_selos_analiticos.py",
    "tests/test_amostragem_nlu.py",
    "tests/test_auditar_acumulacao_real.py",
    "tests/test_avaliacao_nlu_piloto.py",
    "tests/test_avaliar_backends.py",
    "tests/test_benchmark_openvino_variantes.py",
    "tests/test_cache_conversacional_concorrencia.py",
    "tests/test_caracterizacao_funcoes_io.py",
    "tests/test_caracterizacao_funcoes_puras.py",
    "tests/test_cartao.py",
    "tests/test_claims_guard.py",
    "tests/test_compilador_generico.py",
    "tests/test_consulta_dados.py",
    "tests/test_dataset_analitico.py",
    "tests/test_db_utils.py",
    "tests/test_estado_conversacional.py",
    "tests/test_executor_generico.py",
    "tests/test_expansao_lote1.py",
    "tests/test_exportadores_nlu.py",
    "tests/test_extrasor_slots.py",
    "tests/test_fallback_analitico.py",
    "tests/test_intencao.py",
    "tests/test_kaggle_nlu.py",
    "tests/test_kaggle_notebook_auditoria.py",
    "tests/test_openvino_config_regressao.py",
    "tests/test_padroes_consulta.py",
    "tests/test_parametrizacao_nlu.py",
    "tests/test_parser_parametrizacao.py",
    "tests/test_pedidos_mistos.py",
    "tests/test_piloto_nlu.py",
    "tests/test_query_spec_contrato.py",
    "tests/test_queryspec_p0_regressoes.py",
    "tests/test_registro_campos.py",
    "tests/test_reranker_backends.py",
    "tests/test_reranker_modulo.py",
    "tests/test_resolucao_mista.py",
    "tests/test_resolvedor.py",
    "tests/test_reuso_analise_request.py",
    "tests/test_roteador.py",
    "tests/test_semantica.py",
    "tests/test_sintetizador.py",
    "tests/test_sql_fragmentos.py",
    "tests/test_stream_analitico_fases.py",
    "tests/test_suite_linguistica.py",
    "tests/test_treinar_cli.py",
    "tests/test_treino_debertinha.py",
    "tests/test_vocabulario.py",
    "tests/test_wrapper_litert.py",
    "tests/test_hippo.py",
})


def _linhas_com_caminho(diff: str):
    """Associa remoções ao caminho original (edição ou deleção autorizada); renomes não recebem exceção."""
    original = atual = None
    deletado = False
    for linha in diff.splitlines():
        if linha.startswith("diff --git "):
            original = atual = None
            deletado = False
        elif linha.startswith("--- "):
            original = linha[6:] if linha.startswith("--- a/") else None
            atual = None
            deletado = False
        elif linha.startswith("+++ "):
            if linha == "+++ /dev/null":
                atual = None
                deletado = original is not None
            else:
                atual = linha[6:] if linha.startswith("+++ b/") else None
                deletado = False
        yield (original if (original == atual or deletado) else None), linha


def _linhas_sem_migracoes(diff: str, raiz: Path, ref_base: str) -> list[str]:
    """Exime apenas arquivos inteiros aprovados, com baseline e bytes fixados.

    Manifesto ausente/inválido ou qualquer divergência falha fechado, mesmo sem
    remoções no diff. Não muda a baseline nem autoriza o próprio gate.
    """
    try:
        manifesto = json.loads((raiz / MANIFESTO_MIGRACOES).read_text())
        if not isinstance(manifesto, dict):
            raise ValueError("manifesto deve ser objeto")
        for campo in ("reason", "user_authorization"):
            if not isinstance(manifesto.get(campo), str) or not manifesto[campo].strip():
                raise ValueError(f"manifesto sem {campo}")
        commit = manifesto.get("baseline_commit")
        if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise ValueError("baseline_commit inválido")
        base_atual = subprocess.check_output(
            ["git", "rev-parse", "--verify", ref_base], cwd=raiz, text=True,
        ).strip()
        if base_atual != commit:
            raise ValueError("baseline alterada; revisão necessária")
        entradas = manifesto.get("entries")
        if not isinstance(entradas, list) or not entradas:
            raise ValueError("entries deve ser lista não vazia")
        linhas = list(_linhas_com_caminho(diff))
        com_remocoes = {
            caminho for caminho, linha in linhas
            if linha.startswith("-") and not linha.startswith("---")
            and any(termo in linha for termo in ("def test_", "assert "))
        }
        aprovados = set()
        for entrada in entradas:
            if not isinstance(entrada, dict):
                raise ValueError("entrada deve ser objeto")
            caminho = entrada.get("path")
            eh_deletado = entrada.get("deleted", False)
            if not isinstance(eh_deletado, bool):
                raise ValueError("campo deleted deve ser booleano")
            permitidos = CAMINHOS_LEGADO_DESCARTADOS if eh_deletado else CAMINHOS_MIGRAVEIS
            # Igualdade exata exclui traversal, absolutos, aliases e o próprio gate.
            if not isinstance(caminho, str) or caminho not in permitidos:
                raise ValueError("path não autorizado")
            if caminho in aprovados:
                raise ValueError("path duplicado")
            if caminho not in com_remocoes:
                raise ValueError("entrada sem remoção real de teste/assert")
            if not isinstance(entrada.get("reviewed_tradeoffs"), str) or not entrada["reviewed_tradeoffs"].strip():
                raise ValueError("entrada sem reviewed_tradeoffs")
            arquivo = raiz / caminho
            if arquivo.resolve() != raiz.resolve() / caminho or arquivo.is_symlink():
                raise ValueError("path não pode usar symlink")
            original = subprocess.check_output(
                ["git", "show", f"{commit}:{caminho}"], cwd=raiz,
            )
            orig_digest = entrada.get("original_sha256")
            if not isinstance(orig_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", orig_digest):
                raise ValueError("original_sha256 inválido")
            if hashlib.sha256(original).hexdigest() != orig_digest:
                raise ValueError(f"{caminho}: original_sha256 divergente; revisão necessária")
            if eh_deletado:
                if arquivo.exists():
                    raise ValueError(f"{caminho}: marcado deleted=true, mas ainda existe no disco")
                if entrada.get("approved_sha256") is not None:
                    raise ValueError(f"{caminho}: deleted=true não pode declarar approved_sha256")
            else:
                app_digest = entrada.get("approved_sha256")
                if not isinstance(app_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", app_digest):
                    raise ValueError("approved_sha256 inválido")
                if hashlib.sha256(arquivo.read_bytes()).hexdigest() != app_digest:
                    raise ValueError(f"{caminho}: approved_sha256 divergente; revisão necessária")
            aprovados.add(caminho)
        return [linha for caminho, linha in linhas if caminho not in aprovados]
    except (OSError, subprocess.CalledProcessError, TypeError) as erro:
        raise ValueError(f"não foi possível validar manifesto de migrações: {erro}") from erro


def test_sem_remocao_de_testes_ou_asserts() -> None:
    if not (RAIZ / ".git").exists():
        pytest.skip("exige checkout git ativo")
    ref_base = None
    for ref in ("main", "origin/main"):
        try:
            subprocess.check_output(
                ["git", "rev-parse", "--verify", ref],
                cwd=RAIZ,
                text=True,
                stderr=subprocess.DEVNULL,
            )
            ref_base = ref
            break
        except (FileNotFoundError, subprocess.CalledProcessError):
            continue
    if not ref_base:
        pytest.skip("branch base (main ou origin/main) nao encontrada")
    try:
        diff = subprocess.check_output(
            ["git", "diff", "--unified=0", ref_base, "--", "tests/"],
            cwd=RAIZ,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        pytest.skip("git indisponivel")
    diff = "\n".join(_linhas_sem_migracoes(diff, RAIZ, ref_base))
    remocoes = [
        linha
        for linha in diff.splitlines()
        if linha.startswith("-")
        and not linha.startswith("---")
        and any(termo in linha for termo in ("def test_", "assert "))
    ]
    assert remocoes == [], f"asserções ou testes existentes foram removidos ou alterados: {remocoes}"
