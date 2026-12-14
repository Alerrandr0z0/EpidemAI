"""O RAG documental não importa o caminho de consultas analíticas."""
import os
import subprocess
import sys


def test_import_pipeline_nao_carrega_parser_analitico():
    codigo = """
import sys
import epidemai.rag.pipeline
proibidos = {
    'estado_conversacional', 'padroes_consulta', 'roteador', 'resolvedor',
    'parametrizacao', 'query_spec', 'vocabulario', 'analitico',
    'claims_guard', 'executor_generico',
}
carregados = {n for n in sys.modules if n.startswith('epidemai.')
              and proibidos.intersection(n.split('.'))}
assert not carregados, sorted(carregados)
"""
    resultado = subprocess.run(
        [sys.executable, "-c", codigo], env=os.environ.copy(),
        capture_output=True, text=True, timeout=60,
    )
    assert resultado.returncode == 0, resultado.stdout + resultado.stderr
