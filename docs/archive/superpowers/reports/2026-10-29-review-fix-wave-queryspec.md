# Relatório de Execução — Fix Wave Final QuerySpec

**Data:** 29 de Outubro de 2026  
**Status:** Concluído com Sucesso  
**Mensagem de Commit:** `fix(queryspec): saneamento de ancoras temporais, localidades rurais e normalizacao de idades`

---

## 1. Escopo das Correções Implementadas

### Finding 1: Ancoragem de Janelas Temporais Relativas (`snapshot_epi_ate`)
- **Arquivo modificado:** `src/epidemai/compilador_generico.py` e `src/epidemai/executor_generico.py`
- **Comportamento:**
  - `compilar_query_spec_sql` aceita o argumento opcional `data_ancora: dt.date | str | None = None`.
  - Ao compilar `spec.tempo.ultimos`, se `data_ancora` for informada, gera SQL `f"{col} >= date(?, ?)"` com a data âncora serializada em ISO format como parâmetro e o modificador de tempo relativo.
  - `executar_query_spec_local` passa `prov.snapshot_epi_ate or hoje` como `data_ancora` para `compilar_query_spec_sql`.

### Finding 2: Canonicalização de Sub-Localidades Rurais
- **Arquivo modificado:** `src/epidemai/compilador_generico.py`
- **Comportamento:**
  - Importação de `_canonical_bairro` de `epidemai.consulta`.
  - Em `_compilar_condicao`: quando `col == "_bairro"` e `cond.campo == "BAIRRO_REF"` (case-insensitive), valores textuais são canonicalizados com `_canonical_bairro(valor)`.
  - Sub-localidades rurais como `"ZONA RURAL"`, `"AREA RURAL"` e `"SITIO MAISA"` mapeiam deterministicamente para `"AREA RURAL DE MOSSORO"`, retornando os 133 casos reais em vez de 0 linhas.
  - Tratamento idêntico aplicado para coleções no operador `"em"` e limites no operador `"entre"`.

### Finding 3: Operador `entre` para `unidade == 'meses'`
- **Arquivo modificado:** `src/epidemai/compilador_generico.py`
- **Comportamento:**
  - Em `_compilar_idade`: quando `op == "entre"` e `idade.unidade == "meses"`, compila:
    `"((TP_IDADE = 2 AND NU_IDADE_N BETWEEN ? AND ?) OR (TP_IDADE = 1 AND NU_IDADE_N BETWEEN ? AND ?))"` com parâmetros posicionais `[idade.valor, idade.valor_ate, idade.valor * 30.4, idade.valor_ate * 30.4]`.

### Finding 4: Normalização de `NU_IDADE_N` em Agregações Estatísticas (`media`, `minimo`, `maximo`)
- **Arquivo modificado:** `src/epidemai/compilador_generico.py` e `src/epidemai/executor_generico.py`
- **Comportamento:**
  - Em `_compilar_medida`: para `tipo in ("media", "duracao_media", "minimo", "maximo")` e `campo_med in ("NU_IDADE_N", "IDADE_ANOS", "IDADE")`, usa a expressão SQL canônica de normalização de idades para anos:
    ```sql
    (CASE WHEN TP_IDADE = 3 OR TP_IDADE IS NULL THEN NU_IDADE_N WHEN TP_IDADE = 2 THEN NU_IDADE_N / 12.0 WHEN TP_IDADE = 1 THEN NU_IDADE_N / 365.25 ELSE 0 END)
    ```
  - Em `executor_generico.py`, preserva a precisão de ponto flutuante em `minimo` e `maximo` sem truncar idades parciais para inteiro.

### Finding 5: `ano_fora_do_snapshot` com `SEM_RESPOSTA`
- **Arquivo modificado:** `src/epidemai/executor_generico.py`
- **Comportamento:**
  - Ao detectar anos fora da cobertura do snapshot (`< 2020` ou `> 2026`), define explicitamente `resultado["valor"] = None`, `resultado["selo"] = "SEM_RESPOSTA"`, `resultado["motivo"] = "ano_fora_do_snapshot"`, em vez de retornar `valor: 0` e `selo: "DADO_PARCIAL"`.

---

## 2. Testes de Regressão

Foram criados novos testes automatizados em:
- `tests/test_compilador_generico.py`:
  - `test_compilacao_tempo_ultimos_com_data_ancora`
  - `test_compilacao_bairro_ref_sub_localidades_rurais_canonicalizacao`
  - `test_compilacao_idade_entre_meses`
  - `test_compilacao_normalizacao_idade_em_agregacoes_estatisticas`
- `tests/test_executor_generico.py`:
  - `test_executar_tempo_ultimos_ancorado_no_snapshot`
  - `test_executar_sub_localidades_rurais_canonicalizadas`
  - `test_executar_idade_entre_meses`
  - `test_executar_agregacoes_estatisticas_idade_normalizada`
  - `test_executar_ano_fora_do_snapshot_sem_resposta`

---

## 3. Resumo da Verificação

- **Comando executado:** `PYTHONPATH=src ~/rvenv/bin/python -m pytest tests/ -q`
- **Resultado:** 444 testes passaram (1 warning deprecation do starlette testclient).
- **Cobertura:** 100% dos testes da suíte completa (incluindo as 30 perguntas-ouro e regressoes p0) verdes.
