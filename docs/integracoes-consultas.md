# Consultas externas declarativas (Contrato v2)

## Fronteira

O provedor é responsável pelo significado epidemiológico dos indicadores, autorização, consulta, regras de filtragem e metadados de qualidade (corte, completude e avisos). O EpidemAI interpreta o pedido, valida o escopo contra o catálogo declarativo, propõe ou executa leituras somente-GET e formata o resultado deterministicamente. O EpidemAI **não** abre o banco analítico do provedor, **não** calcula taxas ausentes e **não** executa SQL como fallback. O índice SQLite documental do RAG permanece local.

Este contrato (v2) suporta:

- **Tipos de resultado estruturados (`tipo_resultado`):** `inteiro`, `numero`, `ranking`, `distribuicao`, `proporcao`, `comparacao`, `serie_temporal` e `tabela` (com `caminho_dados`, `campo_chave`, `campo_valor` e `campos_exibicao` opcionais).
- **Parâmetros opcionais, multivalorados e papéis semânticos (`Parametro`):** `obrigatorio`, `multiplo` (serializado como query params repetidos, ex.: `years=2023&years=2024`), `apenas_negacao`, `papel` (`filtro`, `dimensao`, `limite`, `ordem`, `alvo`, `metrica`, `granularidade`), `enum`, `aliases`, `aliases_numericos` e `descricao`.
- **Reuso de filtros (`parametros_comuns` + `herdar_parametros`):** o catálogo pode declarar blocos compartilhados de parâmetros uma única vez e herdá-los nas operações, mantendo manifestos completos abaixo do teto de 256 KiB.
- **Planos compostos multi-etapas (DAG):** perguntas compostas encadeadas (ex.: total + ranking top-1 + proporção filtrada pelo resultado do ranking) são assinadas em um único token HMAC, com encadeamento determinístico de chaves vencedoras e tratamento explícito de empates (até 5 itens empatados).
- **Metadados de qualidade (`campos_qualidade`):** mapeia `corte`, `completude` e `avisos` tanto no topo da resposta quanto dentro de `qualidade.{campo}`.

## Configuração

O proprietário do provedor mantém o catálogo. O deployment monta uma cópia confiável no processo e informa o caminho via `EPIDEMAI_CAPACIDADES`:

```bash
export EPIDEMAI_CAPACIDADES=/caminho/absoluto/capacidades.json
export EPIDEMAI_NLU_ATIVO=true
export EPIDEMAI_NLU_MULTI_ATIVO=true
export EPIDEMAI_PLANEJADOR_MODO=encoder
export EPIDEMAI_CONSULTA_AUTO_CONFIRMAR=false   # true executa leituras aprovadas sem clique manual
make subir
```

Não há caminho padrão para repositórios vizinhos. Sem `EPIDEMAI_CAPACIDADES`, o catálogo é vazio e pedidos analíticos retornam `rota=NAO_RESPONDIVEL` (`motivo=catalog_empty`). Qualquer alteração no arquivo invalida propostas pendentes.

Exemplo sintético agnóstico de domínio (v2):

```json
{
  "parametros_comuns": {
    "filtros_base": {
      "ano": {"tipo": "inteiro", "nome_http": "years", "obrigatorio": false, "multiplo": true, "minimo": 1900, "maximo": 2030}
    }
  },
  "operacoes": [
    {
      "id": "ranking_acervo",
      "descricao": "Ranking de itens publicados por categoria.",
      "recorte_publico": "Acervo público da biblioteca; inclui data de corte e completude.",
      "url": "http://127.0.0.1:9000/ranking",
      "herdar_parametros": ["filtros_base"],
      "parametros": {
        "dimensao": {"tipo": "texto", "nome_http": "dimensao", "obrigatorio": true, "papel": "dimensao", "enum": ["categoria", "idioma"]},
        "limite": {"tipo": "inteiro", "nome_http": "limit", "obrigatorio": false, "papel": "limite", "minimo": 1, "maximo": 50}
      },
      "campo_resultado": "itens",
      "tipo_resultado": "ranking",
      "campo_chave": "chave",
      "campo_valor": "valor",
      "permite_agrupamento": true,
      "rotulo": "Ranking da biblioteca",
      "unidade": "itens",
      "fonte": "Biblioteca de demonstração",
      "campos_qualidade": {"corte": "data_corte", "completude": "completude"}
    }
  ]
}
```

O `SRAGBack` mantém seu manifesto completo v2 em `integrations/epidemai-srag-v2-docker.json` (montado por `integrations/epidemai.compose.yml` apontando para `/api/query/{metric,ranking,proportion,compare,series,profile}`), além dos exemplos mínimos v1 (`integrations/epidemai-contagem.json` e `integrations/epidemai-summary-docker.json`).

## Roteamento NLU + `PlanejadorEncoder` (zero LLM no binding)

Em produção (`EPIDEMAI_NLU_ATIVO=true`, `EPIDEMAI_PLANEJADOR_MODO=encoder`):

1. **`RoteadorHibridoNLU` (`src/epidemai/aplicacao/roteador_nlu.py`):** higieniza o histórico (descartando boilerplate de propostas/resultados para preservar o orçamento de tokens) e executa o modelo NLU (`nlu-caminho-b-v6` / `v7` em OpenVINO INT8) para classificar intenções (`documental`, `executar`, `clarificar`, `fora_escopo`, `nao_respondível`) e segmentar pedidos multi-componente com grafo de dependências.
2. **`PlanejadorEncoder` (`src/epidemai/consultas/planejador_encoder.py`):** seleciona a operação usando o embedder compartilhado (`colibri-32k-ov-int8` com prompts assimétricos `document`/`query`), extrai spans com `GLiNER2` (OpenVINO INT8) e aplica o **`Scope-Faithfulness Gate` (`src/epidemai/consultas/escopo.py`)**.
3. **`Scope-Faithfulness Gate` v2:** valida compatibilidade estrutural (`ranking`, `proporcao`, `comparacao`, `serie_temporal`, escalar) contra o `tipo_resultado` da operação, extrai parâmetros multivalorados, `limite`/`ordem`, `alvo` (sem contaminar o denominador de proporções) e bloqueia recortes/métricas fora do catálogo com `rota=NAO_RESPONDIVEL` (`motivo=unsupported_by_catalog`), sem gerar token assinável.
4. Quando `EPIDEMAI_NLU_ATIVO=false`, o fallback documental direto permanece limitado a definições completas de uma palavra (`O que é X?` / `Defina X.`).

## Confirmação assinada e `EPIDEMAI_CONSULTA_AUTO_CONFIRMAR`

- **Modo padrão (`EPIDEMAI_CONSULTA_AUTO_CONFIRMAR=false`):**
  1. `POST /perguntar` ou `/perguntar-stream` retorna `selo=SEM_RESPOSTA`, `rota=CONFIRMAR` e `proposta_consulta` contendo `token` HMAC-SHA256 (TTL 300 s, vinculado ao digest SHA-256 do catálogo inteiro), operação (ou `passos` em plano composto), argumentos, `recorte_publico` e fonte.
  2. A confirmação envia `{"mensagem": "Confirmar consulta", "historico": [], "confirmacao_consulta": "<token>"}`. O servidor ignora mensagem/histórico e executa apenas o plano assinado.
- **Modo execução direta (`EPIDEMAI_CONSULTA_AUTO_CONFIRMAR=true`):**
  - Somente-leitura, opt-in explícito no deployment. A proposta continua sendo validada e assinada pelo mesmo contrato fechado, sendo executada em seguida e devolvida diretamente com `rota=CONSULTAR`, `resultado_consulta` (ou `resultados_consultas`), parâmetros aplicados, restrições fixas da fonte e metadados de qualidade.

Não persistir tokens no histórico, navegador ou logs. Manter 1 worker no processo API (segredo HMAC efêmero por configuração).

## Resultado, formatação e falhas

- Respostas executadas retornam `selo=DADO_PARCIAL`, `rota=CONSULTAR`, `resultado_consulta` (e `resultados_consultas` em planos compostos) e texto Markdown determinístico (valor escalar, tabela de ranking/comparação/série/perfil ou frase de proporção com numerador e denominador). Não há chamada ao LLM para reescrever números.
- Zero inteiro é válido; campo ausente, `null`, booleano, `NaN` ou negativo falha fechado com `contract_invalid`. Erros 401/403, 503 (`source_unavailable`, `cache_degraded`), timeout (10 s) ou payload > 128 KiB nunca acionam SQL local nem resposta numérica via RAG.
- Limites: catálogo até 256 KiB; resposta HTTP até 128 KiB; até 500 linhas por resultado estruturado; até 5 chaves empatadas no fan-out de planos compostos; redirects desabilitados.

## Suítes de teste principais

- `tests/test_consultas_externas.py`, `tests/test_confirmacao_consulta.py`, `tests/test_api_consultas_externas.py`
- `tests/test_escopo_consultas.py`, `tests/test_planejador_encoder.py`, `tests/test_hotfixes_contrato_p0.py`
- `tests/test_contrato_v2.py`, `tests/test_plano_composto_dag.py`
- `tests/test_fabrica_nlu.py`, `tests/test_pipeline_independente.py`
