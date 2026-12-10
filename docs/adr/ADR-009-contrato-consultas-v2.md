# ADR-009: Contrato Declarativo de Consultas v2 e Execução Multi-Etapas (DAG)

| Campo | Valor |
| --- | --- |
| **Arquivo** | `docs/adr/ADR-009-contrato-consultas-v2.md` |
| **Status** | Implementado e verificado |
| **Data** | 2026-12-10 |
| **Relação com ADR-008** | Preserva 100% os 9 contratos de camadas do `.importlinter` (`http → aplicacao → rag \| consultas \| nlu → core`) e o desacoplamento total de SRAG no `EpidemAI`. |

## Contexto

A primeira versão do contrato externo (`docs/integracoes-consultas.md` v1) suportava apenas leituras escalares únicas (`tipo_resultado ∈ {inteiro, numero}`), parâmetros escalares repetidos por operação, confirmação exclusiva para 1 consulta por turno e nenhuma propagação de resultado entre subpedidos.

A auditoria sistemática ao vivo contra o `SRAGBack` demonstrou que:

1. Mais de 30 endpoints analíticos já existentes no provedor (rankings, distribuições, proporções, comparações, séries temporais, perfis clínicos/vacinais/maternos/comorbidades) eram inacessíveis pelo contrato v1.
2. Superlativos/agrupamentos (`"Quais os 5 bairros com mais casos?"`) vazavam no Scope Gate para operações escalares (`total_notificacoes`), entregando o total geral em vez de recusar ou ranquear.
3. O histórico do chat contendo blocos de propostas e restrições estourava o orçamento de tokens do NLU, quebrando perguntas subsequentes com `MSG_ESTRUTURA`.
4. Pedidos compostos encadeados (ex.: total + ranking top-1 + proporção filtrada pelo líder) eram recusados em `_executar_multi` (`len(propostas) > 1`) e não podiam propagar o valor vencedor (nem tratar empates).

## Decisão

Evoluir o contrato de forma **100% declarativa e agnóstica a domínio** em `epidemai.consultas` e `epidemai.aplicacao`:

1. **`catalogo.py` (v2 retrocompatível):**
   - Adiciona `parametros_comuns` / `herdar_parametros` no `Catalogo`.
   - Adiciona `multiplo: bool` e `papel` (`filtro`, `dimensao`, `limite`, `ordem`, `alvo`, `metrica`, `granularidade`) em `Parametro`, serializando listas como parâmetros HTTP repetidos.
   - Expande `tipo_resultado` para `inteiro`, `numero`, `ranking`, `distribuicao`, `proporcao`, `comparacao`, `serie_temporal` e `tabela`, com `caminho_dados`, `campo_chave`, `campo_valor`, `campos_exibicao` e flags `permite_agrupamento`/`permite_proporcao`.
2. **`escopo.py` e `planejador_encoder.py`:**
   - Introduz `detectar_intencao_estrutural` e `operacao_compativel_com_intencao`, impedindo vazamento de ranking/proporção/comparação/série para escalares.
   - Prioriza parâmetros `papel="alvo"` sobre filtros homólogos para não contaminar denominadores em proporções.
   - Utiliza prompts assimétricos (`document`/`query`) no pareador com `colibri-32k-ov-int8`.
3. **`orquestrador.py`, `orquestrador_chat.py` e `roteador_nlu.py`:**
   - Higieniza o histórico enviado ao NLU (mantendo apenas falas curtas do usuário e fazendo fallback sem histórico quando o contexto antigo degrada a confiança de uma pergunta autossuficiente).
   - Introduz `_ConfirmacaoComposta` / `propor_plano_composto`: múltiplos passos validados em um único token HMAC-SHA256, com inferência agnóstica de `binding_chave` a partir de dimensões de passos `ranking`/`distribuicao` e fan-out controlado para empates (até 5 itens).
   - Conecta `EPIDEMAI_CONSULTA_AUTO_CONFIRMAR` (default `false`) no `Settings` e na fábrica de consultas, executando somente planos validados e assinados pelo mesmo contrato fechado.
   - Usa `html.escape(..., quote=False)` para preservar proteção contra tags HTML/XSS sem exibir `&quot;` em Markdown/UI.

## Consequências

- O `EpidemAI` permanece livre de SQL e de dependências sobre esquemas de provedores externos.
- Qualquer provedor (ex.: `SRAGBack` via `/api/query/{metric,ranking,proportion,compare,series,profile}`) consegue expor toda a sua superfície analítica em um único manifesto compacto (< 60 KB), com data de corte e completude declarados.
- Os 9 contratos `.importlinter` e a suíte de integridade permanecem 100% preservados.
