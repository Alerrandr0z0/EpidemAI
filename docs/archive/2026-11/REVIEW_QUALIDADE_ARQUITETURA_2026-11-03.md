# Review de qualidade, desempenho e arquitetura — 2026-11-03

Revisão da branch `feat/empacotamento-contexto`, commit `c70b8bc`.
Escopo: auditoria; nenhuma alteração funcional nesta revisão.

## Conclusão parcial: empacotamento e avaliação

Não há evidência de ótimo global. Os 19 casos foram usados para escolher
orçamento e estratégia; portanto são regressão/desenvolvimento, não uma
estimativa independente da generalização. Presença do ID ouro não garante
preservação da sentença-resposta, das exceções clínicas ou resposta correta.

### Alta — CitationGuard aceita valores clínicos sem lastro

`src/epidemai/guard.py:54-60` dispensa inteiros de 1–2 dígitos quando
`UNIDADE` não casa com a resposta. O filtro não restringe essa dispensa aos
números dentro de citações `[Fonte N]`. As unidades mg e dias não estão no
padrão; o `%` cercado por limites de palavra também não cobre o exemplo abaixo.

Sonda executada com contexto `Administrar 5 mg.`:

| Resposta | aprovado |
|---|---|
| Administrar 99 mg. | True |
| Reavaliar em 99 dias. | True |
| Letalidade de 99%. | True |

Defeito preexistente. Corrigir a exclusão de referências por posição/sintaxe
e cobrir doses, intervalos e percentuais. Mesmo corrigido, presença numérica
não verifica associação correta entre valor, entidade, unidade e condição.

### Alta — Fim de linha não equivale a fim de sentença clínica

`src/epidemai/context.py:92-113` aceita qualquer quebra de linha como fronteira.
Sonda com prefixo longo e `Administrar 2\n5 mg conforme avaliação.` retorna
fragmento terminado em `Administrar 2`. Uma abreviação como `Dr. Silva` também
pode ser interrompida em `Dr.`. A correção do ponto decimal é útil, mas não
justifica a garantia de nunca cortar números/sentenças.

É preciso distinguir quebras da extração de PDF, sentenças e tabelas; na
dúvida, omitir o fragmento. Preservar sentença completa ainda não garante
preservar uma exceção na sentença seguinte.

### Alta — O gate 19/19 não verifica evidência nem geração

`tests/test_retrieval_pool_batch.py:73-98` verifica interseção de IDs e não
avalia o texto preservado, não gera resposta e não chama `CitationGuard`.
Assim, a declaração anterior de ausência de violações do guard não está
demonstrada por esse teste. Requer avaliação independente com spans-resposta,
condições/exceções, evidências no final do chunk e questões sem resposta.

### Média — Desempenho e ótimo estão apresentados com certeza excessiva

`src/epidemai/context.py:75-80` chama 4800 de ponto Pareto e atribui ~0,2 s
ao acréscimo. +200 caracteres / 3,6 é uma estimativa de ~55 tokens de
orçamento, não uma medição do aumento real do contexto ou de TTFT: o
preenchimento residual também altera o volume entregue. Não houve novo
benchmark de latência nesta revisão.

Avaliar tempos por estágio e ponta a ponta, cold/warm, p50/p95, RSS, throughput
e concorrência 1/2/4, com qualidade pareada. Não prometer ganhos antes disso.

### Média — Reprodutibilidade dos artefatos OpenVINO é incompleta

`src/epidemai/openvino_export.py:26-29` permite calibrar sem exclusões quando
o arquivo de gabarito não existe; `:59` limita documentos a 1000 caracteres;
`:105-108` preserva aliases INT8 existentes mesmo depois de nova exportação;
`:110-112` registra apenas variante/modelo, sem hashes ou versões.

Falhar quando a exclusão obrigatória não está disponível; exportar em diretório
novo e publicar artefatos coerentes; registrar corpus, exclusões, versões,
revisão do modelo e hashes. Verificar representatividade por comprimentos e
estruturas, além do idioma. São melhorias de confiança operacional; não há
prova de que o artefato atual esteja incorreto.

A inspeção do XML local encontrou 38 `FakeQuantize` e 41 constantes `i8`,
compatíveis com quantização real. Já `openvino_reranker.py:32-40` reporta
`int8` incondicionalmente, mesmo aceitando outros XMLs em `:43-55`.

## Arquitetura e estabilidade — revisão independente

O monólito modular é adequado ao cenário CPU local. Manter a separação
API → orquestração → recuperação/contexto → runtime LLM, com SQLite e modelos
locais. Não há evidência que justifique microserviços ou um banco vetorial
remoto. Fortalecer contratos e limites dentro das fronteiras existentes.

### Alta — Transporte LLM pode aceitar resposta interrompida

`llm_client.py:207-232` converte apenas status HTTP em `LlmIndisponivel`;
exceções de transporte escapam. EOF sem `[DONE]` encerra normalmente e
`chat()` retorna o conteúdo acumulado. `pipeline.py:434-447` e
`deepsearch.py:732-742` capturam apenas `LlmIndisponivel` para resposta parcial.
O revisor reproduziu EOF prematuro e exceção de leitura em sonda isolada.
Normalizar falhas e tornar explícitos sucesso, resposta parcial e cancelamento.

### Alta — Limite de download não limita bytes recebidos

`deepsearch.py:192-194` lê todo o corpo com `httpx.get()` antes de recortar
`MAX_HTML_BYTES`. A conversão PDF tem seu próprio timeout, e várias buscas
podem acumular tempo. Usar leitura incremental com limite de bytes e deadline
total compartilhado. O impacto de RSS/latência sob carga ainda exige medição.

### Alta — Telemetria pode incluir termos da pergunta em claro

`deepsearch.py:619-620` armazena consulta relaxada em `passos`; o evento chega
a `api.py:484-485` e é persistido. `telemetria.py:87-95` só hasheia o campo
`msg`, serializando os demais, inclusive aninhados. Isso contradiz o contrato
de log somente de forma. Adotar campos permitidos explicitamente e testar
o caminho de busca relaxada.

### Média — Admissão limitada chega tarde

`pipeline.py:215-221` serializa recuperação por lock sem timeout de aquisição;
`deepsearch.py:635-636` cria executor de seis workers por requisição;
`wrapper_litert.py:400-409` limita admissão apenas no LLM. A estrutura permite
acumular trabalho antes dessa fila. Medir saturação e espera antes de aumentar
paralelismo; admissão antecipada e executor compartilhado são opções locais.
Não foi demonstrada corrupção concorrente de modelo nesta revisão.

### Média — Falha documental bloqueia também consultas analíticas

`api.py:131-136,153,223` exige índice RAG antes de decidir a rota analítica
em `:158-170,292-302`. Assim, um índice documental indisponível bloqueia
consultas cujo banco analítico continua disponível. Validar dependências
por rota, preservando o erro HTTP antes de iniciar SSE documental.

## Direção de otimização

1. Fechar contratos de evidência, falha de stream, telemetria e limites reais.
2. Criar avaliação independente por spans e respostas; manter os 19 casos
   como regressão. Não ajustar novos limiares contra o mesmo conjunto e
   apresentar isso como generalização.
3. Medir fila, embedding, BM25, tokenização, rerank, packing, TTFT e geração
   separadamente, além de p95 ponta a ponta e RSS sob concorrência.
4. Só então avaliar agrupamento por comprimento no reranker, batch/threads
   por carga e cache versionado. São hipóteses, não ganhos comprovados.
5. Melhorias de chunking/higiene devem preservar tabelas, condições e spans,
   com ablações isoladas. Mais contexto não é necessariamente melhor.

## Verificação desta revisão

- `pytest tests/test_context.py tests/test_guard.py -q`: **51 passed**.
- Sondas acima executadas contra o código atual, sem alterar produção.
- Os 652 testes da execução anterior são evidência histórica; a suíte inteira
  não foi repetida nesta auditoria.
- Testes verdes coexistem com os contraexemplos: faltam casos de cobertura.
