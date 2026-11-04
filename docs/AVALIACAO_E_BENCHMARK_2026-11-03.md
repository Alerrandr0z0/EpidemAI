# Avaliação independente, benchmark e deadline — 2026-11-03

> **Registro histórico:** a rubrica e o empacotamento foram alterados após
> esta execução. Os números abaixo não representam a rubrica 1.1 nem os
> resultados do código atual; não foram recalculados ou generalizados.

Execução na branch `feat/empacotamento-contexto` (worktree
`empacotamento-contexto`), com o índice real `data/epidemai.db` (2.192
chunks). O LLM (`:8081`) não estava no ar; por isso não há medição de
geração/TTFT neste relatório.

## 1. Evidência por span

Comando:

```bash
make avaliar-evidencia
# ou
PYTHONPATH=src uv run --locked --all-extras python experiments/avaliar_evidencia.py
```

A anotação congelada está em `data/avaliacao_evidencia_v1.json` (21 casos
com spans + 3 recusas esperadas). O avaliador compara o **texto final do
contexto** com os spans, não apenas a presença do ID ouro. Normaliza caixa,
acentos e espaços.

Resultado (`data/sweep/avaliacao_evidencia.json`):

| métrica | valor |
|---|---|
| casos com todos os spans | **17/20** |
| cobertura macro (média por caso) | **92,5%** |
| cobertura micro (spans clínicos estritos) | **92,9%** |
| recusas documentadas formalmente | **4** |
| latência recuperação + contexto | p50 **577 ms**, p95 **736 ms** |

Lacunas reais observadas (cada uma é uma especificação clínica que não chegou ao contexto):

| pergunta | span ausente | chunks no contexto |
|---|---|---|
| O que é síndrome pós-covid? | 4 semanas | 94, 99, 90, 104 |
| Quem tem direito à vacina contra influenza? | Crianças na faixa etária de 6 meses a menores de 6 anos | 449, 493, 52 |
| Quais as complicações da leptospirose? | síndrome de Weil | 1871, 1869, 1876 |

A rubrica foi tornada estrita: generalizações como "grupos prioritários" deixaram de ser aceitas como substituto da faixa etária infantil obrigatória, e menções conceituais genéricas deixaram de satisfazer o critério temporal de 4 semanas. A avaliação documenta fielmente as lacunas clínicas sem inflar artificialmente os números.

Um quinto caso foi **falso positivo da anotação**, não da recuperação: o
contexto trazia "até 48 horas", equivalente clínico de "primeiras 48
horas". O avaliador passou a aceitar alternativas de redação por grupo de
span; exigir string literal transformava paráfrase em lacuna.

Isso mostra o que o gate por ID não via: em pelo menos dois casos o chunk
certo está no contexto, mas a sentença que responde não está. Também expõe
dois gabaritos problemáticos em `perguntas_dominio_v2.json`: as perguntas de
vacina apontam para chunks de meningococo/meningite (387/425), enquanto o
conteúdo de influenza está em 163/164.

**Limite:** o conjunto é de desenvolvimento; as mesmas perguntas orientaram
ajustes anteriores. Não é um holdout intocado e não estima generalização.

## 2. Respostas: guard + rubrica

O mesmo relatório avalia 9 respostas congeladas em
`data/avaliacao_respostas_v1.json`:

| métrica | valor |
|---|---|
| veredito do `CitationGuard` correto | **9/9** |
| falsos aprovados | **0** |
| falsas rejeições | **0** |
| respostas positivas com todos os fatos obrigatórios | **2/4** |

Os dois casos incompletos são propositais e mostram o limite do guard:

- `fato_omitido`: o contexto traz "roedores" e "síndrome de Weil", mas a
  resposta só cita roedores. O guard aprova (não há número sem lastro); a
  rubrica de fatos reprova.
- `substituicao_qualitativa`: a resposta troca "roedores" por "mosquitos".
  O guard aprova; a rubrica reprova.

Ou seja: o guard protege números, não substituições qualitativas. A rubrica
por spans cobre esse buraco, mas é uma anotação congelada — não um juiz
semântico geral.

## 3. Deadline rígido

`/deepsearch` e `/deepsearch-stream` agora impõem um **teto de tempo na
resposta**, além do deadline cooperativo que já atravessa busca, leitura,
PDF e geração:

- `/deepsearch`: `asyncio.wait_for` sobre o trabalho em thread; estouro
  devolve **HTTP 504**.
- `/deepsearch-stream`: cada evento é aguardado com o tempo restante; ao
  estourar, emite `{"tipo":"erro","codigo":"prazo_excedido"}` e encerra.
  O fechamento do gerador é agendado para depois que o `next()` em voo
  devolver o controle, evitando fechar o gerador concorrentemente.

Testes de regressão com serviço que dorme 0,8 s e orçamento de 0,2 s
confirmam resposta em menos de 0,6 s.

**Limite honesto:** o teto vale para a resposta ao cliente. Uma chamada
nativa já bloqueada em thread não é interrompida pelo Python; ela termina
quando a operação subjacente devolver. O processo não é isolado por
requisição.

## 4. Benchmark por estágio

Comando:

```bash
make benchmark-estagios
# ou
PYTHONPATH=src ~/rvenv/bin/python experiments/benchmark_estagios.py \
  --repeticoes 1 --concorrencia 1,2,4
```

Cada nível roda em processos separados, porque o pipeline serializa a
recuperação por lock dentro de um processo. O relatório está em
`data/sweep/benchmark_estagios.json`.

| concorrência | throughput | total quente p50 | p95 | RSS pico somado |
|---|---|---|---|---|
| 1 | 0,83 q/s | 601 ms | 657 ms | 1.872 MiB |
| 2 | 1,06 q/s | 1.261 ms | 1.404 ms | 3.665 MiB |
| 4 | 1,01 q/s | 2.999 ms | 3.733 ms | 5.714 MiB |

Estágios no nível 1:

| estágio | p50 | p95 |
|---|---|---|
| denso | 12,0 ms | 22,9 ms |
| BM25 | 0,3 ms | 0,4 ms |
| filtros | 4,9 ms | 7,9 ms |
| rerank | **588,9 ms** | **675,4 ms** |
| total | 600,8 ms | 699,4 ms |

O benchmark separa explicitamente `warmup_ms`, regime permanente (`steady_state`) e perfil de memória (`memory_profile`), permitindo isolar o impacto de inicialização da execução estável. Adicionalmente, spans OpenTelemetry sanitizados monitoram a recuperação sem reter conteúdo textual clínico ou PII.

Leitura: o rerank responde por ~97% do tempo quente. A concorrência 2→4
não aumenta throughput (1,11 → 1,07 q/s), mas mais que dobra a latência p50
e eleva o RSS a 5,2 GiB. Isso é medição, não hipótese; qualquer mudança de
threads/batch precisa repetir este benchmark.

**Limite:** TTFT e geração ficaram `disponivel: false` porque o LLM não
estava no ar. O script mede esses campos quando `--llm` encontra o servidor.
Os relatórios gravam `worktree_dirty`; nesta execução ele é `true`, então o
commit registrado **não** contém o código e os dados usados.

## 5. Reprodutibilidade dos artefatos OpenVINO

`benchmark-metadata.json` passa a registrar:

- hash SHA-256 de um **snapshot SQLite consistente** (API `backup`, com
  dados ainda no WAL), não do arquivo `.db` isolado;
- hash do gabarito;
- hashes dos artefatos XML/BIN/tokenizer presentes;
- versões de `nncf`, `openvino`, `optimum-intel`, `transformers`, `torch` e
  do Python;
- identificador e revisão do modelo quando disponível;
- número efetivo de pares de calibração.

O teste `test_metadados_hash_inclui_dados_ainda_no_wal` insere uma linha
sem checkpoint e confirma que o hash muda — o arquivo principal sozinho não
mudaria.

## Reprodução

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src \
  ~/rvenv/bin/python -m pytest tests -q
```

Resultado da suíte completa nesta execução: **703 passed, 2 warnings, 0 failed** (execução de 2026-11-03).

## Pendências descobertas nesta rodada

1. `perguntas_dominio_v2.json` tem dois gabaritos errados: as perguntas de
   vacina contra influenza apontam para chunks de meningococo/meningite
   (387/425), enquanto o conteúdo está em 163/164. Corrigir muda o conjunto
   de desenvolvimento e deve ser decisão explícita.
2. As 3 perguntas de recusa são registradas, mas **não pontuadas**: sem uma
   resposta gerada não há como atribuir acerto/erro de recusa. O relatório
   agora marca `avaliadas_automaticamente: false`.
3. A busca de "exames laboratoriais" não traz o chunk 37 (RT-qPCR/RT-LAMP);
   "pós-covid" não traz o 91 (definição de 4 semanas); "leptospirose" não
   traz o 1870 (síndrome de Weil); "vacina" não traz o 164 (faixa infantil).
   São lacunas de recuperação/empacotamento, não de anotação.
4. O teto rígido limita a resposta, não a thread já bloqueada; uma chamada
   nativa presa mantém a vaga de admissão até terminar.
5. O lock de recuperação do `RagPipeline` continua sem timeout de aquisição,
   e `_fase_leitura` cria um executor de 6 workers por requisição.
6. A rubrica de respostas é congelada e cobre 9 casos; não é juiz semântico
   geral nem mede geração real.
7. O `benchmark-metadata.json` registra hashes e versões, mas ainda não
   registra a lista de exclusões (IDs ouro) nem a representatividade dos
   pares de calibração por comprimento/estrutura; a revisão do modelo pode
   ficar `null` quando a biblioteca não a expõe.
