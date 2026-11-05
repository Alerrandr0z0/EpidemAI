# Contextual Retrieval: qualidade, otimização e desempenho

Restrição: inferência local em Intel i5-12450H. Complementa a investigação de arquitetura e entidades de 2026-11-03.

## Checklist

- [x] Rastrear contextualização da indexação até o prompt.
- [x] Conferir evidência histórica e seus controles.
- [x] Medir custo de tokens, truncagem e efeitos lexicais.
- [x] Comparar alternativas adequadas à CPU com fontes primárias.
- [x] Registrar prioridades, critérios e limites da investigação.

## 1. Parecer

**Manter contextualização, mas revisar sua precisão semântica, a representação textual e os limites de chunking antes de acrescentar resumos gerados por LLM.**

O contexto atual tem benefício lexical demonstrável. Seu custo não é zero: ocupa janelas de embedding/reranking e muda os rankings. A maior oportunidade encontrada na representação do embedding foi inesperada: espaços de alinhamento do texto extraído, sobretudo de tabelas, consomem muitos tokens do bekko.

As sondagens desta investigação não publicaram índice, não geraram novos embeddings nem alteraram código de produção. São ablações em memória, contagem com tokenizadores locais e reprodução do caminho existente. Não são benchmark de latência nem prova de qualidade de geração.

## 2. O que o EpidemAI implementa hoje

Referências: `src/epidemai/indexar.py:92–112,391–399`, `src/epidemai/retrieval.py:172–181,217–220,428–434,514–518`, `src/epidemai/context.py:125–150`.

1. O indexador reconstrói capítulo/seção com `hierarquia.py`, combinando headings e sumário.
2. `montar_contexto()` cria `[Contexto Clínico: Guia: ... | Agravo: ... | Tipo: ... | Seção: ...]`.
3. Todos os **2.192 chunks** satisfazem `texto = contexto + '\n\n' + corpo`.
4. Embedding, BM25 e cross-encoder recebem o mesmo `texto` contextualizado.
5. O LLM recebe **corpo + citação**, montados separadamente; não recebe automaticamente o cabeçalho canônico inteiro de `texto`.

Há, portanto, quatro problemas distintos: contextualização para embedding, para BM25, para reranking e seleção de evidências no prompt. Um único formato não precisa ser o melhor para todos.

### Diferença para a proposta da Anthropic

O artigo original [1] contextualiza cada chunk com uma explicação específica gerada a partir do documento, em geral de 50–100 tokens, antes de embedding e BM25. O sistema atual usa **metadados estruturais determinísticos**, não essa explicação semântica por chunk.

Os ganhos publicados de 49%/67% são reduções relativas de falha no protocolo do artigo, incluindo top-20 e configurações diferentes. Não significam ganho esperado no Success@5 do EpidemAI. Copiar seu pool de 150 candidatos ou enviar 20 chunks ao LLM local não tem custo equivalente nesta CPU.

## 3. Evidência histórica: benefício, com limites de atribuição

`data/sweep/contextual_candidate_2026-11-02.json` registra AB/BA entre controle pré-contrato e candidato canônico:

| Medida histórica | Controle | Candidato |
|---|---:|---:|
| Success@1 | 8/19 | 11/19 |
| Success@3 | 16/19 | 17/19 |
| Success@5 | 17/19 | 18/19 |
| Recall@5 macro | 64,65% | 72,98% |
| Busca p50, duas rodadas | 1.023,5–1.056,3 ms | 1.112,6–1.119,4 ms |

O gate registrou qualidade aprovada e latência **inconclusiva**. Controle e candidato têm commits distintos (`fe9c9ab` e `7f70819`) e identidades de índice diferentes; esse histórico apoia a adoção da versão contextual, mas não isola cada campo do cabeçalho nem demonstra superioridade em velocidade.

`experiments/exp_ctx.py`, apesar do nome, investiga modelos/janelas de cross-encoder sobre um índice antigo e pool denso. Não é um harness moderno de ablação de Contextual Retrieval. Reutilizá-lo sem revisão confundiria mudanças de modelo, pool e contextualização.

## 4. Ablação lexical atual: retirar contexto piora cobertura

Método: construir cinco índices BM25 somente em memória com `BM25Lexical`, mesmo conjunto de 2.192 corpos/IDs, parâmetros e 19 perguntas ativas. Nenhum filtro temático, denso ou reranker nesta tabela. Success significa pelo menos um ID ouro no top-k.

| Representação para BM25 | @1 | @3 | @5 | @20 | @50 |
|---|---:|---:|---:|---:|---:|
| Cabeçalho atual + corpo | 12/19 | 14/19 | 15/19 | 18/19 | 19/19 |
| Só corpo | 6/19 | 11/19 | 11/19 | 13/19 | 16/19 |
| Título + corpo | 9/19 | 13/19 | 14/19 | 17/19 | 19/19 |
| Capítulo + título + corpo | 11/19 | 13/19 | 14/19 | 18/19 | 19/19 |
| Atual, removendo apenas `Tipo: SRAG` | 11/19 | 13/19 | 14/19 | 18/19 | 19/19 |

Em @20, corpo puro perde cinco casos e não ganha nenhum frente ao atual: síndrome gripal, indicações de UTI, CID-10, transmissão de leptospirose e definição de dengue. Capítulo+título preserva os mesmos sucessos @20, mas perde tratamento da peste em @5.

**Interpretação:** não é seguro remover contexto para economizar tokens. O formato compacto é candidato a teste, não vencedor. Mesmo remover uma classificação semanticamente questionável altera um sucesso lexical em @5 (CID-10); correção semântica precisa vir acompanhada de avaliação do pipeline completo.

Na dengue, o ouro 1398 está no rank BM25 20 atual, 21 com só corpo e 18 com título+corpo. Isso reforça a sensibilidade perto dos cortes, sem justificar ajuste específico para uma pergunta.

## 5. Custo de tokens e truncagem

Mesmo corpus, tokenizadores locais das versões registradas no relatório de arquitetura; contagem sem truncagem. A tabela inclui os dois tokens especiais de entrada simples e **não inclui pergunta do reranker**.

| Tokenizador / texto atual | Mediana | p95 | Acima da janela |
|---|---:|---:|---:|
| bekko, janela 768 | 314 | 1.697,2 | **334/2.192 (15,24%)** |
| mMiniLM PT, janela 512 | 324 | 851,45 | **598/2.192 (27,28%)** |

O comentário em `retrieval.py:288–292` de que a janela 768 corta ~2% não representa o corpus/tokenizador observado hoje. Não usar esse número antigo como garantia.

### Quanto é cabeçalho?

- bekko: mediana 35 e p95 62 tokens de prefixo; aproximadamente 7,54% da soma de tokens dos textos completos, sem especiais.
- Reranker: mediana 43 e p95 72 tokens; aproximadamente 11,68%.
- Sem prefixo, ainda há 311 chunks acima de 768 no bekko e 513 acima de 512 no reranker. **O prefixo não explica sozinho o problema.**

Contando pergunta + documento + quatro tokens especiais nos **56 pares pergunta–ouro** das 19 perguntas:

| Representação | Pares que excedem 512 |
|---|---:|
| Atual | 15/56 |
| Só corpo | 12/56 |
| Capítulo+título+corpo | 13/56 |
| Atual sem `Tipo: SRAG` | 14/56 |

Os 56 são ocorrências de pares; chunks podem se repetir entre perguntas. Truncagem não prova perda da sentença-resposta: falta anotação da evidência por span para medir essa perda diretamente.

Chunks 126 e 456, de coleta, têm respectivamente 828 e 779 tokens de documento no reranker sem especiais; seus corpos têm 760 e 729. O chunk de dengue 1398 tem só 232: sua perda já reproduzida vem do corte do pool, não de janela longa.

## 6. Insight: espaços de alinhamento degradam a representação do bekko

Sonda: `re.sub(r'[ \t]+', ' ', texto)`, sem remover pipes nem quebras de linha. A transformação foi aplicada apenas a strings em memória.

| Medida no bekko | Atual | Espaços horizontais compactados |
|---|---:|---:|
| Tokens totais, com especiais e antes de truncagem | 1.132.581 | 847.198 |
| p95 | 1.697,2 | 828 |
| Máximo | 4.773 | 1.558 |
| Chunks que excedem 768 | 334 | 153 |
| Soma após aplicar teto de 768 | 863.341 | 812.592 |
| Posições estimadas após padding, batch 8, ordem dos IDs | 1.501.152 | 1.440.392 |

São **25,2% menos tokens brutos** e **181 chunks adicionais que cabem inteiros**. Porém, após truncagem, a redução de tokens é ~5,88%; no proxy de posições com padding, ~4,05%. Logo **não é correto prometer 25% de aceleração**. Não houve medição de tempo de encode nem avaliação de embeddings reconstruídos.

Exemplos extremos: chunks 1973/1974 passaram de 4.688 para 164 tokens; 1975, de 4.773 para 249. O corpo contém longas sequências de espaços após instruções de profilaxia, vindas da extração/alinhamento.

No tokenizer do reranker, a compactação produziu **IDs de tokens idênticos nos 2.192 chunks**, sem redução de comprimento. O benefício depende do tokenizer; não se transfere automaticamente ao OpenVINO.

Outra sonda manteve o retrieval atual sem corte de pool e compactou somente os corpos antes do empacotamento. Cobertura de ouro no contexto ficou **17/19 → 17/19**, sem mudança nas listas selecionadas. Portanto, essa limpeza não resolve os dois problemas conhecidos de empacotamento.

Antes de adoção, distinguir espaços redundantes de tabelas delimitadas por pipes de alinhamento sem delimitadores. Preservar células, cabeçalhos, unidades e relação entre colunas. Versionar o texto de indexação e recomputar embeddings; não reutilizar cache antigo sob uma representação nova.

## 7. Problemas semânticos e estruturais

### 7.1 `Tipo: SRAG` não é derivado da condição descrita pelo chunk

`indexar.py:85–89` associa capítulos COVID-19 e influenza a SRAG. Isso gera **244 chunks** com esse campo, incluindo agente etiológico, transmissão e o chunk **477**, sobre “Critérios epidemiológicos desejáveis para a implantação de unidades sentinelas de síndrome gripal (SG)”.

O campo pode funcionar como expansão de busca, mas não é uma classificação clínica específica validada. Confunde pertinência ao domínio respiratório com descrição de SRAG. Essa distinção é especialmente importante para Entity-Enhanced RAG: metadados incorretos virariam associações incorretas no índice de entidades.

O gate valida conformidade do cabeçalho com o produtor, não a verdade semântica dessa taxonomia. Um formato internamente consistente ainda pode induzir escopo errado.

### 7.2 Nome longo do guia adiciona tópicos além do trecho

O guia integrado tem prefixo médio de ~228,6 caracteres, contra ~121–127 nos volumes. Seu nome menciona COVID-19, influenza e outros vírus mesmo quando o trecho trata de um conceito mais específico. Isso pode ajudar domínio geral e prejudicar discriminação entre entidades; é hipótese a medir por campo, não motivo para remover proveniência.

Separar metadados de exibição de texto útil à busca permite preservar referência completa sem repeti-la necessariamente em cada entrada de modelo.

### 7.3 Os limites de chunking não são rígidos

`indexar.py:216–256` acumula unidades provenientes de linhas/células. Uma unidade individual maior que o teto é adicionada inteira. Reprodução: uma linha com 600 repetições de `palavra` produziu um único chunk com 4.799 caracteres e 600 palavras, apesar dos limites 4.000/450.

No banco real:

- cinco corpos excedem 4.000 caracteres; máximo 5.157;
- um corpo excede 450 palavras na contagem do próprio indexador;
- três corpos excedem 4.600 caracteres e não cabem sozinhos no orçamento padrão de contexto, antes mesmo da citação.

O gate atual não impõe teto de tokens por modelo nem esses máximos de corpo. A solução não é partir tabelas arbitrariamente: exige unidades semânticas, cabeçalhos repetidos quando necessários e preservação de evidência com IDs/assinaturas remapeados.

## 8. Alternativas e recomendação para produção local

| Alternativa | O que resolve | Custo e limite | Prioridade |
|---|---|---|---|
| **Contexto estrutural preciso + higiene de texto + limites por tokens** | Erros já observados, espaços e truncagem | Reindexação/avaliação; cuidado com tabelas | **Primeira** |
| Representações por estágio: metadados completos para exibição, contexto compacto para modelos | Evita transportar informação bibliográfica desnecessária | Mais artefatos/versionamento; compactação pode perder qualidade | Ablação controlada |
| Entidades normalizadas herdadas de capítulo/seção | Desambiguação e aliases com baixo custo online | Precisa distinguir menção direta de escopo herdado | Após revisão semântica |
| Contexto semântico local gerado offline, seletivo | Resolve referentes, condições e relações implícitas | Tempo de geração, janela do LLM e validação factual | Segunda etapa, em chunks ambíguos |
| Contexto LLM para todos os chunks | Aproxima a técnica original da Anthropic | Maior custo offline e risco de introduzir fatos/duplicação | Sem justificativa para começar por aqui |
| Late chunking [2] | Incorpora vizinhança no embedding antes do pooling | Requer suporte a estados por token e contexto longo; RAM/CPU; não melhora BM25 sozinho | Pesquisa posterior |

**Direção recomendada:** contextualização determinística como baseline, com uma hipótese separada de geração semântica seletiva. A contribuição do LLM deve ser avaliada contra esse baseline forte, não contra “corpo puro”, que já mostrou ser inferior.

Uma contextualização semântica offline no i5 deve usar documento/seção disponível dentro da janela local, registrar exatamente essa fonte e reconhecer que isso difere de fornecer o documento completo ao modelo do artigo. Extrair trechos de definição e cabeçalhos é alternativa barata antes de geração abstrativa.

## 9. Protocolo para otimização, qualidade e desempenho

1. **Controle confiável:** manter o índice atual congelado; comparar com seleção de pool sem a perda individual conhecida. Avaliar @3/@5 por caso, cobertura no contexto e evidências completas. Não misturar a correção do pool com ganho de contextualização.
2. **Higiene primeiro:** testar compactação apropriada à estrutura e reparo de unidades superdimensionadas. Para limpeza sem mudança de chunks, IDs/corpos de referência permanecem mapeáveis; para rechunking, remapear por conteúdo/spans, não por IDs numéricos reaproveitados.
3. **Formato de contexto:** comparar atual, capítulo+título e campos semanticamente revisados, isolando a alteração em BM25, embedding e reranker. Mesmo pool para atribuir efeito do reranker; pipeline completo para medir efeito final.
4. **Entidades e contexto semântico:** medir incrementalmente aliases e depois explicações offline seletivas. Não mudar léxico, chunking e modelo juntos.
5. **Teste novo independente:** incluir seções genéricas, tabelas, evidência no fim do chunk, SG versus SRAG, múltiplas doenças no mesmo capítulo, referências anafóricas, negações, condições temporais e perguntas sem resposta.

Métricas de qualidade: precisão de escopo/metadados, cobertura de spans após truncagem, Success@k e recall, ganho/perda pareados, entidades/valores preservados, suficiência do contexto e respostas/citações avaliadas por humano.

Métricas de custo: tempo e RSS de indexação; tempo de contextualização offline; custo por documento atualizado; tokens brutos, truncados e após padding; encode de query; BM25; tokenização e inferência do reranker; TTFT e latência total sob 1/2/4 clientes. Repetições AB/BA e motor/artefatos fixados para desempenho; nenhuma porcentagem de tokens deve ser apresentada como ganho de tempo sem benchmark.

O objetivo é uma fronteira qualidade–custo: não existe “contexto máximo” que seja universalmente melhor. Uma melhoria deve preservar casos conhecidos e provar benefício no teste independente, respeitando orçamento total de CPU/memória.

## 10. Integração com a prioridade acordada

1. Resolver a perda no pool e a perda posterior no empacotamento.
2. Investigar **higiene textual, escopo contextual e chunking** como parte da mesma frente de qualidade de evidência, com ablações independentes.
3. Consolidar runtime/fallback, consistência corpus/web e avaliação independente.
4. Experimentar entidades leves sobre metadados corretos.
5. Só então contextualização semântica seletiva ou grafos mais ricos, se houver lacuna demonstrada.

Esse encadeamento evita construir entidades ou resumos sobre taxonomia imprecisa e texto que o modelo nem consegue ler inteiro.

## 11. Implementação do empacotamento (2026-11-03)

O diagnóstico do §10.1 fechou a perda que restava depois da correção do pool.
Com `pula` e 4.600 chars, dois casos perdiam o ouro **só no empacotamento**:

| Caso | Ouro | Por que ficava de fora |
|---|---|---|
| "Quando o paciente com SRAG deve ser coletado para teste?" | 126 (2.865 chars) | blocos 465+482 consumiam ~4.020 chars; o 126 não cabia inteiro e era descartado |
| "Qual a definição de caso de dengue no Brasil?" | 1398 (802 chars) | 1416+1369 deixavam ~701 chars, faltavam ~101 para o bloco inteiro |

Duas mudanças em `context.py`:

1. **Orçamento 4.600 → 4.800 chars** (~1.330 tokens). Custo medido: ~55
   tokens de prefill; o 1398 passa a caber inteiro.
2. **Segunda passagem de fração residual.** A primeira passagem continua
   estritamente binária (chunk inteiro ou nada), preservando a integridade
   dos números. Se sobrarem ≥ 250 chars que nenhum chunk inteiro usa, o
   melhor chunk pulado cede o começo, cortado no último fim de frase
   (`.`/`!`/`?` + espaço/fim, ou `\n`). Sem fronteira limpa o fragmento é
   descartado — nunca se parte palavra ou número. `modo="break"` (legado)
   não preenche resíduo.

Medição nos 19 casos ativos (`tests/test_retrieval_pool_batch.py`):

| Variante | Ouro no contexto |
|---|---:|
| 4.600, sem resíduo (antes) | 17/19 (89,5%) |
| 4.800 + fração residual | **19/19 (100,0%)** |

Success@3 e Success@5 não mudaram, e o `CitationGuard` não acusou número
sem lastro. O teste de regressão fixa `ctx_acc == 19` e verifica
explicitamente os chunks 126 e 1398.



1. Anthropic, **Introducing Contextual Retrieval**, 2024-09-19: https://www.anthropic.com/engineering/contextual-retrieval — fonte primária de contextual embeddings/BM25, metodologia e custos. Consultada em 2026-11-03.
2. Günther et al., **Late Chunking: Contextual Chunk Embeddings Using Long-Context Embedding Models**, versão de 2025-07-07: https://arxiv.org/abs/2409.04701 — contextualização antes do pooling; não equivale a prefixar metadados. Consultada em 2026-11-03.
3. Código/artefatos locais citados, em `3caaadeb6daf5a6b5897abee08daed519a1241e8`. Corpus e versões dos modelos iguais aos registrados em `docs/archive/2026-11/INVESTIGACAO_ENTITY_RAG_2026-11-03.md`.

## Reprodução compacta das contagens de tokens

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src ~/rvenv/bin/python - <<'PY'
import re, sqlite3
from transformers import AutoTokenizer

db = sqlite3.connect('file:data/epidemai.db?mode=ro', uri=True)
textos = [r[0] for r in db.execute('SELECT texto FROM chunks ORDER BY id')]
db.close()
for modelo, janela in [
    ('hotchpotch/bekko-embedding-v1-a25m', 768),
    ('data/models/unicamp-dl--mMiniLM-L6-v2-pt-v2-openvino-int8', 512),
]:
    tok = AutoTokenizer.from_pretrained(modelo, local_files_only=True)
    for nome, docs in [
        ('atual', textos),
        ('horizontal', [re.sub(r'[ \t]+', ' ', t) for t in textos]),
    ]:
        ids = tok(docs, truncation=False, add_special_tokens=True)['input_ids']
        print(modelo, nome, 'tokens', sum(map(len, ids)),
              'acima_da_janela', sum(len(x) > janela for x in ids))
PY
```
