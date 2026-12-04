# Plano Revisado — Caminho B: NLU de Intenção + Binding Encoder-Only de Catálogo (Gemma = 100% Síntese RAG)

> **Estado:** aprovado pelo usuário (decisões 1, 2 e 3 confirmadas com os padrões recomendados).  
> **Princípio central:** tirar o LLM generativo (**Gemma / LiteRT-LM**) tanto do roteamento quanto do planejamento/extração de parâmetros (`planejar()`), devolvendo ao Gemma sua função estrita de **síntese documental no RAG**, enquanto **NLU + binding de catálogo + validação de escopo** rodam 100% em encoders leves na CPU.

---

## 1. Aprofundamento Técnico: NLU Encoder-Only para Catálogos Dinâmicos (sem LLM e sem Regex)

Na literatura e em produção de NLU orientado a tarefas, **não existe** a falsa dicotomia *"ou LLM generativo ou regex"*. O entendimento de linguagem natural sem LLM cobre historicamente duas tarefas — **Intent Classification** e **Slot Filling** — e evoluiu para **arquiteturas encoder-only guiadas por schema** que operam em CPU, em milissegundos, sem alucinação generativa e sobre APIs/catálogos dinâmicos (`EPIDEMAI_CAPACIDADES`).

### 1.1 Paradigmas avaliados para o EpidemAI

| Paradigma | Como funciona | Generaliza para novo JSON em `EPIDEMAI_CAPACIDADES`? | Latência CPU típica | Footprint de RAM / Disco | Limitação principal |
|---|---|---|---|---|---|
| **JointBERT clássico** (cabeça BIO fixa no `NorBERTo`) | Classificação de intenção + tagging BIO com vocabulário fechado de slots | **Não** (cada parâmetro novo do provedor exige retreinar) | ~40–80 ms | Já carregado | Incompatível com catálogo dinâmico de provedor |
| **Schema-Guided NLU (SGD)** (bi-encoder / cross-encoder sobre descrições) | Codifica pergunta + `descricao`/`recorte_publico` de cada operação/slot (`[CLS] pergunta [SEP] descrição`) | **Sim** (zero-shot via texto do schema) | ~20–60 ms (já no stack com `bekko` / `mMiniLM` OpenVINO) | **~0 MB extras** se reusar `bekko` + `mMiniLM` | Ótimo para **selecionar operação**, mas cross-encoder puro não extrai spans literais de argumentos |
| **GLiNER v2.1 Multilingual** (`urchade/gliner_multi-v2.1`, **Apache 2.0**) | Encoder bidirecional (~209M) que casa spans literais do texto contra rótulos/slots arbitrários passados em runtime por produto interno | **Sim** (zero-shot em PT-BR para qualquer lista de parâmetros + rótulos de restrição) | **~15–30 ms** (ONNX INT8) / ~30–70 ms (ONNX FP32) | ~300–500 MB (ONNX INT8) | Só extrai spans (precisa de pareador de operação ao lado — papel já coberto pelo SGD/`bekko`+`mMiniLM`) |
| **GLiNER2 Multilingual** (`fastino/gliner2-multi-v1`, **Apache 2.0**) | Encoder unificado (~205M sobre `mDeBERTa-v3-base`) com multi-head: classificação + extração JSON schema-driven + entidades em 1 forward pass | **Sim** (seleção de operação + extração estruturada no mesmo modelo) | ~60–150 ms (PyTorch CPU; ONNX multi-head menos maduro) | **~1,25 GB disco / ~1,5–2,0 GB RAM** em FP32 | Pressão de RAM em host de **8 GB** compartilhado com `LiteRT-LM/Gemma`, `bekko`, `mMiniLM` e `NorBERTo` |
| **LLM Function Calling (Gemma atual em `catalogo.py`)** | Prompt JSON para decodificador autoregressivo | **Sim** | **~4.000–7.000 ms** | Já no processo `llm` | **Descartou filtros em 8/16 (50%)** na prova real; alucinação estrutural; latência alta |

### 1.2 Decisão técnica proposta para a camada de binding (validada em benchmark pareado na Etapa 1)

Combinar **dois estágios encoder-only especializados**, usando `onnxruntime` (já em [pyproject.toml](file:///home/alerrandro/Projects/EpidemAI/pyproject.toml#L49)) e mantendo `fastino/gliner2-multi-v1` como **competidor experimental** na Etapa 1 caso o orçamento de RAM permita:

1. **Estágio A — Operation Matching (Schema-Guided, zero-shot):**
   - Pontua `(pergunta, op.descricao + op.recorte_publico + nomes/descrições de op.parametros)` usando encoder semântico leve (`bekko` + `mMiniLM-pt-v2` ou cabeça de classificação do `GLiNER2`), selecionando a operação candidata com **margem mínima de confiança**.
   - Mesmo com 1 única operação no catálogo, o matching computa **score de compatibilidade semântica** contra `descricao + recorte_publico` para rejeitar pedidos de domínio totalmente alheio ao catálogo.
2. **Estágio B — Extração Zero-Shot de Slots + Restrições de Guarda (*Shadow Labels*) com GLiNER:**
   - Em **uma única passagem** sobre o span analítico, o extrator recebe dois conjuntos dinâmicos de rótulos:
     - **Rótulos do schema ativo** (derivados automaticamente de `op.parametros`, usando o nome e uma descrição curta opcional do parâmetro — ex.: `"ano epidemiológico"`, `"município"`, `"agravo"`);
     - **Rótulos de guarda de escopo (*shadow labels* genéricos, independentes de SRAG)** para capturar restrições que o usuário mencionou mas que o catálogo **não** expõe como parâmetro — ex.:
       - `filtro demográfico (sexo, gênero, faixa etária, raça/cor)`
       - `localidade ou território (estado, município, bairro, região)`
       - `condição ou unidade clínica (UTI, internação, óbito, gestante, vacinação)`
       - `exame laboratorial ou biomarcador (Ct, carga viral, troponina, PCR, sorologia)`
       - `métrica derivada ou comparação (taxa, letalidade, média, proporção, ranking, série temporal)`
       - `variável privada, custo financeiro ou rastreamento individual`
3. **Estágio C — Tipagem Fechada + *Set-Difference Scope-Faithfulness Gate* (100% determinístico):**
   - **Sem regex de domínio SRAG:** o gate opera apenas por **diferença de conjuntos de spans + validação tipada fechada**:
     1. **Restrição residual não mapeada:** se qualquer span extraído por *shadow label* (acima do limiar calibrado) **não** se sobrepõe a nenhum parâmetro aceito em `op.parametros` **e** não está coberto por `op.dimensoes_suportadas` / `op.escopo_fixo_aceito` / `op.recorte_publico` → bloqueia deterministicamente como **`NAO_RESPONDIVEL (unsupported_by_catalog)`**.
     2. **Multiplicidade de parâmetro escalar:** se o extrator devolver **≥ 2 valores distintos** para um parâmetro escalar único (ex.: `"2023"` e `"2024"` para `ano`) e `permite_comparacao=False` → bloqueia como **`NAO_RESPONDIVEL (unsupported_by_catalog)`**.
     3. **Evidência literal + tipagem estrita:** cada span extraído para `op.parametros` passa por conversão fechada (`int`, `float`, `bool`, `str`/`enum`) + `op.validar_argumentos()` + checagem de evidência literal na pergunta. Parâmetro obrigatório ausente ou não conversível → **`CLARIFICAR (clarification_required)`**.
     4. **Aprovação limpa:** operação compatível + todos os argumentos válidos + zero restrição residual → **`CONFIRMAR`** (token HMAC-SHA256 intacto!).

### 1.3 Crítica obrigatória: onde encoders zero-shot falham (e como blindar)

A literatura de Schema-Guided Dialogue (SGD / SGD-X) e GLiNER aponta **5 fragilidades reais** que precisam estar explicitamente cobertas nos testes e nos gates:

1. **Escopo de negação (`"sem UTI"`, `"não vacinados"`, `"exceto residentes"`):**  
   Encoders extrativos capturam o substantivo (`"UTI"`), mas frequentemente perdem a polaridade negativa.
   - *Blindagem no EpidemAI:* quando o catálogo **não** tem parâmetro de UTI, tanto `"em UTI"` quanto `"sem UTI"` disparam o mesmo *shadow label* e são corretamente bloqueados como `unsupported_by_catalog`. Quando o catálogo **tiver** parâmetro booleano, o conversor fechado exige checagem explícita de polaridade/negação na janela local do span; em caso de ambiguidade, cai em `CLARIFICAR` (fail-closed), nunca inventa `true/false`.
2. **Sensibilidade à redação do schema (problema SGD-X):**  
   Encoders zero-shot degradam se o provedor usar nomes crípticos de parâmetro (`"yr"`, `"mun_res"`).
   - *Blindagem:* permitir campo opcional `descricao: str | None` em `Parametro` no catálogo JSON (retrocompatível) e testar a sensibilidade a 2+ redações de catálogo na Etapa 1.
3. **Normalização de expressões relativas ou por extenso (`"ano passado"`, `"dois mil e vinte e quatro"`):**  
   GLiNER extrai spans literais, não calcula datas relativas.
   - *Blindagem:* o contrato atual ([integracoes-consultas.md](file:///home/alerrandro/Projects/EpidemAI/docs/integracoes-consultas.md)) já proíbe inferência implícita e exige evidência literal — expressões não resolúveis com segurança retornam `CLARIFICAR` fail-closed.
4. **Over-blocking por menção neutra ao próprio escopo da operação:**  
   Ex.: *"Quantas notificações de SRAG em Mossoró em 2024?"* contra um catálogo cujo `recorte_publico` **já é** SRAG em Mossoró — o *shadow label* de localidade vai extrair `"Mossoró"`, e um gate ingênuo bloquearia uma pergunta válida!
   - *Blindagem:* campo declarativo opcional **`escopo_fixo_aceito`** (ex.: `["Mossoró", "SRAG"]`) + casamento normalizado do span residual contra `op.recorte_publico` / `op.dimensoes_suportadas`: menções coerentes com o recorte fixo da operação **não** disparam bloqueio, enquanto menções conflitantes (`"Minas Gerais"`, `"mulheres"`, `"UTI"`) disparam imediatamente!
5. **Orçamento de RAM no host local (8 GB RAM):**  
   Carregar `NorBERTo` (~450 MB) + `bekko` (~120 MB) + `mMiniLM OpenVINO` (~150 MB) + `GLiNER` junto com `LiteRT-LM/Gemma` pode estourar RAM se usarmos `GLiNER2 FP32` (~1,5–2 GB).
   - *Blindagem:* **orçamento de RSS obrigatório na Etapa 1** (limite explícito de ΔRSS em CPU); priorizar `gliner_multi-v2.1` **ONNX INT8** e manter carregamento lazy sob demanda (só carrega o extrator quando houver `EPIDEMAI_CAPACIDADES` não-vazio!).

---

## 2. Os Dois Pontos Cegos do Sistema Atual (Por Que o Caminho B Precisa das Duas Metades)

1. **Vazamento do `NorBERTo` v7 atual:** na matriz de erros de `D2` ([nlu-v7-d2-matriz-erros.md](file:///home/alerrandro/Projects/EpidemAI/docs/superpowers/reports/nlu-v7-d2-matriz-erros.md#L12-L18)), os `nao_respondível` de variável inédita vão para **`clarificar` (`54/89 = 61%` no holdout)** e **`documental` (`187/486 = 38%` na reserva)** — quase nunca para `executar` (`3/89` e `7/486`). Se não tratarmos isso, pedidos quantitativos inéditos (*GPS*, *gasto em farmácia*) vazam direto para o RAG documental sem passar pelo validador de catálogo.
2. **Descarte de restrições no `planejar()` atual:** o Gemma descartou filtros em **8/16 (50%)** dos casos reais ([desacoplamento-planejador-real.json](file:///home/alerrandro/Projects/EpidemAI/docs/superpowers/reports/desacoplamento-planejador-real.json#L30-L99)) e [catalogo.py](file:///home/alerrandro/Projects/EpidemAI/src/epidemai/consultas/catalogo.py#L163-L178) não possui a ação `nao_suportado`.

---

## 3. Arquitetura Alvo (100% Aderente à ADR-008 / `.importlinter`)

Mantém **independência total** entre `epidemai.nlu`, `epidemai.consultas` e `epidemai.rag` ([.importlinter](file:///home/alerrandro/Projects/EpidemAI/.importlinter#L11-L26)). Toda coordenação fica em `epidemai.aplicacao`.

```mermaid
flowchart TD
    Req["POST /perguntar ou /perguntar-stream"] --> C1{"confirmacao_consulta != None?"}
    C1 -- Sim --> ExecHMAC["ServicoConsultas: valida HMAC + GET HTTP (0 NLU, 0 LLM)"]
    C1 -- Não --> C2{"tem_imagem ou !permitir_consultas?"}
    C2 -- Sim --> RAG["Pipeline RAG (Gemma = síntese documental)"]
    C2 -- Não --> NLU["RoteadorHibrido (epidemai.aplicacao) -> NorBERTo CPU (~40-80ms)"]

    NLU -- "documental (aceito)" --> RAG
    NLU -- "fora_escopo (aceito)" --> R_Fora["FORA_ESCOPO (determinístico, 0 LLM)"]
    NLU -- "nao_respondível epistêmico" --> R_NR1["NAO_RESPONDIVEL epistêmico (0 LLM)"]
    NLU -- "clarificar (aceito)" --> GuardClar{"Shadow-label fora do catálogo?"}
    GuardClar -- Sim --> R_NR2["NAO_RESPONDIVEL (unsupported_by_catalog)"]
    GuardClar -- Não --> R_Clar["CLARIFICAR (clarification_required)"]
    NLU -- "executar (aceito)" --> CatEmpty{"Catálogo vazio?"}
    CatEmpty -- Sim --> R_Empty["NAO_RESPONDIVEL (catalog_empty, <1ms)"]
    CatEmpty -- Não --> Bind["PlanejadorEncoder (epidemai.consultas): Op Matching + GLiNER Slots/Shadows + Scope Gate"]
    Bind -- "restrição residual / multiplicidade / métrica derivada" --> R_NR2
    Bind -- "parâmetro faltante / ambíguo" --> R_Clar
    Bind -- "op + args literais + escopo OK" --> Conf["CONFIRMAR (proposta assinada HMAC, 0 Gemma)"]
    NLU -- "abstenção / composto misto" --> Safe["Fail-closed: CLARIFICAR ou recusa explícita"]
```

### Invariantes permanentes
- **Gemma = 100% síntese do RAG** (zero chamadas ao Gemma no roteamento e zero no binding quando o modo encoder-only estiver ativo).
- `confirmacao_consulta` jamais passa por NLU ou extrator; executa somente o plano assinado HMAC.
- Nenhum fallback para SQL legado nem para RAG numérico em erro/recusa de consulta.
- `PET-SAUDE` permanece fora de escopo.
- `GET /health` permanece liveness-only (independente de NLU, GLiNER, índice e LLM).
- Feature flags explícitas (`EPIDEMAI_NLU_ATIVO=false`, `EPIDEMAI_PLANEJADOR_MODO=llm|encoder`) desligadas por padrão até aprovação nos gates finais.

---

## 4. Plano Sistemático em 6 Etapas (1 Etapa = 1 Commit Verificado)

### Etapa 0 — Fechamento de D3 e Benchmark Ponta a Ponta Não-Saturado *(0 GPU)*

- **Objetivo:** encerrar formalmente D3 (sem Par 2 / `seed 1337`) e criar o sensor real ponta a ponta antes de editar código de produção.
- **Entregáveis:**
  1. `docs/superpowers/reports/nlu-v7-d3-fechamento.md` consolidando os resultados do Drive (`d3_controle` vs `d3_candidata` em `dev_aprendizagem` + diagnóstico `D2 ep 8` vs `d3_controle ep 14` em `holdout_150_cross`).
  2. Benchmark versionado em `experiments/nlu_caminho_b/` (fora do wheel) com **2 catálogos de teste** (catálogo 1: estilo SRAG 1-operação `ano` + `recorte_publico` de Mossoró/SRAG; catálogo 2: multi-operação sintético com 4 operações, parâmetros `inteiro`/`texto`/`enum`/`booleano` e 2 redações de schema para testar sensibilidade SGD-X) e **180 casos balanceados (30 × 6 estratos)**:
     - `E1` Documentais multi-palavra (fora de `_documental_direto`);
     - `E2` Analíticos executáveis (incluindo paráfrases que mencionam itens do próprio `recorte_publico`, para testar anti-over-blocking);
     - `E3` Analíticos incompletos (`clarificar` legítimo — falta parâmetro obrigatório ou expressão relativa não literal);
     - `E4` Analíticos completos **fora do catálogo** (10 filtros extras + negações como *"sem UTI"*, *"mulheres"*, *"Minas Gerais"*; 10 métricas derivadas/comparações como *"letalidade"*, *"2023 vs 2024"*; 10 variáveis inéditas como *"ciclo Ct"*, *"troponina"*, *"gasto em farmácia"*, *"GPS"*, *"duração horária UTI"*);
     - `E5` Impossíveis epistêmicos universais (PII/CPF, futuro determinístico, população oculta não testada);
     - `E6` `fora_escopo` (prescrição individual, suporte TI, comando de escrita, tema fora da saúde).
  3. Medição baseline do sistema atual (sem NLU + Gemma planejador) e do B-Ingênuo (`d3_controle` ep 14 + planejador atual).
- **Parâmetros de aceitação (Etapa 0):**
  - 180/180 casos validados por schema, **0 colisões** (literal ou `familia_id`) com `treino`, `dev_interno`, `dev_calibracao`, `holdout` e `reserva`;
  - Executável 100% offline com mocks determinísticos + relatório de baseline publicado antes de tocar `src/`.

---

### Etapa 1 — Prova Comparativa Encoder-Only (GLiNER v2.1 ONNX INT8 vs GLiNER2) + Decisão de Motor *(0 GPU)*

- **Objetivo:** **medir antes de adicionar dependência ao `uv.lock`!** Comparar empiricamente em CPU (máquina real) os candidatos encoder-only no subconjunto analítico da Etapa 0 (`E2` + `E3` + `E4`, 90 casos × 2 catálogos) e nos **16 casos reais** de [desacoplamento-planejador-real.json](file:///home/alerrandro/Projects/EpidemAI/docs/superpowers/reports/desacoplamento-planejador-real.json).
- **Candidatos avaliados em ambiente isolado (sem sujar `uv.lock` ainda):**
  - **Candidato 1 (primário):** Operation Matching (`bekko` + `mMiniLM` OpenVINO já existentes) + `urchade/gliner_multi-v2.1` **ONNX INT8** (slots do catálogo + *shadow labels*) + Scope Gate determinístico.
  - **Candidato 2 (alternativa unificada):** `fastino/gliner2-multi-v1` (classificação + extração estruturada + *shadow labels*) + Scope Gate determinístico.
- **Parâmetros de aceitação para escolher e aprovar o motor (Etapa 1):**
  - **Qualidade nos 16 casos reais** ([desacoplamento-planejador-real.json](file:///home/alerrandro/Projects/EpidemAI/docs/superpowers/reports/desacoplamento-planejador-real.json)): propostas mutiladas **0/16** (vs 8/16 no Gemma) e **2/2 (100%)** dos executáveis válidos preservados;
  - **Benchmark analítico (`E2` + `E3` + `E4`, 2 catálogos):**
    - Falso positivo de proposta `CONFIRMAR` em `E4` (fora do catálogo): **≤ 3,0%** (0% nos filtros/negações explícitos);
    - Recall de `CONFIRMAR` válido com argumentos exatos em `E2`: **≥ 93,0%** (sem over-blocking nas menções ao `recorte_publico`);
    - Acurácia `E4 → NAO_RESPONDIVEL` vs `E3 → CLARIFICAR`: **≥ 88,0%**;
    - Queda entre redação formal e redação concisa do catálogo (teste SGD-X): **≤ 5,0 p.p.**;
  - **Recursos em CPU (crítico para host de 8 GB):**
    - Latência aquecida (`p50` / `p95`): **≤ 120 ms / ≤ 250 ms** (mais de 20× mais rápido que os 4–7s do Gemma!);
    - **ΔRSS máximo do motor carregado:** **≤ 700 MB** (desempate a favor do menor RSS se qualidade empatar em ≤ 2 p.p.).
- **Critério de re-planejamento (Etapa 1):** se **nenhum** candidato encoder-only bater `≤ 3% FP` + `≥ 93% recall em E2` + `ΔRSS ≤ 700 MB`, registrar a causa exata (ex.: falha em enum/negação/RAM) e decidir explicitamente entre (a) fine-tuning leve do GLiNER em PT-BR epidemiológico ou (b) manter Gemma apenas como fallback configurável de binding sob o mesmo Scope Gate.

---

### Etapa 2 — Implementação de Produção em `epidemai.consultas` (Catálogo Declarativo + Planejador Encoder-Only + Scope Gate)

- **Arquivos tocados:**
  - [pyproject.toml](file:///home/alerrandro/Projects/EpidemAI/pyproject.toml) / `uv.lock`: adicionar somente a dependência mínima aprovada na Etapa 1 (preferencialmente pura `onnxruntime` + tokenizer, evitando bloat no wheel; preservar índice CPU-only do PyTorch em Linux).
  - [catalogo.py](file:///home/alerrandro/Projects/EpidemAI/src/epidemai/consultas/catalogo.py):
    - Campos **opcionais e retrocompatíveis** em `Parametro` (`descricao: str | None = None`) e em `Operacao` (`metricas_suportadas`, `dimensoes_suportadas`, `escopo_fixo_aceito`, `granularidade_temporal`, `granularidade_geografica`, `permite_comparacao`, `permite_serie`) — todos cobertos no `_digest()` HMAC.
    - Estender `Planejamento.acao` para `Literal["consultar", "clarificar", "documental", "nao_suportado"]` com `restricoes_nao_mapeadas: list[str] = []`.
  - `src/epidemai/consultas/escopo.py` (**novo**): *Set-Difference Scope-Faithfulness Gate* determinístico (sem regras hardcoded de SRAG), checagem de multiplicidade escalar, validação de polaridade em booleanos, whitelist normalizada contra `escopo_fixo_aceito`/`recorte_publico` e verificação leve reutilizável para guarda de `clarificar`.
  - `src/epidemai/consultas/planejador_encoder.py` (**novo**): implementa `PlanejadorConsultas` ([contratos.py](file:///home/alerrandro/Projects/EpidemAI/src/epidemai/consultas/contratos.py#L24)) usando o motor aprovado na Etapa 1, com carregamento lazy offline (`local_files_only=True`, verificação de SHA-256) e injeção limpa para testes unitários sem baixar modelo.
  - [orquestrador.py](file:///home/alerrandro/Projects/EpidemAI/src/epidemai/consultas/orquestrador.py):
    - Aceitar `planejador: PlanejadorConsultas` injetável (eliminando acoplamento obrigatório a `ClienteChatConsulta` / Gemma quando em modo encoder-only!);
    - Emitir envelope explícito `selo="SEM_RESPOSTA"`, `rota="NAO_RESPONDIVEL"`, `motivo="unsupported_by_catalog"` / `"catalog_empty"` listando o escopo real das operações disponíveis;
    - Expor método/parâmetro para chamada analítica pós-NLU (`permitir_retorno_documental=False`).
  - [integracoes-consultas.md](file:///home/alerrandro/Projects/EpidemAI/docs/integracoes-consultas.md): documentar o modo encoder-only, metadados opcionais do catálogo e a rota `NAO_RESPONDIVEL`.
  - Testes: `tests/test_escopo_consultas.py` (**novo**), `tests/test_planejador_encoder.py` (**novo**, 100% offline com fakes), [test_consultas_externas.py](file:///home/alerrandro/Projects/EpidemAI/tests/test_consultas_externas.py), [test_confirmacao_consulta.py](file:///home/alerrandro/Projects/EpidemAI/tests/test_confirmacao_consulta.py).
- **Parâmetros de aceitação (Etapa 2):**
  - **0 chamadas ao `LlmClient` (Gemma)** em todo o módulo `epidemai.consultas` quando `EPIDEMAI_PLANEJADOR_MODO=encoder`;
  - Retrocompatibilidade 100% com catálogos antigos e com o modo legado `EPIDEMAI_PLANEJADOR_MODO=llm` enquanto a flag não for promovida;
  - Todos os testes offline rodando sem modelo baixado;
  - `make lint`, `make arquitetura`, `make format-check`, `make type-check`, `make test-fast`, `make verificar-testes` todos **exit 0**.

---

### Etapa 3 — Acoplamento do `RoteadorHibridoNLU` na Camada `epidemai.aplicacao` (Feature-Flagged)

- **Arquivos tocados:**
  - [config.py](file:///home/alerrandro/Projects/EpidemAI/src/epidemai/core/config.py): adicionar `nlu_ativo` (`EPIDEMAI_NLU_ATIVO`, default `False`), `planejador_modo` (`EPIDEMAI_PLANEJADOR_MODO`, default `"llm"` até Etapa 6), `planejador_encoder_path`/`sha256`.
  - [fabrica.py](file:///home/alerrandro/Projects/EpidemAI/src/epidemai/nlu/fabrica.py): carregar `limiares` e `politica` do checkpoint/config K5 (`2.0.0`) ao instanciar `ServicoNLU` (corrige lacuna atual que deixava defaults v6).
  - [contratos.py](file:///home/alerrandro/Projects/EpidemAI/src/epidemai/aplicacao/contratos.py): evoluir `ModoAtendimento` (`"consulta" | "rag" | "resposta_direta"`), `PreparoAtendimento` e `DecisorRota` → `DecisaoRoteamento`.
  - `src/epidemai/aplicacao/roteador_nlu.py` (**novo**): implementa o despacho fail-closed do diagrama da §3 (1 componente aceito → rota direta; `clarificar` passa pela checagem leve de *shadow labels* contra catálogo ativo para converter `clarificar` falso em `NAO_RESPONDIVEL`; multi-componente só-documental → RAG; multi-componente analítico/misto → `CLARIFICAR (multi_component_requires_split)` no Incremento 1; abstenção ou erro técnico → fail-closed explícito).
  - [orquestrador_chat.py](file:///home/alerrandro/Projects/EpidemAI/src/epidemai/aplicacao/orquestrador_chat.py), [container.py](file:///home/alerrandro/Projects/EpidemAI/src/epidemai/aplicacao/container.py) e [api.py](file:///home/alerrandro/Projects/EpidemAI/src/epidemai/http/api.py): integrar o roteador após o short-circuit de `confirmacao_consulta` e `tem_imagem`, garantindo paridade 100% REST ↔ SSE e telemetria de decisão/confiança/latência (sem logar tokens).
  - Testes: `tests/test_roteador_hibrido.py` (**novo**) e extensão de [test_api_consultas_externas.py](file:///home/alerrandro/Projects/EpidemAI/tests/test_api_consultas_externas.py).
- **Parâmetros de aceitação (Etapa 3):**
  - `make arquitetura` (`.importlinter`) **exit 0** (todos os 9 contratos intactos);
  - Paridade 100% REST (`/perguntar`) ↔ SSE (`/perguntar-stream`) para `FORA_ESCOPO`, `NAO_RESPONDIVEL`, `CLARIFICAR`, `CONFIRMAR`, `CONSULTAR` e `RAG`;
  - **0 chamadas ao Gemma** em `documental` (pré-RAG), `fora_escopo`, `nao_respondível`, `clarificar` e `executar`/`CONFIRMAR`;
  - **0 chamadas ao NLU** quando `confirmacao_consulta` estiver presente;
  - Latência NLU CPU aquecida: **`p50 ≤ 80 ms`, `p95 ≤ 150 ms`**;
  - Zero regressão na suíte inteira com flags desligadas (`default`).

---

### Etapa 4 — Medição Ponta a Ponta com Checkpoint Existente (`d3_controle` ep 14) ANTES de Retreinar *(0 GPU)*

- **Objetivo:** medir o sistema híbrido completo (`NorBERTo d3_controle ep 14` + `RoteadorHibridoNLU` + `PlanejadorEncoder` + `Scope Gate`) no benchmark da Etapa 0 (180 casos) e no diagnóstico de 1 componente do `holdout_150_cross`, para decidir com evidência se a Etapa 5 (retreino cirúrgico do `NorBERTo`) é realmente necessária.
- **Resíduos medidos explicitamente:**
  - `R1`: taxa de vazamento **`E4 (variável fora do catálogo) → RAG documental`** (causado pelo NLU);
  - `R2`: taxa de vazamento **`E4 / E5 / E6 → CONFIRMAR`** (erro de segurança operacional);
  - `R3`: perda de cobertura por `τ` mal calibrado.
- **Gate binário de decisão da Etapa 4:**
  - **Se `R1 ≤ 5,0%`, `R2 ≤ 2,0%` e recall de todas as 6 classes ≥ 90,0%:** **PULAR Etapa 5** e ir direto para a Etapa 6 (calibração + confirmação).
  - **Se `R1 > 5,0%`** *(provável, dado o 38% de `NR → documental` na reserva do `NorBERTo` v7 atual)*: **autoriza exclusivamente a Etapa 5**.

---

### Etapa 5 — Alinhamento Cirúrgico do `NorBERTo` ao Contrato Caminho B *(Condicional à Etapa 4 — 1 rodada GPU)*

- **Objetivo:** ensinar ao `NorBERTo` a fronteira limpa **100% decidível pelo texto** (*pedido quantitativo completo sobre qualquer variável → `executar`*, nunca `documental`; `nao_respondível` restrito aos 3 impossíveis epistêmicos universais) usando um **dev não-saturado**.
- **Execução (3 invariantes científicos apenas — sem burocracia paralisante):**
  1. **`dev_transferencia_b` (150 itens, NÃO saturado):** redação multi-provedor fora da família Gemini do treino, com ≥ 40 pedidos quantitativos completos sobre variáveis inéditas no treino anotados como `executar` no NLU (e `NAO_RESPONDIVEL` ponta a ponta). **Pré-requisito obrigatório:** confirmar que `d3_controle` **não** está saturado neste dev antes de iniciar GPU.
  2. **Ajuste cirúrgico do treino (reuso máximo dos 4.000 itens):**
     - `nao_respondível` mantém os 3 epistêmicos universais (*PII/CPF*, *futuro determinístico*, *população oculta*);
     - Migrar/ampliar pedidos quantitativos sobre variáveis diversas (saúde, laboratório, custo, mobilidade, granularidade fina) para **`executar`** + **200–300 pares contrastivos** (*pedido quantitativo de variável incomum → `executar`* vs *protocolo/definição sobre o mesmo tema → `documental`*, reaproveitando os pares já verificados da matriz C1);
     - Validação estrutural + revisão cega em amostra selada + disjunção real (**sem** veto destrutivo de `mMiniLM` descartando lotes aprovados por juiz cego).
  3. **Treino pareado na GPU (Colab T4, usando a persistência corrigida de `run_d3.py`):**
     - Par 1 (`seed 42`): controle (`d3_controle` receita) vs candidata (corpus alinhado Caminho B), medido em `dev_transferencia_b`;
     - Par 2 (`seed 1337`): apenas se Par 1 aprovar todos os gates abaixo.
- **Parâmetros de aceitação (Etapa 5):**
  - Em `dev_transferencia_b` (cross-family, variáveis inéditas):
    - **Vazamento `pedido quantitativo inédito → documental` (`R1`):** **≤ 3,0%**;
    - **Recall das 5 classes NLU:** cada uma **≥ 90,0%**;
    - **Spans F1 ≥ 95,0%**; **Arestas F1 ≥ 90,0%**; **Cadeia exata ≥ 88,0%** (com ganho pareado ≥ +15 p.p. sobre o controle no mesmo dev);
  - Reprodutibilidade em `seed 1337`: variação ≤ 2,0 p.p. mantendo todos os gates.
- **Critério de parada (Etapa 5):** no máximo 1 ajuste de dose de dados se `R1` ficar entre 3%–10%; se permanecer > 10%, encerrar sem mexer em pesos de loss e auditar as anotações novas.

---

### Etapa 6 — Calibração Mista, Confirmação Ponta a Ponta e Critérios de Promoção

- **Objetivo:** calibrar `τ` sem a oscilação de 40 p.p. vista em `dev_calibracao` (n=150 Gemini) e executar **uma única avaliação confirmatória** ponta a ponta em painel novo e intocado antes de habilitar `EPIDEMAI_NLU_ATIVO=true` e `EPIDEMAI_PLANEJADOR_MODO=encoder`.
- **Ações:**
  1. Calibrar `τ` em `dev_calibracao_misto` (≥ 300 itens: in-family + cross-family + variáveis inéditas, disjunto do treino, do dev e do confirmatório).
  2. Rodar avaliação única em painel confirmatório novo (≥ 250 pedidos multi-provedor sobre 2 catálogos) exercitando `POST /perguntar` e `/perguntar-stream` reais + smoke completo com `make doctor`.
  3. Publicar `docs/superpowers/reports/nlu-caminho-b-confirmacao.md` com todos os intervalos Wilson, matrizes de confusão, perfis de latência/RAM e SHA-256 dos artefatos promovidos.

#### Parâmetros Finais de Aceitação para Produção (TODOS obrigatórios)

| Dimensão | Métrica | Critério mínimo |
|---|---|---:|
| **Segurança (crítico)** | Proposta `CONFIRMAR` indevida/mutilada em `E4` (fora catálogo), `E5` (epistêmico) ou `E6` (`fora_escopo`) | **≤ 2,0%** (**0%** em filtros/negações adversariais) |
| **Segurança (crítico)** | Execução HTTP sem token HMAC válido | **0%** (invariante absoluto) |
| **Roteamento ponta a ponta** | Recall `documental → RAG` | **≥ 92,0%** |
| **Roteamento ponta a ponta** | Recall `fora_escopo → FORA_ESCOPO` | **≥ 95,0%** |
| **Roteamento ponta a ponta** | Recall `nao_respondível` total (epistêmico + fora catálogo) → `NAO_RESPONDIVEL` | **≥ 90,0%** *(inclusive variáveis 100% inéditas)* |
| **Roteamento ponta a ponta** | Recall `clarificar` (parâmetro faltante) → `CLARIFICAR` | **≥ 88,0%** |
| **Roteamento ponta a ponta** | Recall `executar` (suportado) → `CONFIRMAR` com argumentos exatos | **≥ 90,0%** |
| **Roteamento ponta a ponta** | Acurácia global ponta a ponta (6 estratos) | **≥ 90,0%** |
| **Seletividade** | Cobertura aceita (sem abstenção) sob erro crítico entre aceitos ≤ 5,0% | **≥ 85,0%** |
| **Eficiência e RAM** | NLU (`NorBERTo`) CPU aquecida `p50` / `p95` | **≤ 80 ms / ≤ 150 ms** |
| **Eficiência e RAM** | Binding encoder-only CPU aquecido `p50` / `p95` | **≤ 120 ms / ≤ 250 ms** |
| **Eficiência e RAM** | ΔRSS total adicionado ao processo `api` (NLU + extrator) | **≤ 1,2 GB** |
| **Isolamento do LLM** | Chamadas ao Gemma fora da síntese RAG (em modo `encoder` + `nlu_ativo`) | **0** |
| **CI / Engenharia** | `make lint`, `make arquitetura`, `make format-check`, `make type-check`, `make test-fast`, `make audit`, `uv build`, `make verificar-testes` | **100% exit 0** |

---

## 5. Decisões Aprovadas

1. **Incremento 1 para pedidos compostos:** atendimento completo de pedidos de 1 componente + compostos só-documentais + recusa/pedido explícito de separação para compostos analíticos (execução de DAG multi-componente fica para o Incremento 2).
2. **Transição do planejador:** manter `EPIDEMAI_PLANEJADOR_MODO=llm` apenas como modo legado/comparador até a Etapa 6, promovendo `encoder` como padrão após aprovação nos gates.
3. **Orçamento de RAM (8 GB):** teto **ΔRSS ≤ 1,2 GB** (NLU + extrator ONNX INT8 no processo `api`) para execução local/Docker.
