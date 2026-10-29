# Camada de Consulta Aberta sobre o SIVEP-Gripe — Design

**Data:** 2026-10-29
**Status:** proposta para aprovação
**Repositório:** EpidemAI (`src/epidemai`)
**Substitui conceitualmente:** o extrator de intenção de `analitico.py` (não o executor)

---

## 1. Intenção e por quê

O dashboard representa um conjunto fixo de recortes. O chat existe para responder o que o dashboard não antecipa: **qualquer recorte que os campos do SIVEP suportem, inclusive combinações que ninguém previu**.

Hoje o chat opera sobre um subconjunto artificial: 9 métricas, 8 dimensões e filtros fixos. A auditoria de 2026-10-29 mostrou que o problema não é só estreiteza — é **perda silenciosa**. Exemplos reproduzidos:

- `casos em 2027` responde o total histórico (2.445) em vez de recusar;
- `casos em janeiro de 2024` responde o ano inteiro;
- `Área Rural de Mossoró` (96 registros) responde o município;
- `menores de 2 anos` responde **0** (faixa `menor_2` interceptada com `idade_anos=2`);
- `maiores de 60 anos` responde **28** (idade exata 60, não 60+);
- `crianças de 18 meses` responde **2.445** (mês de idade não é extraído);
- célula de 4 casos é exibida **sem** nota de k-anonimato.

O docstring do módulo promete “sem silent drop”. O sistema viola a própria promessa. Este design torna a promessa estrutural.

---

## 2. Objetivos

1. **Espaço aberto e composicional:** qualquer combinação de filtros, agrupamentos e medidas sobre campos registrados — não apenas as 9 métricas atuais.
2. **Nada reconhecido é descartado:** todo termo de conteúdo da pergunta vira slot ou gera clarificação explícita.
3. **Semântica correta de dado ausente:** campo vazio/ignorado/não-aplicável não é “não”; denominador e completude são declarados.
4. **Determinismo no que importa:** SQL sempre gerado por compilador; LLM nunca escreve SQL nem escolhe denominador.
5. **Idade, tempo e território como tipos de primeira classe** (valor + unidade + operador), não inteiros soltos.
6. **Uma única orquestração** para síncrono e streaming.

## 3. Não-objetivos

- Substituir o dashboard ou o RAG documental.
- Ampliar escopo geográfico (continua Mossoró/SRAG) ou integrar a 2B.
- Responder perguntas clínicas/documentais pelo motor analítico.
- Criar data warehouse, coluna nova ou alterar o snapshot.
- Medianas, regressões, projeções e inferência estatística na primeira entrega.
- Mudar a semântica do `ClaimsGuard`.

## 4. Anti-objetivos (falhas mesmo se “funcionar”)

- Responder 0 para um filtro não suportado.
- Responder a parte suportada **sem** declarar o que ficou de fora.
- Tratar campo vazio como “não tem”.
- Deixar o LLM emitir SQL ou inventar campo/valor.
- Exibir célula territorial pequena sem nota de k-anonimato.
- Manter duas pipelines (síncrona/stream) que possam divergir.

---

## 5. Restrições

- Python 3.12, Pydantic v2, SQLite read-only, sem dependência nova obrigatória.
- LLM local `gemma-4-E2B` via wrapper LiteRT: ~0,85 s/request, ~21 ms/token, **sem decodificação restrita por JSON Schema**.
- Executor atual (`consulta.py`) é a fonte de verdade de SQL, k-anonimato, proveniência e selo.
- Contrato da API (`/perguntar`, `/perguntar-stream`) e formato de `ResultadoConsulta` não podem quebrar.
- 30 perguntas-ouro atuais devem continuar passando.
- `ClaimsGuard` continua validando toda síntese.
- Fonte de capacidade: colunas reais de `casos_srag` (128) + dicionário `docs/dicionario-de-dados-2019-a-2025.pdf` + paridade com SRAGBack.

## 6. O que já existe (e o que falta)

| Ativo | Estado | Uso no design |
|---|---|---|
| `Consulta` (enums) + `compilar_consulta_sql` | Funciona, fechado em 9 métricas/8 dimensões | Vira adaptador legado; compilador genérico o substitui |
| `obter_tool_definition_srag()` | Existe, só usado em teste | Base do schema do planner, regenerado do `QuerySpec` |
| `data/schema_sivep.json` | 95 campos, extração suja (“Não”, “Ignorado”) | Insumo de curadoria, não registro |
| `data/perguntas_ouro_dados.json` | 30 perguntas + `Consulta` esperada | Conjunto-ouro inicial, a expandir |
| LLM local E2B | Disponível, sem constrained decoding | Planner apenas no residual, com validação dura |
| `executar_consulta_local` | k-anonimato, avisos, proveniência | Reutilizado; avisos passam a ter enum exaustivo |

---

## 7. Caminhos considerados

**A. Planner LLM único.** LLM traduz a pergunta em `QuerySpec`; Pydantic valida; compilador executa.
Cobre paráfrases, mas o E2B erra campo/valor com facilidade, não há gramática restritiva, e a auditabilidade fica dependente de um modelo pequeno. Latência e não-determinismo em dado de saúde.

**B. Parser determinístico único.** Gramática composicional sobre registro de campos.
Auditável e rápido, cobre qualquer combinação de campos registrados, mas a cobertura de linguagem natural é limitada ao léxico/gramática.

**C. Híbrido (escolhido).** Gramática resolve o caso comum; planner LLM entra só quando sobram termos ou não há parse; ambos produzem o mesmo `QuerySpec`; um validador único rejeita o que estiver fora do registro.
Mantém âncora determinística e cobre o imprevisto. Custo: dois componentes e um contrato compartilhado.

**Descarte:** LLM escreve SQL direto — inseguro, não auditável, incompatível com `ClaimsGuard` e k-anonimato.

---

## 8. Arquitetura

```
pergunta
  │
  ├─ segmentador de orações
  │
  ├─ gramática composicional ──► QuerySpec ─┐
  │        (caso comum)                     │
  │                                         ├─ validador único ─► compilador SQL ─► executor ─► resultado
  └─ planner LLM (residual) ───► QuerySpec ─┘        │                                   │
        (schema + campos candidatos)                │                                   └─ apresentação genérica
                                                    └─ termos não resolvidos ─► clarificação
```

### 8.1 Registro de campos (`RegistroCampos`)

Fonte única de capacidade, versionada (`registro_versao`). Uma entrada por campo **semanticamente utilizável** de `casos_srag` (não necessariamente as 128; campos técnicos como `unique_hash` ficam fora).

```jsonc
{
  "campo": "DIABETES",
  "rotulo": "Diabetes",
  "tipo": "categorico_codificado",        // categorico | codificado | data | numerico | texto
  "valores": {"1": "Sim", "2": "Não", "9": "Ignorado"},
  "validos": ["1", "2"],
  "ignorados": ["9"],
  "nao_aplicavel": [],
  "dimensao": true,
  "medidas": ["contagem_condicional"],
  "operadores": ["=", "!="],
  "sinonimos": ["diabetes", "diabetico", "diabetica"],
  "denominador": "registros_com_campo_valido",
  "nivel_privacidade": "normal",          // normal | territorial
  "fonte": "dicionario:SIVEP; db:DIABETES"
}
```

Regras:

- `sinonimos` alimentam gramática e retrieval do planner; nunca são a única forma de reconhecer o campo.
- `valores` mapeia código→rótulo; apresentação e planner usam o rótulo, o compilador usa o código.
- `ignorados`/`nao_aplicavel` definem o que **não** entra no denominador de métricas condicionais.
- Campos sem dado (ex.: `TABAG` 0%) **entram no registro** com `disponibilidade: "sem_dados"`; a consulta é recusada com motivo, não respondida como zero.
- `IDADE_ANOS` fica fora; idade é campo derivado especial (ver 8.4).
- Curadoria: colunas do banco + dicionário + valores distintos reais + paridade SRAGBack. O JSON sujo não é usado direto.

### 8.2 `QuerySpec` (contrato genérico)

Substitui os enums fechados por referências ao registro, mantendo `extra="forbid"`.

```python
class QuerySpec(BaseModel):
    contrato_versao: Literal["1.0.0"]
    escopo: Escopo                     # SRAG/Mossoró/2A (inalterado)
    medida: Medida
    dimensoes: list[Dimensao] = []
    filtros: list[Condicao] = []
    tempo: Tempo | None = None
    ordenacao: Ordenacao | None = None
    limite: int | None = None
    cobertura: Cobertura
    proveniencia_intencao: ProvenienciaIntencao

class Medida(BaseModel):
    tipo: Literal["contagem", "contagem_condicional", "razao", "media",
                  "minimo", "maximo", "duracao_media"]
    campo: str | None = None           # contagem_condicional/media/etc.
    condicao: Condicao | None = None   # contagem_condicional
    numerador: Condicao | None = None  # razao
    denominador: Condicao | None = None
    unidade: str | None = None

class Condicao(BaseModel):
    campo: str
    operador: Literal["=", "!=", ">", ">=", "<", "<=", "entre", "em", "nao_nulo", "nulo"]
    valor: Any = None
    valor_ate: Any = None
    unidade: str | None = None

class Dimensao(BaseModel):
    campo: str
    granularidade: Literal["dia", "semana_epi", "mes", "trimestre",
                           "semestre", "ano"] | None = None
    faixas: list[Faixa] | None = None  # bucketização explícita (ex.: idade)

class Tempo(BaseModel):
    campo: Literal["DT_SIN_PRI", "DT_NOTIFIC", "DT_EVOLUCA", "DT_INTERNA", "DT_ENTUTI"]
    granularidade: Literal["dia", "semana_epi", "mes", "trimestre", "semestre", "ano"]
    de: date | None = None
    ate: date | None = None
    ultimos: int | None = None
    unidade_relativa: Literal["dias", "semanas", "meses", "anos"] | None = None
```

`Cobertura` declara explicitamente: denominador (`todos` | `registros_com_campo_valido`), tratamento de ignorados (`excluir` | `incluir_como_categoria`) e `n_denominador` (preenchido pelo executor). `proveniencia_intencao` guarda `via` (`gramatica` | `planner`), termos consumidos e confiança — para auditoria e avaliação, não para decisão silenciosa.

### 8.3 Medidas genéricas

| Tipo | SQL | Cobre |
|---|---|---|
| `contagem` | `COUNT(*)` | casos notificados |
| `contagem_condicional` | `SUM(CASE WHEN <cond> THEN 1 ELSE 0 END)` | diabéticos, vacinados, UTI, sintomas, etiologia, óbitos |
| `razao` | numerador / denominador (condições explícitas) | letalidade, taxa UTI/hospitalizados, cobertura vacinal |
| `media`/`minimo`/`maximo` | agregação sobre campo numérico derivado | idade média, permanência |
| `duracao_media` | diferença entre datas com filtro de validade | tempo até óbito, dias de UTI |

Isso elimina o catálogo fechado: **qualquer campo codificado vira medida condicional**, qualquer categórico vira dimensão, qualquer campo vira filtro — desde que esteja no registro.

### 8.4 Idade como tipo

`IdadeExpressao` (mutuamente exclusiva com qualquer legado `faixa_etaria`):

```python
class IdadeExpressao(BaseModel):
    operador: Literal["exato", "menor", "menor_igual", "maior", "maior_igual", "entre"]
    valor: int
    unidade: Literal["dias", "meses", "anos"]
    valor_ate: int | None = None
    unidade_ate: Literal["dias", "meses", "anos"] | None = None
```

Compilação normaliza tudo para dias (ou anos fracionários) considerando `TP_IDADE` 1=dias, 2=meses, 3=anos.
- `menores de 2 anos` → `menor 2 anos` (314 casos), sem interseção indevida com exato;
- `maiores de 60` → `maior_igual 60 anos` (906 casos);
- `1 ano de idade` → `exato 1 ano` (62 casos);
- `recém-nascido` → `menor 28 dias` (20 casos);
- `entre 50 e 60` → `entre 50 e 60 anos`.
- **Aproximação informada para meses acima de 1 ano:** O SIVEP só registra a unidade `meses` até 11 meses; a partir de 1 ano, a ficha grava em anos completos. Pedidos como *"crianças de 18 meses"* são mapeados para `exato 1 ano` com aviso/nota metodológica obrigatória: *"A base SIVEP consolida idades ≥ 1 ano em anos completos; exibindo crianças de 1 ano (12 a 23 meses)"*. Isso evita o retorno incorreto de 0 casos ou recusas desnecessárias.

### 8.5 Compilador e executor

- Compilador único: `QuerySpec` → SQL parametrizado, CTEs de tempo (`_ano_epi`, `_semana_epi`, `_mes`) e território (`_bairro`, `_zona`) mantidas.
- **Taxonomia Territorial e Agregação Rural:** "Área Rural de Mossoró" resolve para o **agregado rural completo (133 registros)**, mapeando localidades rurais (sítios, fazendas, assentamentos, vilas rurais e zona rural declarada) para a categoria canônica `AREA RURAL DE MOSSORO`. Isso alinha a base ao SRAGBack/painel, previne poluição visual e evita perda por variações de grafia e typos.
- **Janelas Temporais e Anos de Borda:** Anos 2020 e 2026 são tratados como anos parciais do snapshot (com aviso `periodo_incompleto`). Anos fora de [2020..2026] (ex.: 2019 ou 2027+) falham fechado com `ano_fora_do_snapshot`. Janelas relativas ("últimos 12 meses") são ancoradas em `snapshot_epi_ate` com aviso `dados_desatualizados`.
- Filtros sempre parametrizados; nomes de campo/coluna só do registro (nunca da pergunta).
- k-anonimato: qualquer dimensão/filtro territorial ativa `k=5`; a nota é obrigatória e o código de aviso vem de um **enum compartilhado** com a apresentação.
- Teste de exaustividade: todo código do enum de avisos precisa ter renderização; adicionar código sem renderizar quebra o build de testes.
- `ResultadoConsulta` mantém compatibilidade retroativa: preserva `consulta` (nullable/legado), adiciona `query_spec` e suporta multi-consultas com `resultados: list[dict]`. Na série temporal/ranking, cada item carrega `denominador` e `n_validos` próprios quando houver taxas ou medidas condicionais.

### 8.6 Camada de intenção

**Gramática (primeiro caminho).** Slots tipados sobre o registro:

- medida: “quantos/total/número”, “taxa/proporção/percentual”, “média”;
- agrupamento: “por X”, “distribuição por X”, “cada X”, “ao longo de”, “série”;
- filtro: “de/do/em/no X”, “com/sem”, “entre A e B”, “maior/menor que”, “de A a B”, “últimos N”;
- unidades: anos/meses/dias, doses, percentual;
- ordenação/limite: “top N”, “maior/menor”, “todos” (sem limite implícito);
- múltiplas dimensões e múltiplos filtros são listas, não `elif`.

**Planner (residual).** Só é chamado se a gramática deixar termos não resolvidos, houver ambiguidade de valor, ou não houver parse.

- Recebe a oração + **subconjunto de campos candidatos** (retrieval léxico/embedding sobre o registro + campos núcleo), não o registro inteiro — o prefill do E2B é o gargalo.
- Prompt exige JSON do `QuerySpec`; sem `response_format`, a saída é parseada e validada por Pydantic; erro → uma retentativa com a mensagem de validação; erro de novo → clarificação.
- Proibido: SQL, campo fora do registro, valor fora de `valores`, combinação que viole regra do registro.
- `confianca` é registrada, mas **não** é gate isolado; a decisão é validação + termos resolvidos.

**Arbitragem.**

1. Gramática completa e sem ambiguidade → executa.
2. Senão, planner com a parcial da gramática como dica → valida → executa.
3. Senão, clarificação: lista termos não resolvidos e exemplos de campos suportados (gerados do registro, não prosa fixa).
4. Nunca executar spec parcial. Resposta parcial só existe com `limitacoes` não vazias e visíveis.

### 8.7 Invariante “nada reconhecido é descartado”

Formalização:

- A oração é segmentada em termos de conteúdo.
- Cada termo precisa ser consumido por: sinônimo de campo, valor do registro, léxico de operador, palavra de escopo ou stopword.
- `QuerySpec.proveniencia_intencao.termos_consumidos` registra o mapeamento.
- Se sobrar termo → clarificação (ou planner); nunca execução silenciosa.
- O teste de aceitação verifica: para toda pergunta do conjunto-ouro, `termos_nao_resolvidos == []` **ou** a resposta é clarificação explícita.

### 8.8 Apresentação genérica

- Escalar → KPI; uma dimensão → tabela/ranking; duas ou mais → tabela agrupada/pivot com limite explícito.
- Rótulos de dimensão, valores e unidades vêm do registro; nenhum `dict` de dimensão no código de apresentação.
- Nota de completude obrigatória quando o denominador é “registros com campo válido”: “entre os N registros com o campo informado”.
- Avisos: enum compartilhado, renderização exaustiva; k-anonimato, denominador zero/pequeno, série vazia, período incompleto, snapshot defasado, campo sem dados.
- Uma única função de composição para cartão + síntese, usada por síncrono e stream.

### 8.9 Multi-oração e contexto

- Segmentação por `?`, `;` e coordenação interrogativa (“e quantos”, “e qual”), sem quebrar “entre 50 e 60”.
- Cada oração vira um `QuerySpec`; contexto do mesmo turno é herdado explicitamente (não por reparse).
- Falha em uma oração não impede as demais; a resposta final declara o que não foi resolvido.
- **Estado Conversacional e Hidratação de QuerySpec:** A API `/perguntar` e `/perguntar-stream` permanece stateless via HTTP. Cada resposta analítica do assistente embute nos metadados estruturados o `QuerySpec` resolvido do turno. No turno seguinte, o resolvedor hidrata o contexto diretamente desse spec, sem depender de reparse de linguagem natural de mensagens anteriores e sem alterar o contrato de mensagens do chat.

---

## 9. Semântica de dados

| Situação | Regra |
|---|---|
| Campo vazio | Não entra no denominador de medidas do campo; a resposta declara explicitamente o `n` preenchido e percentual de completude |
| Código ignorado (9) | Excluído por padrão em taxas e filtros pontuais; em dimensões categóricas ("por sexo", "por raça"), "Ignorado / Não informado" entra como linha própria por padrão para fechar a coorte |
| Não aplicável (ex.: gestante em homem) | Excluído do denominador do campo |
| Campo sem nenhum dado (`TABAG`) | Consulta recusada com motivo “campo sem dados no snapshot” |
| Vacinação | Status (`VACINA_COV`) e doses são medidas distintas; “vacinado” = status válido, não “dose 1 preenchida” |
| Comorbidade / Campo esparso | Prevalência calculada sobre a **amostra válida** por padrão (ex.: 456 diabéticos em 638 registros preenchidos = 71,5%), com nota explícita de completude (ex.: *"73,9% das notificações não informaram comorbidade"*). Favorece transparência e auditabilidade epidemiológica |
| Idade | Valor + unidade + operador; nunca interseção de faixa com idade exata. Idades em meses ≥ 1 ano (ex.: 18 meses) mapeiam para anos completos com nota explicativa de granularidade |
| Tempo | Janela explícita (absoluta ou relativa); anos 2020 e 2026 são tratados como bordas parciais do snapshot (com aviso `periodo_incompleto`); anos fora de [2020..2026] falham fechado; janelas relativas ancoram em `snapshot_epi_ate` |
| Território | 49 refs mapeados para bairros canônicos e agregado rural `AREA RURAL DE MOSSORO` (133 casos totais), evitando poluição de sub-rótulos e typos; multi-bairro é lista, não primeiro match |
| Ignorado em dimensão | Categoria “Ignorado / Não informado” incluída por padrão para fechar a soma da série; excluída apenas se solicitado ("excluindo ignorados") |

---

## 10. Testes e avaliação

- **Conjunto-ouro existente:** 30 perguntas com `Consulta` esperada; adaptador v0.1 garante compatibilidade contínua.
- **Conjunto-ouro aberto (novo):** Perguntas por campo/grupo, incluindo idade (dias/meses/anos, abertos e faixas), tempo (mês, semana, trimestre, semestre, relativo), território (49 refs, multi-bairro), comorbidade/vacina/sintoma com denominador, e combinações (2 filtros + 2 dimensões + medida condicional).
- **Invariantes (property tests):**
  - nenhum termo de conteúdo desaparece sem clarificação;
  - nenhum campo/valor fora do registro chega ao SQL;
  - idade: `menor` nunca vira `exato`;
  - denominador declarado é o usado no cálculo;
  - toda combinação válida compila para SQL parametrizado.
- **Privacidade:** célula territorial <5 nunca aparece sem nota; teste exaustivo do enum de avisos.
- **Planner:** avaliação offline com conjunto-ouro; métricas: spec exata, campos corretos, valores corretos, taxa de clarificação correta, latência p95. Só entra em produção acima do limiar definido na fase 3 (sugestão: ≥95% de specs válidas sem campo inventado; 0 execuções com termo não resolvido).
- **Regressão:** os bugs de idade e os 8 casos de silent drop viram testes permanentes.

---

## 11. Entregas e ordem

O trabalho é um projeto de algumas semanas, fatiado em cinco entregas verticais:

1. **Contrato + registro mínimo + compilador genérico.** Campos de idade, tempo, território, sexo, classi_fin. Corrige os bugs de idade; prova o `QuerySpec` e a apresentação escalar/série. 30 perguntas-ouro continuam passando.
2. **Expansão do registro + semântica de ausência.** Demografia (raça, escolaridade, gestante), gravidade/desfecho, sintomas, vacinação, comorbidades, exames, etiologia, notificação. Política de denominador e nota de completude.
3. **Gramática composicional.** Substitui o extrator de frases; múltiplas dimensões/filtros; tempo granular; multi-bairro; clarificação.
4. **Planner residual.** Retrieval de campos candidatos, prompt, validação, retry, telemetria de `via`.
5. **Consolidação.** Pipeline única (síncrono/stream), remoção do extrator antigo, apresentação genérica final, conjunto-ouro ampliado.

Cada entrega é utilizável sozinha. A 1 já elimina os P0 de idade/território/tempo; a 3 elimina os silent drops restantes; a 4 amplia cobertura de linguagem.

## 12. Compatibilidade e migração

- `Consulta` v0.1 permanece como adaptador para API e testes existentes; o compilador genérico produz o mesmo `ResultadoConsulta`.
- `obter_tool_definition_srag()` passa a derivar de `QuerySpec` (versão nova), mantendo o nome da ferramenta.
- `semantica.py` deixa de decidir métrica/dimensão; no máximo fornece candidatos ao planner.
- Remoção do extrator antigo só na entrega 5, após o conjunto-ouro novo passar.
- Uma única orquestração substitui `processar_requisicao_analitica` e `responder_analitico_stream` duplicados.

## 13. Decisões tomadas

- `QuerySpec` genérico; `Consulta` vira adaptador legado.
- Híbrido gramática→planner, com gramática sempre que completa.
- Registro curado manualmente a partir de banco + dicionário; o JSON extraído do PDF não é fonte direta.
- Denominador padrão de medida por campo = registros com campo válido, sempre divulgado com nota de completude amostral (Decisão do usuário).
- Idade modelada como valor+unidade+operador; meses ≥ 1 ano mapeados para ano completo com nota de granularidade (Decisão do usuário).
- Território rural agregado em `AREA RURAL DE MOSSORO` (133 casos) para integridade territorial e prevenção de erros por variações de grafia (Decisão do usuário).
- Anos 2020 e 2026 tratados como anos parciais do snapshot; anos fora do intervalo falham fechado (Decisão do builder).
- Dimensões categóricas incluem categoria "Ignorado / Não informado" por padrão para fechar a soma da série (Decisão do builder).
- Estado conversacional carrega `QuerySpec` hidratado via metadados das respostas do assistente, sem reparse de texto (Decisão do builder).
- Série temporal/ranking expõe `denominador` e `n_validos` por célula (Decisão do builder).
- LLM nunca escreve SQL; validação Pydantic + registro é a barreira.
- Resposta parcial só com limitações explícitas; caso contrário, clarificação.
- Escopo continua SRAG/Mossoró/2A.
- Denominador padrão de medida por campo = registros com campo válido, sempre divulgado.
- Idade modelada como valor+unidade+operador.
- LLM nunca escreve SQL; validação Pydantic + registro é a barreira.
- Resposta parcial só com limitações explícitas; caso contrário, clarificação.
- Escopo continua SRAG/Mossoró/2A.

## 14. Deixado para o builder

- Ferramenta/fluxo de curadoria do registro e como versioná-lo.
- Inventário completo de regras da gramática e ordem de precedência.
- Estratégia de shortlist de campos para o planner e tamanho do prompt.
- Detalhes de compilação SQL, índices e limites de performance.
- Formato exato de pivot/tabela para 2+ dimensões.
- Limiares de aceitação do planner por fase.

## 15. Riscos

| Risco | Mitigação |
|---|---|
| Curadoria dos 128 campos virar projeto infinito | Entregas por grupo; campos técnicos ficam fora; começar pelo corte vertical |
| E2B inventar campo/valor | Validação estrita contra registro; retry; clarificação; avaliação offline |
| Latência do planner | Só residual; prompt com subconjunto; cache; p95 medido |
| Regressão nas 30 perguntas-ouro | Adaptador + suíte rodando em toda entrega |
| Divergência síncrono/stream | Pipeline única na entrega 5; testes de paridade |
| Número enganoso em campo esparso | Denominador declarado e nota de completude obrigatória |
| Drift com SRAGBack | Testes de paridade de constantes e semântica |
