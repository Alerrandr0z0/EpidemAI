# Benchmark de Backends e Quantização do Cross-Encoder

Data: 2026-11-02  
Modelo testado: `unicamp-dl/mMiniLM-L6-v2-pt-v2` (XLM-RoBERTa MiniLM de 6 camadas, 107M parâmetros)  
Hardware de teste: Intel Core i5-12450H (4 P-cores com SMT + 4 E-cores, AVX2, AVX-VNNI, 7,5 GB RAM)  
Afinidade e threads: Fixados em 4 P-cores lógicos (`0, 2, 4, 6`), 4 threads.  
Gabarito de avaliação: 19 casos ativos em `data/perguntas_dominio_v2.json` sobre o corpus canônico (`data/epidemai.db`, 2.192 chunks).

---

## 1. Contexto e Motivação

O reranker *Cross-Encoder* responde pela maior fatia de latência no pipeline de recuperação (~600 a ~1.000 ms apenas no estágio de rerank). Investigamos se backends compilados e quantização INT8 poderiam acelerar o modelo na CPU sem degradar a acurácia de recuperação (Success@3 e Success@5) nem violar o teto orçamentário de memória (+500 MB de RSS).

---

## 2. Metodologia do Experimento

- **Isolamento:** Código de produção em `src/epidemai/` permaneceu intocado; os backends foram avaliados via harness experimental dedicado (`experiments/avaliar_backends.py` e `experiments/avaliar_backends_worker.py`).
- **Protocolo AB/BA:** Cada candidato foi avaliado em 4 rodadas alternadas (duas do controle PyTorch FP32 e duas do candidato) em subprocessos separados e limpos, com warmup prévio.
- **Métricas:** Medição caso a caso de Success@3, Success@5, presença do chunk ouro no contexto empacotado, percentis de latência (p50 e p95), RSS aquecido pós-warmup e pico de RSS (VmHWM).
- **Critério de Aceite Estrito:** Nenhuma perda individual de caso em Success@3/@5, sem piora consistente de p50/p95 e acréscimo de RSS aquecido inferior a 500 MB decimais (500.000.000 bytes).

---

## 3. Investigação: A Importância Crítica da Calibração em PT-BR

### 3.1. Falha da Calibração Padrão (SST-2 em inglês)
Ao quantizar o Cross-Encoder para OpenVINO INT8 usando os helpers padrão de mercado (`Sentence Transformers` / `Optimum-Intel`):
- O conjunto de calibração padrão é `glue/sst2` (resenhas de cinema em inglês, de sentença única).
- O Cross-Encoder em português opera sobre pares `<s> pergunta </s></s> trecho </s>` com vocabulário técnico de saúde e até 512 tokens.
- O resultado foi degradação de acurácia: **2 perdas em Success@3** e **1 perda em Success@5** devido a limiares de saturação de ativação descalibrados.

### 3.2. Causa Raiz do Erro de Tipagem no NNCF com NumPy Moderno
A quantização INT8 estática com NNCF 2.19 falhou inicialmente com `TypeError: issubclass() arg 2 must be a class` porque com NumPy >= 2.3 `numpy.typing.NDArray` é um `TypeAliasType` do módulo `typing`, rejeitado pela função nativa `issubclass()`. A correção foi utilizar NumPy 2.2.6 no ambiente de exportação, permitindo a execução completa de *SmoothQuant*, coleta de estatísticas e *Fast Bias correction*.

### 3.3. Calibração de Domínio em Português
Construímos um conjunto de calibração com **128 pares de `(pergunta, trecho)` no domínio epidemiológico**, amostrados do corpus real (`data/epidemai.db`), **excluindo estritamente todos os 48 chunks ouro dos 19 casos de teste** para preservar a integridade do holdout sem vazamento de dados (*data leakage*).

---

## 4. Resultados Comparativos Consolidados

Resultados medidos em ambiente controlado sobre os 19 casos ativos:

| Backend / Variante | Success@3 | Success@5 | Contexto Ouro | Latência p50 | Latência p95 | Delta RSS Aquecido | Status do Gate Estrito |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch FP32 (Controle)** | **17/19** (89,5%) | **18/19** (94,7%) | **16/19** (84,2%) | ~1.380 ms | ~1.730 ms | Baseline (~1.235 MB) | Referência |
| **PyTorch INT8 (Dinâmico)** | Instável | Instável | Instável | ~1.150 ms (-17%) | - | Sem acréscimo | Não recomendado (distorção de escala) |
| **ONNX FP32 (Optimum)** | 17/19 (89,5%) | 18/19 (94,7%) | 16/19 (84,2%) | 1.903 ms (+38%) | 2.279 ms (+32%) | +798 MB | **FAIL** (latência e memória) |
| **ONNX INT8 (Dinâmico)** | 11/19 (57,9%) | 12/19 (63,2%) | 12/19 (63,2%) | 1.877 ms (+36%) | 2.143 ms (+24%) | +462 MB | **FAIL** (degradação severa de acurácia) |
| **OpenVINO FP32** | 17/19 (89,5%) | 18/19 (94,7%) | 16/19 (84,2%) | 1.386 ms (empate) | 1.588–1.975 ms | +511 MB | **FAIL** (memória > 500 MB) |
| **OpenVINO INT8 (Inglês / SST-2)** | 15/19 (78,9%) | 17/19 (89,5%) | 15/19 (78,9%) | 612 ms (-56%) | 766 ms (-56%) | +515 MB | **FAIL** (perdas @3/@5 e memória) |
| **OpenVINO INT8 (PT-BR Domínio)** | **17/19** (89,5%) | **18/19** (94,7%) | **16/19** (84,2%) | **620–648 ms (-55%)** | **766–782 ms (-56%)** | **+501,7 MiB** (526 MB) | **FAIL por 26 MB** (qualidade e latência perfeitas) |

---

## 5. Principais Conclusões

1. **OpenVINO INT8 com calibração PT-BR é o vencedor claro de desempenho:**
   - **Corta a latência total de busca pela metade (~630 ms vs ~1.380 ms, -55%)**.
   - **Preserva 100% da acurácia de recuperação do modelo FP32** (zero perdas em @3, @5 e contexto ouro em relação ao controle).
   - Tira proveito total das instruções vetoriais **AVX-VNNI** (`vpdpbusd`) do processador Intel Alder Lake.
2. **A única restrição restante é a margem de memória (+26 MB além dos 500 MB decimais):**
   - O runtime em C++ do OpenVINO alocou ~1.736 MB de RSS aquecido contra ~1.235 MB do PyTorch, resultando em um delta de 526 MB decimais.
3. **ONNX Runtime foi amplamente superado pelo OpenVINO nesta CPU Intel:**
   - O runtime ONNX foi 38% mais lento em FP32 e a quantização INT8 dinâmica sem calibração destruiu a acurácia do reranker.
4. **Artefato de dados:**
   - Todos os dados brutos e métricas de cada execução constam em `data/sweep/backend_reranker_2026-11-02.json`.
