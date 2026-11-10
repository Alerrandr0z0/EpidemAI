# Primeiro treinamento exploratório NLU

## Candidata inicial

Usar `google/flan-t5-small`, revisão imutável `0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab`, arquitetura encoder-decoder T5, aproximadamente 77 milhões de parâmetros, licença Apache-2.0 segundo o [registro do modelo](https://huggingface.co/google/flan-t5-small). Modelo público sem gated access na consulta de 09-11-2026. A página lista inglês, francês, romeno, alemão e multilingue, sem evidência específica de competência em português epidemiológico: isso é uma limitação importante, não uma recomendação de qualidade ou vencedor.

O propósito desta primeira execução é testar o fluxo generativo estruturado; não compara as três arquiteturas nem justifica pular as candidatas encoder. Pesos e tokenizer devem ser carregados pela mesma revisão e `trust_remote_code=False`. Verificar direitos e disponibilidade no momento do download.

## Protocolo

- Treinar somente `exports/generativo/treino.jsonl`, validar em `desenvolvimento.jsonl`, sem carregar o teste no processo de ajuste ou na construção de prompts.
- Entrada é JSON canônico de `entrada` (pergunta, histórico e política), sem `id`, metadados ou `alvo_json`. O alvo é `alvo_json`; `labels` devem mascarar padding com `-100`. Preservar política integral e recusar entradas ou alvos que excedam limites configurados: nunca truncar silenciosamente.
- Fixar semente 42, batch 1, acumulação 4, AdamW, learning rate 0.0001, no máximo 5 épocas; registrar configuração, revisões, versions de libs, GPU, fingerprint do pacote, tempos e pico de memória. Estes hiperparâmetros são início exploratório, não uma reivindicação de ótimo.
- Medir loss de desenvolvimento ao fim de cada época, salvar checkpoint retomável (modelo, tokenizer, otimizador, estado aleatório e progresso); escolher checkpoint exclusivamente por menor loss de desenvolvimento. Após congelar, avaliação semântica separada do treinamento; não usar teste conhecido para ajuste ou selecionar vencedor.
- Salvar baseline sem ajuste e treinado para comparar gerações em desenvolvimento; reportar JSON inválido e falhas em vez de filtrá-las. Avaliação final em teste é separada e exploratória, pois os autores conhecem os 12 casos.
- Kaggle fornece o runtime; notebook fino chama código do repositório. Não instalar dependências CPU-only do projeto no runtime GPU. Testar primeiro em CPU com modelo/tokenizer falsos ou configuração minúscula local, sem rede, antes de enviar um notebook privado ou consumir GPU.

## Limitações e segurança

35 exemplos de treino não demonstram generalização. A política de entrada é longa e contém português; se o modelo/tokenizer não acomodar entrada e alvo inteiros no hardware, registrar falha e reconsiderar candidata, não cortar texto ou descartar exemplos. Não enviar credenciais, dataset de teste para o processo de treinamento nem publicar artefatos automaticamente. O dataset é sanitizado/documental conforme informado; controle de visibilidade permanece explícito. Nenhuma validação humana especializada ou desempenho clínico é alegado.
