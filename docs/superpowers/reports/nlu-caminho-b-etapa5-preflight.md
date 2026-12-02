# Caminho B — preflight dos artefatos da etapa 5

**Estado: bloqueado antes de treino.** Esta auditoria é somente leitura; os
artefatos não versionados existentes permanecem intactos. O plano aplicável é
`docs/superpowers/plans/nlu-caminho-b-hibrido.md`, seção 4, etapa 5.

## Dados existentes

Os arquivos em `experiments/nlu_caminho_b/dados_etapa5/` correspondem aos
respectivos hashes e listas de IDs dos manifestos. O validador
`AnotacaoNLU.model_validate_json` aceitou 4.800/4.800 registros de treino e
150/150 de desenvolvimento. Isso não valida semanticamente os rótulos.

| Conjunto | Registros | Perguntas únicas | Ocorrências repetidas |
|---|---:|---:|---:|
| Treino herdado | 4.000 | 3.985 | 15 |
| Adições `cb_trn_` | 800 | 429 | 371 |
| Dev de transferência | 150 | 150 | 0 |

As contagens textuais usam Unicode NFKC, `casefold` e normalização de espaços;
não incluem equivalência semântica. Não foi encontrada interseção textual
exata entre treino e dev por essa normalização. Isso não demonstra disjunção
de famílias, moldes ou mecanismos.

O dev possui 30 itens identificados pela família `dev_b_exec_inedito`, ante
o mínimo de 40 pedidos quantitativos sobre variáveis inéditas exigido pelo
plano. O avaliador atual usa esse mesmo identificador para o denominador de
R1. O gerador produz 100 pares contrastivos (200 itens), não os 200–300 pares
previstos. Seus temas incluem mecanismos também presentes no dev; rótulos
de família e ausência de coincidência literal não provam novidade.

O artefato `baseline_d3_dev_transferencia_b.json` registra cadeia exata de
62% para 150 itens e R1 4/30. Ele não contém, por si só, prova independente
dos hashes do checkpoint, dados e configuração usados; esta auditoria não
reexecutou inferência. Não foram encontrados no diretório recibos da revisão
cega nem da disjunção integral exigidas para admissão.

## Execução

`run_etapa5_colab.py` passa o manifesto do dev de transferência ao comando
de treino como `--manifesto-dev`; portanto, o utiliza para escolha de época.
O mesmo script escreve checkpoints em `/content/resultados_cb/`, sem
espelhamento no Drive ou retomada implementados. Ele também oferece uma
alternativa de arquitetura DeBERTinha que não integra o par controle/candidata
NorBERTo pré-registrado. Sua presença não autoriza mudança do desenho.

## Condições para avançar

1. Preparar versões separadas e imutáveis dos dados, com a quantidade de
   pares e de variáveis inéditas exigida; verificar repetições, proveniência,
   rótulos e disjunção com inventários completos, sem tocar nos originais.
2. Realizar revisão cega da amostra selada e registrar seus recibos e hashes.
3. Reservar o dev de transferência para avaliação posterior à seleção de
   época, selecionando época em desenvolvimento separado nos dois braços.
4. Adaptar o runner com preflight fail-closed, persistência e retomada no Drive,
   supervisão remota e testes de interrupção, antes de alocar GPU.
5. Comparar os dois braços sob a mesma configuração e seed, variando somente
   o corpus, e aplicar os gates da etapa 5. A segunda seed só é autorizada
   após aprovação do primeiro par.
