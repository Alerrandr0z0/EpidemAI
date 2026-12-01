# D3: recuperação e persistência dos checkpoints

## Incidente de 2026-12-01

A sessão `nlu-v7-d3-par2` perdeu a conexão e deixou de aparecer nas
atribuições Colab. O histórico registrou `session_terminated`, motivo
`pruned`, às 14:53:31 UTC. Isso não determina a causa da perda da VM.
O controlador repetia chamadas à sessão inexistente, sem treinar.
Foi encerrado somente esse controlador local.

O espelhamento comparava timestamps com resolução diferente entre disco
local e Drive, repetindo cópias grandes. Além disso, a cópia síncrona
bloqueava a drenagem do log e o watchdog. `status.json` era publicado
antes dos checkpoints, permitindo anunciar uma época ainda não persistida.
O resumo final também era produzido apenas no armazenamento efêmero.

## Auditoria por conteúdo

A sessão CPU `nlu-v7-d3-auditoria` leu os originais sem alterá-los.
Cada arquivo foi copiado para custódia local, com SHA-256 conferido,
CRC de todas as entradas ZIP e leitura PyTorch:

| Arquivo original no Drive | Época | SHA-256 |
| --- | ---: | --- |
| `ultimo.pt` | 3 | `f32464461e5d33acc2433f03afacc65f7421ee680ebf39ed1666967df55be9eb` |
| `melhor.pt` | 2 | `b7f79399a0f4c9448d42ad6e3729fced587ce30a7f8136d55de00df2007d5706` |
| `.d3-a908asyi` | 4 | `d03a01b5c57f09ab2f0ffed8292ab3d3aaa2a291f8beeca4bece3585f2c5f353` |
| `.d3-ume0puak` | 3 | `f32464461e5d33acc2433f03afacc65f7421ee680ebf39ed1666967df55be9eb` |

O temporário completo da época 4 contém modelo, otimizador, scheduler,
RNG CPU/Python/CUDA e histórico 1–4. A época 4 também era a melhor época,
conforme histórico e status. Portanto, seus mesmos bytes foram preparados
como `ultimo.pt` e `melhor.pt` em uma raiz nova:

`/content/drive/MyDrive/epidemai/e41-d3-retomada-20261201/controle/`

Ambas as cópias passaram na conferência SHA-256 após a gravação.
`recuperacao.json` registra origem, justificativa e hashes dos manifestos.
Os quatro arquivos originais permanecem preservados. A próxima época é 5.

## Correções e limites

- Snapshots locais por hardlinks fixam os inodes da geração enquanto o
  treino publica arquivos novos por substituição atômica.
- O status é publicado somente após as cópias verificadas; checkpoints
  mais recentes que o status aguardam a próxima passagem.
- Um cache de identidade evita recópias mesmo com timestamps arredondados.
- Uma única thread serial faz o espelhamento; o log e o watchdog continuam
  funcionando durante I/O. Falhas de cópia interrompem a execução.
- Resultados finais são publicados no Drive, com `resumo_v7.json` por último.
- `D3_DRIVE_ROOT` separa a retomada dos originais; `D3_EXIGIR_RETOMADA=1`
  impede que o controle inicie silenciosamente do zero.
- O limite operacional do runner passou de 90 minutos para 6 horas,
  sem alterar épocas, paciência, perdas, semente ou dados.
- O controlador não relança após falha/desconexão, usa lock local e só
  inicia a candidata após receber o resumo final do controle no Drive.

Os testes incluem interrupção de cópia, substituição concorrente da origem,
arredondamento de timestamps, log durante I/O bloqueado, publicação final,
interrupção do controlador e sequência dos braços. A prova pequena no
Drive real confirmou atualização de checkpoint e ausência de recópia.
Validação local: 53 testes focados passaram; `make test-fast` passou com
1.268 testes e três itens excluídos pelas marcas do alvo. Ruff focado e
`bash -n` também passaram.

O status publicado por último não é uma transação multi-arquivo: uma falha
no meio pode deixar arquivos de épocas diferentes. Por isso, após qualquer
interrupção, a retomada exige verificar o par por conteúdo; presença ou
tamanho isolados não bastam. Os originais desta recuperação não são usados
como saída do próximo treino.

Esse registro não significa que o par terminou nem que passou no gate
experimental. A seleção de época continua no dev de 110 itens; os 40 de
aprendizagem permanecem separados, assim como a calibração.
