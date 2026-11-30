# NLU v7 — auditoria de capacidade de desenvolvimento disjunto

## Escopo e integridade

Auditoria somente dos artefatos preexistentes, sem consultar novamente textos
ou resultados dos painéis externos, sem gerar dados ou executar modelos.
As contagens abaixo descrevem desenhos específicos, não limites universais
do espaço de exemplos.

Os manifests `SHA256SUMS` de `e41-dev-mecanismos.KhsThKRt`,
`e41-dev-recorte.G1z1Z6Bg`, `e41-insercao-capacidade.93Yrt4EM` e
`e41-piloto-matriz.TvAxUoNS` foram verificados. Os pins de entrada das
três auditorias principais também foram recalculados: respectivamente
10/10, 37/37 e 41/41, sem divergências ou arquivos ausentes.
Arquivos ficam em `~/.local/state/epidemai/`; os hashes são recibos de
integridade, não garantia de validade semântica.

## Desenvolvimento independente

O inventário de mecanismos reserva três candidatos: casos suspeitos conhecidos
em surtos, razão latente de inconclusivo e motivo de rejeição de requisição GAL.
O próprio inventário registra **zero famílias aprovadas, zero itens selados e
dev não selado**. A fonte específica para o terceiro mecanismo continua
pendente. Não alegar que esses três são mecanismos validados.

No `e41-dev-recorte.G1z1Z6Bg/auditoria.json`, três projeções negativas
passaram pelo gate parcial. Entretanto `par` e `ancora` eram inaplicáveis,
`aprovado=false`, `selado=false` e o máximo constava como desconhecido.
Não se trata de três pares completos aprovados.

A matriz posterior `e41-piloto-matriz.TvAxUoNS/matriz.json` testou quatro
posições por família, incluindo controles, contra os inventários fixados:
**0/3 famílias livres e 12/12 itens bloqueados**. O controle documental de
surto, por exemplo, colidiu com uma família/âncora já ocupada. O artefato
registra que não houve textos nem inferência nessa etapa. Não se pode
transformar o gate parcial anterior em prova de capacidade do painel completo.

## Inserção no treino

O recorte anterior examinou cinco pares pré-redação, em três mecanismos;
testou 31 subconjuntos não vazios e não demonstrou subconjunto compatível com
o desenho conjunto de substituição então usado. O teto de remoção 48 refere-se
àquele desenho com três mecanismos e cotas iguais; **não é capacidade de
inserção demonstrada nem cota para a próxima intervenção**. O auditor também
registrou zero mecanismos novos selados para dev e exclusão dos três
diagnósticos já observados. A auditoria D1/A1 posterior separadamente obteve
33/48 pares no Tier 1 e não foi promovida.

## Consequência operacional

A capacidade de um dev independente com controles comparáveis e a capacidade
de inserção válida **ainda não foram demonstradas**. Não há base para fixar
cota, gerar em escala, treinar nova candidata ou tratar os painéis históricos
como seletor. O próximo trabalho é especificar e verificar novos grupos
independentes com evidência e controles, incluindo o escopo exato das oito
chaves e a atomicidade; uma projeção parcial ou uma identidade nova não
substitui esse gate. A eventual nova rodada exige protocolo prospectivo
separado da rodada já encerrada, avaliação própria e confirmação limpa.
