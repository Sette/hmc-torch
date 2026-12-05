# 37 — Avaliação do risco de defesa e plano de redução (P0)

Avaliação franca, feita em 2026-12-05, da chance de defender e ser aprovado, com ações para reduzir o
risco. Baseada só no que está no repositório e nos planos (`/home/brunos/git/phd/plano-defesa-2027.md`,
[spec 08](08-reviewer-risks.md), `docs/tese/chapters/08-conclusao.tex` e a memória do projeto). Não
conhece a banca, o orientador nem a tolerância do PPGCC.

## Objetivo

Registrar onde está o risco da defesa, o que o trabalho entrega e o que a banca vai questionar, e fechar
as ações que reduzem o risco de calendário antes de 31/01/2027.

## Resposta curta

- **Aprovação, se a defesa acontecer:** chance alta. Teses que chegam à banca raramente reprovam, e o
  trabalho é honesto, rigoroso e reprodutível. A banca cobra coerência e domínio, não SOTA.
- **Chegar à defesa até 04/06/2027:** é o risco real, e é de calendário, não de qualidade. O plano
  depende de um evento só, o aceite do IJCNN em 15/03/2027, e não tem reserva dentro do prazo.

## O que o trabalho entrega

Pontos fortes:
- Estudo controlado em 27 datasets, 3 objetivos × raw/reconciliado, protocolo só-validação, 3 seeds. A
  reconciliação ajuda em 26/27 (AUPRC, Wilcoxon p = 2,1e-7).
- Operador esparso `BlockDiagonalR`, O(C+E): memória 1.400× menor no GO, zero violações. É a contribuição
  mais concreta como algoritmo.
- Rigor incomum: retirada do "SOTA no WOS" (limiar escolhido no teste), auditoria do Surj (0,232 contra
  0,312 reportado), resultados negativos reportados (autoencoders, SR-GAE, DepthCal) e teste de
  homologia no ESM-2 (specs 29 e 31).
- Plataforma de código aberto (`hmc-torch`).

## O que a banca vai questionar

- **Novidade incremental.** A R-matrix é do C-HMCNN (2020). O novo é a forma esparsa, o estudo e a
  atribuição do ganho à inferência (spec 08, objeção 1).
- **O método não vence por margem.** FunCat e GO: a 0,002 a 0,005 do C-HMCNN. WOS: 0,8704 abaixo do HPT.
  Só o cross-domain ganha (3 de 4 datasets, 0,857 contra 0,849).
- **ESM-2.** O HMCN-F (reimplementação nossa) fica à frente do nosso MLP em todos os splits, cerca de
  0,015 AUPRC (spec 29). O ganho vem do encoder, não do método.
- **Contribuições nulas ou negativas** (SR-GAE, DepthCal, autoencoders, hinge, spec 31). É honesto, mas a
  banca pode perguntar qual é a contribuição original.

## Riscos, por gravidade

1. **Ponto único de falha no calendário.** Se o IJCNN rejeitar em 15/03, a KBS (decide em agosto) e o
   IEEE Access não cabem antes de 04/06. Sem prorrogação, o requisito de aceite não fecha. Aceite de um
   estudo empírico de 6 páginas, sem SOTA e com ganho pequeno: incerto; chute de 35% a 50%, sem dado de
   comitê.
2. **Requisitos formais não confirmados:** estrato Qualis do IJCNN e da KBS no índice restrito, e se
   aceite ou submissão durante o trancamento vale para o pedido de banca.
3. **A banca questionar a novidade** e a tese soar como "estudo empírico mais resultados negativos".
4. **Prazo do texto:** pedido de banca até 05/05 e texto final até 20/05, com a tese ainda em escrita.

## Passos

1. [ ] Levantar, com o orientador e a secretaria, outro venue de Qualis restrito com notificação até
   abril e sem conflito de dupla submissão com o IJCNN; identificar ao menos um antes de 31/01/2027.
2. [ ] Confirmar com a secretaria, por escrito: Qualis do IJCNN e da KBS, validade de aceite ou submissão
   durante o trancamento, e se existe prorrogação do prazo de 04/06/2027.
3. [ ] Reenquadrar a contribuição na tese e nos papers em três frases: operador esparso exato; o ganho
   vem da inferência e não da loss, com estatística; auditoria de reprodutibilidade com resultados
   negativos. Sem afirmar SOTA em lugar nenhum.
4. [ ] Ensaiar as perguntas duras (novidade contra o C-HMCNN, ganhos pequenos, por que o HMCN-F vence com
   ESM-2, por que o Surj não reproduz), com uma resposta de uma frase para cada. Pode virar anexo do
   spec 08.
5. [ ] Proteger o cronograma da tese: capítulos 4 a 6 em jan/fev; checkpoint com o orientador em
   15/01/2027.

## Critério de aceite

- [ ] Orientador e secretaria confirmaram por escrito os itens do passo 2.
- [ ] Existe ao menos um venue alternativo identificado antes de 31/01/2027.
- [ ] A contribuição está redigida da mesma forma na tese, na KBS e no IJCNN.
- [ ] Há uma resposta curta para cada pergunta do passo 4.

## Relacionados

[spec 08](08-reviewer-risks.md) (riscos de revisão na KBS), [spec 29](29-esm2-comparacao-metodos.md) e
[spec 31](31-esm2-tronco-hmcnf.md) (resultados do ESM-2), [spec 28](28-artefatos-zenodo.md) (artefatos).
