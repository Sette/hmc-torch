# 34 — IEEE Access: equações largas (P1) — [x] feito

## Objetivo

Quebrar as equações que passam da coluna, sem mudar a matemática.

## Fatos

- Sete overfull de equação: 49,7 / 60,9 / 61,7 / 34,7 / 25,7 / 14,6 / 80,8 pt (terminam nas
  linhas ~297, 406, 432, 489, 505, 1587, 1598 do `body.tex`).

## Passos

1. `split`/`aligned`/`multline`, quebrando antes de `+`/`=`; conferir que amsmath está carregado.
2. Preservar `\label` e a numeração (`\eqref`).

## Checklist

- [x] zero overfull de equação; numeração das equações inalterada

## Resultado

`cases` com condição em 2 linhas (`eq:rmatrix`); `multline` em `eq:bce`, `eq:mcloss`, `eq:res_gcn`, `eq:sr_gae`; quebra antes da fração em `eq:proto_cl` e `eq:inst_cl`. Overfull 60 → 51 (só os da classe restam).
