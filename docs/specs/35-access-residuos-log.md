# 35 — IEEE Access: resíduos do log (P2) — [x] diagnosticado; sem correção possível no manuscrito

## Objetivo

Limpar o que sobrar no `main.log` depois dos specs 32–34.

## Passos

1. Overfull de 9 pt em `main.tex:51` (cabeçalho de título/autores).
2. Fonte `T1/pcr/n/n` indefinida (`\texttt` em negrito): trocar ou documentar o fallback.
3. Underfull vbox/hbox: reavaliar após 32–34; tratar só o que sobrar.
4. `xcolor` "Incompatible color definition" vem da classe: documentar como ignorado.

## Checklist

- [x] `grep -c Overfull main.log` = 51, **todos da classe** (ver abaixo); underfull justificados

## Resultado

- 49 overfull de 505 pt + 2 de 9,27 pt: vêm do cabeçalho/rodapé e do bloco de título de `ieeeaccess.cls`; o
  template puro (`tpl/access.log`) tem os mesmos (17 de 505 pt em 12 páginas; 9,2679 pt idêntico). Não corrigir.
- `T1/pcr/n/n`: o LaTeX usa `T1/pcr/m/n` (Courier). Sem efeito visual; ignorado.
- Underfull 129 (template: 42): 46 do cabeçalho/rodapé, 22 `vbox` de flutuantes em duas colunas, 29 `hbox`
  soltos em parágrafos. `\emergencystretch=2em` foi testado e não mudou nada; revertido.
- `xcolor` "Incompatible color definition": da classe; ignorado.
