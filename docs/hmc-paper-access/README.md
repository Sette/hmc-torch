# Versão IEEE Access (contingência se o IJCNN rejeitar em 15/03/2027)

Gerada em 2026-12-02 a partir do paper completo da KBS (`../hmc-paper/main.tex`) no template
oficial `ieeeaccess.cls` (ACCESS_latex_template_20260513, em `tpl/`).

## Build

    pdflatex main && bibtex main && pdflatex main && pdflatex main

(`latexmk` falhou nesta máquina com a fonte formata; o ciclo manual funciona.)

## Estado

- Compila, 24 páginas (IEEE Access recomenda < 20; sem limite rígido; APC US$ 2.160).
- `body.tex` = corpo da KBS (de `\section{Introduction}` até antes de CRediT), gerado por script;
  `abstract.tex` = abstract da KBS. Qualquer ajuste de conteúdo deve ser feito aqui, não na KBS.
- Os 2 diagramas TikZ viraram PDF (`figures/tikz1.pdf`, `figures/tikz2.pdf`): TikZ não carrega
  junto da classe `ieeeaccess`.
- `\textbf` foi redefinido no preâmbulo: a classe o define via `\bf` com argumento não
  delimitado, o que quebra `\textbf{$x$}` e `\textbf{\texttt{..}}`.
- 13 tabelas largas em `table*` ou `\resizebox`; figuras largas em `figure*`; equações quebradas (specs 32–35).
  Restam só os 51 overfull da própria classe (iguais no template `tpl/`).

## Falta

- Cortar 3–4 páginas (candidatos: Surj por dataset, autoencoders, análise por nível, calibração).
- Seções finais (CRediT, conflito de interesse, disponibilidade de dados, agradecimentos, declaração
  de IA) no formato do Access; citação formal ao sistema de IA.
- ORCID do orientador, `\history`/`\doi` (preenchidos pelo IEEE), carta de apresentação.
- Revisar sobreposição com a KBS: o mesmo manuscrito não pode ir a dois periódicos ao mesmo tempo.
- Não submeter enquanto o IJCNN estiver em avaliação (política de submissão simultânea).
