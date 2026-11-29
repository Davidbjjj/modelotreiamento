# Histórico de treinamento e evolução do modelo

Projeto: dado um texto (colado ou vindo de OCR), dizer se é uma **questão de concurso** e, se for, separar em **Cabeçalho**, **Enunciado** e **Alternativas** (formato definido em `contexto.md`).

## Arquivos

| Arquivo | Função |
|---|---|
| `contexto.md` | Especificação da tarefa e do formato de saída |
| `treinar.py` | Treina o classificador e contém o extrator (segmentação + estruturação) |
| `avaliar.py` | Mede a qualidade da separação em questões reais dos CSVs |
| `app.py` | Site local (`python app.py` → http://localhost:8000) |
| `modelo.joblib` | Classificador treinado |
| `questoesAdministrativoCespe.csv`, `QuestoesCespeFCC/*.csv` | Questões (exemplos positivos) |
| `jornal.csv` | Notícias (exemplos negativos) |

## Como o sistema funciona

Dois componentes independentes:

1. **Classificador (aprendido):** TF-IDF + regressão logística responde "é questão de concurso?" com uma probabilidade. É a única parte que usa o treino.
2. **Extrator (regras / regex):** localiza as alternativas a)–e), separa cabeçalho de enunciado e divide textos com várias questões. **Não é aprendido**: melhorias aqui são ajustes de código, não retreino.

---

## Versão 1 — primeiro modelo

**Pedido:** "treine um modelo" com base no `contexto.md`.

O `contexto.md` descreve um prompt para LLM, e não havia dataset de treino pronto. Os CSVs da pasta resolviam o problema:

- **Positivos:** 6.141 questões do Cespe (Administrativo), reconstruídas como `enunciado + alternativas`.
- **Negativos:** 20.000 notícias amostradas do `jornal.csv` (312 MB).
- **Modelo:** TF-IDF (1–2 gramas) + `LogisticRegression`.
- **Extrator:** regex simples para alternativas; cabeçalho = linhas iniciais que citam banca/ano.

Resultado: 100% de acerto no conjunto de teste e um site de duas colunas (entrada à esquerda, estrutura à direita).

**Ressalva já feita na época:** os 100% eram suspeitos. As notícias não têm "a) b) c)", então o modelo podia estar apenas detectando esse formato.

## Problema 1 — questão de gramática rejeitada

**O que você viu:** a questão "Indique a única oração em que o sujeito é indeterminado…" (alternativas curtas, separadas por linhas em branco, com "Questão 1" no topo) foi classificada como *não é questão*.

**Diagnóstico:** o modelo decidia pelo **vocabulário**. Todos os positivos eram jurídicos/administrativos, com alternativas longas; uma questão de português com frases curtas parecia "estranha".

**O que foi feito (v2):**
- Adicionadas as 12 pastas de `QuestoesCespeFCC/` (Administrativo, Civil, Constitucional, Penal, Processuais, **Português**…) → **41.591 questões**. O CSV de Português não tem linha de cabeçalho; o leitor passou a tratar isso.
- **Aumento de dados (formatação):** alternativas em maiúscula/minúscula, separadas por `\n`, linha em branco ou espaço, e prefixo "Questão N".
- **Negativos difíceis:** trechos curtos de notícia e notícias transformadas em falsas listas `a) … b) …` (para o modelo não aprender só "tem a) b) c)").
- Primeira tentativa não bastou: a probabilidade da sua questão subiu só para 0,36 e continuou rejeitada.
- **Features de estrutura:** a função `preparar()` acrescenta tokens ao texto — quantas alternativas a)–e) aparecem em sequência e se existe um enunciado antes da letra "a)". Assim o modelo enxerga a *forma* de uma questão, não só as palavras.
- **Mais aumento:** alternativas encurtadas (2–5 palavras) em 30% dos exemplos e enunciados curtos em 20%, para cobrir questões de gramática.

**Resultado:** a questão passou a ser reconhecida com **99,6%** de confiança e estruturada corretamente. Uma notícia de controle ficou com 4%.

## Problema 2 — PDF com OCR, várias questões, enunciado cortado

**O que você viu:** o texto do OCR continha 3 questões numeradas (`1. (FCC - 2022) …`). A resposta do sistema tinha:

- a questão 3 absorvendo as questões 1 e 2 (dezenas de alternativas, letras inválidas como "j", "o", "q");
- o **cabeçalho contendo parte do enunciado** ("Em relação ao processo de comunicação em redes de computadores,") e o enunciado só com "assinale a alternativa correta.";
- enunciados vazios;
- quebras de linha do OCR no meio de frases ("à\nmemória principal").

**Diagnóstico:** três falhas do extrator, nenhuma do classificador:

1. O texto era tratado como **uma única questão**.
2. Qualquer linha curta contendo nome de banca **ou um ano solto** ia para o cabeçalho. A mesma linha tinha cabeçalho *e* início do enunciado.
3. A última alternativa ia até o fim do texto, engolindo a questão seguinte.

**O que foi feito (v3):**

- `separar_questoes()`: divide o texto em blocos por `1.`, `2)`, `Questão 3`, exigindo numeração crescente. Blocos sem alternativas (ex.: texto de apoio) são anexados à questão seguinte, para não perder conteúdo.
- `achar_alternativas()`: só aceita a sequência **a → b → c → d → e em ordem**, parando no "e".
- **Cabeçalho = apenas o prefixo** (`1. (FCC - 2022)`, `Questão 1`). O resto da frase, inteiro, é enunciado.
- Linha só vira "metadado" se citar uma **banca** (FCC, FGV, Cespe…) ou rótulo explícito (`Cargo:`, `Órgão:`) e tiver até 10 palavras. Ano sozinho não conta mais.
- `limpar()`: une quebras de linha de OCR e preserva parágrafos.
- Classificação passa a ser feita **por questão**, não pelo texto inteiro.
- O treino ganhou prefixos variados nos exemplos (`1.`, `1)`, `(UEL - 2023)`, `QUESTÃO 5 -`…).
- Site atualizado para mostrar uma caixa por questão.

**Como foi validado:** criado o `avaliar.py`, que pega questões reais dos CSVs, numera, junta 3 por vez, roda o extrator e compara com o original. Esse teste **encontrou um bug que o exemplo do OCR não mostrava**: enunciados que começavam com um ano ("…em 2014…", "Lei … 2013") ainda eram cortados, o mesmo defeito do item 2. Corrigido com a regra de banca descrita acima.

| Métrica (3.000 questões reais) | Antes da correção do ano | Depois |
|---|---|---|
| Grupos de 3 questões separados corretamente | 991/1000 | 991/1000 |
| Enunciado idêntico ao original | 99,5% | 99,97% |
| Alternativas idênticas ao original | 99,9% | 99,9% |

Com o texto do seu OCR, o resultado ficou: 3 questões, cada uma com cabeçalho `N. (BANCA - ANO)`, enunciado completo e 5 alternativas limpas. Você confirmou que funcionou.

---

## Limitações conhecidas

- **Os "100%" do treino não medem desempenho real.** O teste do classificador usa o mesmo tipo de dado do treino (CSV de questões vs. notícias). Só o `avaliar.py` e os seus testes com texto real mostram o comportamento de verdade.
- **Negativos são só notícias.** Leis, resumos teóricos, artigos e textos de apoio podem ser classificados errado. Faltam exemplos desse tipo.
- **Questões sem alternativas a)–e)** (ex.: Certo/Errado do Cespe) provavelmente não são reconhecidas pelo classificador.
- **Questões sem numeração coladas em sequência:** o texto da seguinte vai parar na última alternativa da anterior.
- **9 de 1.000 grupos** de teste não foram segmentados corretamente e não foram analisados um a um.
- **Cabeçalho/enunciado são regras**, não aprendizado: um formato novo (outro padrão de numeração, outras bancas) pode exigir ajuste no código.

## Próximos passos sugeridos

1. Reunir negativos mais variados (leis, resumos, textos de apoio) e retreinar.
2. Incluir questões Certo/Errado.
3. Analisar os 9 grupos que falharam na segmentação.
4. Montar um conjunto de teste fixo com PDFs/OCR reais (não sintéticos) para acompanhar a evolução a cada mudança.
5. Se for usar um LLM no lugar das regras: gerar um dataset JSONL no formato do `contexto.md` para fine-tuning.

## Como reproduzir

```
python treinar.py          # treina e salva modelo.joblib
python avaliar.py          # mede a separação enunciado/alternativas
python app.py              # abre o site em http://localhost:8000
```
