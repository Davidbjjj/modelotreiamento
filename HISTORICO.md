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

## Problema 3 — lista de exercícios discursiva (sem alternativas)

**O que você viu:** numa lista de Mecânica dos Sólidos (14 questões "Determine…", com "(Resposta: 125,4 kN.)" no fim), só 4 questões saíram, e erradas.

**Diagnóstico:**

1. **Classificador:** só viu questões com a)–e) contra notícias. Para "7. … determine a tensão normal na barra" ele dava de 0,08 a 0,37, e a questão era descartada.
2. **Extrator:** os subitens do enunciado ("determine (a) a tensão em AB e (b) em BC") viravam alternativas A/B/C.
3. A resposta "(Resposta: …)" ficava no enunciado; "(Respostas: (a) 87,7 MPa (b) …)" era lida como uma segunda questão.
4. "12 O elemento…" (número sem ponto) não abria questão; a capa ("Curso:/Professor:/Aluno:") grudava na questão 1 e as referências na 14.

**O que foi feito (v4, sem retreino; o `modelo.joblib` é o mesmo):**

- Saída nova: `tipo` (`OBJETIVA` | `CERTO_ERRADO` | `DISCURSIVA`) e `resposta` (texto; `""` quando há "Resposta:" mas o valor está em imagem; `null` sem resposta).
- `eh_discursiva()`: sem alternativas (subitens "(a) (b)" não contam), sem palavras de objetiva (assinale, alternativa, julgue…) e com comando de exercício (imperativo no início de frase/depois de vírgula, infinitivo no início de frase, pergunta no fim) ou resposta escrita.
- `parece_discursiva()` no `analisar_todas`: bloco rejeitado pelo classificador (p ≥ 0,02) vira questão se for discursiva **e** tiver número de questão ou "Resposta:".
- `separar_resposta()`: tira a resposta e o "Fonte: (…)" (que vai para o fim do enunciado).
- Segmentação: "12 O" só como a próxima exata da sequência; capa não gruda; corte em "Referências bibliográficas".
- Correção: `ler_questoes()` procurava `questoesAdministrativoCespe.csv` na raiz, que não existe mais (está em `QuestoesCespeFCC/`). `treinar.py` e `avaliar.py` quebravam.

**Como foi validado:**

| Medida | Antes | Depois |
|---|---|---|
| Lista de Mecânica (14 questões) | 4 extraídas, todas erradas | 14 DISCURSIVA, 9 respostas em texto + 4 em imagem (no back) |
| `avaliar.py` (objetivas reais) | 989/1000 · 99,9% · 99,8% | igual |
| Objetivas com alternativas marcadas DISCURSIVA (`--discursivas`) | — | 0/5000 |
| Notícias com "N. " na frente aceitas como questão | 1/5000 | 7/5000 |

O último número é um teste de estresse (notícia não costuma vir numerada); os 7 casos são frases como "Clique aqui e resolva as 90 questões".

**No NotEasy (back):** `DISCURSIVA` é guardada como a Certo/Errado: opções fixas "Acertei/Errei" e gabarito 0. A resposta esperada fica em `explicacao`; a imagem logo abaixo de "Respostas:" fica como imagem da resposta. Na sessão o aluno escreve um rascunho, abre a resposta esperada e marca se acertou. Nota, desempenho e revisão funcionam sem caso especial.

---

## Limitações conhecidas

- **Discursivas são reconhecidas por regra, não pelo classificador.** Para o classificador aprender, faltam exemplos reais de questões discursivas (listas, provas abertas) no treino. Com algumas centenas, dá para incluí-las como positivos e retreinar.

- **Os "100%" do treino não medem desempenho real.** O teste do classificador usa o mesmo tipo de dado do treino (CSV de questões vs. notícias). Só o `avaliar.py` e os seus testes com texto real mostram o comportamento de verdade.
- **Negativos são só notícias.** Leis, resumos teóricos, artigos e textos de apoio podem ser classificados errado. Faltam exemplos desse tipo.
- **Questões Certo/Errado do Cespe** (sem a)–e)) provavelmente não são reconhecidas pelo classificador. As discursivas passaram a ser reconhecidas pela regra do Problema 3.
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
python avaliar.py --discursivas   # regra das discursivas: objetivas e notícias que ela pegaria por engano
python app.py              # abre o site em http://localhost:8000
```
