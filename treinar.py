"""Treina o classificador "é questão de concurso?" e fornece o extrator
Cabeçalho / Enunciado / Alternativas descrito em contexto.md.

Uso:
    python treinar.py                 # treina e salva modelo.joblib
    python treinar.py "texto..."      # classifica/estrutura um texto (uma ou várias questões)
"""
import glob
import json
import random
import re
import sys
from collections import Counter

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

from pathlib import Path

MODELO = str(Path(__file__).with_name("modelo.joblib"))
N_JORNAL = 20000
N_DIFICEIS = 9000
BANCAS = ["FCC", "CESPE", "CEBRASPE", "FGV", "VUNESP", "UEL", "CESGRANRIO", "IBFC", "FUNDATEC"]

ALT_RE = re.compile(r"(?:^|\s)\(?([a-eA-E])[\)\.]\s+")
# início de questão: "1.", "1)", "Questão 1", "QUESTÃO 1 -" no começo de linha
# (o "1.º SÉRIE" de capa é ordinal, não questão: o º/ª logo após o ponto descarta o candidato)
# Aceita também "Q1.", "Questão nº 1" e "(1)". Depois do separador não pode vir ordinal (º ª °) nem dígito: "8.112/1990" ou
# "2.500 reais" no começo de uma linha de OCR são número de lei/valor, não questão.
INICIO_RE = re.compile(
    r"(?mi)^[ \t]*(?:(?:quest[ãa]o|q)[ \t]*(?:n[ºo°]\.?[ \t]*)?|\()?(\d{1,3})"
    r"(?:\)[ \t]*(?![\d])|[ \t]*(?:[.\-–:](?![ºª°\d])|(?=\n)))[ \t]*")
# a) b) c)... sem consumir o espaço que vem depois (em "A) B)" o B) precisa do espaço que o A) usaria) e
# aceitando o marcador no fim do texto. O ALT_RE original continua nas features do modelo (não mexer: o
# modelo foi treinado com ele).
ALT_SEQ_RE = re.compile(r"(?:^|\s)\(?([a-eA-E])[\)\.](?=\s|$)")
# a) b) c)... só no início de linha (não consome a quebra de linha anterior, como o ALT_RE faz)
# Também "A - texto", "A – texto" e "a)texto" (sem espaço), formatos comuns de PDF/OCR.
ALT_LINHA_RE = re.compile(r"(?m)^[ \t]*\(?([a-eA-E])(?:[\)\.]\s+|\)(?=\S)|[ \t]+[-–—][ \t]+)")
# linhas de navegação/cabeçalho de página que vêm entre as questões em PDFs de cadernos
RUIDO_RE = re.compile(
    r"(?mi)^[ \t]*(?:voltar ao sum[áa]rio|subsecretaria de educa[çc][ãa]o.*|ger[êe]ncia de ensino m[ée]dio"
    r"|(?:escola|estudante|professor\(a\))[ \t]*:.*|descritor mobilizado[ \t]*:.*"
    r"|rascunho|[–-][ \t]*\d{1,3}[ \t]*[–-]|\d{1,2}[º°] ano do ensino m[ée]dio|matem[áa]tica)[ \t]*$\n?")
# onde o conteúdo de questões acaba: cartão-resposta / máscara de correção / instruções de preenchimento
CORTE_RE = re.compile(
    r"(?mi)^[ \t]*(?:-[ \t]*leia cada quest[ãa]o\b|cadernos? de atividades\b|cart[ãa]o[- ]resposta\b"
    r"|m[áa]scara de corre[çc][ãa]o\b|refer[êe]ncias(?:[ \t]+bibliogr[áa]ficas)?[ \t]*:?[ \t]*$"
    r"|bibliografia[ \t]*:?[ \t]*$)")
# rótulos de cabeçalho de lista/prova ("Curso:", "Professor:", "Aluno:", "Data:")
CAPA_RE = re.compile(
    r"(?im)^[ \t]*(?:curso|professor[a]?|disciplina|alun[oa]|nome(?:[ \t]+do[ \t]+candidato)?|data|turma|matr[íi]cula"
    r"|per[íi]odo|semestre|inscri[çc][ãa]o|n[º°o][ \t]*de[ \t]+inscri[çc][ãa]o|cargo|[óo]rg[ãa]o"
    r"|cadernos?[ \t]+de[ \t]+(?:provas?|quest[õo]es))[ \t]*:")
# prefixo de cabeçalho estendido: "Q1.", "Questão nº 1", "(1)" além de "1.", "Questão 1" e "(BANCA - ANO)"
PREFIXO_EXT_RE = re.compile(
    r"^\s*(?:(?:(?:quest[ãa]o|q)\s*(?:n[ºo°]\.?\s*)?)?\d{1,3}\s*(?:[.\)\-–:]\s*)?|\(\d{1,3}\)\s*)?(?:\([^)\n]{2,80}\)\s*)?", re.I)
# "N. (BANCA - ANO) enunciado..." com texto de verdade (>= 40 caracteres): questão cujas alternativas são imagem
PARECE_ENUNCIADO_RE = re.compile(
    r"(?s)^\s*\d{1,3}\s*[.\)]\s*(?:\([^)\n]{2,40}\)\s*\S.{39,}"      # "N. (BANCA - ANO) enunciado"
    r"|\S.{38,}(?:[?:]|\b(?:é|foi|são|será|vale|valem|seria|representa))\s*$)")  # termina em ? : ou "...é"
# nova sequência a) depois da última alternativa = já é outra questão (ou lixo), não continuação dela
REINICIO_ALT_RE = re.compile(r"(?:^|\s)\(?[aA][\)\.]\s+")
# prefixo de cabeçalho: numeração e/ou "(BANCA - ANO)"
PREFIXO_RE = re.compile(
    r"^\s*(?:(?:quest[ãa]o\s*)?\d{1,3}\s*(?:[.\)\-–:]\s*)?)?(?:\([^)\n]{2,80}\)\s*)?", re.I)
# linha de metadados só se citar banca ou rótulo explícito (um ano solto aparece em enunciados)
META_RE = re.compile(
    r"(\b(cespe|cebraspe|fgv|fcc|vunesp|cesgranrio|ibfc|fundatec)\b|^(ano|órgão|cargo|prova|concurso|banca)\s*:)", re.I)
# "12 O elemento ABC..." (número sem ponto/parêntese): só abre questão se for exatamente a próxima da sequência
INICIO_SEM_PONTO_RE = re.compile(r"(?m)^[ \t]*(\d{1,3})[ \t]+(?=[A-ZÁÉÍÓÚÂÊÔÃÕÇ][a-záéíóúâêôãõç]?)")
QUESTAO_RE = re.compile(r"(?im)^[ \t]*(?:quest[ãa]o)[ \t]+(\d{1,3})\b")

# ---- questões discursivas (listas de exercícios, provas abertas): sem alternativas, com comando de resolução
# Imperativo ("Determine", "Calcule"): no início de frase, depois de vírgula ou de "e" ("Sabendo que P = 500 N,
# determine..."). No meio da frase é subjuntivo de notícia ("que o país apresente", "caso alguém resolva")
IMPERATIVO_RE = re.compile(
    r"(?i)(?:^|[.;:?!][ \t]*|,[ \t]*|\n[ \t]*|(?<![\wÀ-ú])e[ \t]+)(?:determine|calcule|explique|justifique|demonstre|mostre|prove|resolva|desenvolva|descreva"
    r"|encontre|obtenha|esboce|desenhe|trace|compare|discorra|comente|defina|cite|liste|elabore|redija|escreva"
    r"|estime|verifique|deduza|construa|implemente|dimensione|projete|analise|discuta|apresente|enumere"
    r"|diferencie|caracterize|conceitue|interprete|represente|expresse|esquematize|avalie|compute|simule|plote"
    r"|determinem|calculem|expliquem|justifiquem|resolvam|descrevam|aborde|responda|disserte|exponha|argumente|fundamente)(?![\wÀ-ú])")
# comandos de prova aberta que não são verbo no imperativo: "Dissertação (máximo 30 linhas)", "Em que consiste ...?"
COMANDO_EXTRA_RE = re.compile(r"(?i)\bem que consiste\b|\bdissertação\b|\bpe[çc]a\s+pr[áa]tic")
# Infinitivo ("Determinar a tensão..."): comum em notícia ("vai analisar"), por isso só no início de frase
INFINITIVO_RE = re.compile(
    r"(?i)(?:^|[.;:?!]\s+|\n\s*)(?:determinar|calcular|explicar|justificar|demonstrar|mostrar|provar|resolver"
    r"|desenvolver|descrever|encontrar|obter|esboçar|desenhar|traçar|comparar|discorrer|comentar|definir|citar"
    r"|listar|elaborar|redigir|escrever|estimar|verificar|deduzir|construir|implementar|dimensionar|projetar"
    r"|analisar|discutir|apresentar|enumerar|diferenciar|caracterizar|conceituar|interpretar|representar"
    r"|expressar|esquematizar|avaliar|computar|simular|plotar)(?![\wÀ-ú])")
# palavras de questão objetiva / certo-errado: com elas a questão não é discursiva (as alternativas podem estar
# em imagem, e o back tenta lê-las de lá)
OBJETIVA_RE = re.compile(
    r"(?i)(?<![\wÀ-ú])(?:assinal\w*|alternativas?|marque|julgue|certo\s+ou\s+errado"
    r"|op[çc](?:ão|ões|ao|oes)\s+(?:correta|incorreta|errada|verdadeira|falsa)s?"
    r"|itens?\s+(?:a\s+seguir|abaixo|corretos?|incorretos?))(?![\wÀ-ú])")
# "(Resposta: 125,4 kN.)", "(Respostas: (a) 87,7 MPa ...)", "Resposta:" com o valor na linha seguinte (ou em imagem)
RESPOSTA_RE = re.compile(r"(?i)(\(\s*)?(?<![\wÀ-ú])(?:respostas?|resp\.)[ \t]*[:\-–][ \t]*")
# "Fonte: (BEER et al., 2011)": crédito da figura, não é enunciado nem resposta
FONTE_RE = re.compile(r"(?im)^[ \t]*fonte[ \t]*:[^\n]*$\n?")


# ---------------------------------------------------------------- dados / treino
def ler_questoes():
    import pandas as pd  # só no treino: fora do bundle do deploy
    """Lê todos os CSVs de questões (alguns não têm linha de cabeçalho)."""
    base = Path(__file__).parent
    arquivos = sorted(glob.glob(str(base / "QuestoesCespeFCC" / "*.csv")))
    # o CSV avulso de Administrativo/Cespe é o mesmo que já está na pasta: só entra se não estiver lá
    avulso = base / "questoesAdministrativoCespe.csv"
    if avulso.exists() and not any(Path(f).name == avulso.name for f in arquivos):
        arquivos.insert(0, str(avulso))
    pares = []
    for f in arquivos:
        d = pd.read_csv(f, header=None, names=["p", "a", "r", "ano"], dtype=str)
        d = d[d["p"] != "Perguntas"].dropna(subset=["p", "a"])
        pares += list(zip(d["p"], d["a"]))
    return pares


def preparar(textos):
    """Acrescenta tokens de estrutura: quantas alternativas a)-e) em sequência e se há enunciado antes."""
    saida = []
    for t in textos:
        marcas = [m for m in ALT_RE.finditer(t)]
        seq, esperado, primeira = 0, "a", None
        for m in marcas:
            if m.group(1).lower() == esperado:
                if primeira is None:
                    primeira = m.start()
                seq += 1
                esperado = chr(ord(esperado) + 1)
        extra = [f"zzalt{seq}"]
        if seq >= 3:
            stem = PREFIXO_RE.sub("", t[:primeira], count=1).strip()
            extra.append("zzcomenunciado" if len(stem) > 15 else "zzsemenunciado")
            if stem.endswith(("?", ":", ".", ",")) or stem.endswith(("à", "da", "de", "o", "a")):
                extra.append("zzfimenunc")
        saida.append(t + " " + " ".join(extra * 3))
    return saida


def prefixo_aleatorio(rng):
    n = rng.randint(1, 80)
    banca = f"({rng.choice(BANCAS)} - {rng.randint(2010, 2024)})"
    return rng.choice(["", "", f"{n}. ", f"{n}) ", f"{n}. {banca} ", f"{banca} ",
                       f"Questão {n}\n", f"Questão {n}\n\n", f"QUESTÃO {n} - "])


def formatar(pergunta, alternativas, rng):
    """Varia a formatação como aparece quando alguém cola uma questão."""
    alts = [a.strip() for a in str(alternativas).split(" | ")]
    if rng.random() < 0.3:  # alternativas curtas, como em questões de gramática
        alts = [" ".join(a.split()[:rng.randint(2, 5)]) for a in alts]
    if rng.random() < 0.2:  # enunciado curto
        pergunta = " ".join(str(pergunta).split()[:rng.randint(6, 20)])
    if rng.random() < 0.5:
        alts = [re.sub(r"^([a-e])\)", lambda m: m.group(1).upper() + ")", a) for a in alts]
    r = rng.random()
    if r < 0.05:    # "A - texto", "A – texto": marcador com travessão (PDF/OCR)
        tr = rng.choice([" - ", " – "])
        alts = [re.sub(r"^([a-eA-E])\)\s*", lambda m: m.group(1).upper() + tr, a) for a in alts]
    elif r < 0.09:  # "a)texto": sem espaço depois do marcador
        alts = [re.sub(r"^([a-eA-E]\))\s*", r"\1", a) for a in alts]
    sep = rng.choice(["\n", "\n\n", "\n \n", " "])
    return prefixo_aleatorio(rng) + str(pergunta).strip() + rng.choice(["\n", "\n\n"]) + sep.join(alts)


def falsa_lista(texto, rng):
    """Negativo difícil: notícia com itens a) b) c) que não é questão."""
    frases = [f for f in re.split(r"(?<=[.!?])\s+", texto) if len(f) > 15][:5]
    sep = rng.choice(["\n", "\n\n", " "])
    return sep.join(f"{chr(97 + i)}) {f}" for i, f in enumerate(frases))


def carregar_dados():
    import pandas as pd
    rng = random.Random(0)
    pares = ler_questoes()
    pos = [formatar(p, a, rng) for p, a in pares]
    j = pd.read_csv(Path(__file__).with_name("jornal.csv"), usecols=["title", "text"], nrows=200000).dropna()
    j = j.sample(min(N_JORNAL, len(j)), random_state=0)
    textos = (j["title"] + "\n" + j["text"]).str.slice(0, 3000).tolist()
    neg = textos[:]
    neg += [t[: rng.randint(150, 700)] for t in textos[: N_JORNAL // 4]]        # trechos curtos
    neg += [falsa_lista(t, rng) for t in textos[N_JORNAL // 4 : N_JORNAL // 2]]  # listas sem ser questão
    # negativos difíceis: leis, resumos, receitas, quiz, instruções de prova, súmulas, capas, editais (negativos.py);
    # o vocabulário vem das alternativas das próprias questões, para não ensinar "vocabulário jurídico = questão"
    import negativos
    alts = [a for _, al in pares[::3] for a in str(al).split(" | ")]
    neg += negativos.gerar(N_DIFICEIS, seed=1, pool=alts)
    import positivos
    pos += positivos.gerar(2500, seed=2)
    print(f"{len(pos)} questões, {len(neg)} negativos")
    return pos + neg, [1] * len(pos) + [0] * len(neg)


def treinar():
    X, y = carregar_dados()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
    modelo = make_pipeline(
        FunctionTransformer(preparar),
        TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=200000, sublinear_tf=True),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )
    modelo.fit(Xtr, ytr)
    print(classification_report(yte, modelo.predict(Xte), target_names=["não é questão", "questão"]))
    joblib.dump(modelo, MODELO)
    print(f"Modelo salvo em {MODELO}")


# ---------------------------------------------------------------- extração
def limpar(s):
    """Une quebras de linha de OCR no meio de frases; preserva parágrafos (linha em branco)."""
    s = re.sub(r"[ \t]+", " ", s.strip())
    paragrafos = [re.sub(r"\s*\n\s*", " ", p).strip() for p in re.split(r"\n\s*\n", s)]
    return "\n\n".join(p for p in paragrafos if p)


def achar_alternativas(t):
    """Encontra a sequência a), b), c)... em ordem. Retorna (inicio_da_primeira, [(letra, ini_texto, fim)]).
    Prefere marcadores no início de linha: um "em B." no meio da frase não pode virar a alternativa b)."""
    todas = list(ALT_SEQ_RE.finditer(t))
    em_linha = list(ALT_LINHA_RE.finditer(t))
    ini, alts = _sequencia_alternativas(t, em_linha)
    if len(alts) >= 3:
        return ini, alts
    return _sequencia_alternativas(t, todas)


def _sequencia_alternativas(t, marcas):
    for i, m in enumerate(marcas):
        if m.group(1).lower() != "a":
            continue
        seq, esperado = [m], "b"
        for n in marcas[i + 1:]:
            if n.group(1).lower() == esperado:
                seq.append(n)
                esperado = chr(ord(esperado) + 1)
                if esperado > "e":
                    break
        if len(seq) >= 2:
            fins = [s.start() for s in seq[1:]] + [fim_da_ultima(t, seq)]
            return seq[0].start(), [(s.group(1).upper(), s.end(), f) for s, f in zip(seq, fins)]
    return None, []


def alternativas_com_texto(t):
    """True se há ao menos duas alternativas com conteúdo: "A) B) C)" vazios (conteúdo em figura) não contam."""
    _, alts = achar_alternativas(t)
    return sum(1 for _, a, b in alts if limpar(t[a:b]).strip()) >= 2


def so_o_enunciado(t):
    """O bloco sem a lista de alternativas (que, quando o conteúdo é figura, vem como "A) B) C)" vazios)."""
    ini, alts = achar_alternativas(t)
    return t[:ini] if alts else t


def fim_da_ultima(t, seq):
    """A última alternativa não pode engolir o resto do documento (cartão-resposta, outras questões)."""
    ult = seq[-1]
    regiao = t[ult.end():]
    uma_linha = len(seq) >= 3 and all(
        "\n" not in t[a.end():b.start()].strip() for a, b in zip(seq, seq[1:]))
    cortes = [len(regiao)]
    for padrao in (r"\n" if uma_linha else r"\n\s*\n", REINICIO_ALT_RE.pattern):
        achou = re.search(padrao, regiao)
        if achou:
            cortes.append(achou.start())
    return ult.end() + min(cortes)


# ---------------------------------------------------------------- pré-processamento do texto (PDF/OCR)
PAGINA_RE = re.compile(r"(?i)^[ \t]*(?:p[áa]g(?:ina|\.)?[ \t]*\d{1,4}(?:[ \t]*(?:de|/)[ \t]*\d{1,4})?|[-–][ \t]*\d{1,4}[ \t]*[-–])[ \t]*$")
NUMERO_SOZINHO_RE = re.compile(r"^[ \t]*\d{1,3}[ \t]*$")
NUMERACAO_SOZINHA_RE = re.compile(r"(?i)^[ \t]*(?:quest[ãa]o[ \t]*\d{1,3}[ \t]*[.\)\-–:]?|\d{1,3}[.\)]|\(\d{1,3}\))[ \t]*$")
MARCADOR_LINHA_RE = re.compile(r"(?i)^[ \t]*(?:\(?[a-e][\)\.]|\(?\d{1,3}[\)\.]|quest[ãa]o\b|q\d)")
SUMARIO_RE = re.compile(r"(?m)^[^\n]*(?:\.{4,}|…{2,}|(?:\. ){4,})[ \t]*\d{1,4}[ \t]*$\n?")
SUMARIO_TITULO_RE = re.compile(r"(?im)^[ \t]*(?:sum[áa]rio|[íi]ndice)[ \t]*$\n?")
RODAPE_PALAVRAS_RE = re.compile(r"(?i)\b(?:concurso|caderno|tribunal|p[áa]gina|prova|edital|c[óo]digo|ministério|secretaria|cebraspe|cespe|fcc|fgv|vunesp)\b")
CERTO_ERRADO_LINHA_RE = re.compile(r"(?i)^[ \t]*(?:\(\s*\)\s*)?(?:certo|errado|c|e)[ \t]*$")


def juntar_hifenizacao(t, vocab=None):
    """"adminis-\ntração" -> "administração" (hífen de quebra de linha do PDF/OCR). Palavra composta quebrada no hífen
    ("Advogado-\nGeral") perde só a quebra. Com `vocab` (vocabulário do modelo), a junção sem hífen só vale se a palavra
    existir ou se as duas metades não forem palavras; "ex-\nprefeito" mantém o hífen. Não mexe em "a)"/"1." depois."""
    def juntar(m):
        a, b = m.group(1), m.group(2)
        if b[:1].isupper():
            return f"{a}-{b}"
        if vocab is not None:
            ja, jb = re.sub(r"[^\wÀ-ÿ]", "", a).lower(), re.sub(r"[^\wÀ-ÿ]", "", b).lower()
            if (ja + jb) not in vocab and ja in vocab and jb in vocab:
                return f"{a}-{b}"
        return a + b
    return re.sub(r"([A-Za-zÀ-ÿ]+)-[ \t]*\n[ \t]*([A-Za-zÀ-ÿ]+)(?![\)\.](?:\s|$))", juntar, t)


def remover_sumario(t):
    """Linhas de sumário com pontilhado ("1. Língua Portuguesa ...... 3") e o título "SUMÁRIO"/"ÍNDICE"."""
    if not SUMARIO_RE.search(t):
        return t
    t = SUMARIO_RE.sub("", t)
    return SUMARIO_TITULO_RE.sub("", t)


def remover_ruido_repetido(t):
    """Cabeçalho/rodapé de página que se repete (normalizando dígitos), "Página 3 de 12" e número de página solto
    ao lado deles ou no meio de uma frase. Não toca em marcadores de alternativa/questão nem em Certo/Errado."""
    linhas = t.split("\n")

    def chave(l):
        return re.sub(r"\d+", "#", re.sub(r"\s+", " ", l.strip().lower()))

    cont = Counter(chave(l) for l in linhas if l.strip())
    apagar = set()
    for i, l in enumerate(linhas):
        s = l.strip()
        if not s:
            continue
        if PAGINA_RE.match(l):
            apagar.add(i)
            continue
        if len(s) < 10 or len(s) > 100 or len(s.split()) < 2 or MARCADOR_LINHA_RE.match(s) or CERTO_ERRADO_LINHA_RE.match(s):
            continue
        # rodapé/cabeçalho começa em maiúscula ou dígito e não é meia-frase (linha que acaba em hífen/vírgula, ou em
        # ponto sem palavra típica de rodapé: pedaço de alternativa que se repete)
        if not (s[0].isupper() or s[0].isdigit()) or s.endswith(("-", ",", ";", ":")):
            continue
        if s.endswith(".") and not RODAPE_PALAVRAS_RE.search(s):
            continue
        if i > 0 and any(NUMERACAO_SOZINHA_RE.match(x) for x in linhas[max(0, i - 2):i] if x.strip()):
            continue            # "1.\nCESPE 2018 - TCE/PB": metadado da questão, não rodapé de página
        if cont[chave(l)] >= 3:
            apagar.add(i)
    if not apagar:
        return t

    def vizinho_nao_vazio(i, passo):
        j = i + passo
        while 0 <= j < len(linhas) and not linhas[j].strip():
            j += passo
        return j if 0 <= j < len(linhas) else None

    # número de página solto colado ao rodapé removido ("12\\nCONCURSO PÚBLICO - ANALISTA")
    for i in list(apagar):
        for passo in (-1, 1):
            j = vizinho_nao_vazio(i, passo)
            while j is not None and (j in apagar):
                j = vizinho_nao_vazio(j, passo)
            if j is not None and NUMERO_SOZINHO_RE.match(linhas[j]):
                apagar.add(j)
    saida = [l for i, l in enumerate(linhas) if i not in apagar]
    return "\n".join(saida)


def remover_numero_no_meio_da_frase(t):
    """Número de página sozinho numa linha, no meio de uma frase ("...obrigação\\n\\n12\\n\\ncuja despesa"): a linha anterior
    não termina a frase e a seguinte continua em minúscula."""
    linhas = t.split("\n")
    saida = []
    for i, l in enumerate(linhas):
        if NUMERO_SOZINHO_RE.match(l):
            ant = next((x for x in reversed(saida) if x.strip()), "")
            prox = next((x for x in linhas[i + 1:] if x.strip()), "")
            if ant and prox and not re.search(r"[.?!:;)\"”»]\s*$", ant) and prox.lstrip()[:1].islower():
                continue
        saida.append(l)
    return "\n".join(saida)


def linearizar_colunas(t):
    """PDF de duas colunas extraído em modo "layout" (colunas lado a lado na mesma linha): acha a calha vertical
    (colunas de caracteres vazias em quase todas as linhas) e lê a coluna esquerda inteira antes da direita.
    Linhas que cruzam a calha (títulos) fecham a seção. Textos de uma coluna só passam intactos."""
    t = t.expandtabs(8)
    linhas = [l.rstrip() for l in t.split("\n")]
    nao_vazias = [l for l in linhas if l.strip()]
    if len(nao_vazias) < 6:
        return t
    largura = max(len(l) for l in nao_vazias)
    if largura < 50:
        return t
    n = len(nao_vazias)
    ocup = [0] * (largura + 1)
    for l in nao_vazias:
        for c, ch in enumerate(l):
            if ch != " ":
                ocup[c] += 1
    tol = max(1, int(0.06 * n))
    lo, hi = int(largura * 0.22), int(largura * 0.78)
    melhor = None
    c = lo
    while c < hi:
        if ocup[c] <= tol:
            ini = c
            while c < hi and ocup[c] <= tol:
                c += 1
            if c - ini >= 2 and (melhor is None or c - ini > melhor[1] - melhor[0]):
                melhor = (ini, c)
        else:
            c += 1
    if not melhor:
        return t
    g0, g1 = melhor
    esq = [l for l in nao_vazias if l[:g0].strip()]
    dir_ = [l for l in nao_vazias if len(l) > g1 and l[g1:].strip()]
    ambas = [l for l in nao_vazias if l[:g0].strip() and len(l) > g1 and l[g1:].strip()]
    if len(esq) < 0.3 * n or len(dir_) < 0.3 * n or len(ambas) < max(3, 0.2 * n):
        return t
    saida, col_e, col_d = [], [], []

    def fechar():
        while col_e and not col_e[-1].strip():
            col_e.pop()
        while col_d and not col_d[-1].strip():
            col_d.pop()
        if col_e:
            saida.extend(col_e)
        if col_d:
            primeira = next((x for x in col_d if x.strip()), "")
            if col_e and (INICIO_RE.match(primeira) or QUESTAO_RE.match(primeira)):
                saida.append("")
            saida.extend(col_d)
        if col_e or col_d:
            saida.append("")
        col_e.clear()
        col_d.clear()

    for l in linhas:
        if not l.strip():
            col_e.append("")
            col_d.append("")
            continue
        if l[g0:g1].strip():          # cruza a calha: título/linha larga, fecha a seção
            fechar()
            saida.append(l)
            continue
        col_e.append(l[:g0].rstrip())
        col_d.append(l[g1:].strip() if len(l) > g1 else "")
    fechar()
    return "\n".join(saida)


def preprocessar(texto, vocab=None):
    """Limpezas comuns do texto que vem de PDF/OCR, antes de segmentar."""
    t = str(texto).replace("\r\n", "\n").replace("\r", "\n")
    paginas = t.split("\f")
    t = "\n\n".join(linearizar_colunas(p) for p in paginas)
    t = remover_sumario(t)
    t = remover_ruido_repetido(t)
    t = remover_numero_no_meio_da_frase(t)
    t = juntar_hifenizacao(t, vocab)
    return t


GABARITO_RE = re.compile(r"^\s*(gabarito|respostas?)\b", re.I)


GABARITO_TITULO_RE = re.compile(
    r"(?im)^[ \t]*(gabarito|respostas?(?:[ \t]+comentadas?)?|chave(?:[ \t]+de[ \t]+respostas?)?)"
    r"(?:[ \t]*:[ \t]*)?(?:[ \t]*$)",
)


def separar_gabarito(texto):
    """Separa o bloco de gabarito das questões e retorna (texto_sem_gabarito, respostas)."""
    titulo = None
    for m in GABARITO_TITULO_RE.finditer(texto):
        # "Resposta(s):" sozinho na linha, no fim de uma questão discursiva, não abre gabarito: só vale se vier
        # seguido de pares número-letra (ou de nada, no fim do texto); "Gabarito"/"Chave" valem sempre
        if not re.match(r"(?i)respostas?(?:\s+comentadas?)?$", m.group(1).strip()):
            titulo = m
            break
        seguinte = texto[m.end():].lstrip()
        if not seguinte or re.match(r"(?i)\(?(?:quest[aã]o[ \t]*)?\d{1,3}[ \t]*[)\].:=\-–]?[ \t]*(?:alternativa[ \t]+)?"
                                    r"(?:[A-E]|certo|errado|correta|incorreta)\b", seguinte):
            titulo = m
            break
    if titulo:
        fim_titulo = titulo.end()
        resto = texto[fim_titulo:].strip()
        texto_questoes = texto[: titulo.start()].strip()
    else:
        # sem título em linha própria: "Gabarito: 1-E 2-C" -- a palavra só vale se vier seguida de pares número-letra
        # ("Conforme o gabarito oficial divulgado, ..." no meio do enunciado não é gabarito)
        titulo = None
        for m in re.finditer(
                r"(?i)\b(?:gabaritos?|respostas?[ \t]+comentadas?|chave[ \t]+de[ \t]+respostas?)\b"
                r"(?:[ \t]+(?:oficial|comentado|preliminar|definitivo|final))?[ \t]*[:\-–]?\s*", texto):
            if re.match(r"(?i)\(?(?:quest[aã]o[ \t]*)?\d{1,3}[ \t]*[)\].:=\-–]?[ \t]*(?:alternativa[ \t]+)?"
                        r"(?:[A-E]|certo|errado|correta|incorreta)\b", texto[m.end():]):
                titulo = m
                break
        if not titulo:
            return texto, {}
        texto_questoes = texto[: titulo.start()].strip()
        resto = texto[titulo.end():].strip()

    respostas = {}
    resto = tabela_horizontal_para_pares(resto.replace("|", " "))
    pares = re.finditer(
        r"(?<![\wÀ-ú])"
        r"(?:quest[aã]o[ \t]*)?"
        r"(\d{1,3})"
        r"[ \t]*(?:[)\].:=\-–]|-)?[ \t]*"
        r"(?:alternativa[ \t]+)?"
        r"(A|B|C|D|E|CERTO|ERRADO|CORRETA|INCORRETA)\b",
        resto,
        re.I,
    )
    for m in pares:
        numero = int(m.group(1))
        resposta = m.group(2).upper()
        respostas[numero] = resposta
    return texto_questoes, respostas


def tabela_horizontal_para_pares(resto):
    """Gabarito em duas linhas ("1 2 3 4 5" / "A B C D E"): pareia pela posição e devolve "1-A 2-B ...". Outras linhas
    ficam como estão."""
    linhas = resto.split("\n")
    saida, i = [], 0
    while i < len(linhas):
        nums = linhas[i].split()
        if i + 1 < len(linhas) and len(nums) >= 2 and all(re.fullmatch(r"\d{1,3}", x) for x in nums):
            letras = linhas[i + 1].split()
            if len(letras) == len(nums) and all(re.fullmatch(r"(?i)[A-E]|certo|errado|c|e", x) for x in letras):
                saida.append(" ".join(f"{n}-{l}" for n, l in zip(nums, letras)))
                i += 2
                continue
        saida.append(linhas[i])
        i += 1
    return "\n".join(saida)


def separar_por_alternativas(t):
    """Divide questões sem numeração: cada sequência a)-e) fecha uma questão e o que vem
    depois dela já é o enunciado da próxima. Retorna None se houver menos de 2 questões."""
    marcas = list(ALT_RE.finditer(t))
    grupos, i = [], 0
    while i < len(marcas):
        if marcas[i].group(1).lower() != "a":
            i += 1
            continue
        seq, esperado, j = [marcas[i]], "b", i + 1
        while j < len(marcas) and marcas[j].group(1).lower() != "a" and esperado <= "e":
            if marcas[j].group(1).lower() == esperado:
                seq.append(marcas[j])
                esperado = chr(ord(esperado) + 1)
            j += 1
        if len(seq) >= 2:
            grupos.append(seq)
            i = marcas.index(seq[-1]) + 1
        else:
            i += 1
    # "(Respostas: (a) 87,7 MPa. (b) 19,51 MPa.)": itens da resposta de uma discursiva, não uma nova questão
    grupos = [g for g in grupos if not re.search(r"(?i)(?:respostas?|resp\.)[ \t]*[:\-–][ \t]*\(?$", t[:g[0].start()])]
    if len(grupos) < 2:
        return None

    blocos, inicio = [], 0
    for k, seq in enumerate(grupos):
        ult = seq[-1]
        limite = grupos[k + 1][0].start() if k + 1 < len(grupos) else len(t)
        regiao = t[ult.end():limite]
        # alternativas anteriores de uma linha só => a última também ocupa uma linha só
        uma_linha = len(seq) >= 3 and all(
            "\n" not in t[a.end():b.start()].strip() for a, b in zip(seq, seq[1:]))
        corte = re.search(r"\n" if uma_linha else r"\n\s*\n", regiao)
        fim = ult.end() + (corte.start() if corte else len(regiao))
        blocos.append(t[inicio:fim].strip())
        inicio = fim
    resto = t[inicio:].strip()
    if resto and not GABARITO_RE.match(resto):
        blocos[-1] += "\n" + resto
    return blocos


# "Texto para as questões 12 e 13." / "Texto para a questão 5" / "Textos para as questões 3 a 5"
APOIO_RE = re.compile(
    r"(?im)^[ 	]*textos?[ 	]+(?:para|das?|dos?|referente[s]?[ 	]+(?:a|às?))[ 	]+(?:a|as|o|os|às?)?[ 	]*quest[ãõa]\w*"
    r"[ 	]+(\d{1,3}(?:[ 	]*(?:,|e|a|ao|à)[ 	]*\d{1,3})*)[ 	]*[.:]?[ 	]*$")


def anexar_textos_de_apoio(blocos):
    """Um texto de apoio comum a várias questões fica solto no fim da questão anterior (antes do "12."), onde
    seria descartado. Aqui ele sai de lá e entra no enunciado de cada questão citada ("para as questões 12 e 13")."""
    def numero(b):
        m = INICIO_RE.match(b)
        return int(m.group(1)) if m else None

    for i, b in enumerate(blocos):
        m = APOIO_RE.search(b)
        if not m:
            continue
        citadas = [int(n) for n in re.findall(r"\d{1,3}", m.group(1))]
        if re.search(r"(?i)\d[ 	]*(?:a|ao|à)[ 	]*\d", m.group(1)) and len(citadas) == 2:
            citadas = list(range(citadas[0], citadas[1] + 1))                       # "3 a 5" = 3, 4, 5
        apoio = b[m.end():].strip()
        # o apoio vai até a próxima questão; aqui o bloco já termina nela (é o fim de b)
        destinos = [j for j in range(i + 1, len(blocos)) if numero(blocos[j]) in citadas]
        if not apoio or not destinos:
            continue
        blocos[i] = b[: m.start()].rstrip()
        for j in destinos:
            cab = INICIO_RE.match(blocos[j])
            blocos[j] = blocos[j][: cab.end()] + apoio + "\n" + blocos[j][cab.end():]
    return blocos


JULGUE_INSTRUCAO_RE = re.compile(r"(?is)^\s*(?:julgue|considere|analise|leia|com base|a respeito|acerca)\b")


def _intro_de_itens(trecho):
    """O trecho (desde o início da questão anterior) termina numa introdução de itens ("Considere as afirmações:") e ainda
    não tem alternativas: o "1." que vem depois é um item do enunciado, não uma nova questão."""
    if achar_alternativas(trecho)[1]:
        return False
    fim = trecho.rstrip()
    # "Resposta(s):" no fim de uma discursiva (sem texto depois) não introduz itens
    fim = re.sub(r"(?i)\n[ \t]*respostas?[ \t]*:[ \t]*(?:\n[ \t]*\d{0,3}[ \t]*)*$", "", fim).rstrip()
    ultima = fim.split("\n")[-1] if fim else ""
    if OBJETIVA_RE.search(fim[-250:]):
        return False                      # "assinale...:" / "julgue os itens:" -> o que vem depois é outra questão
    return bool(re.search(r":\s*$", fim) or re.search(
        r"(?i)(?:afirmativas?|afirma[çc][õo]es|assertivas?|proposi[çc][õo]es|asser[çc][õo]es|itens|seguintes|considere)[^.?!]{0,80}$", ultima)
        and not re.search(r"[.?!]\s*$", fim))


def _escolher_inicios(t):
    """Posições (matches) que abrem questão numerada, em ordem."""
    cands = [m for m in INICIO_RE.finditer(t)
             if t[m.end():].split("\n", 1)[0].strip() or re.match(r"(?i)\s*(?:quest|q\d)", m.group(0))]
    cands = [(m, False) for m in cands]
    ja = {m.start() for m, _ in cands}
    cands += [(m, True) for m in INICIO_SEM_PONTO_RE.finditer(t) if m.start() not in ja]
    ja = {m.start() for m, _ in cands}
    cands += [(m, False) for m in QUESTAO_RE.finditer(t) if m.start() not in ja]
    cands.sort(key=lambda c: c[0].start())
    escolhidos, ultimo, vistos, item_n = [], 0, set(), None
    for idx, (m, sem_ponto) in enumerate(cands):
        n = int(m.group(1))
        ini_prev = escolhidos[-1].start() if escolhidos else 0
        trecho = t[ini_prev:m.start()]
        if escolhidos:
            # itens "1. 2. 3." dentro do enunciado ("Considere as afirmações:")
            if item_n is not None and n == item_n + 1 and not achar_alternativas(trecho)[1]:
                item_n = n
                continue
            if _intro_de_itens(trecho):
                item_n = n
                continue
        item_n = None
        if sem_ponto:  # "12 O elemento": sem pontuação, só vale como a próxima exata da sequência
            if escolhidos and n == ultimo + 1:
                escolhidos.append(m)
                vistos.add(n)
                ultimo = n
            continue
        reinicio = n == 1 and ultimo > 1
        fora_de_ordem = ultimo - 3 <= n < ultimo and n not in vistos
        proximo = n == ultimo + 1
        salto = False
        if escolhidos and n > ultimo + 1:
            fim_bloco = cands[idx + 1][0].start() if idx + 1 < len(cands) else len(t)
            salto = len(achar_alternativas(t[m.end():fim_bloco])[1]) >= 3     # questões puladas/ausentes
        if reinicio:
            vistos = set()
        if not escolhidos or proximo or reinicio or fora_de_ordem or salto:
            escolhidos.append(m)
            vistos.add(n)
            if not fora_de_ordem:
                ultimo = n
    return escolhidos


def _separar(texto):
    """Divide em blocos de questão e devolve (blocos, instrucao_do_grupo)."""
    t = texto.strip()
    escolhidos = _escolher_inicios(t)
    if len(escolhidos) == 1:
        # uma questão numerada só: "A) e B)" soltos no enunciado não podem partir a questão em duas
        return [t], ""
    if len(escolhidos) < 2:
        return (separar_por_alternativas(t) or [t]), ""
    cortes = [m.start() for m in escolhidos] + [len(t)]
    blocos = [t[a:b].strip() for a, b in zip(cortes, cortes[1:])]
    antes = t[: cortes[0]].strip()
    instrucao = ""
    if antes:
        # texto antes da 1ª questão: alternativas -> bloco próprio; capa/sumário -> descarta; "Texto para as questões
        # 1 e 2" -> bloco próprio (o apoio é distribuído às questões citadas); "Julgue os itens a seguir" -> instrução
        # do grupo (vai no cabeçalho); banca/ano -> fica junto da questão; o resto (título de seção, "TEXTO I") sai
        if achar_alternativas(antes)[1] or APOIO_RE.search(antes):
            blocos.insert(0, antes)
        elif len(CAPA_RE.findall(antes)) >= 2:
            pass
        elif len(antes) <= 400 and JULGUE_INSTRUCAO_RE.match(antes):
            instrucao = limpar(antes)
        elif len(antes) <= 400 and META_RE.search(antes):
            blocos[0] = antes + "\n" + blocos[0]
    blocos = anexar_textos_de_apoio(blocos)
    # bloco sem alternativas (ex.: texto de apoio) é anexado à questão seguinte
    saida, pendente = [], ""
    for b in blocos:
        # Questão numerada sem alternativas no texto (alternativas em imagem) continua sendo uma questão:
        # só texto sem número (apoio) é anexado à seguinte
        if (achar_alternativas(b)[1] or INICIO_RE.match(b) or INICIO_SEM_PONTO_RE.match(b)
                or QUESTAO_RE.match(b)):
            saida.append((pendente + "\n" + b).strip() if pendente else b)
            pendente = ""
        else:
            pendente = (pendente + "\n" + b).strip()
    if pendente and saida:
        saida[-1] += "\n" + pendente
    if len(saida) >= 2:
        return saida, instrucao
    # numeração só no gabarito ("1)A 2)E ...") ou em itens soltos: segmenta pelas alternativas
    return (separar_por_alternativas(t) or saida or [t]), instrucao


def separar_questoes(texto):
    """Divide um texto com várias questões numeradas (1., 2) ..., Questão 3) em blocos."""
    return _separar(texto)[0]


def separar_resposta(t):
    """Tira do fim da questão a resposta esperada e as linhas "Fonte: (...)".
    Retorna (texto_sem_elas, resposta, fontes). resposta é None sem marcador "Resposta:" e "" quando o marcador
    existe mas o valor não veio no texto (está numa imagem logo abaixo)."""
    fontes = [f.strip() for f in FONTE_RE.findall(t)]
    t = FONTE_RE.sub("", t).strip()
    marcas = list(RESPOSTA_RE.finditer(t))
    if not marcas:
        return t, None, fontes
    m = marcas[-1]
    antes = t[: m.start()].rstrip()
    if len(PREFIXO_EXT_RE.sub("", antes, count=1).strip()) < 15:   # "Resposta:" no começo não fecha enunciado
        return t, None, fontes
    resposta = t[m.end():].strip()
    resposta = re.sub(r"\n[ \t]*\n?[ \t]*\d{1,3}[ \t]*$", "", resposta).strip()   # número de página colado no fim
    if re.fullmatch(r"\d{1,3}", resposta):                  # número de página solto depois de "Respostas:" vazio (valor numa imagem)
        resposta = ""
    if m.group(1):                                          # "(Resposta: 125,4 kN.)" -> sem o ")" que fecha
        resposta = re.sub(r"\)\s*[.;]?\s*$", "", resposta).strip()
    return antes, limpar(resposta), fontes


def tem_comando(texto):
    """Comando de exercício discursivo: "Determine...", "calcule...", "Determinar a tensão..." ou uma pergunta
    no fim ("Qual é a tensão na barra?"); um "?" no meio do texto é citação de notícia."""
    return bool(IMPERATIVO_RE.search(texto) or INFINITIVO_RE.search(texto) or COMANDO_EXTRA_RE.search(texto)
                or re.search(r"\?[\s\"'”»)]*$", texto))


def alternativas_reais(t, resposta=None):
    """achar_alternativas, sem contar os subitens "(a) ... (b) ..." do enunciado de uma questão discursiva
    ("determine (a) a tensão em AB e (b) a tensão em BC"). Subitem: menos de 4 itens (ou resposta escrita
    no texto), comando de resolução antes deles e nenhuma palavra de questão objetiva."""
    ini, alts = achar_alternativas(t)
    if not alts:
        return None, []
    enunciado = t[:ini]
    if OBJETIVA_RE.search(enunciado) or not tem_comando(enunciado):
        return ini, alts
    if len(alts) < 4 or (resposta and not re.fullmatch(r"\(?[a-eA-E]\)?\.?", resposta)):
        return None, []
    return ini, alts


def eh_discursiva(t):
    """Questão aberta: sem alternativas (subitens "(a) (b)" não contam), sem palavra de questão objetiva e com
    comando de resolução ou resposta escrita no fim."""
    sem, resposta, _ = separar_resposta(t)
    if alternativas_reais(sem, resposta)[1] or OBJETIVA_RE.search(sem):
        return False
    corpo = PREFIXO_EXT_RE.sub("", sem, count=1).strip()
    return len(corpo) >= 30 and (resposta is not None or tem_comando(corpo))


# "Certo"/"Errado", "( ) Certo ( ) Errado", "( ) C ( ) E", "(C ou E)" no fim da assertiva Cespe/Cebraspe
CE_PALAVRAS_FIM_RE = re.compile(
    r"(?is)[\s:\-–]*(?:\(\s*\)\s*)?\bcerto\b[\s/,;|\-–]*(?:ou)?[\s/,;|\-–]*(?:\(\s*\)\s*)?\berrado\b[\s.]*$")
CE_CAIXAS_FIM_RE = re.compile(r"(?is)[\s:\-–]*\(\s*\)\s*c\b[\s/,;|\-–]*\(\s*\)\s*e\b[\s.]*$")
CE_PAREN_FIM_RE = re.compile(r"(?is)[\s:\-–]*\(\s*(?:c\s*ou\s*e|certo\s*ou\s*errado)\s*\)[\s.]*$")
JULGUE_RE = re.compile(r"(?i)\bjulgue\b|\b(?:o|os)\s+itens?\s+(?:a\s+seguir|seguintes?|subsequentes?|abaixo)\b")
ASSINALE_RE = re.compile(r"(?i)(?<![\wÀ-ú])(?:assinal\w*|marque|alternativas?|op[çc](?:ão|ões|ao|oes))(?![\wÀ-ú])")
CE_ALTS = ["C) Certo", "E) Errado"]


def cortar_certo_errado(corpo):
    """(corpo_sem_as_opcoes, achou): tira "Certo/Errado", "( ) C ( ) E" ou "(C ou E)" do fim do texto."""
    for rx in (CE_CAIXAS_FIM_RE, CE_PALAVRAS_FIM_RE, CE_PAREN_FIM_RE):
        m = rx.search(corpo)
        if m and m.start() > 0:
            return corpo[:m.start()].rstrip(), True
    return corpo, False


def assertiva_certo_errado(corpo):
    """Texto afirmativo, sem comando e sem palavras de objetiva ("assinale"...): assertiva Cespe/Cebraspe, que o aluno
    julga Certo ou Errado mesmo quando o PDF não traz as opções."""
    c = PREFIXO_EXT_RE.sub("", corpo, count=1).strip()
    if len(c) < 25 or ASSINALE_RE.search(c) or c.rstrip().endswith("?"):
        return False
    return not tem_comando(c)


def com_instrucao(cabecalho, instrucao):
    """"Julgue os itens a seguir..." antes do grupo: entra no cabeçalho de cada questão do grupo."""
    if not instrucao:
        return cabecalho
    return instrucao if cabecalho == "Não informado" else f"{cabecalho} {instrucao}"


SOMA_RE = re.compile(r"(?m)^[ \t]*\(?01\)[ \t]+\S[\s\S]*?^[ \t]*\(?02\)[ \t]+\S[\s\S]*?^[ \t]*\(?04\)[ \t]+\S|\(01\)[ \t]+\S[\s\S]*?\(02\)[ \t]+\S[\s\S]*?\(04\)[ \t]+\S")


def extrair(texto, instrucao=""):
    """Separa cabeçalho, enunciado e alternativas de UMA questão."""
    t = texto.strip()
    if eh_discursiva(t):
        return extrair_discursiva(t, instrucao)
    ini, alts = achar_alternativas(t)
    if alts:
        corpo = t[:ini]
        alternativas = [f"{l}) {limpar(t[a:b])}" for l, a, b in alts]
    elif SOMA_RE.search(t):
        # questão de soma ("(01) ... (02) ... (04) ..."): nem objetiva nem Certo/Errado; vai como aberta, com os itens no enunciado
        return extrair_discursiva(t, instrucao)
    else:
        corpo, tinha_opcoes = cortar_certo_errado(t)
        palavras = bool(re.search(r"\bcerto\b", t, re.I) and re.search(r"\berrado\b", t, re.I))
        if tinha_opcoes or palavras or JULGUE_RE.search(t) or (
                not ASSINALE_RE.search(t) and assertiva_certo_errado(corpo)):
            alternativas = list(CE_ALTS)
        elif ASSINALE_RE.search(t):
            alternativas = []          # objetiva cujas alternativas estão em imagem: o back as lê de lá
        else:
            return extrair_discursiva(t, instrucao)
        if palavras and not tinha_opcoes:
            corpo = t
    cabecalho, enunciado = separar_cabecalho(corpo)
    return {
        "cabecalho": com_instrucao(cabecalho, instrucao),
        "enunciado": enunciado,
        "alternativas": alternativas,
        "tipo": "CERTO_ERRADO" if alternativas == CE_ALTS else "OBJETIVA",
        "resposta": None,
    }


def extrair_discursiva(t, instrucao=""):
    """Questão aberta: enunciado inteiro (com os subitens "(a) (b)"), sem alternativas, e a resposta esperada
    ("(Resposta: 125,4 kN.)") separada do enunciado. O crédito "Fonte: ..." fica no fim do enunciado."""
    sem, resposta, fontes = separar_resposta(t)
    cabecalho, enunciado = separar_cabecalho(sem)
    if fontes:
        enunciado += "\n\n" + "\n".join(fontes)
    return {
        "cabecalho": com_instrucao(cabecalho, instrucao),
        "enunciado": enunciado,
        "alternativas": [],
        "tipo": "DISCURSIVA",
        "resposta": resposta,
    }


def separar_cabecalho(corpo):
    """(cabeçalho, enunciado) do texto da questão sem as alternativas."""
    # cabeçalho: numeração e "(BANCA - ANO)" no começo; o resto da frase é enunciado
    m = PREFIXO_EXT_RE.match(corpo)
    cab = [m.group(0).strip()] if m and m.group(0).strip() else []
    resto = corpo[m.end():] if m else corpo
    if cab and "(" in cab[0]:
        resto = re.sub(r"^[ 	]*[.\-–:]+[ 	]*", "", resto)   # "(Saresp 2007). Considere..." -> "Considere..."
    # linhas iniciais só de metadados (ex.: "CESPE 2018 - TCE/PB"), sem ser parte da frase
    linhas = resto.splitlines()
    while len(linhas) > 1:
        l = linhas[0].strip()
        if not l:
            linhas.pop(0)
        elif META_RE.search(l) and len(l.split()) <= 10 and not l.endswith((",", ":", "?", ".")):
            cab.append(linhas.pop(0).strip())
        else:
            break
    return " ".join(cab) or "Não informado", limpar("\n".join(linhas))


# piso do classificador para a regra das discursivas (medido em avaliar.py --discursivas: notícias numeradas)
PISO_DISCURSIVA = 0.02


INSTRUCAO_PROVA_RE = re.compile(
    r"(?i)\b(?:caderno|cart[ãa]o|candidato|calculadora|fiscal|folha de respostas?|caneta|assinatura|inscri[çc][ãa]o|"
    r"edital|tempo de prova|dura[çc][ãa]o da prova|boa sorte)\b")


def parece_discursiva(b):
    """Bloco que o classificador rejeitou, mas é questão discursiva: além de eh_discursiva, precisa começar com
    número de questão ou trazer a resposta escrita ("Resposta: ...")."""
    if not eh_discursiva(b):
        return False
    sem, resposta, _ = separar_resposta(b)
    if INSTRUCAO_PROVA_RE.search(sem):
        return False          # "1. Verifique se o caderno contém 60 questões.": instrução de prova, não exercício
    corpo = PREFIXO_EXT_RE.sub("", sem, count=1).strip()
    return (resposta is not None or bool(INICIO_RE.match(sem) or INICIO_SEM_PONTO_RE.match(sem))
            or bool(IMPERATIVO_RE.match(corpo)) or bool(COMANDO_EXTRA_RE.match(corpo)))


_VOCAB = {}


def vocabulario(modelo):
    """Palavras (sem bigramas) que o TF-IDF do modelo conhece; serve para decidir hifenização de quebra de linha."""
    if id(modelo) not in _VOCAB:
        try:
            v = modelo.named_steps["tfidfvectorizer"].vocabulary_
            _VOCAB[id(modelo)] = {w for w in v if " " not in w}
        except Exception:
            _VOCAB[id(modelo)] = None
    return _VOCAB[id(modelo)]


def analisar_todas(texto, modelo=None, gabarito_texto=None):
    """Segmenta o texto em questões, classifica e estrutura cada uma."""
    modelo = modelo or joblib.load(MODELO)
    texto = preprocessar(texto, vocabulario(modelo))
    texto_sem_gabarito, gabarito = separar_gabarito(texto)
    if gabarito_texto:
        _, gabarito_separado = separar_gabarito(
            "Gabarito\n" + str(gabarito_texto).strip()
        )
        gabarito.update(gabarito_separado)
    blocos_brutos, instrucao = _separar(RUIDO_RE.sub("", texto_sem_gabarito))
    blocos = [CORTE_RE.split(b, maxsplit=1)[0].strip() for b in blocos_brutos]
    blocos = [b for b in blocos if b] or [""]
    probs = modelo.predict_proba(blocos)[:, 1]
    # Numeração contígua: um bloco com alternativas, entre duas questões aceitas de numeração vizinha (n-1 e n+1),
    # é questão mesmo com probabilidade baixa (enunciados só com fórmulas, tabelas ou figuras derrubam o classificador)
    def _num(b):
        m = INICIO_RE.match(b) or QUESTAO_RE.search(b)
        return int(m.group(1)) if m else None
    nums = [_num(b) for b in blocos]
    aceitos = {n for n, p in zip(nums, probs) if n is not None and p >= 0.5}
    probs = list(probs)
    mudou = True
    while mudou:
        mudou = False
        for i, (b, n) in enumerate(zip(blocos, nums)):
            if n is None or not (0.02 <= probs[i] < 0.5) or not alternativas_com_texto(b):
                continue
            if ((n - 1) in aceitos and (n + 1) in aceitos) or ((n - 1) in aceitos and (n - 2) in aceitos) or ((n + 1) in aceitos and (n + 2) in aceitos):
                probs[i] = 0.5
                aceitos.add(n)
                mudou = True
    saida = []
    for b, p in zip(blocos, probs):
        # Questão numerada, com enunciado e sem alternativas no texto (ficam em imagem): o classificador
        # depende das alternativas e a descartaria; o que a identifica aqui é o número + o enunciado
        # (piso de 0,05: texto comum com um "1. ...?" não vira questão; as que se perdem têm 0,08 a 0,25)
        if 0.05 <= p < 0.5 and not alternativas_com_texto(b) and PARECE_ENUNCIADO_RE.match(so_o_enunciado(b)):
            p = 0.5
        # Questão discursiva (lista de exercícios): o classificador só viu questões com alternativas a)-e) e dá
        # 0,08 a 0,37 a um "7. ... determine a tensão normal na barra. (Resposta: - 4,97 MPa.)"
        if PISO_DISCURSIVA <= p < 0.5 and parece_discursiva(b):
            p = 0.5
        if p < 0.5:
            saida.append({"is_question": False, "probabilidade": float(p)})
        else:
            resultado = extrair(b, instrucao)
            numero = INICIO_RE.match(b)
            if not numero:
                numero = QUESTAO_RE.search(b)
            numero = int(numero.group(1)) if numero else None
            resposta = gabarito.get(numero)
            if resposta in ("C", "E") and resultado["tipo"] == "CERTO_ERRADO":
                resposta = "CERTO" if resposta == "C" else "ERRADO"
            # não apaga a resposta esperada de discursiva (extraída de "Resposta: ...") quando o documento não tem bloco de gabarito
            if resposta is not None or resultado.get("resposta") is None:
                resultado["resposta"] = resposta
            saida.append({"is_question": True, "probabilidade": float(p), **resultado})
    return saida


def analisar(texto, modelo=None):
    """Compatibilidade: retorna só o primeiro resultado."""
    return analisar_todas(texto, modelo)[0]


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(json.dumps(analisar_todas(" ".join(sys.argv[1:])), ensure_ascii=False, indent=2))
    else:
        import treinar as _t  # evita pickle de 'preparar' como __main__
        _t.treinar()
