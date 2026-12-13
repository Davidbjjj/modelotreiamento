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
BANCAS = ["FCC", "CESPE", "CEBRASPE", "FGV", "VUNESP", "UEL", "CESGRANRIO", "IBFC", "FUNDATEC"]

ALT_RE = re.compile(r"(?:^|\s)\(?([a-eA-E])[\)\.]\s+")
# início de questão: "1.", "1)", "Questão 1", "QUESTÃO 1 -" no começo de linha
# (o "1.º SÉRIE" de capa é ordinal, não questão: o º/ª logo após o ponto descarta o candidato)
INICIO_RE = re.compile(r"(?mi)^[ \t]*(?:quest[ãa]o[ \t]*)?(\d{1,3})[ \t]*(?:[.\)\-–:](?![ºª°])|(?=\n))[ \t]*")
# a) b) c)... sem consumir o espaço que vem depois (em "A) B)" o B) precisa do espaço que o A) usaria) e
# aceitando o marcador no fim do texto. O ALT_RE original continua nas features do modelo (não mexer: o
# modelo foi treinado com ele).
ALT_SEQ_RE = re.compile(r"(?:^|\s)\(?([a-eA-E])[\)\.](?=\s|$)")
# a) b) c)... só no início de linha (não consome a quebra de linha anterior, como o ALT_RE faz)
ALT_LINHA_RE = re.compile(r"(?m)^[ 	]*\(?([a-eA-E])[\)\.]\s+")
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
    r"(?im)^[ \t]*(?:curso|professor[a]?|disciplina|alun[oa]|nome|data|turma|matr[íi]cula|per[íi]odo|semestre)[ \t]*:")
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
    r"|determinem|calculem|expliquem|justifiquem|resolvam|descrevam)(?![\wÀ-ú])")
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


GABARITO_RE = re.compile(r"^\s*(gabarito|respostas?)\b", re.I)


GABARITO_TITULO_RE = re.compile(
    r"(?im)^[ \t]*(gabarito|respostas?(?:[ \t]+comentadas?)?|chave(?:[ \t]+de[ \t]+respostas?)?)"
    r"(?:[ \t]*:[ \t]*)?(?:[ \t]*$)",
)


def separar_gabarito(texto):
    """Separa o bloco de gabarito das questões e retorna (texto_sem_gabarito, respostas)."""
    titulo = GABARITO_TITULO_RE.search(texto)
    if titulo:
        fim_titulo = titulo.end()
        resto = texto[fim_titulo:].strip()
        texto_questoes = texto[: titulo.start()].strip()
    else:
        titulo = re.search(
            r"(?i)\b(?:gabarito|respostas?[ \t]+comentadas?|chave[ \t]+de[ \t]+respostas?)\b",
            texto,
        )
        if not titulo:
            return texto, {}
        texto_questoes = texto[: titulo.start()].strip()
        resto = texto[titulo.end():].strip()

    respostas = {}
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


def separar_questoes(texto):
    """Divide um texto com várias questões numeradas (1., 2) ..., Questão 3) em blocos."""
    t = texto.strip()
    # "2 ." sozinho numa linha (denominador de fração, resto de equação) não abre questão;
    # só "Questão 2" com quebra de linha pode ficar sem texto na mesma linha
    cands = [m for m in INICIO_RE.finditer(t)
             if t[m.end():].split("\n", 1)[0].strip() or re.match(r"(?i)\s*quest", m.group(0))]
    cands = [(m, False) for m in cands]
    ja = {m.start() for m, _ in cands}
    cands += [(m, True) for m in INICIO_SEM_PONTO_RE.finditer(t) if m.start() not in ja]
    ja = {m.start() for m, _ in cands}
    cands += [(m, False) for m in QUESTAO_RE.finditer(t) if m.start() not in ja]
    cands.sort(key=lambda c: c[0].start())
    # mantém só uma numeração crescente (1,2,3...) para não cortar em números soltos
    # Também aceita: recomeço em 1 (nova atividade/seção) e questão fora de ordem ("10." antes de "9.",
    # comum quando o PDF tem duas colunas)
    escolhidos, ultimo, vistos = [], 0, set()
    for m, sem_ponto in cands:
        n = int(m.group(1))
        if sem_ponto:  # "12 O elemento": sem pontuação, só vale como a próxima exata da sequência
            if escolhidos and n == ultimo + 1:
                escolhidos.append(m)
                vistos.add(n)
                ultimo = n
            continue
        reinicio = n == 1 and ultimo > 1
        fora_de_ordem = ultimo - 3 <= n < ultimo and n not in vistos
        if reinicio:
            vistos = set()
        if n == ultimo + 1 or (not escolhidos and n >= 1) or n > ultimo or reinicio or fora_de_ordem:
            escolhidos.append(m)
            vistos.add(n)
            if not fora_de_ordem:
                ultimo = n
    if len(escolhidos) < 2:
        return separar_por_alternativas(t) or [t]
    cortes = [m.start() for m in escolhidos] + [len(t)]
    blocos = [t[a:b].strip() for a, b in zip(cortes, cortes[1:])]
    antes = t[: cortes[0]].strip()
    if antes:
        # texto antes da 1ª questão: se for curto (ou tiver alternativas) é parte dela; capa/sumário/
        # apresentação de caderno não é, e não pode ser colado na questão 1
        if achar_alternativas(antes)[1]:
            blocos.insert(0, antes)
        elif len(CAPA_RE.findall(antes)) >= 2:
            pass  # "Curso: ... Professor: ... Aluno: ... Data:": cabeçalho de lista, não é parte da questão 1
        elif len(antes) <= 400:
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
        return saida
    # numeração só no gabarito ("1)A 2)E ...") ou em itens soltos: segmenta pelas alternativas
    return separar_por_alternativas(t) or saida or [t]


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
    if len(PREFIXO_RE.sub("", antes, count=1).strip()) < 15:   # "Resposta:" no começo não fecha enunciado
        return t, None, fontes
    resposta = t[m.end():].strip()
    if m.group(1):                                          # "(Resposta: 125,4 kN.)" -> sem o ")" que fecha
        resposta = re.sub(r"\)\s*[.;]?\s*$", "", resposta).strip()
    return antes, limpar(resposta), fontes


def tem_comando(texto):
    """Comando de exercício discursivo: "Determine...", "calcule...", "Determinar a tensão..." ou uma pergunta
    no fim ("Qual é a tensão na barra?"); um "?" no meio do texto é citação de notícia."""
    return bool(IMPERATIVO_RE.search(texto) or INFINITIVO_RE.search(texto)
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
    corpo = PREFIXO_RE.sub("", sem, count=1).strip()
    return len(corpo) >= 30 and (resposta is not None or tem_comando(corpo))


def extrair(texto):
    """Separa cabeçalho, enunciado e alternativas de UMA questão."""
    t = texto.strip()
    if eh_discursiva(t):
        return extrair_discursiva(t)
    ini, alts = achar_alternativas(t)
    if alts:
        corpo = t[:ini]
        alternativas = [f"{l}) {limpar(t[a:b])}" for l, a, b in alts]
    else:
        corpo = t
        certo_errado = re.search(r"\bcerto\b", t, re.I) and re.search(r"\berrado\b", t, re.I)
        alternativas = ["C) Certo", "E) Errado"] if certo_errado else []
    cabecalho, enunciado = separar_cabecalho(corpo)
    return {
        "cabecalho": cabecalho,
        "enunciado": enunciado,
        "alternativas": alternativas,
        "tipo": "CERTO_ERRADO" if alternativas == ["C) Certo", "E) Errado"] else "OBJETIVA",
        "resposta": None,
    }


def extrair_discursiva(t):
    """Questão aberta: enunciado inteiro (com os subitens "(a) (b)"), sem alternativas, e a resposta esperada
    ("(Resposta: 125,4 kN.)") separada do enunciado. O crédito "Fonte: ..." fica no fim do enunciado."""
    sem, resposta, fontes = separar_resposta(t)
    cabecalho, enunciado = separar_cabecalho(sem)
    if fontes:
        enunciado += "\n\n" + "\n".join(fontes)
    return {
        "cabecalho": cabecalho,
        "enunciado": enunciado,
        "alternativas": [],
        "tipo": "DISCURSIVA",
        "resposta": resposta,
    }


def separar_cabecalho(corpo):
    """(cabeçalho, enunciado) do texto da questão sem as alternativas."""
    # cabeçalho: numeração e "(BANCA - ANO)" no começo; o resto da frase é enunciado
    m = PREFIXO_RE.match(corpo)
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


def parece_discursiva(b):
    """Bloco que o classificador rejeitou, mas é questão discursiva: além de eh_discursiva, precisa começar com
    número de questão ou trazer a resposta escrita ("Resposta: ...")."""
    if not eh_discursiva(b):
        return False
    sem, resposta, _ = separar_resposta(b)
    return resposta is not None or bool(INICIO_RE.match(sem) or INICIO_SEM_PONTO_RE.match(sem))


def analisar_todas(texto, modelo=None, gabarito_texto=None):
    """Segmenta o texto em questões, classifica e estrutura cada uma."""
    modelo = modelo or joblib.load(MODELO)
    texto_sem_gabarito, gabarito = separar_gabarito(texto)
    if gabarito_texto:
        _, gabarito_separado = separar_gabarito(
            "Gabarito\n" + str(gabarito_texto).strip()
        )
        gabarito.update(gabarito_separado)
    blocos = [CORTE_RE.split(b, maxsplit=1)[0].strip()
              for b in separar_questoes(RUIDO_RE.sub("", texto_sem_gabarito))]
    blocos = [b for b in blocos if b] or [""]
    probs = modelo.predict_proba(blocos)[:, 1]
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
            resultado = extrair(b)
            numero = INICIO_RE.match(b)
            if not numero:
                numero = QUESTAO_RE.search(b)
            numero = int(numero.group(1)) if numero else None
            resposta = gabarito.get(numero)
            if resposta in ("C", "E") and resultado["tipo"] == "CERTO_ERRADO":
                resposta = "CERTO" if resposta == "C" else "ERRADO"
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
