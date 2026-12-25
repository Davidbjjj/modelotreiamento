"""Negativos difíceis para o classificador: textos que parecem questão (alternativas a)-e), incisos, pergunta, comando)
mas não são. Gerados por combinação de blocos, com variação de formatação."""
import random

TEMAS = ["direito administrativo", "direito constitucional", "direito penal", "direito civil", "direito tributário",
         "administração pública", "língua portuguesa", "informática", "raciocínio lógico", "contabilidade pública",
         "direito do trabalho", "legislação de trânsito", "ética no serviço público", "direito processual civil"]
SUJEITOS = ["a Administração Pública", "o servidor público", "o contribuinte", "o Ministério Público", "o Poder Judiciário",
            "o ente federativo", "o contratado", "o licitante", "o órgão competente", "o responsável legal",
            "a autoridade administrativa", "o empregador", "o proprietário", "o requerente", "o Tribunal de Contas"]
VERBOS = ["poderá", "deverá", "fica obrigado a", "é vedado a", "compete a", "responde por", "não poderá", "terá direito a",
          "será notificado para", "pode requerer", "deve observar", "fica sujeito a"]
OBJETOS = ["o prazo previsto em regulamento", "a publicação do ato no diário oficial", "a fiscalização dos contratos",
           "o cumprimento das obrigações acessórias", "a prestação de contas anual", "o registro do documento",
           "a comunicação prévia ao interessado", "a revisão do ato administrativo", "a requisição de informações",
           "o pagamento da multa aplicada", "a retificação das declarações", "a guarda dos documentos",
           "o exercício da função pública", "a indenização pelos danos causados", "o recurso hierárquico"]
CONDICOES = ["salvo disposição em contrário", "nos termos do regulamento", "quando houver interesse público",
             "mediante decisão fundamentada", "no prazo de trinta dias", "independentemente de autorização",
             "após o trânsito em julgado", "desde que comprovada a boa-fé", "na forma da lei"]
ROM = ["I", "II", "III", "IV", "V", "VI", "VII"]
ALIM = ["farinha de trigo", "ovos", "leite", "açúcar", "manteiga", "sal", "fermento", "óleo", "cebola", "alho", "tomate",
        "arroz", "feijão", "carne moída", "queijo", "macarrão", "azeite", "pimenta", "batata", "cenoura"]
HOBBY = ["leitura", "esportes", "música", "cinema", "viagens", "culinária", "jardinagem", "fotografia", "dança", "games"]
CIDADES = ["Brasília", "Recife", "Curitiba", "Belém", "Goiânia", "Natal", "Vitória", "Manaus", "Salvador", "Fortaleza"]


POOL = []   # frases naturais (alternativas das próprias questões do treino), preenchido por gerar()


def frase(rng):
    if POOL and rng.random() < 0.7:
        return rng.choice(POOL)
    return f"{rng.choice(SUJEITOS)} {rng.choice(VERBOS)} {rng.choice(OBJETOS)}, {rng.choice(CONDICOES)}"


def _alin(rng, n, estilo=None):
    est = estilo or rng.choice(["a)", "A)", "(a)", "a."])
    out = []
    for i in range(n):
        c = chr(97 + i)
        if est == "A)": m = c.upper() + ")"
        elif est == "(a)": m = f"({c})"
        elif est == "a.": m = f"{c}."
        else: m = f"{c})"
        out.append(m)
    return out


def lei(rng):
    art = rng.randint(1, 250)
    cab = rng.choice([f"Art. {art}º", f"Art. {art}.", f"Art. {art}°"])
    partes = [f"{cab} {frase(rng).capitalize()}:"]
    k = rng.randint(2, 5)
    for i in range(k):
        partes.append(f"{ROM[i]} - {frase(rng)};")
    if rng.random() < 0.6:
        for m in _alin(rng, rng.randint(2, 5), "a)"):
            partes.append(f"{m} {frase(rng)};")
    if rng.random() < 0.6:
        partes.append(f"§ 1º {frase(rng).capitalize()}.")
        partes.append(f"§ 2º {frase(rng).capitalize()}.")
    if rng.random() < 0.3:
        partes.insert(0, rng.choice(["LEI Nº 8.666, DE 21 DE JUNHO DE 1993", "DECRETO Nº 9.203, DE 22 DE NOVEMBRO DE 2017",
                                      "CAPÍTULO II\nDAS DISPOSIÇÕES GERAIS", "TÍTULO III\nDA ORGANIZAÇÃO DO ESTADO"]))
    return rng.choice(["\n", "\n", "\n\n"]).join(partes)


def resumo(rng):
    tema = rng.choice(TEMAS)
    abre = rng.choice([f"Resumo de {tema}", f"Anotações de {tema}", f"Pontos importantes - {tema}", f"Revisão: {tema}"])
    n = rng.randint(3, 5)
    est = rng.choice(["a)", "A)", "1.", "-", "•", "(a)"])
    linhas = []
    for i in range(n):
        if est in ("a)", "A)", "(a)"): m = _alin(rng, 5, est)[i]
        elif est == "1.": m = f"{i + 1}."
        else: m = est
        linhas.append(f"{m} {frase(rng)}.")
    fim = rng.choice(["", "", f"\nLembre-se: {frase(rng)}.", f"\nAtenção: {rng.choice(OBJETOS)} é cobrado com frequência."])
    return abre + "\n" + "\n".join(linhas) + fim


def receita(rng):
    ing = rng.sample(ALIM, rng.randint(4, 6))
    m = _alin(rng, len(ing))
    corpo = "\n".join(f"{m[i]} {rng.randint(1, 4)} {rng.choice(['xícaras de', 'colheres de', 'unidades de', 'g de'])} {x}" for i, x in enumerate(ing))
    return rng.choice(["Ingredientes:\n", "Lista de compras:\n", "Receita de bolo\n", "Separe os ingredientes:\n"]) + corpo + \
        rng.choice(["", "\nMisture tudo e leve ao forno por 40 minutos.", "\nModo de preparo: misture e sirva."])


def quiz(rng):
    n = rng.randint(3, 5)
    h = rng.sample(HOBBY, n) if rng.random() < 0.6 else rng.sample(CIDADES, n)
    pergunta = rng.choice(["Enquete: qual o seu passatempo favorito?", "Pesquisa de satisfação: o que você prefere?",
                           "Para onde você gostaria de viajar nas férias?", "Vote na sua opção preferida:",
                           "Formulário de inscrição - escolha o turno:"])
    m = _alin(rng, n)
    return pergunta + "\n" + "\n".join(f"{m[i]} {x}" for i, x in enumerate(h)) + \
        rng.choice(["", "\nVote até sexta-feira.", "\nResponda e concorra a prêmios!"])


def instrucao(rng):
    return rng.choice([
        "Julgue os itens a seguir, acerca de {t}.", "Julgue os itens subsequentes, a respeito de {t}.",
        "Julgue o item a seguir, relativo a {t}.", "INSTRUÇÕES: leia atentamente cada questão e assinale a alternativa correta. "
        "Utilize caneta azul ou preta. Não é permitido o uso de calculadoras.",
        "Para as questões de {t}, marque certo (C) ou errado (E) no cartão de respostas.",
        "Nas questões a seguir, assinale a alternativa correta.", "Atenção: as questões 11 a 20 referem-se a {t}.",
        "LEIA COM ATENÇÃO: a prova contém 60 questões de múltipla escolha, com cinco alternativas cada."
    ]).format(t=rng.choice(TEMAS))


def sumula(rng):
    n = rng.randint(1, 700)
    return rng.choice([
        f"Súmula {n} - {frase(rng).capitalize()}.",
        f"SÚMULA VINCULANTE Nº {n}\n{frase(rng).capitalize()}, {rng.choice(CONDICOES)}.",
        f"EMENTA: RECURSO ESPECIAL. {rng.choice(TEMAS).upper()}. {frase(rng).capitalize()}. 1. {frase(rng).capitalize()}. "
        f"2. {frase(rng).capitalize()}. 3. Recurso especial a que se nega provimento.",
        f"AGRAVO REGIMENTAL. {rng.choice(TEMAS).upper()}. {frase(rng).capitalize()}. Precedentes. Agravo desprovido.",
    ])


def capa(rng):
    c = rng.choice(["CADERNO DE PROVAS", "CADERNO DE QUESTÕES", "PROVA OBJETIVA", "CONCURSO PÚBLICO"])
    org = rng.choice(["TRIBUNAL REGIONAL FEDERAL", "PREFEITURA MUNICIPAL", "SECRETARIA DE ESTADO DA FAZENDA", "MINISTÉRIO PÚBLICO"])
    ano = rng.randint(2012, 2024)
    linhas = [org, f"{c} - {ano}", f"Cargo: {rng.choice(['Analista', 'Técnico', 'Auditor', 'Agente'])}",
              "Nome do candidato: ________________", "Inscrição: ________", "Duração da prova: 4 horas",
              "Não abra este caderno antes da autorização do fiscal."]
    rng.shuffle(linhas)
    if rng.random() < 0.4:
        linhas.append("SUMÁRIO\n1. Língua Portuguesa ........ 3\n2. " + rng.choice(TEMAS).title() + " ........ 12\n3. Informática ........ 20")
    return "\n".join(linhas)


def edital(rng):
    ev = ["Publicação do edital", "Período de inscrições", "Divulgação dos locais de prova", "Aplicação da prova objetiva",
          "Divulgação do gabarito preliminar", "Prazo para recursos", "Resultado final"]
    linhas = [f"{i + 1}. {e}: {rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}" for i, e in enumerate(ev[: rng.randint(4, 7)])]
    return rng.choice(["CRONOGRAMA", "CALENDÁRIO DO CONCURSO", "DAS ETAPAS"]) + "\n" + "\n".join(linhas)


def apoio(rng):
    return rng.choice(["Texto I", "TEXTO CB1A1AAA", "Texto para as questões 5 a 7", "Leia o texto a seguir."]) + "\n" + \
        " ".join(frase(rng).capitalize() + "." for _ in range(rng.randint(3, 6)))


def comentario(rng):
    return rng.choice([
        "Comentário: a alternativa C está correta porque {f}. As demais trazem afirmações incorretas.",
        "Gabarito comentado: item correto. {F}.", "Resolução: a banca considerou certo porque {f}.",
        "Dica de prova: {f}. Esse tema cai sempre em {t}."]).format(f=frase(rng), F=frase(rng).capitalize(), t=rng.choice(TEMAS))


def artigo(rng):
    return f"{rng.choice(TEMAS).title()}: o que você precisa saber\n\n" + "\n\n".join(
        f"{frase(rng).capitalize()}. {frase(rng).capitalize()}." for _ in range(rng.randint(2, 4))) + \
        rng.choice(["", "\n\nE então, o que você acha? Deixe seu comentário."])


def gabarito(rng):
    n = rng.randint(5, 40)
    L = "ABCDE"
    ini = rng.choice([1, 1, 1, rng.randint(2, 30)])
    sep = rng.choice(["\n", " ", "  ", "\t", "; "])
    est = rng.choice(["{n}-{l}", "{n}) {l}", "{n}. {l}", "{n} - {l}", "{n}: {l}", "Questão {n}: {l}", "{n}{l}"])
    itens = sep.join(est.format(n=ini + i, l=rng.choice(L) if rng.random() < 0.8 else rng.choice("CE")) for i in range(n))
    return rng.choice(["GABARITO", "Gabarito", "GABARITO OFICIAL", "Respostas", ""]) + ("\n" if rng.random() < 0.7 else " ") + itens


GERADORES = [(gabarito, 2), (lei, 3), (resumo, 3), (receita, 1), (quiz, 1), (instrucao, 1), (sumula, 2), (capa, 1), (edital, 1),
             (apoio, 1), (comentario, 1), (artigo, 1)]


def gerar(n, seed=1, pool=None):
    global POOL
    rng = random.Random(seed)
    if pool:
        POOL = [p.strip().rstrip(".;").strip() for p in pool if 25 <= len(p.strip()) <= 220]
        POOL = [p[0].lower() + p[1:] for p in POOL if p]
    fns = [f for f, p in GERADORES for _ in range(p)]
    saida = []
    for _ in range(n):
        t = rng.choice(fns)(rng)
        if rng.random() < 0.25:  # prefixo de numeração solto, como em PDF
            t = rng.choice([f"{rng.randint(1, 60)}. ", f"{rng.randint(1, 60)}) ", ""]) + t
        saida.append(t)
    return saida
