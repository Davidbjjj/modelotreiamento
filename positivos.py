"""Positivos difíceis: questões de soma (01)(02)(04)... e discursivas com partes a) b) c), em estilo de lista de exercícios."""
import random
BANCAS = ["Ufpe", "Ufba", "Fuvest", "Unicamp", "Unesp", "Ufsc", "UFRJ", "Mackenzie", "Cesgranrio", "Ita", "Ufpr", "Uerj"]
OBJ = ["polinômio p(x) = x³ - 2x² + 5x + 26", "função f(x) = 2x² - 3x + 1", "equação x⁴ - 5x² + 4 = 0", "matriz A = [[1, 2], [3, 4]]",
       "sequência (a_n) com a_1 = 3 e razão 2", "triângulo ABC retângulo em A", "circunferência de equação x² + y² = 25",
       "número complexo z = 1 + i", "progressão geométrica de razão q", "função g(x) = |x - 3| + 1", "barra de aço de seção circular",
       "viga biapoiada com carga distribuída", "reta r: y = 2x + 1", "polinômio q(x) = x⁵ + ax² - 7"]
AFIRM = ["Sua única raiz real é {n}.", "Para todo n inteiro, f(n) é divisível por {n}.", "O resto da divisão por (x - {n}) é {m}.",
         "O gráfico intercepta o eixo y em {n}.", "A soma das raízes vale {m}.", "Existe k real tal que f(k) = {n}.",
         "O produto das raízes é igual a {m}.", "P({n}) = - {m}.", "O conjunto solução é {{x ∈ IR: x > {n}}}.",
         "O determinante vale {m}.", "A razão da progressão é {n}."]
PED = ["Calcule o valor de {x}.", "Determine as raízes reais.", "Verifique se o número {n} é raiz.", "Encontre o valor de k.",
       "Esboce o gráfico.", "Qual é o resto da divisão?", "Determine a tensão normal máxima.", "Calcule o determinante.",
       "Mostre que a igualdade é válida.", "Determine o conjunto solução."]


def _cab(rng):
    return rng.choice([f"{rng.randint(1, 213)}. ({rng.choice(BANCAS)}) ", f"{rng.randint(1, 60)}. ", f"{rng.randint(1, 60)}) ",
                       f"Questão {rng.randint(1, 60)} - ", f"{rng.randint(1, 213)}. "])


def soma(rng):
    k = rng.randint(3, 5)
    pesos = [1, 2, 4, 8, 16][:k]
    ab = rng.choice(["({:02d}) ", "{:02d}) ", "({:02d}) "])
    it = [ab.format(p) + rng.choice(AFIRM).format(n=rng.randint(1, 9), m=rng.randint(2, 30), x="x") for p in pesos]
    t = _cab(rng) + rng.choice(["Sobre o", "Considere o", "Dado o", "Seja o"]) + " " + rng.choice(OBJ) + ", " + \
        rng.choice(["pode-se afirmar:", "assinale a(s) proposição(ões) correta(s).", "marque a soma das corretas:", "é correto afirmar:"])
    sep = rng.choice(["\n", "\n", " "])
    t += sep + sep.join(it)
    if rng.random() < 0.5:
        t += "\nSoma = " + "(  )"
    return t


def partes(rng):
    k = rng.randint(2, 3)
    t = _cab(rng) + "Considere o " + rng.choice(OBJ) + ".\n"
    for i in range(k):
        t += "abc"[i] + ") " + rng.choice(PED).format(x="x", n=rng.randint(1, 9)) + "\n"
    if rng.random() < 0.3:
        t += f"(Resposta: {rng.randint(1, 99)},{rng.randint(1, 9)} kN.)"
    return t


def gerar(n, seed=2):
    rng = random.Random(seed)
    return [rng.choice([soma, soma, partes])(rng) for _ in range(n)]
