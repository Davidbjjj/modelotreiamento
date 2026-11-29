"""Mede a qualidade da separação cabeçalho/enunciado/alternativas em questões reais dos CSVs.
Uso: python avaliar.py
"""
import random
import re

from treinar import BANCAS, extrair, ler_questoes, separar_questoes


def norm(s):
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def main(n=3000):
    rng = random.Random(1)
    pares = [p for p in ler_questoes() if len(p[1].split(" | ")) == 5]
    amostra = rng.sample(pares, n)

    ok_enun = ok_alt = ok_seg = 0
    exemplos = []
    for i in range(0, n - 3, 3):
        blocos_ref, textos = [], []
        for k, (perg, alt) in enumerate(amostra[i:i + 3], start=1):
            alts = [a.strip() for a in alt.split(" | ")]
            if rng.random() < 0.5:
                alts = [re.sub(r"^([a-e])\)", lambda m: m.group(1).upper() + ")", a) for a in alts]
            sep = rng.choice(["\n", "\n\n"])
            pref = rng.choice([f"{k}. ", f"{k}) ", f"{k}. ({rng.choice(BANCAS)} - 2022) ", f"Questão {k}\n"])
            textos.append(pref + perg.strip() + "\n" + sep.join(alts))
            blocos_ref.append((perg, alts))
        achados = separar_questoes("\n".join(textos))
        if len(achados) == 3:
            ok_seg += 1
        else:
            continue
        for b, (perg, alts) in zip(achados, blocos_ref):
            r = extrair(b)
            e_ok = norm(r["enunciado"]) == norm(perg)
            a_ok = [norm(a) for a in r["alternativas"]] == [norm(a) for a in alts]
            ok_enun += e_ok
            ok_alt += a_ok
            if not (e_ok and a_ok) and len(exemplos) < 3:
                exemplos.append((perg[:150], r["enunciado"][:150], r["cabecalho"]))
    total_q = ok_seg * 3
    print(f"grupos de 3 questões segmentados corretamente: {ok_seg}/{n // 3}")
    print(f"enunciado idêntico ao original: {ok_enun}/{total_q}  ({100 * ok_enun / max(total_q, 1):.1f}%)")
    print(f"alternativas idênticas ao original: {ok_alt}/{total_q}  ({100 * ok_alt / max(total_q, 1):.1f}%)")
    for orig, obt, cab in exemplos:
        print("\n-- esperado:", orig, "\n   obtido:  ", obt, "\n   cabeçalho:", cab)


if __name__ == "__main__":
    main()
