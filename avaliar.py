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


def discursivas(n_jornal=5000):
    """Regra das questões discursivas: (1) nenhuma questão objetiva dos CSVs pode virar DISCURSIVA;
    (2) notícias numeradas ("3. texto...") não podem passar como questão (falso positivo da regra)."""
    import joblib
    import pandas as pd
    from pathlib import Path
    from treinar import MODELO, PISO_DISCURSIVA, analisar_todas, eh_discursiva, parece_discursiva

    rng = random.Random(2)
    pares = [p for p in ler_questoes() if len(p[1].split(" | ")) >= 4]
    amostra = rng.sample(pares, 5000)
    viraram = [perg for perg, alt in amostra
               if eh_discursiva(f"1. {perg.strip()}\n" + "\n".join(a.strip() for a in alt.split(" | ")))]
    print(f"objetivas (com alternativas) marcadas como DISCURSIVA: {len(viraram)}/{len(amostra)}")
    for v in viraram[:3]:
        print("   ", v[:120].replace("\n", " "))
    # sem as alternativas (como quando elas estão em imagem): o back ainda tenta ler as alternativas da imagem
    sem_alt = sum(eh_discursiva(f"1. {perg.strip()}") for perg, _ in amostra)
    print(f"enunciados de objetivas sem as alternativas marcados como DISCURSIVA: {sem_alt}/{len(amostra)}")

    modelo = joblib.load(MODELO)
    j = pd.read_csv(Path(__file__).with_name("jornal.csv"), usecols=["text"], nrows=60000).dropna()
    textos = j["text"].sample(n_jornal, random_state=3).str.slice(0, 1200).tolist()
    numeradas = [f"{rng.randint(1, 40)}. {t}" for t in textos]
    regra = sum(parece_discursiva(t) for t in numeradas)
    print(f"notícias numeradas que a regra aceitaria (sem piso): {regra}/{len(numeradas)}")
    fp = sum(r["is_question"] for t in numeradas for r in analisar_todas(t, modelo)[:1])
    print(f"notícias numeradas aceitas como questão (piso {PISO_DISCURSIVA}): {fp}/{len(numeradas)}")


if __name__ == "__main__":
    import sys
    discursivas() if "--discursivas" in sys.argv else main()
