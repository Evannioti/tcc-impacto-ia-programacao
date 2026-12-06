# -*- coding: utf-8 -*-
"""
Reprodução da Etapa 3 do TCC: Stack Overflow Developer Survey 2025 (Quadro 8 e Figura 3).

Uso:
    python survey_analysis.py

O arquivo results.csv é baixado de um commit fixo do repositório StackExchange/Survey
e conferido pelo hash SHA-256.
"""
from pathlib import Path
import sys
import hashlib
import urllib.request

import numpy as np
import pandas as pd

COMMIT = "6ae2209cd35a55e92739ba82f7887fb86807a069"
URL = f"https://media.githubusercontent.com/media/StackExchange/Survey/{COMMIT}/packages/archive/2025/results.csv"
SHA256 = "2d1f65308877282edfb4470520eabbc08cb499118432a3dcec6a66c086aa2baa"

BASE = Path(__file__).resolve().parent
DATA, OUT, FIG = BASE / "data", BASE / "resultados", BASE / "figuras"
for p in (DATA, OUT, FIG):
    p.mkdir(exist_ok=True)

USE = ["Yes, I use AI tools daily", "Yes, I use AI tools weekly", "Yes, I use AI tools monthly or infrequently"]
INDICATORS = [
    # (rótulo, coluna, respostas que contam como positivas)
    ("Usa ferramentas de IA", "AISelect", USE),
    ("Usa ou planeja usar", "AISelect", USE + ["No, but I plan to soon"]),
    ("Usa IA diariamente", "AISelect", ["Yes, I use AI tools daily"]),
    ("Postura favorável", "AISent", ["Very favorable", "Favorable"]),
    ("Confia na precisão", "AIAcc", ["Highly trust", "Somewhat trust"]),
    ("Desconfia da precisão", "AIAcc", ["Highly distrust", "Somewhat distrust"]),
    ("IA boa em tarefas complexas", "AIComplex", ["Very well at handling complex tasks", "Good, but not great at handling complex tasks"]),
    ("IA ruim em tarefas complexas", "AIComplex", ["Bad at handling complex tasks", "Very poor at handling complex tasks"]),
    ("Usa agentes (diário ou semanal)", "AIAgents", ["Yes, I use AI agents at work daily", "Yes, I use AI agents at work weekly"]),
    ("Usa IA só como autocompletar", "AIAgents", ["No, I use AI exclusively in copilot/autocomplete mode"]),
]


def load() -> pd.DataFrame:
    path = DATA / "results.csv"
    if not path.exists():
        print("baixando results.csv (~141 MB) ...", flush=True)
        urllib.request.urlretrieve(URL, path)
    h = hashlib.sha256(path.read_bytes()).hexdigest()
    if h != SHA256:
        raise SystemExit(f"results.csv com hash inesperado: {h}")
    return pd.read_csv(path, low_memory=False)


def has_lang(series: pd.Series, lang: str) -> pd.Series:
    return series.fillna("").str.split(";").map(lambda xs: lang in xs)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    df = load()
    prof = df["MainBranch"] == "I am a developer by profession"
    groups = {
        "Todos": df,
        "Profissionais": df[prof],
        "Prof. Java": df[prof & has_lang(df["LanguageHaveWorkedWith"], "Java")],
        "Prof. JavaScript": df[prof & has_lang(df["LanguageHaveWorkedWith"], "JavaScript")],
        "Prof. usuários de IA": df[prof & df["AISelect"].isin(USE)],
    }
    print(f"Respostas: {len(df):,} | profissionais: {prof.sum():,} | "
          f"Java: {len(groups['Prof. Java']):,} | JavaScript: {len(groups['Prof. JavaScript']):,}")

    pct, err, ns = {}, {}, {}
    for g, d in groups.items():
        ns[g] = d["AISelect"].notna().sum()
        for lab, col, pos in INDICATORS:
            answered = d[col].dropna()
            p = answered.isin(pos).mean()
            pct[(lab, g)] = 100 * p
            err[(lab, g)] = 100 * 1.96 * np.sqrt(p * (1 - p) / len(answered))
            ns[(lab, g)] = len(answered)
    q8 = pd.DataFrame({g: [pct[(lab, g)] for lab, _, _ in INDICATORS] for g in groups},
                      index=[lab for lab, _, _ in INDICATORS]).round(1)
    q8.columns = [f"{g} (n ≈ {ns[g]:,})".replace(",", ".") for g in groups]
    me = pd.DataFrame({g: [err[(lab, g)] for lab, _, _ in INDICATORS] for g in groups},
                      index=q8.index).round(2)
    n_by_q = pd.DataFrame({g: [ns[(lab, g)] for lab, _, _ in INDICATORS] for g in groups}, index=q8.index)
    q8.to_csv(OUT / "quadro8_survey.csv"); me.to_csv(OUT / "quadro8_margens_erro.csv"); n_by_q.to_csv(OUT / "quadro8_n_por_pergunta.csv")
    print("\nQuadro 8 (% dos que responderam a cada pergunta)\n", q8.to_string())
    print("\nn por pergunta\n", n_by_q.to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = ["Usa ferramentas de IA", "Usa IA diariamente", "Postura favorável", "Confia na precisão", "Desconfia da precisão"]
    vals = q8.loc[show].iloc[:, 1]
    ax = vals.plot.barh(figsize=(8, 3.8), xlim=(0, 100))
    ax.invert_yaxis(); ax.set_xlabel("% dos desenvolvedores profissionais que responderam")
    for i, v in enumerate(vals):
        ax.text(v + 1, i, f"{v:.1f}%".replace(".", ","), va="center")
    plt.tight_layout(); plt.savefig(FIG / "figura3_survey.png", dpi=200); plt.close()


if __name__ == "__main__":
    main()
