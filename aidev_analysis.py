# -*- coding: utf-8 -*-
"""
Reprodução da Etapa 2 do TCC: análise do AIDev (versão 5, subconjunto AIDev-pop),
PRs de agentes de IA em repositórios Java e JavaScript.

Uso:
    python aidev_analysis.py            # baixa só as colunas necessárias, gera resultados/ e figuras/

Os dados são lidos da revisão fixa do repositório hao-li/AIDev no Hugging Face,
para que qualquer pessoa obtenha exatamente a mesma versão.
"""
from pathlib import Path
import sys
from itertools import combinations
import re

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

REPO = "hao-li/AIDev"
REVISION = "b8dc67df93e7c11f6f20c84129db7232eb1ec253"  # ramo principal em 08/11/2026 (dados da v5: commit c81e9b18)
LANGS = ["Java", "JavaScript"]
AGENT_ORDER = ["Claude_Code", "Copilot", "OpenAI_Codex", "Cursor", "Devin", "Google_Jules"]
MIN_GROUP = 30          # grupos agente x linguagem com menos PRs saem dos testes
ALPHA = 0.05
TEST_REGEX = re.compile(r"(^|/)(tests?|__tests__|specs?)/|\.(test|spec)\.[jt]sx?$|(Test|Tests|IT)\.java$")

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
OUT = BASE / "resultados"
FIG = BASE / "figuras"
for p in (DATA, OUT, FIG):
    p.mkdir(exist_ok=True)

COLUMNS = {
    "pull_request": ["id", "agent", "state", "created_at", "closed_at", "merged_at", "repo_id"],
    "repository": ["id", "language"],
    "pr_reviews": ["pr_id", "user_type", "submitted_at"],
    "pr_commit_details": ["pr_id", "sha", "filename", "additions", "deletions"],
}


def load(table: str, pr_ids=None) -> pd.DataFrame:
    """Lê só as colunas usadas, direto do Hugging Face, e guarda uma cópia local."""
    cache = DATA / f"{table}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    path = f"datasets/{REPO}@{REVISION}/{table}.parquet"
    print(f"baixando {table} (colunas: {', '.join(COLUMNS[table])}) ...", flush=True)
    pf = pq.ParquetFile(fs.open(path, "rb", block_size=16 * 2**20))
    parts = []
    for i in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(i, columns=COLUMNS[table]).to_pandas()
        if pr_ids is not None:
            t = t[t["pr_id"].isin(pr_ids)]
        parts.append(t)
    df = pd.concat(parts, ignore_index=True)
    df.to_parquet(cache, index=False)
    return df


def cramers_v(table: np.ndarray) -> float:
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.sum()
    r, k = table.shape
    return float(np.sqrt(chi2 / (n * (min(r, k) - 1))))


def label(agent: str) -> str:
    return {"Claude_Code": "Claude Code", "Copilot": "GitHub Copilot", "OpenAI_Codex": "OpenAI Codex",
            "Cursor": "Cursor", "Devin": "Devin", "Google_Jules": "Google Jules"}.get(agent, agent)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    # ---------------------------------------------------------------- dados
    pr = load("pull_request")
    repo = load("repository")
    print(f"pull_request: {len(pr):,} PRs | repository: {len(repo):,} repositórios")

    df = pr.merge(repo.rename(columns={"id": "repo_id"}), on="repo_id", how="inner")
    df = df[df["language"].isin(LANGS)].copy()
    for c in ("created_at", "closed_at", "merged_at"):
        df[c] = pd.to_datetime(df[c], utc=True, errors="coerce")
    ids = set(df["id"])
    print(f"PRs Java/JavaScript: {len(df):,}")

    rev = load("pr_reviews", pr_ids=ids)
    rev = rev[rev["pr_id"].isin(ids)]
    rev["submitted_at"] = pd.to_datetime(rev["submitted_at"], utc=True, errors="coerce")
    human = rev[rev["user_type"] != "Bot"]
    first_rev = human.groupby("pr_id")["submitted_at"].min().rename("first_review")

    cd = load("pr_commit_details", pr_ids=ids)
    cd = cd[cd["pr_id"].isin(ids)]
    cd["is_test"] = cd["filename"].fillna("").map(lambda s: bool(TEST_REGEX.search(s)))
    size = cd.groupby("pr_id").agg(
        files=("filename", "nunique"),
        commits=("sha", "nunique"),
        has_test=("is_test", "any"),
    )
    size["lines"] = (cd["additions"].fillna(0) + cd["deletions"].fillna(0)).groupby(cd["pr_id"]).sum()

    df = df.set_index("id").join(first_rev).join(size)
    df["closed"] = df["state"] == "closed"
    df["merged"] = df["merged_at"].notna()
    df["has_review"] = df["first_review"].notna()
    df["has_details"] = df["files"].notna()
    df["h_merge"] = (df["merged_at"] - df["created_at"]).dt.total_seconds() / 3600
    df["h_review"] = (df["first_review"] - df["created_at"]).dt.total_seconds() / 3600
    df.loc[~df["merged"], "h_merge"] = np.nan

    # ---------------------------------------------------------------- Quadro 4
    q4 = df.pivot_table(index="agent", columns="language", values="state", aggfunc="size", fill_value=0)
    q4 = q4.reindex([a for a in AGENT_ORDER if a in q4.index])
    q4.loc["Total"] = q4.sum()
    q4.index = [label(a) for a in q4.index]
    q4.to_csv(OUT / "quadro4_prs_por_agente.csv")
    print("\nQuadro 4\n", q4)
    print(f"Com detalhes de commit: {df['has_details'].mean():.1%} | com revisão humana: {df['has_review'].mean():.1%}")

    tested = df.groupby(["agent", "language"]).filter(lambda g: len(g) >= MIN_GROUP)
    print(f"Amostra dos testes (grupos com >= {MIN_GROUP} PRs): {len(tested):,}")

    # ---------------------------------------------------------------- Quadro 5
    rows = []
    for (lang, agent), g in tested.groupby(["language", "agent"]):
        closed = g[g["closed"]]
        det = g[g["has_details"]]
        rows.append({"Agente": label(agent), "Linguagem": lang, "PRs fechados": len(closed),
                     "Integrados (%)": 100 * closed["merged"].mean(),
                     "Com revisão humana (%)": 100 * g["has_review"].mean(),
                     "Com arquivo identificado como teste (%)": 100 * det["has_test"].mean()})
    q5 = pd.DataFrame(rows)
    q5["_o"] = q5["Agente"].map({label(a): i for i, a in enumerate(AGENT_ORDER)})
    q5 = q5.sort_values(["Linguagem", "_o"]).drop(columns="_o").round(1)
    q5.to_csv(OUT / "quadro5_integracao_revisao_testes.csv", index=False)
    print("\nQuadro 5\n", q5.to_string(index=False))

    # ---------------------------------------------------------------- testes
    report = []
    for lang in LANGS:
        g = tested[tested["language"] == lang]
        agents = [a for a in AGENT_ORDER if a in set(g["agent"])]
        closed = g[g["closed"]]
        det = g[g["has_details"]]
        n_pairs = sum(len(list(combinations([a for a in AGENT_ORDER if a in set(tested[tested.language == l]["agent"])], 2))) for l in LANGS)

        for name, base, col in [("integração", closed, "merged"), ("arquivo de teste", det, "has_test")]:
            ct = pd.crosstab(base["agent"], base[col]).reindex(agents).values
            chi2, p, dof, _ = stats.chi2_contingency(ct, correction=False)
            report.append(f"{lang} | {name}: qui-quadrado = {chi2:.1f}; gl = {dof}; p = {p:.2e}; V = {cramers_v(ct):.3f}")
            for a, b in combinations(agents, 2):
                sub = base[base["agent"].isin([a, b])]
                ct2 = pd.crosstab(sub["agent"], sub[col]).values
                p2 = stats.chi2_contingency(ct2, correction=False)[1]
                report.append(f"    {label(a)} x {label(b)}: p ajustado = {min(1, p2 * n_pairs):.4g}")

        for name, col, base in [("tempo até o merge", "h_merge", g[g["merged"]]),
                                ("tempo até a 1ª revisão humana", "h_review", g[g["has_review"]]),
                                ("linhas alteradas", "lines", det)]:
            samples = [base.loc[base["agent"] == a, col].dropna() for a in agents]
            h, p = stats.kruskal(*samples)
            report.append(f"{lang} | {name}: Kruskal-Wallis H = {h:.1f}; p = {p:.2e}")
            for a, b in combinations(agents, 2):
                x = base.loc[base["agent"] == a, col].dropna(); y = base.loc[base["agent"] == b, col].dropna()
                p2 = stats.mannwhitneyu(x, y, alternative="two-sided").pvalue
                report.append(f"    {label(a)} x {label(b)}: p ajustado = {min(1, p2 * n_pairs):.4g}")
    (OUT / "testes_estatisticos.txt").write_text("\n".join(report), encoding="utf-8")
    print("\n" + "\n".join(l for l in report if not l.startswith("    ")))

    # ---------------------------------------------------------------- Quadros 6 e 7
    def q(s, k): return s.quantile(k)
    rows6, rows7 = [], []
    for (lang, agent), g in tested.groupby(["language", "agent"]):
        m = g.loc[g["merged"], "h_merge"].dropna(); r = g.loc[g["has_review"], "h_review"].dropna()
        rows6.append({"Agente": label(agent), "Linguagem": lang,
                      "Até o merge": f"{m.median():.2f} [{q(m, .25):.2f}–{q(m, .75):.2f}]",
                      "Até a 1ª revisão humana": f"{r.median():.2f} [{q(r, .25):.2f}–{q(r, .75):.2f}]",
                      "PRs revisados": len(r)})
        d = g[g["has_details"]]
        rows7.append({"Agente": label(agent), "Linguagem": lang, "Linhas alteradas": d["lines"].median(),
                      "Arquivos": d["files"].median(), "Commits": d["commits"].median()})
    q6 = pd.DataFrame(rows6); q7 = pd.DataFrame(rows7)
    q6.to_csv(OUT / "quadro6_tempos.csv", index=False); q7.to_csv(OUT / "quadro7_tamanho.csv", index=False)
    print("\nQuadro 6\n", q6.to_string(index=False)); print("\nQuadro 7\n", q7.to_string(index=False))

    # ---------------------------------------------------------------- figuras
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    piv = q5.pivot(index="Agente", columns="Linguagem", values="Integrados (%)")
    piv = piv.reindex([label(a) for a in AGENT_ORDER if label(a) in piv.index])
    ax = piv.plot.bar(figsize=(8, 4.5), rot=0)
    ax.set_ylabel("PRs fechados integrados (%)"); ax.set_xlabel(""); ax.set_ylim(0, 100)
    plt.tight_layout(); plt.savefig(FIG / "figura1_taxa_integracao.png", dpi=200); plt.close()

    # Figura 2: mediana e intervalo interquartil dos tempos (escala logarítmica)
    floor = 0.005
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
    grp = list(tested.groupby(["language", "agent"]))
    names = [f"{label(a)} ({l})" for (l, a), _ in grp]
    for ax, (col, base_col, title) in zip(axes, [("h_merge", "merged", "Até o merge"),
                                                ("h_review", "has_review", "Até a 1ª revisão humana")]):
        for y, ((l, a), g) in enumerate(grp):
            s = g.loc[g[base_col], col].dropna()
            q1, med, q3 = (max(floor, s.quantile(k)) for k in (.25, .5, .75))
            ax.plot([q1, q3], [y, y], color="#4C72B0", lw=2)
            ax.plot(med, y, "o", color="#C44E52")
        ax.set_xscale("log"); ax.set_title(title); ax.set_xlabel("horas (escala logarítmica)")
    axes[0].set_yticks(range(len(names))); axes[0].set_yticklabels(names); axes[0].invert_yaxis()
    plt.tight_layout(); plt.savefig(FIG / "figura2_tempos.png", dpi=200); plt.close()
    print(f"\nArquivos gerados em {OUT} e {FIG}")


if __name__ == "__main__":
    main()
