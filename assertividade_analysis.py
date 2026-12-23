# -*- coding: utf-8 -*-
"""
Análises incluídas após a defesa (considerações da banca):
  A) assertividade funcional do código gerado: pass@k em Java e JavaScript, a partir das
     execuções públicas do MultiPL-E (HumanEval traduzido);
  B) participação humana nos PRs do AIDev: quem integra e o que ocorre nos PRs revisados;
  C) perguntas do Stack Overflow Survey sobre ajuda humana e frustrações com a IA.

Uso:  python assertividade_analysis.py [baixar|passk|humano|survey]     (sem argumento: tudo)
Depende de data/pull_request.parquet e data/repository.parquet (gerados por aidev_analysis.py).
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

from aidev_analysis import AGENT_ORDER, DATA, LANGS, MIN_GROUP, OUT, REPO, REVISION, cramers_v, label

MPE_REPO = "nuprl/MultiPL-E-completions"
MPE_REVISION = "64df476ca24ffa9e4205827bbdaaa8761df75a71"
MODELOS = {"davinci": "Codex (code-davinci-002)", "codellama_13b_base": "Code Llama 13B",
           "starcoder2_15b": "StarCoder2 15B", "deepseekcoder_v2lite_base": "DeepSeek-Coder-V2 Lite"}
LING = {"java": "Java", "js": "JavaScript"}


def ids_amostra():
    pr = pd.read_parquet(DATA / "pull_request.parquet")
    repo = pd.read_parquet(DATA / "repository.parquet").rename(columns={"id": "repo_id"})
    df = pr.merge(repo, on="repo_id")
    return df[df["language"].isin(LANGS)].set_index("id")


def baixar():
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    ids = set(ids_amostra().index)

    def aidev(tabela, cols, destino, filtro=None):
        if (DATA / destino).exists():
            return
        caminho = f"datasets/{REPO}@{REVISION}/{tabela}.parquet"
        n = pq.ParquetFile(fs.open(caminho, "rb")).metadata.num_row_groups

        def grupo(i):
            t = pq.ParquetFile(fs.open(caminho, "rb", block_size=4 * 2**20)).read_row_group(i, columns=cols).to_pandas()
            t = t[t["pr_id"].isin(ids)]
            return t if filtro is None else t[t["event"].isin(filtro)]
        with ThreadPoolExecutor(8) as ex:
            pd.concat(ex.map(grupo, range(n)), ignore_index=True).to_parquet(DATA / destino, index=False)
        print("ok", destino, flush=True)

    def mpe(arg):
        lang, m = arg
        destino = DATA / f"multipl_e_{lang}_{m}.parquet"
        if destino.exists():
            return
        base = f"datasets/{MPE_REPO}@{MPE_REVISION}/humaneval.{lang}.{m}.0.2.reworded"
        t = pd.concat([pq.ParquetFile(fs.open(f, "rb")).read(columns=["problem", "statuses"]).to_pandas()
                       for f in fs.glob(base + "/*.parquet")])
        t["n"] = t["statuses"].map(len)
        t["c"] = t["statuses"].map(lambda s: sum(x == "OK" for x in s))
        for st in sorted({x for s in t["statuses"] for x in s}):
            t["st_" + st] = t["statuses"].map(lambda s: sum(x == st for x in s))
        t.drop(columns="statuses").to_parquet(destino, index=False)
        print("ok", destino.name, flush=True)

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(mpe, [(l, m) for l in LING for m in MODELOS]))
    aidev("pr_reviews", ["pr_id", "user", "user_type", "state", "submitted_at"], "pr_reviews_estado.parquet")
    aidev("pr_timeline", ["pr_id", "event", "actor", "created_at"], "pr_timeline_merge.parquet", {"merged", "closed"})
    if not (DATA / "pull_request_autor.parquet").exists():
        t = pq.ParquetFile(fs.open(f"datasets/{REPO}@{REVISION}/pull_request.parquet", "rb", block_size=4 * 2**20)).read(columns=["id", "user"]).to_pandas()
        t[t["id"].isin(ids)].to_parquet(DATA / "pull_request_autor.parquet", index=False)


def pass_at_k(n, c, k):
    """Estimador não enviesado de Chen et al. (2021): 1 - C(n-c, k) / C(n, k)."""
    if n - c < k:
        return 1.0
    return 1.0 - float(np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def passk():
    linhas = []
    for m, nome in MODELOS.items():
        for l, lang in LING.items():
            t = pd.read_parquet(DATA / f"multipl_e_{l}_{m}.parquet")
            r = {"Modelo": nome, "Linguagem": lang, "Problemas": len(t), "n min": t.n.min(), "n max": t.n.max(),
                 "Programas": int(t.n.sum())}
            for k in (1, 10):
                v = np.array([pass_at_k(n, c, k) for n, c in zip(t.n, t.c)])
                r[f"pass@{k} (%)"] = round(100 * v.mean(), 1)
                r[f"ic{k}"] = round(196 * v.std(ddof=1) / np.sqrt(len(v)), 1)
            r["Compila/interpreta (%)"] = round(100 * (1 - t["st_SyntaxError"].sum() / t.n.sum()), 1)
            r["Nunca resolvidos (%)"] = round(100 * (t.c == 0).mean(), 1)
            r.update({c: int(t[c].sum()) for c in t if c.startswith("st_")})
            linhas.append(r)
    q = pd.DataFrame(linhas)
    q.to_csv(OUT / "assertividade_pass_at_k.csv", index=False)
    print(q.T.to_string())


def humano():
    df = ids_amostra()
    df = df.join(pd.read_parquet(DATA / "pull_request_autor.parquet").set_index("id")["user"].rename("autor"))
    df["merged"] = df["merged_at"].notna()
    df["closed"] = df["state"] == "closed"
    rev = pd.read_parquet(DATA / "pr_reviews_estado.parquet")
    rev["submitted_at"] = pd.to_datetime(rev["submitted_at"], utc=True, errors="coerce")
    h = rev[rev["user_type"] != "Bot"].merge(df["autor"], left_on="pr_id", right_index=True)
    df["revisado"] = df.index.isin(h["pr_id"])
    df["revisado_outro"] = df.index.isin(h.loc[h["user"] != h["autor"], "pr_id"])
    for est in ("APPROVED", "CHANGES_REQUESTED", "COMMENTED"):
        df[est] = df.index.isin(h.loc[h["state"] == est, "pr_id"])
    ped = h[h.state == "CHANGES_REQUESTED"].groupby("pr_id").submitted_at.min()
    apr = h[h.state == "APPROVED"].groupby("pr_id").submitted_at.max()
    dep = (apr.reindex(ped.index) > ped)
    tl = pd.read_parquet(DATA / "pr_timeline_merge.parquet")
    df["quem"] = tl[tl.event == "merged"].drop_duplicates("pr_id", keep="last").set_index("pr_id")["actor"]
    # contas de automação: sufixo [bot], "-bot"/"robot" no nome ou contas do próprio agente
    robo = df["quem"].fillna("").str.contains(r"\[bot\]$|bot$|^Copilot$|^bors", case=False)
    df["tipo"] = np.select([~df.merged, df.quem.isna(), robo], ["não integrado", "sem registro", "automação"], "usuário")
    m, f, r = df[df.merged], df[df.closed], df[df.revisado]
    fr = f[f.revisado]
    linhas = []
    for nome, sel in [("Java", df.language == "Java"), ("JavaScript", df.language == "JavaScript"), ("Total", df.language.notna())]:
        M, R, FR, FN = m[sel.loc[m.index]], r[sel.loc[r.index]], fr[sel.loc[fr.index]], f[sel.loc[f.index] & ~f.revisado]
        U = M[M.tipo == "usuário"]
        linhas.append({"Linguagem": nome, "PRs integrados": len(M), "integrados por conta de usuário (%)": 100 * len(U) / len(M),
            "integrados por automação (%)": 100 * (M.tipo == "automação").mean(), "sem registro (%)": 100 * (M.tipo == "sem registro").mean(),
            "por usuário, sem revisão registrada (%)": 100 * (~U.revisado).mean(),
            "integrador é o autor do PR (%)": 100 * (U.quem == U.autor).mean(),
            "PRs revisados": len(R), "revisados por outra pessoa (%)": 100 * R.revisado_outro.mean(),
            "aprovação (%)": 100 * R.APPROVED.mean(), "pedido de mudança (%)": 100 * R.CHANGES_REQUESTED.mean(),
            "fechados revisados": len(FR), "integração, revisados (%)": 100 * FR.merged.mean(),
            "fechados não revisados": len(FN), "integração, não revisados (%)": 100 * FN.merged.mean(),
            "fechados com pedido": int(FR.CHANGES_REQUESTED.sum()),
            "integração, com pedido de mudança (%)": 100 * FR[FR.CHANGES_REQUESTED].merged.mean(),
            "integração, revisados sem pedido (%)": 100 * FR[~FR.CHANGES_REQUESTED].merged.mean(),
            "aprovado após pedido (%)": 100 * dep[dep.index.isin(R.index)].mean()})
    q = pd.DataFrame(linhas).set_index("Linguagem").round(1)
    q.to_csv(OUT / "participacao_humana.csv")
    print(q.T.to_string())
    for nome, base, a in (("revisão x integração", f, "revisado"), ("pedido de mudança x integração", fr, "CHANGES_REQUESTED")):
        ct = pd.crosstab(base[a], base.merged)
        chi2, p, gl, _ = stats.chi2_contingency(ct, correction=False)
        print(f"{nome}: qui-quadrado = {chi2:.1f}; gl = {gl}; p = {p:.1e}; V = {cramers_v(ct.values):.3f}; n = {len(base)}")
    g = r.groupby(["language", "agent"]).agg(n=("CHANGES_REQUESTED", "size"), pedido=("CHANGES_REQUESTED", "mean"))
    print(g.assign(pedido=(100 * g.pedido).round(1)).to_string())
    print("automação:", m[m.tipo == "automação"].quem.value_counts().to_dict())


def survey():
    """Perguntas AIHuman e AIFrustration (múltipla escolha) entre desenvolvedores profissionais."""
    d = pd.read_csv(DATA / "results.csv", usecols=["MainBranch", "AIHuman", "AIFrustration"])
    d = d[d["MainBranch"] == "I am a developer by profession"]
    linhas = []
    for col in ("AIHuman", "AIFrustration"):
        v = d[col].dropna()
        x = v.str.split(";").explode().str.strip().value_counts()
        for op, n in x.items():
            if n >= 100:
                pr = n / len(v)
                linhas.append({"Pergunta": col, "Resposta": op, "n": n, "Respondentes": len(v), "%": round(100 * pr, 1),
                               "margem (p.p.)": round(196 * np.sqrt(pr * (1 - pr) / len(v)), 1)})
    q = pd.DataFrame(linhas)
    q.to_csv(OUT / "survey_fator_humano.csv", index=False)
    print(q.to_string())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    alvo = sys.argv[1:] or ["baixar", "passk", "humano", "survey"]
    for a in alvo:
        {"baixar": baixar, "passk": passk, "humano": humano, "survey": survey}[a]()
