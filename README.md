# Reprodução das análises do TCC

**Ferramentas de IA para Programação: produtividade, integração de código e confiança dos desenvolvedores**
Centro Universitário Maurício de Nassau (UNINASSAU), Engenharia da Computação, 2026.
Autores: Evânnio Barbosa Maia de Sant'Ana Jr., Gabriel César Ferreira Guimarães e Guilherme Marinho Leopoldino Jesus Silva. Orientador: Prof. João Ferreira da Silva Júnior.

Este repositório reproduz os Quadros 5 a 11 e as Figuras 1 a 3 do trabalho a partir de dados públicos em versões fixas.

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Evannioti/tcc-impacto-ia-programacao/blob/main/reproducao_tcc.ipynb)

## Dados

| Fonte | Versão fixada | O que é baixado |
|---|---|---|
| AIDev (Li; Zhang; Hassan, 2026), subconjunto AIDev-pop | `hao-li/AIDev` no Hugging Face, revisão `b8dc67df93e7c11f6f20c84129db7232eb1ec253` (dados da versão 5 publicados no commit `c81e9b18b6d0418d51d350556c491288adf94dab`) | só as colunas usadas de `pull_request`, `repository`, `pr_reviews` e `pr_commit_details` (cerca de 280 MB) |
| Stack Overflow Developer Survey 2025 | `StackExchange/Survey`, commit `6ae2209cd35a55e92739ba82f7887fb86807a069`, `packages/archive/2025/results.csv` (SHA-256 `2d1f6530…aa2baa`) | `results.csv` (141 MB) |
| MultiPL-E (Cassano et al., 2023), execuções publicadas | `nuprl/MultiPL-E-completions` no Hugging Face, revisão `64df476ca24ffa9e4205827bbdaaa8761df75a71` | `problem` e `statuses` de quatro modelos em Java e JavaScript |

Os dados ficam em `data/`, que não vai para o repositório.

## Como executar

Python 3.12:

```bash
pip install -r requirements.txt
python aidev_analysis.py          # Etapa 2: Quadros 5 a 8, testes estatísticos, Figuras 1 e 2
python survey_analysis.py         # Etapa 3: Quadro 10, Figura 3
python assertividade_analysis.py  # Análise complementar: Quadros 9 e 11 e perguntas sobre ajuda humana
```

Ou abra `reproducao_tcc.ipynb` no Google Colab. A primeira execução leva de 5 a 15 minutos, conforme a conexão; as seguintes usam a cópia local em `data/`.

## Saídas

- `resultados/`: quadros em CSV e `testes_estatisticos.txt` (qui-quadrado com V de Cramér, Kruskal-Wallis e comparações par a par com correção de Bonferroni).
- `figuras/`: Figuras 1 a 3 em PNG.

Os nomes dos arquivos em `resultados/` seguem a numeração anterior à defesa. Correspondência com a versão final:

| Arquivo | Quadro na versão final |
|---|---|
| `quadro4_…` a `quadro7_…` | Quadros 5 a 8 |
| `participacao_humana.csv` | Quadro 9 |
| `quadro8_…` | Quadro 10 |
| `assertividade_pass_at_k.csv` | Quadro 11 |
| `survey_fator_humano.csv` | texto da Seção 4.3 |

## Definições

As mesmas do Apêndice A do TCC:

- **PR fechado**: `state` igual a `closed`. **PR integrado**: `merged_at` preenchido. **Taxa de integração**: integrados entre os fechados.
- **Tempo até o merge**: `merged_at − created_at`, em horas, para os PRs integrados.
- **Primeira revisão humana**: menor `submitted_at` entre as revisões com `user_type` diferente de `Bot`.
- **Tamanho**: soma de `additions` e `deletions` de todos os arquivos de todos os commits; arquivos distintos; commits (`sha`) distintos.
- **PR com arquivo identificado como teste**: algum arquivo casa com `(^|/)(tests?|__tests__|specs?)/|\.(test|spec)\.[jt]sx?$|(Test|Tests|IT)\.java$`. O indicador não verifica execução, aprovação nem cobertura dos testes.
- **Linguagem**: campo `language` do repositório (Java ou JavaScript). Grupos com menos de 30 PRs (Devin em Java, 11 PRs) ficam fora dos testes estatísticos.
- **Levantamento**: profissionais = `MainBranch` igual a “I am a developer by profession”; Java e JavaScript pelo valor exato em `LanguageHaveWorkedWith`; cada indicador usa como denominador quem respondeu à pergunta.

## Verificação

Em 06/12/2026, a execução reproduziu exatamente os valores do TCC: 23.419 PRs (23.408 nos testes), todas as células dos Quadros 5 a 8 e 10, as estatísticas qui-quadrado, V de Cramér e H de Kruskal-Wallis, e o p ajustado de 0,0002 entre Claude Code e GitHub Copilot no tempo até o merge em Java.

## Licenças

O AIDev é distribuído sob CC BY 4.0. Os dados do Stack Overflow Developer Survey seguem a licença indicada pelo Stack Overflow no repositório de origem. O código deste repositório pode ser reutilizado com citação do trabalho.
