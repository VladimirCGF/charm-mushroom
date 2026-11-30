"""
train.py - Pipeline completo: EDA -> pré-processamento -> CHARM -> regras
==========================================================================
Grupo 5 - Mineração de Dados (UNITINS) - Algoritmo CHARM / Dataset Mushroom

Saídas (pasta artifacts/):
  model.json          -> dicionário de itens, itemsets fechados, regras e EDA
  rules.csv           -> todas as regras (para abrir no Excel)
  closed_itemsets.csv -> itemsets fechados frequentes
  figs/*.png          -> gráficos usados no relatório

Uso:  python train.py [--min-support 0.2] [--min-confidence 0.9]
"""

import argparse
import json
import os
import time
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from charm import CHARM, generate_rules, prune_redundant, support_count  # noqa: E402
from item_mapping import build_mapping  # noqa: E402

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "artifacts")
FIGS = os.path.join(OUT, "figs")

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 9})
COLOR = "#2a6f97"


def load():
    """Lê o mushroom.dat (FIMI) e a base original UCI (para os nomes)."""
    with open(os.path.join(DATA, "mushroom.dat")) as f:
        trans = [list(map(int, line.split())) for line in f if line.strip()]
    with open(os.path.join(DATA, "agaricus-lepiota.data")) as f:
        uci = [line.strip().split(",") for line in f if line.strip()]
    return trans, uci


def count_frequent_itemsets(item_tidsets, min_count):
    """Conta TODOS os itemsets frequentes (busca vertical simples, estilo
    Eclat). Usado apenas para mostrar a compressão obtida pelo CHARM."""
    items = sorted((i for i, t in item_tidsets.items() if t.bit_count() >= min_count),
                   key=lambda i: item_tidsets[i].bit_count())

    def rec(prefix_nodes):
        total = 0
        for k, (_, t) in enumerate(prefix_nodes):
            total += 1
            nxt = []
            for _, t2 in prefix_nodes[k + 1:]:
                tt = t & t2
                if tt.bit_count() >= min_count:
                    nxt.append((None, tt))
            if nxt:
                total += rec(nxt)
        return total

    return rec([(i, item_tidsets[i]) for i in items])


def main(min_support, min_confidence, min_lift):
    os.makedirs(FIGS, exist_ok=True)
    trans_raw, uci = load()
    mapping = build_mapping(trans_raw, uci)
    label = {i: m["label"] for i, m in mapping.items()}
    n = len(trans_raw)

    # ================================================================ #
    # 1) ANÁLISE EXPLORATÓRIA
    # ================================================================ #
    freq = Counter(i for t in trans_raw for i in t)
    lens = [len(t) for t in trans_raw]
    dup = n - len({tuple(sorted(t)) for t in trans_raw})
    missing_item = next(i for i, m in mapping.items() if m["value"] == "AUSENTE")
    constant_items = [i for i, c in freq.items() if c == n]
    rare_threshold = 0.01
    rare_items = [i for i, c in freq.items() if c / n < rare_threshold]
    # pares perfeitamente correlacionados (mesmas transações)
    rows_of = {}
    for r, t in enumerate(trans_raw):
        for i in t:
            rows_of.setdefault(i, []).append(r)
    groups = {}
    for i, rows in rows_of.items():
        groups.setdefault(tuple(rows), []).append(i)
    identical = [[label[i] for i in g] for g in groups.values() if len(g) > 1]

    eda = {
        "n_transactions": n,
        "n_distinct_items": len(freq),
        "n_attributes_uci": len(uci[0]),
        "items_per_transaction": {"min": min(lens), "max": max(lens), "mean": float(np.mean(lens))},
        "duplicated_transactions": dup,
        "missing_values": {"item": label[missing_item], "count": freq[missing_item],
                           "pct": freq[missing_item] / n},
        "constant_items": [label[i] for i in constant_items],
        "rare_items": sorted([[label[i], freq[i]] for i in rare_items], key=lambda x: x[1]),
        "identical_items": identical,
        "class_distribution": {label[i]: freq[i] for i in mapping if mapping[i]["attribute"] == "classe"},
        "top_items": [[label[i], c, c / n] for i, c in freq.most_common(25)],
    }

    # Gráfico 1: 20 itens mais frequentes
    top = freq.most_common(20)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.barh([label[i] for i, _ in top][::-1], [c / n for _, c in top][::-1], color=COLOR)
    ax.set_xlabel("suporte (fração das transações)")
    ax.set_title("20 itens mais frequentes (antes do pré-processamento)")
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "top_items.png")); plt.close(fig)

    # Gráfico 2: distribuição do suporte dos 119 itens
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.hist([c / n for c in freq.values()], bins=20, color=COLOR, edgecolor="white")
    ax.axvline(min_support, color="#c0392b", ls="--", label=f"suporte mínimo = {min_support:.0%}")
    ax.set_xlabel("suporte do item"); ax.set_ylabel("nº de itens"); ax.legend()
    ax.set_title("Distribuição do suporte dos itens")
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "item_support_hist.png")); plt.close(fig)

    # Gráfico 3: valores distintos por atributo
    attr_vals = Counter(m["attribute"] for m in mapping.values())
    attrs = list(dict.fromkeys(m["attribute"] for _, m in sorted(mapping.items())))
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.barh(attrs[::-1], [attr_vals[a] for a in attrs][::-1], color=COLOR)
    ax.set_xlabel("nº de valores distintos (itens)")
    ax.set_title("Itens gerados por atributo original")
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "values_per_attribute.png")); plt.close(fig)

    # ================================================================ #
    # 2) PRÉ-PROCESSAMENTO
    # ================================================================ #
    # (a) remove o item que representa valor AUSENTE (raiz do caule = '?')
    # (b) remove itens constantes (tipo do véu = parcial está em 100%):
    #     não carregam informação e geram regras triviais com lift = 1
    # (c) remove itens raros (< 1%): nunca atingiriam o suporte mínimo e
    #     poluem o recomendador
    # (d) mantém duplicatas: cada linha é um cogumelo observado distinto
    drop = {missing_item, *constant_items, *rare_items}
    trans = [[i for i in t if i not in drop] for t in trans_raw]
    lens_clean = [len(t) for t in trans]
    eda["preprocessing"] = {
        "removed_items": [label[i] for i in sorted(drop)],
        "n_items_after": len({i for t in trans for i in t}),
        "items_per_transaction_after": {"min": min(lens_clean), "max": max(lens_clean),
                                        "mean": float(np.mean(lens_clean))},
    }

    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    vals, cnts = np.unique(lens_clean, return_counts=True)
    ax.bar(vals, cnts, color=COLOR)
    ax.set_xticks(vals); ax.set_xlabel("itens por transação"); ax.set_ylabel("nº de transações")
    ax.set_title("Itens por transação (após pré-processamento)")
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "items_per_transaction.png")); plt.close(fig)

    # Gráfico 4: heatmap de coocorrência (15 itens mais frequentes, sem o constante)
    top15 = [i for i, _ in Counter(i for t in trans for i in t).most_common(15)]
    onehot = np.zeros((n, len(top15)), dtype=np.int32)
    pos = {i: k for k, i in enumerate(top15)}
    for r, t in enumerate(trans):
        for i in t:
            if i in pos:
                onehot[r, pos[i]] = 1
    co = onehot.T @ onehot / n
    fig, ax = plt.subplots(figsize=(8, 6.8))
    im = ax.imshow(co, cmap="Blues", vmin=0, vmax=1)
    short = [label[i].replace("superfície", "sup.").replace(" do caule", " caule") for i in top15]
    ax.set_xticks(range(len(top15))); ax.set_xticklabels(short, rotation=75, ha="right", fontsize=7)
    ax.set_yticks(range(len(top15))); ax.set_yticklabels(short, fontsize=7)
    for a in range(len(top15)):
        for b in range(len(top15)):
            ax.text(b, a, f"{co[a, b]:.2f}", ha="center", va="center", fontsize=5.5,
                    color="white" if co[a, b] > 0.6 else "black")
    fig.colorbar(im, fraction=0.04, label="suporte conjunto")
    ax.set_title("Coocorrência (suporte do par) - 15 itens mais frequentes")
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "cooccurrence_heatmap.png")); plt.close(fig)

    # ================================================================ #
    # 3) MINERAÇÃO COM CHARM
    # ================================================================ #
    t0 = time.time()
    model = CHARM(min_support).fit(trans)
    t_charm = time.time() - t0
    closed = model.closed_itemsets()
    assert all(model.is_closed(x) for x, _ in closed), "itemset não fechado encontrado!"

    # Comparação: itemsets frequentes x fechados em vários limiares
    compression = []
    for ms in [0.6, 0.5, 0.4, 0.3, 0.25, 0.2]:
        mc = int(round(ms * n))
        m2 = CHARM(ms).fit(trans)
        n_freq = count_frequent_itemsets(m2.item_tidsets, mc)
        compression.append({"min_support": ms, "frequent": n_freq, "closed": len(m2.closed)})
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    xs = [c["min_support"] for c in compression]
    ax.plot(xs, [c["frequent"] for c in compression], "o-", color="#c0392b", label="itemsets frequentes")
    ax.plot(xs, [c["closed"] for c in compression], "o-", color=COLOR, label="itemsets fechados (CHARM)")
    ax.set_yscale("log"); ax.invert_xaxis(); ax.set_xlabel("suporte mínimo"); ax.set_ylabel("quantidade (log)")
    ax.set_title("Compressão obtida pelos itemsets fechados"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "compression.png")); plt.close(fig)

    size_dist = Counter(len(x) for x, _ in closed)
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ks = sorted(size_dist)
    ax.bar(ks, [size_dist[k] for k in ks], color=COLOR)
    ax.set_xlabel("tamanho do itemset fechado"); ax.set_ylabel("quantidade"); ax.set_xticks(ks)
    ax.set_title(f"Itemsets fechados por tamanho (suporte mínimo {min_support:.0%})")
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "closed_sizes.png")); plt.close(fig)

    # ================================================================ #
    # 4) GERAÇÃO E AVALIAÇÃO DAS REGRAS
    # ================================================================ #
    t0 = time.time()
    rules_all = generate_rules(model, min_confidence=min_confidence, min_lift=min_lift)
    rules = prune_redundant(rules_all)
    t_rules = time.time() - t0
    rules.sort(key=lambda r: (-r["lift"], -r["confidence"], -r["support"]))

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    sc = ax.scatter([r["support"] for r in rules], [r["confidence"] for r in rules],
                    c=[r["lift"] for r in rules], cmap="viridis", s=8, alpha=0.7)
    fig.colorbar(sc, label="lift")
    ax.set_xlabel("suporte"); ax.set_ylabel("confiança")
    ax.set_title(f"{len(rules)} regras não redundantes: suporte x confiança")
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "rules_scatter.png")); plt.close(fig)

    # Regras com a CLASSE no consequente (comestível / venenoso)
    class_rules = [r for r in rules if any(mapping[i]["attribute"] == "classe" for i in r["consequent"])
                   and len(r["consequent"]) == 1]
    class_rules.sort(key=lambda r: (-r["confidence"], -r["support"]))

    # ================================================================ #
    # 5) EXPORTAÇÃO
    # ================================================================ #
    def fmt(items):
        return " + ".join(label[i] for i in items)

    def safe(x):
        return None if x == float("inf") else round(x, 6)

    df = pd.DataFrame([{
        "antecedente": fmt(r["antecedent"]), "consequente": fmt(r["consequent"]),
        "suporte": r["support"], "confianca": r["confidence"], "lift": r["lift"],
        "leverage": r["leverage"], "conviction": r["conviction"]} for r in rules])
    df.to_csv(os.path.join(OUT, "rules.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame([{"itemset": fmt(x), "tamanho": len(x), "suporte": s} for x, s in closed]) \
        .to_csv(os.path.join(OUT, "closed_itemsets.csv"), index=False, encoding="utf-8-sig")

    kept_items = sorted({i for t in trans for i in t})
    out = {
        "params": {"algorithm": "CHARM", "min_support": min_support,
                   "min_confidence": min_confidence, "min_lift": min_lift,
                   "max_antecedent": 3, "max_consequent": 2},
        "timing": {"charm_seconds": t_charm, "rules_seconds": t_rules},
        "items": {str(i): mapping[i] | {"support": freq[i] / n} for i in kept_items},
        "eda": eda,
        "compression": compression,
        "n_closed": len(closed),
        "n_rules_before_pruning": len(rules_all),
        "n_rules": len(rules),
        "closed_itemsets": [{"items": x, "support": s} for x, s in closed],
        "rules": [{"antecedent": r["antecedent"], "consequent": r["consequent"],
                   "support": round(r["support"], 6), "confidence": round(r["confidence"], 6),
                   "lift": round(r["lift"], 6), "leverage": round(r["leverage"], 6),
                   "conviction": safe(r["conviction"])} for r in rules],
        "class_rules_top": [{"antecedent": fmt(r["antecedent"]), "consequent": fmt(r["consequent"]),
                             "support": r["support"], "confidence": r["confidence"], "lift": r["lift"],
                             "leverage": r["leverage"], "conviction": safe(r["conviction"])}
                            for r in class_rules[:15]],
    }
    with open(os.path.join(OUT, "model.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)

    print(f"Transações: {n} | itens: {len(freq)} -> {len(kept_items)} após pré-processamento")
    print(f"CHARM (minsup={min_support}): {len(closed)} itemsets fechados em {t_charm:.2f}s")
    print(f"Regras: {len(rules_all)} geradas -> {len(rules)} não redundantes ({t_rules:.2f}s)")
    print("Compressão:", compression)
    print("\nTop 10 regras por lift:")
    print(df.head(10).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-support", type=float, default=0.20)
    ap.add_argument("--min-confidence", type=float, default=0.90)
    ap.add_argument("--min-lift", type=float, default=1.0001)
    a = ap.parse_args()
    main(a.min_support, a.min_confidence, a.min_lift)
