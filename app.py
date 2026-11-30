"""
app.py - Aplicação web (Streamlit) com o modelo de regras do CHARM
====================================================================
Grupo 5 - Mineração de Dados (UNITINS) - Daniel, Vladmir, Nedson, Paulo Henrique

Funcionalidades:
  1. Recomendador / inferência: o usuário informa as características que
     observou em um cogumelo e o sistema sugere, pelas regras, a classe
     provável (comestível/venenoso) e outras características esperadas.
  2. Dashboard de regras: filtros por item, atributo e métricas, tabela e
     gráficos (suporte, confiança, lift, leverage, conviction).
  3. Análise exploratória dos dados.
  4. Explicação do algoritmo e das métricas.

O modelo padrão vem de artifacts/model.json (gerado por train.py). Na barra
lateral é possível minerar de novo, ao vivo, com outros limiares.
"""

import json
import os

import pandas as pd
import plotly.express as px
import streamlit as st

from charm import CHARM, generate_rules, prune_redundant

BASE = os.path.dirname(os.path.abspath(__file__))
st.set_page_config(page_title="CHARM - Regras de Associação (Mushroom)", page_icon="🍄", layout="wide")


# ---------------------------------------------------------------------- #
# Carregamento do modelo e dos dados
# ---------------------------------------------------------------------- #
@st.cache_resource
def load_model():
    with open(os.path.join(BASE, "artifacts", "model.json"), encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_transactions(kept_items):
    """Transações já pré-processadas (mantém só os itens que sobraram)."""
    kept = set(kept_items)
    with open(os.path.join(BASE, "data", "mushroom.dat")) as f:
        return [[i for i in map(int, line.split()) if i in kept] for line in f if line.strip()]


@st.cache_data(show_spinner="Minerando itemsets fechados com CHARM...")
def mine(min_support, min_confidence, min_lift, kept_items):
    """Executa CHARM + geração de regras com os limiares escolhidos."""
    trans = load_transactions(kept_items)
    model = CHARM(min_support).fit(trans)
    rules = prune_redundant(generate_rules(model, min_confidence, min_lift))
    for r in rules:
        if r["conviction"] == float("inf"):
            r["conviction"] = None
    return rules, len(model.closed)


M = load_model()
ITEMS = {int(k): v for k, v in M["items"].items()}
LABEL = {i: v["label"] for i, v in ITEMS.items()}
ATTR = {i: v["attribute"] for i, v in ITEMS.items()}
CLASS_ITEMS = {i for i in ITEMS if ATTR[i] == "classe"}
P = M["params"]

# ---------------------------------------------------------------------- #
# Barra lateral: limiares (permite re-minerar)
# ---------------------------------------------------------------------- #
st.sidebar.header("⚙️ Parâmetros do CHARM")
min_sup = st.sidebar.slider("Suporte mínimo", 0.15, 0.60, float(P["min_support"]), 0.01,
                            help="Fração mínima de cogumelos que devem conter o itemset.")
min_conf = st.sidebar.slider("Confiança mínima", 0.50, 1.00, float(P["min_confidence"]), 0.01)
min_lift = st.sidebar.slider("Lift mínimo", 1.0, 3.0, 1.0, 0.05)

if (min_sup, min_conf) == (P["min_support"], P["min_confidence"]) and min_lift <= 1.0:
    RULES, N_CLOSED = M["rules"], M["n_closed"]
    st.sidebar.caption("Usando o modelo treinado (artifacts/model.json).")
else:
    RULES, N_CLOSED = mine(min_sup, min_conf, max(min_lift, 1.0001), tuple(sorted(ITEMS)))
    st.sidebar.caption("Modelo minerado novamente com os limiares acima.")
st.sidebar.metric("Itemsets fechados", N_CLOSED)
st.sidebar.metric("Regras não redundantes", len(RULES))
st.sidebar.markdown("---")
st.sidebar.markdown("**Grupo 5** · Daniel, Vladmir, Nedson, Paulo Henrique  \nMineração de Dados · UNITINS")


def fmt(items):
    return " + ".join(LABEL[i] for i in items)


def rules_df(rules):
    return pd.DataFrame([{
        "antecedente": fmt(r["antecedent"]), "consequente": fmt(r["consequent"]),
        "suporte": r["support"], "confiança": r["confidence"], "lift": r["lift"],
        "leverage": r["leverage"], "conviction": r["conviction"],
    } for r in rules])


NUM_COLS = {
    "suporte": st.column_config.NumberColumn(format="%.3f"),
    "confiança": st.column_config.NumberColumn(format="%.3f"),
    "lift": st.column_config.NumberColumn(format="%.2f"),
    "leverage": st.column_config.NumberColumn(format="%.3f"),
    "conviction": st.column_config.NumberColumn(format="%.2f", help="vazio = infinito (confiança 100%)"),
}

st.title("🍄 Regras de Associação com CHARM — Base Mushroom")
st.caption("Itemsets fechados frequentes (CHARM) → regras de associação → recomendação e dashboard")

tab_rec, tab_dash, tab_eda, tab_about = st.tabs(
    ["🔎 Recomendador (inferência)", "📊 Dashboard de regras", "📈 Análise exploratória", "ℹ️ Sobre o método"])

# ====================================================================== #
# 1) RECOMENDADOR
# ====================================================================== #
with tab_rec:
    st.subheader("Informe o que você observou no cogumelo")
    st.write("Assim como um carrinho de compras (*pão + manteiga → café*), aqui as características "
             "observadas são o \"carrinho\" e o sistema recomenda as características e a classe que "
             "costumam vir junto, segundo as regras mineradas.")

    attrs = list(dict.fromkeys(v["attribute"] for _, v in sorted(ITEMS.items()) if v["attribute"] != "classe"))
    by_attr = {a: [i for i in sorted(ITEMS) if ATTR[i] == a] for a in attrs}

    exemplos = {
        "(nenhum)": [],
        "Odor fétido + lamelas estreitas": ["odor = fétido", "tamanho das lamelas = estreito"],
        "Sem odor + caule afinado": ["odor = nenhum", "formato do caule = afinado"],
        "Caule sedoso + lamelas próximas": ["superfície do caule acima do anel = sedosa",
                                            "espaçamento das lamelas = próximo"],
    }
    ex = st.selectbox("Carregar um exemplo", list(exemplos))
    preset = {LABEL_ for LABEL_ in exemplos[ex]}

    cols = st.columns(3)
    selected = []
    for k, a in enumerate(attrs):
        opts = ["—"] + [ITEMS[i]["value"] for i in by_attr[a]]
        default = next((ITEMS[i]["value"] for i in by_attr[a] if LABEL[i] in preset), "—")
        v = cols[k % 3].selectbox(a, opts, index=opts.index(default), key=f"sel_{a}_{ex}")
        if v != "—":
            selected.append(next(i for i in by_attr[a] if ITEMS[i]["value"] == v))

    st.markdown("---")
    if not selected:
        st.info("Selecione ao menos uma característica para receber recomendações.")
    else:
        S = set(selected)
        chosen_attrs = {ATTR[i] for i in S}
        # Regras aplicáveis: antecedente contido no que foi observado e
        # consequente com itens de atributos ainda não informados.
        fired = [r for r in RULES if set(r["antecedent"]) <= S
                 and not any(ATTR[i] in chosen_attrs for i in r["consequent"])]
        # Agrega por item recomendado: melhor regra (confiança, depois lift)
        best = {}
        for r in fired:
            for i in r["consequent"]:
                key = (r["confidence"], r["lift"], r["support"])
                if i not in best or key > best[i][0]:
                    best[i] = (key, r)

        c1, c2 = st.columns([1, 2])
        with c1:
            st.markdown("#### Classe provável")
            cls = [(i, best[i][1]) for i in CLASS_ITEMS if i in best]
            if cls:
                i, r = max(cls, key=lambda x: (x[1]["confidence"], x[1]["lift"]))
                venenoso = "venenoso" in LABEL[i]
                (st.error if venenoso else st.success)(
                    f"**{ITEMS[i]['value'].upper()}** — confiança {r['confidence']:.1%}, lift {r['lift']:.2f}")
                st.caption(f"Regra: {fmt(r['antecedent'])} → {fmt(r['consequent'])} "
                           f"(suporte {r['support']:.1%})")
            else:
                st.warning("Nenhuma regra com a classe no consequente atinge os limiares para essas "
                           "características. Informe mais características ou reduza a confiança mínima.")
            st.caption("⚠️ Trabalho acadêmico: nunca use este sistema para decidir se um cogumelo real "
                       "é seguro para consumo.")
        with c2:
            st.markdown("#### Outras características recomendadas")
            recs = sorted(((i, r) for i, (_, r) in best.items() if i not in CLASS_ITEMS),
                          key=lambda x: (-x[1]["confidence"], -x[1]["lift"]))
            if recs:
                st.dataframe(pd.DataFrame([{
                    "recomendação": LABEL[i], "confiança": r["confidence"], "lift": r["lift"],
                    "suporte": r["support"], "regra usada": f"{fmt(r['antecedent'])} → {fmt(r['consequent'])}",
                } for i, r in recs[:15]]), hide_index=True, use_container_width=True, column_config=NUM_COLS)
            else:
                st.write("Nenhuma recomendação para essa combinação.")
        with st.expander(f"Ver as {len(fired)} regras disparadas"):
            if fired:
                st.dataframe(rules_df(sorted(fired, key=lambda r: -r["lift"])), hide_index=True,
                             use_container_width=True, column_config=NUM_COLS)

# ====================================================================== #
# 2) DASHBOARD DE REGRAS
# ====================================================================== #
with tab_dash:
    st.subheader("Dashboard de análise das regras")
    f1, f2, f3 = st.columns(3)
    item_opts = sorted(LABEL.values())
    lab2id = {v: k for k, v in LABEL.items()}
    f_ant = f1.multiselect("Item no antecedente", item_opts)
    f_con = f2.multiselect("Item no consequente", item_opts)
    f_cls = f3.selectbox("Classe no consequente", ["todas", "comestível", "venenoso", "apenas regras com classe"])
    g1, g2, g3 = st.columns(3)
    sort_by = g1.selectbox("Ordenar por", ["lift", "confiança", "suporte", "leverage", "conviction"])
    top_n = g2.slider("Nº de regras na tabela", 10, 500, 50, 10)
    max_len = g3.slider("Tamanho máximo do antecedente", 1, 3, 3)

    R = [r for r in RULES if len(r["antecedent"]) <= max_len
         and all(lab2id[x] in r["antecedent"] for x in f_ant)
         and all(lab2id[x] in r["consequent"] for x in f_con)]
    if f_cls != "todas":
        R = [r for r in R if any(i in CLASS_ITEMS and (f_cls == "apenas regras com classe" or f_cls in LABEL[i])
                                 for i in r["consequent"])]
    df = rules_df(R)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Regras filtradas", len(df))
    if len(df):
        k2.metric("Confiança média", f"{df['confiança'].mean():.1%}")
        k3.metric("Lift médio", f"{df['lift'].mean():.2f}")
        k4.metric("Suporte médio", f"{df['suporte'].mean():.1%}")
        key = {"confiança": "confiança"}.get(sort_by, sort_by)
        df_sorted = df.sort_values(key, ascending=False, na_position="first" if key == "conviction" else "last")
        st.dataframe(df_sorted.head(top_n), hide_index=True, use_container_width=True, column_config=NUM_COLS)
        st.download_button("⬇️ Baixar regras filtradas (CSV)", df_sorted.to_csv(index=False).encode("utf-8-sig"),
                           "regras_charm.csv", "text/csv")

        c1, c2 = st.columns(2)
        fig = px.scatter(df, x="suporte", y="confiança", color="lift", hover_data=["antecedente", "consequente"],
                         color_continuous_scale="Viridis", title="Suporte × confiança (cor = lift)")
        fig.update_traces(marker=dict(size=6, opacity=0.7))
        c1.plotly_chart(fig, use_container_width=True)
        fig = px.histogram(df, x="lift", nbins=40, title="Distribuição do lift")
        c2.plotly_chart(fig, use_container_width=True)

        top = df.sort_values(["lift", "suporte"], ascending=False).head(15).copy()
        top["regra"] = top["antecedente"].str.slice(0, 70) + " → " + top["consequente"].str.slice(0, 50)
        fig = px.bar(top[::-1], x="lift", y="regra", orientation="h", color="confiança",
                     color_continuous_scale="Blues", title="15 regras com maior lift")
        fig.update_layout(height=520, yaxis_title=None)
        st.plotly_chart(fig, use_container_width=True)

        cons_count = pd.Series([LABEL[i] for r in R for i in r["consequent"]]).value_counts().head(15)
        fig = px.bar(x=cons_count.values[::-1], y=cons_count.index[::-1], orientation="h",
                     title="Itens mais frequentes nos consequentes", labels={"x": "nº de regras", "y": ""})
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Nenhuma regra com esses filtros.")

# ====================================================================== #
# 3) ANÁLISE EXPLORATÓRIA
# ====================================================================== #
with tab_eda:
    E = M["eda"]
    st.subheader("Análise exploratória da base Mushroom (FIMI)")
    a, b, c, d = st.columns(4)
    a.metric("Transações (cogumelos)", f"{E['n_transactions']:,}".replace(",", "."))
    b.metric("Itens distintos", E["n_distinct_items"])
    c.metric("Atributos originais (UCI)", E["n_attributes_uci"])
    d.metric("Itens por transação", int(E["items_per_transaction"]["mean"]))
    a, b, c, d = st.columns(4)
    a.metric("Valores ausentes", f"{E['missing_values']['count']} ({E['missing_values']['pct']:.1%})")
    b.metric("Transações duplicadas", E["duplicated_transactions"])
    c.metric("Itens após pré-processamento", E["preprocessing"]["n_items_after"])
    d.metric("Itemsets fechados / frequentes (20%)",
             f"{M['compression'][-1]['closed']} / {M['compression'][-1]['frequent']}")

    c1, c2 = st.columns(2)
    top = pd.DataFrame(E["top_items"], columns=["item", "frequência", "suporte"]).head(20)
    fig = px.bar(top[::-1], x="suporte", y="item", orientation="h", title="20 itens mais frequentes")
    fig.update_layout(height=520, yaxis_title=None)
    c1.plotly_chart(fig, use_container_width=True)
    cd = pd.DataFrame(list(E["class_distribution"].items()), columns=["classe", "quantidade"])
    c2.plotly_chart(px.pie(cd, names="classe", values="quantidade", title="Distribuição da classe",
                           color_discrete_sequence=["#c0392b", "#27ae60"]), use_container_width=True)
    comp = pd.DataFrame(M["compression"]).melt("min_support", var_name="tipo", value_name="quantidade")
    fig = px.line(comp, x="min_support", y="quantidade", color="tipo", markers=True, log_y=True,
                  title="Itemsets frequentes × fechados por suporte mínimo")
    fig.update_xaxes(autorange="reversed")
    c2.plotly_chart(fig, use_container_width=True)

    st.image(os.path.join(BASE, "artifacts", "figs", "cooccurrence_heatmap.png"),
             caption="Heatmap de coocorrência dos 15 itens mais frequentes")
    with st.expander("Inconsistências e tratamento realizado"):
        st.markdown(f"""
- **Valores ausentes:** `{E['missing_values']['item']}` aparece em {E['missing_values']['count']} cogumelos
  (o `?` da base original). O item foi **removido** — ausência não é característica do cogumelo.
- **Item constante:** {', '.join(E['constant_items'])} está em 100% das transações → **removido**
  (gera apenas regras triviais com lift = 1).
- **Itens raros (< 1%):** {len(E['rare_items'])} itens removidos — jamais atingiriam o suporte mínimo.
- **Itens idênticos** (aparecem exatamente nas mesmas transações): {'; '.join(' = '.join(g) for g in E['identical_items'])}.
- **Duplicidades:** {E['duplicated_transactions']} transações duplicadas.
- **Padronização de nomes:** os códigos numéricos (1–119) foram traduzidos para `atributo = valor` em português.
""")

# ====================================================================== #
# 4) SOBRE
# ====================================================================== #
with tab_about:
    st.subheader("CHARM — Closed Association Rule Mining")
    st.markdown(f"""
**CHARM** (Zaki & Hsiao, 2002) minera apenas os **itemsets fechados frequentes**: itemsets que não têm
nenhum superconjunto com o mesmo suporte. Eles representam *sem perda* todos os itemsets frequentes — com
suporte mínimo de 20% a base tem **{M['compression'][-1]['frequent']:,}** itemsets frequentes, mas apenas
**{M['compression'][-1]['closed']:,}** fechados.

Por que ele é adequado à Mushroom: a base é **densa** (cada cogumelo tem ~22 itens e muitos atributos são
correlacionados), então o número de itemsets frequentes explode; o CHARM usa formato vertical (tidsets),
busca em profundidade e 4 propriedades de poda que pulam itemsets não fechados.

| Métrica | Fórmula | Interpretação |
|---|---|---|
| Suporte | P(A ∪ B) | Frequência com que a regra aparece na base |
| Confiança | P(B \\| A) | Dado A, a probabilidade de B |
| Lift | conf / P(B) | >1 associação positiva; =1 independência |
| Leverage | P(A∪B) − P(A)P(B) | Quanto a coocorrência excede o esperado |
| Conviction | (1 − P(B)) / (1 − conf) | ∞ quando a regra nunca falha |

**Limiares do modelo:** suporte ≥ {P['min_support']:.0%}, confiança ≥ {P['min_confidence']:.0%}, lift > 1,
antecedente com até 3 itens e consequente com até 2. Regras redundantes (com uma versão mais geral de
confiança igual ou maior) são descartadas.

**Fonte dos dados:** [FIMI Repository](https://fimi.uantwerpen.be/data/) — `mushroom.dat`, derivado da
base *UCI Mushroom* (Schlimmer, 1987).
""")
