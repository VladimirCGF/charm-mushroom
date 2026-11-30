"""make_report.py - Gera o relatório técnico em PDF a partir de artifacts/."""
import json
import os
import sys

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

BASE = os.path.dirname(os.path.abspath(__file__))
A = os.path.join(BASE, "artifacts")
M = json.load(open(os.path.join(A, "model.json"), encoding="utf-8"))
E = M["eda"]
LABEL = {int(k): v["label"] for k, v in M["items"].items()}
DOCKER = sys.argv[1] if len(sys.argv) > 1 else "https://hub.docker.com/r/vladimircoutinho/charm-mushroom"
GITHUB = sys.argv[2] if len(sys.argv) > 2 else "https://github.com/VladimirCGF/charm-mushroom"
RENDER = sys.argv[3] if len(sys.argv) > 3 else "(link do Render)"

ss = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=15, textColor=colors.HexColor("#1d3557"))
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12, textColor=colors.HexColor("#2a6f97"))
B = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.5, leading=13.5, alignment=4)
SM = ParagraphStyle("sm", parent=B, fontSize=7.5, leading=9.5, alignment=0)
story = []


def p(t, s=B):
    story.append(Paragraph(t, s))


def img(name, w=16):
    from reportlab.lib.utils import ImageReader
    path = os.path.join(A, "figs", name)
    iw, ih = ImageReader(path).getSize()
    story.append(Image(path, width=w * cm, height=w * cm * ih / iw))
    story.append(Spacer(1, 6))


def table(rows, widths, font=7.5):
    t = Table([[Paragraph(str(c), SM) for c in r] for r in rows], colWidths=[w * cm for w in widths], repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dbe9f4")),
                           ("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"), ("FONTSIZE", (0, 0), (-1, -1), font)]))
    story.append(t)
    story.append(Spacer(1, 8))


P = M["params"]
comp = M["compression"]
p("Relatório Técnico — Regras de Associação com CHARM na base Mushroom", H1)
p("<b>Curso:</b> Sistemas de Informação — Mineração de Dados (UNITINS)<br/>"
  "<b>Grupo 5:</b> Daniel, Vladmir, Nedson, Paulo Henrique<br/>"
  f"<b>Docker Hub:</b> {DOCKER}<br/><b>Código-fonte:</b> {GITHUB}<br/><b>Aplicação em nuvem:</b> {RENDER}")

p("1. Descrição do problema", H2)
p("O objetivo é descobrir padrões de coocorrência entre as características morfológicas de cogumelos e usá-los em "
  "uma aplicação web que (a) funciona como <b>sistema de recomendação baseado em regras</b> — o usuário informa as "
  "características observadas e o sistema sugere a classe provável (comestível/venenoso) e outras características "
  "esperadas — e (b) oferece um <b>dashboard</b> com as regras mais relevantes, suas métricas, filtros e gráficos. "
  "O algoritmo designado ao grupo foi o <b>CHARM</b>, que minera itemsets fechados frequentes.")

p("2. Dataset", H2)
p(f"<b>Origem:</b> FIMI Repository (fimi.uantwerpen.be/data, arquivo <i>mushroom.dat</i>), versão transacional da base "
  f"UCI Mushroom (Schlimmer, 1987), com amostras hipotéticas de 23 espécies de cogumelos das famílias Agaricus e Lepiota. "
  f"<b>Registros:</b> {E['n_transactions']} transações (uma por cogumelo). <b>Atributos:</b> {E['n_attributes_uci']} "
  f"atributos categóricos originais (classe + 22 características como odor, cor das lamelas, formato do caule, habitat), "
  f"codificados em <b>{E['n_distinct_items']} itens</b> (cada par atributo=valor vira um item numerado). "
  "Como o FIMI não publica o dicionário dos códigos, ele foi reconstruído cruzando as linhas com a base UCI.")
p("<b>Por que é adequado:</b> cada cogumelo é uma \"cesta\" de características; regras do tipo "
  "<i>odor = fétido → classe = venenoso</i> são exatamente o tipo de padrão que regras de associação descobrem. "
  "A base é densa (todas as transações têm 23 itens) e fortemente correlacionada, cenário em que itemsets fechados "
  "trazem grande ganho.")

p("3. Análise exploratória", H2)
mv = E["missing_values"]
p(f"Transações: <b>{E['n_transactions']}</b>; itens distintos: <b>{E['n_distinct_items']}</b>; itens por transação: "
  f"<b>{E['items_per_transaction']['min']}</b> (constante). Classe: {E['class_distribution']}. "
  f"Valores ausentes: <b>{mv['count']} ({mv['pct']:.1%})</b> no atributo raiz do caule (o <i>?</i> da base original). "
  f"Transações duplicadas: <b>{E['duplicated_transactions']}</b>. Item constante (100%): {', '.join(E['constant_items'])}. "
  f"Itens raros (&lt; 1%): {len(E['rare_items'])}. Inconsistência/redundância: grupos de itens que aparecem exatamente "
  "nas mesmas transações — " + "; ".join(" = ".join(g) for g in E["identical_items"]) + ".")
img("top_items.png", 14)
img("item_support_hist.png", 12)
img("cooccurrence_heatmap.png", 14)
rows = [["Item", "Frequência", "Suporte"]] + [[a, b, f"{c:.1%}"] for a, b, c in E["top_items"][:12]]
table(rows, [9, 3, 3])

p("4. Pré-processamento", H2)
pr = E["preprocessing"]
p("(1) Tradução dos códigos numéricos para <i>atributo = valor</i> em português (padronização de nomes); "
  "(2) remoção do item que representa valor ausente; (3) remoção do item constante <i>tipo do véu = parcial</i> "
  "(sempre presente, gera apenas regras triviais de lift 1); (4) remoção dos itens raros com suporte &lt; 1%; "
  "(5) duplicidades: nenhuma encontrada; (6) conversão para formato <b>vertical</b> (cada item → tidset, "
  "representado como bitset), que é a entrada do CHARM — equivalente a um one-hot encoding por coluna. "
  f"Resultado: {pr['n_items_after']} itens, de {pr['items_per_transaction_after']['min']} a "
  f"{pr['items_per_transaction_after']['max']} itens por transação.")
img("items_per_transaction.png", 11)

p("5. Algoritmo: justificativa do CHARM", H2)
p("O CHARM (Zaki &amp; Hsiao, 2002) encontra apenas os <b>itemsets fechados frequentes</b> — itemsets sem superconjunto "
  "de mesmo suporte. Eles são uma representação compacta e sem perdas de todos os frequentes. O algoritmo foi "
  "implementado do zero em Python (<i>charm.py</i>): busca em profundidade na árvore IT (itemset × tidset), "
  "interseção de tidsets por operação de bits e as quatro propriedades de poda: (1) t(Xi)=t(Xj) → une e remove Xj; "
  "(2) t(Xi)⊂t(Xj) → Xi absorve Xj; (3) t(Xi)⊃t(Xj) → remove Xj e gera filho; (4) caso geral → gera filho; "
  "seguidas da checagem de subsunção via hash do tidset. Cada itemset retornado foi validado por definição "
  "(nenhum item extra está em todas as suas transações).")
rows = [["Suporte mínimo", "Itemsets frequentes", "Itemsets fechados (CHARM)", "Redução"]] + \
    [[f"{c['min_support']:.0%}", c["frequent"], c["closed"], f"{1 - c['closed'] / c['frequent']:.0%}"] for c in comp]
table(rows, [3.5, 4, 4.5, 3])
img("compression.png", 12)
img("closed_sizes.png", 11)

p("6. Métricas e limiares", H2)
table([["Métrica", "Fórmula", "Significado"],
       ["Suporte", "P(A∪B)", "Frequência da regra na base; alto suporte = padrão comum"],
       ["Confiança", "sup(A∪B)/sup(A)", "Probabilidade de B dado A"],
       ["Lift", "conf/sup(B)", "&gt;1 associação positiva, =1 independência, &lt;1 negativa"],
       ["Leverage", "sup(A∪B) − sup(A)·sup(B)", "Excesso de coocorrência sobre o esperado sob independência"],
       ["Conviction", "(1−sup(B))/(1−conf)", "Quanto a regra erraria se A e B fossem independentes; ∞ = nunca falha"]],
      [2.5, 4.5, 9])
p(f"<b>Limiares:</b> suporte ≥ {P['min_support']:.0%} ({int(P['min_support'] * E['n_transactions'])} cogumelos), "
  f"confiança ≥ {P['min_confidence']:.0%}, lift &gt; 1, antecedente ≤ 3 itens e consequente ≤ 2. "
  "<b>Por quê:</b> a base é densa — abaixo de 20% o número de itemsets cresce explosivamente (gráfico de compressão) "
  "com regras cada vez mais específicas; 20% ainda captura as regras sobre a classe (p.ex. odor = fétido, suporte 26,6%). "
  "Confiança de 90% foi escolhida porque o domínio (segurança alimentar) exige regras muito confiáveis; o lift &gt; 1 "
  "descarta associações que ocorrem só por acaso. Regras redundantes (que têm versão mais geral com confiança igual "
  f"ou maior) foram eliminadas: <b>{M['n_rules_before_pruning']}</b> regras geradas → <b>{M['n_rules']}</b> não redundantes. "
  f"Tempo do CHARM: {M['timing']['charm_seconds']:.2f}s; geração de regras: {M['timing']['rules_seconds']:.2f}s.")
img("rules_scatter.png", 12)

p("7. Regras descobertas e interpretação", H2)
p("<b>Regras com a classe no consequente</b> (as mais relevantes para o problema):")
rows = [["Antecedente", "Consequente", "Sup.", "Conf.", "Lift", "Lev."]] + \
    [[r["antecedent"], r["consequent"], f"{r['support']:.3f}", f"{r['confidence']:.2f}", f"{r['lift']:.2f}",
      f"{r['leverage']:.3f}"] for r in M["class_rules_top"][:10]]
table(rows, [7.2, 3.6, 1.4, 1.3, 1.3, 1.4])
top = M["rules"][:8]
p("<b>Regras de maior lift</b> (entre características):")
rows = [["Antecedente", "Consequente", "Sup.", "Conf.", "Lift"]] + \
    [[" + ".join(LABEL[i] for i in r["antecedent"]), " + ".join(LABEL[i] for i in r["consequent"]),
      f"{r['support']:.3f}", f"{r['confidence']:.2f}", f"{r['lift']:.2f}"] for r in top]
table(rows, [7, 5.5, 1.4, 1.3, 1.3])
p("<b>Interpretação prática:</b><br/>"
  "• <i>odor = fétido → venenoso</i> (suporte 26,6%, confiança 100%, lift 2,07): todo cogumelo de cheiro fétido da base "
  "é venenoso; o lift indica que essa associação é duas vezes mais forte que o acaso. O odor é o atributo mais "
  "discriminante da base.<br/>"
  "• <i>odor = nenhum + caule afinado → comestível</i> (suporte 30,7%, confiança 100%, lift 1,93): ausência de odor "
  "aliada ao caule afinado identifica um grande grupo de cogumelos comestíveis.<br/>"
  "• <i>superfície do caule sedosa + lamelas próximas → venenoso</i> (confiança 100%): textura sedosa do caule é um "
  "forte sinal de toxicidade.<br/>"
  "• As regras de maior lift (≈4,7) ligam <i>caule afinado + esporos brancos</i> a <i>sem manchas + lamelas bege</i>: "
  "um grupo morfologicamente coeso (todas venenosas) que sempre aparece junto — um \"perfil\" de espécie. "
  "Em termos de recomendação: quem observa as primeiras características deve esperar as demais.<br/>"
  "• Conviction infinita (regras com 100% de confiança) e leverage positivo confirmam dependência real, não acaso. "
  "Observação: as regras refletem a amostra da base e não devem ser usadas para identificar cogumelos reais.")

p("8. Aplicação, container e implantação", H2)
p("Backend/frontend em <b>Streamlit</b> (<i>app.py</i>) com quatro abas: Recomendador (inferência sobre novas "
  "observações), Dashboard de regras (filtros por item no antecedente/consequente, classe, tamanho, ordenação por "
  "qualquer métrica, gráficos suporte×confiança, histograma de lift, top regras e download CSV), Análise exploratória "
  "e Sobre. A barra lateral permite <b>re-minerar ao vivo</b> com outros limiares de suporte, confiança e lift. "
  "O <i>Dockerfile</i> instala as dependências, executa <i>train.py</i> no build (o modelo é gerado dentro da imagem) "
  "e inicia o Streamlit na porta definida por $PORT (compatível com o Render).<br/>"
  f"<b>Executar:</b> docker run -p 8501:8501 {DOCKER.rsplit('/r/', 1)[-1]} → http://localhost:8501<br/>"
  f"<b>Docker Hub:</b> {DOCKER}<br/><b>GitHub:</b> {GITHUB}<br/><b>Render:</b> {RENDER}")
p("<b>Referência:</b> ZAKI, M. J.; HSIAO, C.-J. CHARM: An Efficient Algorithm for Closed Itemset Mining. "
  "SIAM International Conference on Data Mining, 2002.", SM)

out = os.path.join(BASE, "Relatorio_Tecnico_CHARM_Mushroom_Grupo5.pdf")
SimpleDocTemplate(out, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.7 * cm,
                  bottomMargin=1.7 * cm, title="Relatório CHARM Mushroom - Grupo 5").build(story)
print("PDF:", out)
