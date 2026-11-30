"""
item_mapping.py - Tradução dos códigos numéricos do Mushroom (FIMI) para
nomes legíveis.

O arquivo mushroom.dat do repositório FIMI é a versão "transacional" da base
UCI Mushroom (agaricus-lepiota.data): cada par (atributo = valor) virou um item
numerado de 1 a 119. O FIMI não publica o dicionário, então ele é reconstruído
automaticamente: como as linhas das duas bases estão na mesma ordem, o item k
corresponde ao par atributo=valor cuja coluna indicadora é idêntica.
"""

ATTRIBUTES = [
    ("classe", {"e": "comestível", "p": "venenoso"}),
    ("formato do chapéu", {"b": "sino", "c": "cônico", "x": "convexo", "f": "plano",
                           "k": "com saliência", "s": "afundado"}),
    ("superfície do chapéu", {"f": "fibrosa", "g": "com sulcos", "y": "escamosa", "s": "lisa"}),
    ("cor do chapéu", {"n": "marrom", "b": "bege", "c": "canela", "g": "cinza", "r": "verde",
                       "p": "rosa", "u": "roxo", "e": "vermelho", "w": "branco", "y": "amarelo"}),
    ("manchas (bruises)", {"t": "sim", "f": "não"}),
    ("odor", {"a": "amêndoa", "l": "anis", "c": "creosoto", "y": "peixe", "f": "fétido",
              "m": "mofo", "n": "nenhum", "p": "pungente", "s": "picante"}),
    ("fixação das lamelas", {"a": "presa", "d": "descendente", "f": "livre", "n": "entalhada"}),
    ("espaçamento das lamelas", {"c": "próximo", "w": "lotado", "d": "distante"}),
    ("tamanho das lamelas", {"b": "largo", "n": "estreito"}),
    ("cor das lamelas", {"k": "preto", "n": "marrom", "b": "bege", "h": "chocolate", "g": "cinza",
                         "r": "verde", "o": "laranja", "p": "rosa", "u": "roxo", "e": "vermelho",
                         "w": "branco", "y": "amarelo"}),
    ("formato do caule", {"e": "alargado", "t": "afinado"}),
    ("raiz do caule", {"b": "bulbosa", "c": "clava", "u": "copo", "e": "igual", "z": "rizomorfa",
                       "r": "enraizada", "?": "AUSENTE"}),
    ("superfície do caule acima do anel", {"f": "fibrosa", "y": "escamosa", "k": "sedosa", "s": "lisa"}),
    ("superfície do caule abaixo do anel", {"f": "fibrosa", "y": "escamosa", "k": "sedosa", "s": "lisa"}),
    ("cor do caule acima do anel", {"n": "marrom", "b": "bege", "c": "canela", "g": "cinza", "o": "laranja",
                                    "p": "rosa", "e": "vermelho", "w": "branco", "y": "amarelo"}),
    ("cor do caule abaixo do anel", {"n": "marrom", "b": "bege", "c": "canela", "g": "cinza", "o": "laranja",
                                     "p": "rosa", "e": "vermelho", "w": "branco", "y": "amarelo"}),
    ("tipo do véu", {"p": "parcial", "u": "universal"}),
    ("cor do véu", {"n": "marrom", "o": "laranja", "w": "branco", "y": "amarelo"}),
    ("número de anéis", {"n": "nenhum", "o": "um", "t": "dois"}),
    ("tipo de anel", {"c": "teia", "e": "evanescente", "f": "alargado", "l": "grande",
                      "n": "nenhum", "p": "pendente", "s": "bainha", "z": "zona"}),
    ("cor dos esporos", {"k": "preto", "n": "marrom", "b": "bege", "h": "chocolate", "r": "verde",
                         "o": "laranja", "u": "roxo", "w": "branco", "y": "amarelo"}),
    ("população", {"a": "abundante", "c": "agrupada", "n": "numerosa", "s": "espalhada",
                   "v": "várias", "y": "solitária"}),
    ("habitat", {"g": "gramíneas", "l": "folhas", "m": "prados", "p": "trilhas",
                 "u": "urbano", "w": "resíduos", "d": "bosques"}),
]


def build_mapping(transactions, uci_rows):
    """Retorna dict item(int) -> {"attribute", "value", "code", "label"}."""
    # Para cada item, o conjunto de linhas onde aparece
    item_rows = {}
    for r, trans in enumerate(transactions):
        for it in trans:
            item_rows.setdefault(it, set()).add(r)
    # Para cada par (coluna, valor) da base UCI, o conjunto de linhas
    pair_rows = {}
    for r, row in enumerate(uci_rows):
        for c, v in enumerate(row):
            pair_rows.setdefault((c, v), set()).add(r)
    lookup = {}
    for pair, rows in pair_rows.items():
        lookup.setdefault(frozenset(rows), []).append(pair)

    # Alguns pares são perfeitamente correlacionados (aparecem exatamente nas
    # mesmas linhas, ex.: odor=mofo e cor do caule=canela). Para desempatar,
    # usamos a ordem de numeração do FIMI: os itens foram numerados na ordem
    # da primeira ocorrência (linha a linha, coluna a coluna).
    first_seen = {}
    for r, row in enumerate(uci_rows):
        for c, v in enumerate(row):
            first_seen.setdefault((c, v), (r, c))

    mapping = {}
    used = set()
    for it in sorted(item_rows):
        candidates = sorted(lookup[frozenset(item_rows[it])], key=first_seen.get)
        c, v = next(p for p in candidates if p not in used)
        used.add((c, v))
        attr, values = ATTRIBUTES[c]
        mapping[it] = {
            "attribute": attr,
            "value": values.get(v, v),
            "code": f"{c}:{v}",
            "label": f"{attr} = {values.get(v, v)}",
        }
    return mapping
