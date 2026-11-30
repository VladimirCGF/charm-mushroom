"""
charm.py - Implementação do algoritmo CHARM (Zaki & Hsiao, 2002)
==================================================================
Grupo 5 - Mineração de Dados (UNITINS) - Daniel, Vladmir, Nedson, Paulo Henrique

O CHARM minera *itemsets fechados frequentes* (closed frequent itemsets).
Um itemset X é FECHADO quando nenhum superconjunto próprio de X tem o mesmo
suporte. O conjunto de itemsets fechados é uma representação compacta e sem
perdas de todos os itemsets frequentes: o suporte de qualquer itemset pode ser
obtido a partir do menor fechado que o contém.

Ideias principais do CHARM:
  * Representação VERTICAL: cada item guarda seu tidset (conjunto de IDs das
    transações em que aparece). Aqui o tidset é um inteiro Python usado como
    bitset, de modo que interseção = operador "&" e suporte = bit_count().
  * Busca em profundidade na árvore IT (Itemset-Tidset).
  * Quatro propriedades que podam a busca ao combinar dois nós Xi x t(Xi) e
    Xj x t(Xj):
        1) t(Xi) == t(Xj)  -> Xj é absorvido em Xi (remove Xj; Xi = Xi U Xj)
        2) t(Xi) ⊂  t(Xj)  -> todo Xi vem com Xj  (Xi = Xi U Xj)
        3) t(Xi) ⊃  t(Xj)  -> remove Xj; cria filho Xi U Xj
        4) caso geral      -> cria filho Xi U Xj
  * Checagem de subsunção: um itemset só é guardado como fechado se não
    existe outro já encontrado, com o mesmo tidset, que o contenha.
"""

from itertools import combinations


def build_tidsets(transactions):
    """Converte uma lista de transações (listas de itens) em formato vertical.

    Retorna dict item -> tidset (int usado como bitset: bit k = transação k).
    """
    tidsets = {}
    for tid, trans in enumerate(transactions):
        bit = 1 << tid
        for item in trans:
            tidsets[item] = tidsets.get(item, 0) | bit
    return tidsets


def support_count(tidset):
    """Suporte absoluto = número de bits 1 no tidset."""
    return tidset.bit_count()


class CHARM:
    """Minerador de itemsets fechados frequentes.

    Parâmetros
    ----------
    min_support : float
        Suporte mínimo relativo (0-1).
    """

    def __init__(self, min_support=0.3):
        self.min_support = min_support
        self.closed = {}          # tidset -> frozenset(itemset fechado)
        self.n_transactions = 0
        self.item_tidsets = {}

    # ------------------------------------------------------------------ #
    def fit(self, transactions):
        self.n_transactions = len(transactions)
        self.min_count = max(1, int(round(self.min_support * self.n_transactions)))
        self.item_tidsets = build_tidsets(transactions)

        # Nós iniciais: itens frequentes, ordenados por suporte crescente
        # (heurística do artigo original: reduz o número de combinações).
        nodes = [(frozenset([i]), t) for i, t in self.item_tidsets.items()
                 if support_count(t) >= self.min_count]
        nodes.sort(key=lambda n: (support_count(n[1]), sorted(n[0])))

        self.closed = {}
        self._extend(nodes)
        return self

    # ------------------------------------------------------------------ #
    def _extend(self, nodes):
        """CHARM-EXTEND: explora recursivamente os nós de um mesmo prefixo."""
        removed = [False] * len(nodes)
        for i in range(len(nodes)):
            if removed[i]:
                continue
            X, ti = nodes[i]
            X = set(X)
            children = []                   # (itens extras, tidset)
            for j in range(i + 1, len(nodes)):
                if removed[j]:
                    continue
                Xj, tj = nodes[j]
                t = ti & tj
                if support_count(t) < self.min_count:
                    continue
                if ti == tj:                # Propriedade 1
                    removed[j] = True
                    X |= Xj
                elif t == ti:               # Propriedade 2: t(Xi) ⊂ t(Xj)
                    X |= Xj
                elif t == tj:               # Propriedade 3: t(Xi) ⊃ t(Xj)
                    removed[j] = True
                    children.append((Xj, t))
                else:                       # Propriedade 4
                    children.append((Xj, t))

            if children:
                # Itens absorvidos em X (props. 1 e 2) valem também para os filhos
                new_nodes = [(frozenset(X | Xc), tc) for Xc, tc in children]
                new_nodes.sort(key=lambda n: support_count(n[1]))
                self._extend(new_nodes)

            self._add_if_closed(frozenset(X), ti)

    # ------------------------------------------------------------------ #
    def _add_if_closed(self, X, tidset):
        """Checagem de subsunção usando o próprio tidset como chave de hash.

        Itemsets com o mesmo tidset têm o mesmo fecho; mantemos o maior.
        """
        prev = self.closed.get(tidset)
        # Se já existe um itemset com o mesmo tidset, a união deles tem o
        # mesmo tidset (t ∩ t = t), logo guardamos a união (o fecho).
        self.closed[tidset] = X if prev is None else (prev | X)

    # ------------------------------------------------------------------ #
    def closed_itemsets(self):
        """Lista de (itemset, suporte_relativo), ordenada por suporte desc."""
        n = self.n_transactions
        out = [(sorted(X), support_count(t) / n) for t, X in self.closed.items()]
        out.sort(key=lambda r: (-r[1], len(r[0])))
        return out

    def tidset_of(self, itemset):
        """Tidset de um itemset qualquer (interseção dos tidsets dos itens)."""
        t = (1 << self.n_transactions) - 1
        for i in itemset:
            t &= self.item_tidsets.get(i, 0)
        return t

    def is_closed(self, itemset):
        """Verifica (por definição) se um itemset é fechado: nenhum item extra
        aparece em TODAS as transações que contêm o itemset."""
        t = self.tidset_of(itemset)
        for i, ti in self.item_tidsets.items():
            if i not in itemset and (t & ti) == t:
                return False
        return True


# ---------------------------------------------------------------------- #
# Geração de regras de associação a partir dos itemsets fechados
# ---------------------------------------------------------------------- #
def generate_rules(model, min_confidence=0.9, min_lift=1.0,
                   max_antecedent=3, max_consequent=2, max_itemset=5):
    """Gera regras A -> B a partir dos itemsets fechados do CHARM.

    Todo itemset frequente é subconjunto de algum itemset fechado, então
    percorremos os subconjuntos (até `max_itemset` itens) dos fechados e
    calculamos as métricas com os tidsets (sem nova passada nos dados).

    Métricas (P = probabilidade estimada pela frequência):
        suporte    = P(A ∪ B)
        confiança  = P(B | A) = sup(A ∪ B) / sup(A)
        lift       = conf / sup(B)
        leverage   = sup(A ∪ B) - sup(A)·sup(B)
        conviction = (1 - sup(B)) / (1 - conf)   (inf quando conf = 1)
    """
    n = model.n_transactions
    cache = {}

    def sup(items):
        key = frozenset(items)
        if key not in cache:
            cache[key] = support_count(model.tidset_of(key)) / n
        return cache[key]

    seen_itemsets = set()
    for X in model.closed.values():
        if len(X) < 2:
            continue
        items = sorted(X)
        for k in range(2, min(max_itemset, len(items)) + 1):
            for Z in combinations(items, k):
                seen_itemsets.add(frozenset(Z))

    rules = []
    for Z in seen_itemsets:
        sZ = sup(Z)
        for kb in range(1, min(max_consequent, len(Z) - 1) + 1):
            if len(Z) - kb > max_antecedent:
                continue
            for B in combinations(sorted(Z), kb):
                B = frozenset(B)
                A = Z - B
                sA, sB = sup(A), sup(B)
                conf = sZ / sA
                if conf < min_confidence:
                    continue
                lift = conf / sB
                if lift < min_lift:
                    continue
                leverage = sZ - sA * sB
                conviction = float("inf") if conf >= 1 else (1 - sB) / (1 - conf)
                rules.append({
                    "antecedent": sorted(A), "consequent": sorted(B),
                    "support": sZ, "confidence": conf, "lift": lift,
                    "leverage": leverage, "conviction": conviction,
                })
    return rules


def prune_redundant(rules):
    """Remove regras redundantes: A -> B é descartada se existe A' ⊂ A com
    A' -> B e confiança maior ou igual (a regra mais geral já explica)."""
    by_cons = {}
    for r in rules:
        by_cons.setdefault(tuple(r["consequent"]), []).append(r)
    kept = []
    for cons, rs in by_cons.items():
        best = {frozenset(r["antecedent"]): r["confidence"] for r in rs}
        for r in rs:
            A = frozenset(r["antecedent"])
            redundant = False
            for k in range(1, len(A)):
                for sub in combinations(A, k):
                    c = best.get(frozenset(sub))
                    if c is not None and c >= r["confidence"] - 1e-12:
                        redundant = True
                        break
                if redundant:
                    break
            if not redundant:
                kept.append(r)
    return kept
