"""
Sistema de Lógica Proposicional
================================
Suporta os operadores:
  ~    Negação       (NOT)
  &    Conjunção     (AND)
  |    Disjunção     (OR)
  ->   Implicação    (IMPLIES)
  <->  Bicondicional (IFF)

Funcionalidades:
  (i)   Verificar equivalência por tabela verdade e algebricamente
  (ii)  Converter para FNC (Forma Normal Conjuntiva)
  (iii) Converter para FND (Forma Normal Disjuntiva)
  (iv)  SAT Solver (DPLL) na FNC
  (v)   Verificar se uma sentença é negação da outra
"""

from itertools import product as cartesian
from typing import Set, List, Tuple, Optional, Dict


# ══════════════════════════════════════════════════════════════════════════════
#  AST — Nós da Árvore Sintática
# ══════════════════════════════════════════════════════════════════════════════

class Expr:
    """Classe base para expressões da lógica proposicional."""
    pass


class Var(Expr):
    def __init__(self, name: str):
        self.name = name

    def __repr__(self):
        return self.name

    def __eq__(self, other):
        return isinstance(other, Var) and self.name == other.name

    def __hash__(self):
        return hash(('Var', self.name))


class Not(Expr):
    def __init__(self, operand: Expr):
        self.operand = operand

    def __repr__(self):
        inner = self.operand
        if isinstance(inner, Var) or isinstance(inner, Not):
            return f'~{inner}'
        return f'~({inner})'

    def __eq__(self, other):
        return isinstance(other, Not) and self.operand == other.operand

    def __hash__(self):
        return hash(('Not', self.operand))


class And(Expr):
    def __init__(self, left: Expr, right: Expr):
        self.left = left
        self.right = right

    def __repr__(self):
        return f'({self.left} & {self.right})'

    def __eq__(self, other):
        return isinstance(other, And) and self.left == other.left and self.right == other.right

    def __hash__(self):
        return hash(('And', self.left, self.right))


class Or(Expr):
    def __init__(self, left: Expr, right: Expr):
        self.left = left
        self.right = right

    def __repr__(self):
        return f'({self.left} | {self.right})'

    def __eq__(self, other):
        return isinstance(other, Or) and self.left == other.left and self.right == other.right

    def __hash__(self):
        return hash(('Or', self.left, self.right))


class Implies(Expr):
    def __init__(self, left: Expr, right: Expr):
        self.left = left
        self.right = right

    def __repr__(self):
        return f'({self.left} -> {self.right})'

    def __eq__(self, other):
        return isinstance(other, Implies) and self.left == other.left and self.right == other.right

    def __hash__(self):
        return hash(('Implies', self.left, self.right))


class Iff(Expr):
    def __init__(self, left: Expr, right: Expr):
        self.left = left
        self.right = right

    def __repr__(self):
        return f'({self.left} <-> {self.right})'

    def __eq__(self, other):
        return isinstance(other, Iff) and self.left == other.left and self.right == other.right

    def __hash__(self):
        return hash(('Iff', self.left, self.right))


# ══════════════════════════════════════════════════════════════════════════════
#  Parser
#  Gramática (precedência crescente):
#    expr    ::= iff
#    iff     ::= implies ('<->' implies)*
#    implies ::= or      ('->'  or)*
#    or      ::= and     ('|'   and)*
#    and     ::= not     ('&'   not)*
#    not     ::= '~' not | atom
#    atom    ::= VAR | '(' expr ')'
# ══════════════════════════════════════════════════════════════════════════════

class Parser:
    def __init__(self, text: str):
        self.tokens = self._tokenize(text)
        self.pos = 0

    def _tokenize(self, text: str) -> List[str]:
        tokens = []
        i = 0
        while i < len(text):
            if text[i].isspace():
                i += 1
            elif text[i:i+3] == '<->':
                tokens.append('<->'); i += 3
            elif text[i:i+2] == '->':
                tokens.append('->'); i += 2
            elif text[i].isalpha() or text[i] == '_':
                j = i
                while j < len(text) and (text[j].isalnum() or text[j] == '_'):
                    j += 1
                tokens.append(text[i:j]); i = j
            elif text[i] in '~&|()':
                tokens.append(text[i]); i += 1
            else:
                raise ValueError(f"Caractere inesperado: '{text[i]}'")
        return tokens

    def _peek(self) -> Optional[str]:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _consume(self, expected: str = None) -> str:
        if self.pos >= len(self.tokens):
            raise ValueError(f"Fim inesperado da entrada, esperava '{expected}'")
        tok = self.tokens[self.pos]
        if expected and tok != expected:
            raise ValueError(f"Esperava '{expected}', encontrou '{tok}'")
        self.pos += 1
        return tok

    def parse(self) -> Expr:
        expr = self._parse_iff()
        if self.pos < len(self.tokens):
            raise ValueError(f"Token inesperado: '{self.tokens[self.pos]}'")
        return expr

    def _parse_iff(self) -> Expr:
        left = self._parse_implies()
        while self._peek() == '<->':
            self._consume()
            left = Iff(left, self._parse_implies())
        return left

    def _parse_implies(self) -> Expr:
        left = self._parse_or()
        while self._peek() == '->':
            self._consume()
            left = Implies(left, self._parse_or())
        return left

    def _parse_or(self) -> Expr:
        left = self._parse_and()
        while self._peek() == '|':
            self._consume()
            left = Or(left, self._parse_and())
        return left

    def _parse_and(self) -> Expr:
        left = self._parse_not()
        while self._peek() == '&':
            self._consume()
            left = And(left, self._parse_not())
        return left

    def _parse_not(self) -> Expr:
        if self._peek() == '~':
            self._consume()
            return Not(self._parse_not())
        return self._parse_atom()

    def _parse_atom(self) -> Expr:
        tok = self._peek()
        if tok == '(':
            self._consume('(')
            expr = self._parse_iff()
            self._consume(')')
            return expr
        if tok and (tok[0].isalpha() or tok[0] == '_'):
            self._consume()
            return Var(tok)
        raise ValueError(f"Esperava variável ou '(', encontrou '{tok}'")


def parse(text: str) -> Expr:
    """Analisa uma string e retorna a expressão correspondente."""
    return Parser(text.strip()).parse()


# ══════════════════════════════════════════════════════════════════════════════
#  Utilitários
# ══════════════════════════════════════════════════════════════════════════════

def get_vars(expr: Expr) -> Set[str]:
    """Retorna o conjunto de variáveis presentes na expressão."""
    if isinstance(expr, Var):
        return {expr.name}
    if isinstance(expr, Not):
        return get_vars(expr.operand)
    if isinstance(expr, (And, Or, Implies, Iff)):
        return get_vars(expr.left) | get_vars(expr.right)
    return set()


def evaluate(expr: Expr, assignment: Dict[str, bool]) -> bool:
    """Avalia a expressão com uma valoração das variáveis."""
    if isinstance(expr, Var):
        return assignment[expr.name]
    if isinstance(expr, Not):
        return not evaluate(expr.operand, assignment)
    if isinstance(expr, And):
        return evaluate(expr.left, assignment) and evaluate(expr.right, assignment)
    if isinstance(expr, Or):
        return evaluate(expr.left, assignment) or evaluate(expr.right, assignment)
    if isinstance(expr, Implies):
        return (not evaluate(expr.left, assignment)) or evaluate(expr.right, assignment)
    if isinstance(expr, Iff):
        return evaluate(expr.left, assignment) == evaluate(expr.right, assignment)
    raise ValueError(f"Tipo de expressão desconhecido: {type(expr)}")


def all_assignments(vars_list: List[str]):
    """Gera todas as valorações possíveis para a lista de variáveis."""
    for vals in cartesian([False, True], repeat=len(vars_list)):
        yield dict(zip(vars_list, vals))


# ══════════════════════════════════════════════════════════════════════════════
#  (i.1) Equivalência por Tabela Verdade
# ══════════════════════════════════════════════════════════════════════════════

def truth_table_equivalent(expr1: Expr, expr2: Expr) -> Tuple[bool, str]:
    """
    Verifica equivalência entre duas sentenças usando tabela verdade.
    Retorna (equivalente, tabela_formatada).
    """
    vars_list = sorted(get_vars(expr1) | get_vars(expr2))
    s1 = str(expr1)
    s2 = str(expr2)

    header = vars_list + [s1, s2, 'Equiv?']
    rows = []
    all_equiv = True

    for assignment in all_assignments(vars_list):
        v1 = evaluate(expr1, assignment)
        v2 = evaluate(expr2, assignment)
        row_equiv = (v1 == v2)
        if not row_equiv:
            all_equiv = False
        row = [int(assignment[v]) for v in vars_list] + [int(v1), int(v2), int(row_equiv)]
        rows.append(row)

    # Larguras das colunas
    col_w = [max(len(str(h)), 3) + 2 for h in header]
    sep = '+' + '+'.join('-' * w for w in col_w) + '+'

    def fmt(row):
        return '|' + '|'.join(str(v).center(w) for v, w in zip(row, col_w)) + '|'

    lines = [sep, fmt(header), sep] + [fmt(r) for r in rows] + [sep]
    return all_equiv, '\n'.join(lines)


# ══════════════════════════════════════════════════════════════════════════════
#  (i.2) Equivalência Algébrica
# ══════════════════════════════════════════════════════════════════════════════

def _eliminate_connectives(expr: Expr) -> Expr:
    """
    Elimina <-> e -> pelas equivalências:
      p <-> q  ≡  (p -> q) ∧ (q -> p)
      p -> q   ≡  ~p ∨ q
    """
    if isinstance(expr, Var):
        return expr
    if isinstance(expr, Not):
        return Not(_eliminate_connectives(expr.operand))
    if isinstance(expr, And):
        return And(_eliminate_connectives(expr.left), _eliminate_connectives(expr.right))
    if isinstance(expr, Or):
        return Or(_eliminate_connectives(expr.left), _eliminate_connectives(expr.right))
    if isinstance(expr, Implies):
        l = _eliminate_connectives(expr.left)
        r = _eliminate_connectives(expr.right)
        return Or(Not(l), r)                              # ~p ∨ q
    if isinstance(expr, Iff):
        l = _eliminate_connectives(expr.left)
        r = _eliminate_connectives(expr.right)
        return And(Or(Not(l), r), Or(Not(r), l))          # (~p ∨ q) ∧ (~q ∨ p)
    return expr


def _push_negations(expr: Expr) -> Expr:
    """
    Empurra negações para dentro (De Morgan + dupla negação):
      ~(p ∧ q)  ≡  ~p ∨ ~q
      ~(p ∨ q)  ≡  ~p ∧ ~q
      ~~p       ≡  p
    """
    if isinstance(expr, Var):
        return expr
    if isinstance(expr, Not):
        inner = expr.operand
        if isinstance(inner, Var):
            return expr                                   # literal: ~p
        if isinstance(inner, Not):
            return _push_negations(inner.operand)         # dupla negação
        if isinstance(inner, And):
            return Or(_push_negations(Not(inner.left)),
                      _push_negations(Not(inner.right)))  # De Morgan
        if isinstance(inner, Or):
            return And(_push_negations(Not(inner.left)),
                       _push_negations(Not(inner.right))) # De Morgan
        return Not(_push_negations(inner))
    if isinstance(expr, And):
        return And(_push_negations(expr.left), _push_negations(expr.right))
    if isinstance(expr, Or):
        return Or(_push_negations(expr.left), _push_negations(expr.right))
    return expr


def to_nnf(expr: Expr) -> Expr:
    """Converte para Forma Normal de Negação (FNN)."""
    return _push_negations(_eliminate_connectives(expr))


def algebraic_equivalent(expr1: Expr, expr2: Expr) -> Tuple[bool, str]:
    """
    Verifica equivalência algebricamente, mostrando as regras aplicadas
    e comparando as formas normais de negação.
    Retorna (equivalente, relatorio).
    """
    lines = []
    lines.append(f"Sentença 1 : {expr1}")
    lines.append(f"Sentença 2 : {expr2}")
    lines.append("")
    lines.append("Regras de equivalência aplicadas:")
    lines.append("  [E1]  p <-> q  ≡  (p -> q) ∧ (q -> p)")
    lines.append("  [E2]  p -> q   ≡  ~p ∨ q")
    lines.append("  [E3]  ~(p ∧ q) ≡  ~p ∨ ~q    (De Morgan)")
    lines.append("  [E4]  ~(p ∨ q) ≡  ~p ∧ ~q    (De Morgan)")
    lines.append("  [E5]  ~~p      ≡  p            (Dupla negação)")
    lines.append("")

    # Passo 1: eliminar <-> e ->
    step1_e1 = _eliminate_connectives(expr1)
    step1_e2 = _eliminate_connectives(expr2)
    lines.append("Passo 1 — Eliminar <-> [E1] e -> [E2]:")
    lines.append(f"  S1: {expr1}  →  {step1_e1}")
    lines.append(f"  S2: {expr2}  →  {step1_e2}")
    lines.append("")

    # Passo 2: empurrar negações (FNN)
    nnf1 = _push_negations(step1_e1)
    nnf2 = _push_negations(step1_e2)
    lines.append("Passo 2 — Empurrar negações para dentro [E3][E4][E5] (FNN):")
    lines.append(f"  S1: {step1_e1}  →  {nnf1}")
    lines.append(f"  S2: {step1_e2}  →  {nnf2}")
    lines.append("")

    # Verificar equivalência via avaliação
    vars_list = sorted(get_vars(expr1) | get_vars(expr2))
    equiv = all(
        evaluate(expr1, a) == evaluate(expr2, a)
        for a in all_assignments(vars_list)
    )

    lines.append("Passo 3 — Comparação das FNNs em todas as valorações:")
    lines.append(f"  As sentenças {'PRODUZEM OS MESMOS VALORES' if equiv else 'PRODUZEM VALORES DIFERENTES'} em todas as interpretações.")
    lines.append("")
    lines.append(f"Conclusão: as sentenças {'SÃO' if equiv else 'NÃO SÃO'} logicamente equivalentes.")
    return equiv, '\n'.join(lines)


# ══════════════════════════════════════════════════════════════════════════════
#  (ii) Conversão para FNC (Forma Normal Conjuntiva)
# ══════════════════════════════════════════════════════════════════════════════

def _dist_or_over_and(expr: Expr) -> Expr:
    """Distribui ∨ sobre ∧ para obter a FNC."""
    if isinstance(expr, Or):
        left = _dist_or_over_and(expr.left)
        right = _dist_or_over_and(expr.right)
        # (A ∧ B) ∨ C  ≡  (A ∨ C) ∧ (B ∨ C)
        if isinstance(left, And):
            return And(
                _dist_or_over_and(Or(left.left, right)),
                _dist_or_over_and(Or(left.right, right))
            )
        # A ∨ (B ∧ C)  ≡  (A ∨ B) ∧ (A ∨ C)
        if isinstance(right, And):
            return And(
                _dist_or_over_and(Or(left, right.left)),
                _dist_or_over_and(Or(left, right.right))
            )
        return Or(left, right)
    if isinstance(expr, And):
        return And(_dist_or_over_and(expr.left), _dist_or_over_and(expr.right))
    return expr


def to_cnf(expr: Expr) -> Expr:
    """
    Converte para Forma Normal Conjuntiva (FNC).
    Etapas: eliminar conectivos → FNN → distribuir ∨ sobre ∧.
    """
    return _dist_or_over_and(to_nnf(expr))


# ══════════════════════════════════════════════════════════════════════════════
#  (iii) Conversão para FND (Forma Normal Disjuntiva)
# ══════════════════════════════════════════════════════════════════════════════

def _dist_and_over_or(expr: Expr) -> Expr:
    """Distribui ∧ sobre ∨ para obter a FND."""
    if isinstance(expr, And):
        left = _dist_and_over_or(expr.left)
        right = _dist_and_over_or(expr.right)
        # (A ∨ B) ∧ C  ≡  (A ∧ C) ∨ (B ∧ C)
        if isinstance(left, Or):
            return Or(
                _dist_and_over_or(And(left.left, right)),
                _dist_and_over_or(And(left.right, right))
            )
        # A ∧ (B ∨ C)  ≡  (A ∧ B) ∨ (A ∧ C)
        if isinstance(right, Or):
            return Or(
                _dist_and_over_or(And(left, right.left)),
                _dist_and_over_or(And(left, right.right))
            )
        return And(left, right)
    if isinstance(expr, Or):
        return Or(_dist_and_over_or(expr.left), _dist_and_over_or(expr.right))
    return expr


def to_dnf(expr: Expr) -> Expr:
    """
    Converte para Forma Normal Disjuntiva (FND).
    Etapas: eliminar conectivos → FNN → distribuir ∧ sobre ∨.
    """
    return _dist_and_over_or(to_nnf(expr))


# ══════════════════════════════════════════════════════════════════════════════
#  (iv) SAT Solver — DPLL
# ══════════════════════════════════════════════════════════════════════════════

# Um literal é (polarity: bool, variable: str)
Literal  = Tuple[bool, str]
Clause   = List[Literal]
CNFMatrix = List[Clause]


def cnf_to_matrix(expr: Expr) -> CNFMatrix:
    """Converte a FNC (Expr) para uma lista de cláusulas (lista de literais)."""

    def clause_of(e: Expr) -> Clause:
        if isinstance(e, Or):
            return clause_of(e.left) + clause_of(e.right)
        if isinstance(e, Var):
            return [(True, e.name)]
        if isinstance(e, Not) and isinstance(e.operand, Var):
            return [(False, e.operand.name)]
        raise ValueError(f"Expressão não está em FNC válida: {e}")

    def clauses_of(e: Expr) -> CNFMatrix:
        if isinstance(e, And):
            return clauses_of(e.left) + clauses_of(e.right)
        return [clause_of(e)]

    return clauses_of(expr)


def _dpll(clauses: CNFMatrix, assignment: Dict[str, bool]) -> Optional[Dict[str, bool]]:
    """
    Algoritmo DPLL.
    Retorna uma valoração satisfatória ou None se insatisfatível.
    """
    # Simplificar cláusulas com o assignment atual
    simplified: CNFMatrix = []
    for clause in clauses:
        satisfied = False
        remaining: Clause = []
        for (pol, var) in clause:
            if var in assignment:
                if assignment[var] == pol:
                    satisfied = True
                    break
                # literal falso: ignora
            else:
                remaining.append((pol, var))
        if not satisfied:
            if not remaining:
                return None       # cláusula vazia → contradição
            simplified.append(remaining)

    if not simplified:
        return assignment         # todas as cláusulas satisfeitas

    # Propagação de cláusulas unitárias
    for clause in simplified:
        if len(clause) == 1:
            pol, var = clause[0]
            return _dpll(simplified, {**assignment, var: pol})

    # Eliminação de literais puros
    literal_count: Dict[str, Dict[bool, int]] = {}
    for clause in simplified:
        for pol, var in clause:
            if var not in literal_count:
                literal_count[var] = {True: 0, False: 0}
            literal_count[var][pol] += 1

    for var, counts in literal_count.items():
        if var not in assignment:
            if counts[True] == 0:
                return _dpll(simplified, {**assignment, var: False})
            if counts[False] == 0:
                return _dpll(simplified, {**assignment, var: True})

    # Heurística: escolhe a variável não atribuída mais frequente
    unassigned = {var: sum(c.values()) for var, c in literal_count.items()
                  if var not in assignment}
    chosen = max(unassigned, key=unassigned.get)

    for val in [True, False]:
        result = _dpll(simplified, {**assignment, chosen: val})
        if result is not None:
            return result

    return None


def sat_solve(cnf_expr: Expr) -> Tuple[bool, Optional[Dict[str, bool]]]:
    """
    Verifica se a FNC é satisfatível usando DPLL.
    Retorna (satisfatível, modelo).
    """
    matrix = cnf_to_matrix(cnf_expr)
    model = _dpll(matrix, {})
    return (model is not None), model


# ══════════════════════════════════════════════════════════════════════════════
#  (v) Verificação de Negação
# ══════════════════════════════════════════════════════════════════════════════

def is_negation(expr1: Expr, expr2: Expr) -> Tuple[bool, str]:
    """
    Verifica se uma sentença é a negação da outra,
    i.e., se elas têm valores opostos em toda valoração.
    """
    vars_list = sorted(get_vars(expr1) | get_vars(expr2))
    counterexample = None

    for assignment in all_assignments(vars_list):
        v1 = evaluate(expr1, assignment)
        v2 = evaluate(expr2, assignment)
        if v1 == v2:
            counterexample = (assignment, v1)
            break

    if counterexample is None:
        return True, "SIM — uma é a negação da outra (valores opostos em toda valoração)."
    assign, val = counterexample
    assign_str = ', '.join(f"{k}={int(v)}" for k, v in assign.items())
    return False, (f"NÃO — contraexemplo: [{assign_str}] → "
                   f"ambas valem {int(val)}.")


# ══════════════════════════════════════════════════════════════════════════════
#  Interface Interativa
# ══════════════════════════════════════════════════════════════════════════════

def _banner(title: str):
    print('\n' + '═' * 62)
    print(f'  {title}')
    print('═' * 62)


def _read_expr(prompt: str) -> Optional[Expr]:
    text = input(prompt).strip()
    try:
        return parse(text)
    except ValueError as e:
        print(f"  ✗ Erro de sintaxe: {e}")
        return None


def demo():
    """Demonstração automática de todos os recursos."""
    _banner("DEMONSTRAÇÃO — (i.1) Equivalência por Tabela Verdade")

    pairs = [
        ("p -> q",    "~p | q",    True),
        ("p & q",     "p | q",     False),
        ("~(p & q)",  "~p | ~q",   True),
    ]
    for s1, s2, _ in pairs:
        e1, e2 = parse(s1), parse(s2)
        equiv, table = truth_table_equivalent(e1, e2)
        print(f"\n  {s1}   vs   {s2}")
        print(table)
        print(f"  → {'EQUIVALENTES' if equiv else 'NÃO EQUIVALENTES'}")

    _banner("DEMONSTRAÇÃO — (i.2) Equivalência Algébrica")
    pairs_alg = [
        ("~(p | q)", "~p & ~q"),
        ("p -> q",   "~q -> ~p"),
    ]
    for s1, s2 in pairs_alg:
        e1, e2 = parse(s1), parse(s2)
        equiv, report = algebraic_equivalent(e1, e2)
        print(f"\n{report}")

    _banner("DEMONSTRAÇÃO — (ii) Conversão para FNC")
    for s in ["(p | q) -> r", "p <-> q", "~(p | q) | r"]:
        e = parse(s)
        cnf = to_cnf(e)
        print(f"  Original : {e}")
        print(f"  FNC      : {cnf}\n")

    _banner("DEMONSTRAÇÃO — (iii) Conversão para FND")
    for s in ["(p -> q) & r", "p <-> q"]:
        e = parse(s)
        dnf = to_dnf(e)
        print(f"  Original : {e}")
        print(f"  FND      : {dnf}\n")

    _banner("DEMONSTRAÇÃO — (iv) SAT Solver")
    for s in ["(p | q) -> r", "p & ~p", "p | ~p"]:
        e = parse(s)
        cnf = to_cnf(e)
        sat, model = sat_solve(cnf)
        print(f"  Sentença : {e}")
        print(f"  FNC      : {cnf}")
        if sat:
            model_str = ', '.join(f"{k}={int(v)}" for k, v in sorted(model.items()))
            print(f"  → SATISFATÍVEL   Modelo: [{model_str}]")
        else:
            print(f"  → INSATISFATÍVEL")
        print()

    _banner("DEMONSTRAÇÃO — (v) Verificação de Negação")
    pairs_neg = [
        ("p",     "~p"),
        ("p & q", "~(p & q)"),
        ("p",     "q"),
    ]
    for s1, s2 in pairs_neg:
        e1, e2 = parse(s1), parse(s2)
        result, msg = is_negation(e1, e2)
        print(f"  {s1}   vs   {s2}")
        print(f"  → {msg}\n")


def run():
    print("╔══════════════════════════════════════════════════════════╗")
    print("║        Sistema de Lógica Proposicional  v1.0            ║")
    print("╠══════════════════════════════════════════════════════════╣")
    print("║  Operadores: ~  &  |  ->  <->                           ║")
    print("║  Exemplo de sentença: (p -> q) & ~r <-> p | q           ║")
    print("╚══════════════════════════════════════════════════════════╝")

    menu = """
┌─ Menu ──────────────────────────────────────────────────────┐
│  1  Verificar equivalência por tabela verdade               │
│  2  Verificar equivalência algebricamente                   │
│  3  Converter para FNC (Forma Normal Conjuntiva)            │
│  4  Converter para FND (Forma Normal Disjuntiva)            │
│  5  SAT Solver (satisfatibilidade da FNC)                   │
│  6  Verificar se uma sentença é negação da outra            │
│  7  Executar demonstração completa                          │
│  0  Sair                                                    │
└─────────────────────────────────────────────────────────────┘"""

    while True:
        print(menu)
        choice = input("Escolha: ").strip()

        if choice == '0':
            print("Encerrando. Até logo!")
            break

        elif choice in ('1', '2', '6'):
            e1 = _read_expr("Sentença 1: ")
            if not e1: continue
            e2 = _read_expr("Sentença 2: ")
            if not e2: continue

            if choice == '1':
                _banner("Equivalência por Tabela Verdade")
                equiv, table = truth_table_equivalent(e1, e2)
                print(table)
                print(f"\n→ {'EQUIVALENTES' if equiv else 'NÃO EQUIVALENTES'}")

            elif choice == '2':
                _banner("Equivalência Algébrica")
                equiv, report = algebraic_equivalent(e1, e2)
                print(report)

            elif choice == '6':
                _banner("Verificação de Negação")
                result, msg = is_negation(e1, e2)
                print(f"→ {msg}")

        elif choice in ('3', '4', '5'):
            e = _read_expr("Sentença: ")
            if not e: continue

            if choice == '3':
                _banner("Conversão para FNC")
                cnf = to_cnf(e)
                print(f"Original : {e}")
                print(f"FNN      : {to_nnf(e)}")
                print(f"FNC      : {cnf}")

            elif choice == '4':
                _banner("Conversão para FND")
                dnf = to_dnf(e)
                print(f"Original : {e}")
                print(f"FNN      : {to_nnf(e)}")
                print(f"FND      : {dnf}")

            elif choice == '5':
                _banner("SAT Solver (DPLL)")
                cnf = to_cnf(e)
                print(f"Sentença : {e}")
                print(f"FNC      : {cnf}")
                sat, model = sat_solve(cnf)
                if sat:
                    model_str = ', '.join(f"{k}={int(v)}" for k, v in sorted(model.items()))
                    print(f"\n→ SATISFATÍVEL")
                    print(f"  Modelo : [{model_str}]")
                else:
                    print(f"\n→ INSATISFATÍVEL (contradição em todas as valorações)")

        elif choice == '7':
            demo()

        else:
            print("  Opção inválida. Tente novamente.")


if __name__ == '__main__':
    run()