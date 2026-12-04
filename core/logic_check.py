"""
Checks simple propositional logic claims by computing truth tables, plus one
invalid search task (asking depth-first search for a shortest path).

Only formulas written with symbols (¬ ~ ∧ ∨ → ↔) and capital-letter
variables are checked. Claims written purely in words are not verified.
"""

import itertools
import re

CANDIDATE = re.compile(r"(?<![A-Za-z])(?:[¬~(]\s*)*[A-Z](?![a-z])(?:[\s()¬~∧∨→↔]|[A-Z](?![a-z]))*")
OPERATORS = "¬~∧∨→↔"


def parse(formula: str):
    tokens = re.findall(r"[A-Z]|[¬~∧∨→↔()]", formula)
    position = 0

    def peek():
        return tokens[position] if position < len(tokens) else None

    def take():
        nonlocal position
        position += 1
        return tokens[position - 1]

    def binary(level):
        operators = ["↔", "→", "∨", "∧"]
        if level == len(operators):
            return unary()
        left = binary(level + 1)
        while peek() == operators[level]:
            op = take()
            # Implication groups to the right.
            right = binary(level if op == "→" else level + 1)
            left = (op, left, right)
        return left

    def unary():
        token = take() if peek() else None
        if token in ("¬", "~"):
            return ("not", unary())
        if token == "(":
            node = binary(0)
            if peek() != ")":
                raise ValueError("unbalanced")
            take()
            return node
        if token and token.isalpha():
            return ("var", token)
        raise ValueError("bad formula")

    tree = binary(0)

    if position != len(tokens):
        raise ValueError("trailing text")

    return tree


def evaluate(node, values):
    kind = node[0]
    if kind == "var":
        return values[node[1]]
    if kind == "not":
        return not evaluate(node[1], values)
    a, b = evaluate(node[1], values), evaluate(node[2], values)
    return {"∧": a and b, "∨": a or b, "→": (not a) or b, "↔": a == b}[kind]


def formulas_in(text: str) -> list:
    found = {}

    for match in CANDIDATE.findall(text):
        candidate = match.strip()

        if not any(op in candidate for op in OPERATORS):
            continue

        while candidate.endswith("(") or candidate.count(")") > candidate.count("("):
            candidate = candidate[:-1].strip()

        try:
            found[re.sub(r"\s", "", candidate)] = parse(candidate)
        except ValueError:
            continue

    return list(found.items())


def truth_rows(trees):
    names = sorted(set(re.findall(r"'var', '([A-Z])'", str(trees))))[:8]

    for combo in itertools.product([True, False], repeat=len(names)):
        values = dict(zip(names, combo))
        try:
            yield [evaluate(tree, values) for tree in trees]
        except KeyError:
            return


def broken_table(text: str) -> bool:
    """A Markdown-style table whose rows have different column counts."""

    counts = {
        len(line.strip().strip("|").split("|"))
        for line in text.splitlines()
        if line.strip().startswith("|") and not set(line) <= set("|-: ")
    }

    return len(counts) > 1


QUALIFIED_COST = re.compile(
    r"(equal|uniform|unit|identical|same)[- ]+(step |edge |path )?(costs?|weights?)|"
    r"(costs?|weights?) (are|is) (all )?(equal|the same|1)|unweighted|fewest (edges|steps)", re.I)

# Well-known false statements about core AI topics: (pattern, correction).
FALSE_CLAIMS = [
    (r"\b(dfs|depth[- ]first search)\b[^.]{0,80}(without backtracking|does(n't| not) backtrack|"
     r"cannot backtrack|can't backtrack|(inability|unable) to backtrack|lack of backtracking|"
     r"lacks? (of )?backtracking)",
     "Depth-first search DOES backtrack when it reaches a dead end."),
    (r"(without backtracking|(inability|unable) to backtrack|lack of backtracking)[^.]{0,60}\b(dfs|depth[- ]first)",
     "Depth-first search DOES backtrack when it reaches a dead end."),
    (r"uniform[- ]cost search[^.]{0,60}(fails to be optimal|is not optimal|is inferior)",
     "Uniform cost search is cost-optimal when step costs are positive."),
    (r"\b(dfs|depth[- ]first search)\b[^.]{0,30}\b(is (still )?optimal|guarantees (an |the )?(optimal|shortest))",
     "Depth-first search is not optimal."),
    (r"simple reflex agents?\b[^.]{0,50}\b(a|an) (model|goal|utility)[- ]based",
     "Model-based, goal-based and utility-based agents are not simple reflex agents."),
]


def claim_problems(question_text: str, answer: str) -> list:
    text = f"{question_text} {answer}"
    problems = [
        f"Incorrect technical claim. {correction}"
        for pattern, correction in FALSE_CLAIMS if re.search(pattern, text, re.I)
    ]

    bfs_shortest = re.search(
        r"\b(bfs|breadth[- ]first search)\b[^.]{0,60}\b(always|guarantees?)\b[^.]{0,40}\b(shortest|optimal)",
        text, re.I)

    if bfs_shortest and not QUALIFIED_COST.search(text):
        problems.append(
            "Incorrect technical claim. BFS finds the cheapest path only when all "
            "step costs are equal; state that assumption."
        )


    # Machine-learning fundamentals: reject category errors and universal claims.
    ml_false_claims = [
        (r"\bdbscan\b[^.]{0,100}\b(dimensionality reduction|reduces? dimensionality|preserves? variance|principal components?)\b",
         "DBSCAN is a density-based clustering algorithm, not a dimensionality-reduction method. Use PCA for dimensionality reduction."),
        (r"\b(classification|classifier)\b[^.]{0,100}\b(always|generally|typically|necessarily)\b[^.]{0,60}\b(larger|more)\s+(data|dataset|samples?)",
         "There is no general rule that classification requires more data than regression; data needs depend on task complexity, noise, class balance and model."),
        (r"\b(coefficients?|betas?)\b[^.]{0,100}\b(always|necessarily|inherently)\s+unique\b",
         "Least-squares coefficients are unique under the usual full-column-rank condition; rank-deficient designs can have non-unique solutions."),
        (r"\b(cross[- ]validation)\s+(?:on|using|with)\s+(?:a\s+)?(separate|held[- ]out)\s+test set\b",
         "Cross-validation estimates performance using folds of the training data; keep a separate held-out test set for final evaluation."),
        (r"\bdbscan\b[^.]{0,100}\b(elbow method|silhouette score)\b[^.]{0,100}\b(variance|dimensionality reduction)\b",
         "Do not attribute variance preservation or dimensionality reduction to DBSCAN; those are not DBSCAN outputs."),
    ]
    for pattern, correction in ml_false_claims:
        if re.search(pattern, text, re.I):
            problems.append(f"Incorrect technical claim. {correction}")

    return list(dict.fromkeys(problems))


def logic_problems(question_text: str, answer: str) -> list:
    problems = claim_problems(question_text, answer)

    if re.search(
        r"\b(apply|use|using)\b[^.?]{0,40}\b(dfs|depth[- ]first search)\b[^.?]{0,20}\bto find the shortest",
        question_text, re.I,
    ):
        problems.append("Invalid task: depth-first search does not guarantee a shortest path.")

    if broken_table(answer):
        problems.append("The truth table in the answer has inconsistent columns.")

    found = formulas_in(f"{question_text}\n{answer}")
    claim = answer.casefold()

    if len(found) == 2 and "equivalent" in claim:
        denied = re.search(r"\bnot\s+(logically\s+)?equivalent", claim)
        asserted = re.search(r"\b(are|is)\s+(therefore\s+)?(logically\s+)?equivalent\b", claim)
        # "If ... then they are equivalent" explains a method, it is not a verdict.
        conditional = re.search(r"\bif\b[^.]*\b(are|is)\s+(logically\s+)?equivalent", claim)

        if denied or (asserted and not conditional) or "and b are logically equivalent" in claim:
            same = all(a == b for a, b in truth_rows([tree for _, tree in found]))
            names = f"{found[0][0]} and {found[1][0]}"

            if denied and same:
                problems.append(f"Wrong claim: {names} ARE logically equivalent.")
            elif not denied and not same:
                problems.append(f"Wrong claim: {names} are NOT logically equivalent.")

    if len(found) == 1:
        name, tree = found[0]
        results = [row[0] for row in truth_rows([tree])]

        if re.search(r"\bis a tautology\b", claim) and not all(results):
            problems.append(f"Wrong claim: {name} is not a tautology.")
        if re.search(r"\bis (a contradiction|unsatisfiable|not satisfiable)\b", claim) and any(results):
            problems.append(f"Wrong claim: {name} is satisfiable.")

    return problems
