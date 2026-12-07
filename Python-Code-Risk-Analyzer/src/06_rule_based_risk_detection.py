"""Source code exported from notebook cell 6. Run notebook cells in order."""

import ast

DANGEROUS_CALLS = {
    "eval": "Evaluate arbitrary code",
    "exec": "Execute arbitrary code",
    "input": "Untrusted user input",
    "os.system": "Execute system command",
    "subprocess.call": "Execute shell commands",
    "pickle.load": "Unsafe deserialization",
    "open": "File access",
}

def get_full_name(node):
    """Return full dotted name of a call (e.g. os.system)."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parts = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if isinstance(node, ast.Name):
            parts.append(node.id)
        return ".".join(reversed(parts))
    return None

def extract_line_nodes(tree, code_lines):
    """Map AST nodes to their line numbers."""
    line_map = {i: [] for i in range(1, len(code_lines) + 1)}
    for node in ast.walk(tree):
        if hasattr(node, "lineno"):
            line_map[node.lineno].append(node)
    return line_map

def analyze_code(code):
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return {
            "risk_score": 10,
            "emoji": "❌",
            "msg": f"Syntax Error: {e.msg}",
            "suggested_tests": ["Provide valid Python code to analyze."]
        }

    code_lines = code.split("\n")
    line_nodes = extract_line_nodes(tree, code_lines)

    total_risk = 0
    test_cases = []

    for lineno, nodes in line_nodes.items():
        for node in nodes:

            # --- Dangerous calls detection -----------------------------
            if isinstance(node, ast.Call):
                name = get_full_name(node.func)

                # SAFE detection for dangerous functions
                if name in DANGEROUS_CALLS:
                    total_risk += 5
                    test_cases.append(f"Line {lineno}: test {name} with safe and unsafe input.")

                # Unknown function call
                elif isinstance(node.func, ast.Name) and name not in DANGEROUS_CALLS:
                    total_risk += 1
                    test_cases.append(f"Line {lineno}: test unknown function '{name}'.")

            # --- Loop constructs ---------------------------------------
            if isinstance(node, (ast.For, ast.While)):
                total_risk += 1
                test_cases.append(f"Line {lineno}: test loop iterations + edge cases.")

            # --- Branches ---------------------------------------------
            if isinstance(node, ast.If):
                total_risk += 1
                test_cases.append(f"Line {lineno}: test both True/False paths.")

            # --- Exception handling -----------------------------------
            if isinstance(node, ast.Try):
                total_risk += 1
                test_cases.append(f"Line {lineno}: trigger try + except flow.")

    # --- Normalize score ---------------------------------------------
    if total_risk < 3:
        emoji = "🟢"
    elif total_risk < 7:
        emoji = "🟡"
    else:
        emoji = "🔴"

    return {
        "risk_score": total_risk,
        "emoji": emoji,
        "suggested_tests": list(dict.fromkeys(test_cases)),
    }
