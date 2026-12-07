"""Source code exported from notebook cell 5. Run notebook cells in order."""

import ast
import pandas as pd
import numpy as np
from collections import defaultdict
import joblib

# Load trained ML model + feature columns
clf = joblib.load("python_risk_model.pkl")
feature_columns = list(pd.read_csv("python_ast_features.csv").columns)
feature_columns.remove("label")

safe_calls = ["print", "len", "sum", "range", "max", "min", "abs", "sorted"]
trivial_nodes = ["FunctionDef", "Return", "Expr", "Load", "Store", "FormattedValue", "JoinedStr", "arguments", "arg"]

keywords = ["eval", "exec", "input", "os.system", "subprocess.call", "pickle.load", "open"]

# ---------------------------
# AST nodes per line
# ---------------------------
def ast_nodes_by_line(code):
    line_nodes = defaultdict(list)
    try:
        tree = ast.parse(code)
    except:
        return line_nodes
    for node in ast.walk(tree):
        if hasattr(node, "lineno"):
            line_nodes[node.lineno].append(type(node).__name__)
    return line_nodes

# ---------------------------
# Analyze code and generate line-level test cases
# ---------------------------
def analyze_code_with_tests(code, clf, feature_columns):
    feat_dict = defaultdict(int)
    try:
        tree = ast.parse(code)
    except:
        return 1.0, {}, {}, {}  # unparsable code treated as high risk

    # Build ML features ignoring trivial nodes and safe calls
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            # simple function call
            if isinstance(node.func, ast.Name):
                if node.func.id not in safe_calls:
                    feat_dict[f"call_{node.func.id}"] += 1
            # attribute calls
            elif isinstance(node.func, ast.Attribute):
                parts = []
                cur = node.func
                while isinstance(cur, ast.Attribute):
                    parts.append(cur.attr)
                    cur = cur.value
                if isinstance(cur, ast.Name):
                    parts.append(cur.id)
                func_name = ".".join(reversed(parts))
                if func_name not in safe_calls:
                    feat_dict[f"call_{func_name}"] += 1

        node_type = type(node).__name__
        if node_type not in trivial_nodes:
            feat_dict[node_type] += 1
        if isinstance(node, ast.For):
            feat_dict["for_count"] += 1
        if isinstance(node, ast.While):
            feat_dict["while_count"] += 1
        if isinstance(node, ast.If):
            feat_dict["if_count"] += 1
        if isinstance(node, ast.Try):
            feat_dict["try_count"] += 1

    x_vec = [feat_dict.get(col, 0) for col in feature_columns]
    overall_risk = clf.predict_proba([x_vec])[0][1]

    # ---------------------------
    # Line-level analysis
    # ---------------------------
    line_nodes = ast_nodes_by_line(code)
    lines = code.splitlines()
    line_risks = {}
    explanations = {}
    suggested_tests = {}

    for line_no, nodes in line_nodes.items():
      node_score = 0
      keyword_hits = [kw for kw in keywords if kw in lines[line_no - 1]]

      for n in nodes:
        # skip trivial nodes
        if n in trivial_nodes:
            continue
        # skip safe calls
        if n.startswith("call_"):
            func_name = n[5:]
            if func_name in safe_calls:
                continue
            # dangerous call contributes to node_score
            node_score += feat_dict.get(n,0)
        # Only count dangerous non-call nodes (optional: can ignore For/While)
        elif n in ["For","While","If","Try"]:
            # count only if keywords exist on this line
            if keyword_hits:
                node_score += feat_dict.get(n,0)
        else:
            node_score += feat_dict.get(n,0)

    # Compute risk
        risk = 1 - np.exp(-0.05*node_score) + 0.25*len(keyword_hits)
        risk = min(risk,1.0)
    # force safe for harmless lines
        if lines[line_no-1].strip().startswith("def") and node_score==0 and not keyword_hits:
          risk = 0.0

        line_risks[line_no] = risk


        # Explanation / test suggestions
        msgs = []
        tests = []
        if keyword_hits:
            for kw in keyword_hits:
                msgs.append(f"High risk: '{kw}' executes untrusted input or system commands")
                if kw == "eval":
                    tests.append("Test safe and malicious input (e.g., '1+1', '__import__(\"os\").system(\"ls\")')")
                elif kw == "exec":
                    tests.append("Test safe and malicious code")
                elif kw == "input":
                    tests.append("Test normal and edge input")
                elif kw in ["os.system", "subprocess.call"]:
                    tests.append("Test safe and unexpected system commands")
                elif kw == "pickle.load":
                    tests.append("Test valid and malicious pickle files")
                elif kw == "open":
                    tests.append("Test file exists, missing file, invalid path")
        # Branch/loop suggestions
        for n in nodes:
            if n == "If":
                msgs.append("Branch detected: test both True/False paths")
                tests.append("Test True and False paths for this if-condition")
            if n == "For":
                msgs.append("Loop detected: test zero, one, multiple iterations")
                tests.append("Test loop with zero, one, multiple iterations")
            if n == "While":
                msgs.append("While loop detected: test zero, one, max iterations")
                tests.append("Test while-loop with zero, one, max iterations")
            if n == "Try":
                msgs.append("Try/Except block detected: test normal and exception cases")
                tests.append("Test both normal and exception handling")

        explanations[line_no] = " | ".join(msgs) if msgs else "No specific risk detected"
        suggested_tests[line_no] = tests if tests else ["No specific tests needed"]

    return overall_risk, line_risks, explanations, suggested_tests
