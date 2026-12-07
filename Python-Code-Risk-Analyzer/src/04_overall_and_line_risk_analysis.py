"""Source code exported from notebook cell 4. Run notebook cells in order."""

import ast
import pandas as pd
import joblib
from collections import defaultdict
import numpy as np

# Load trained model
clf = joblib.load("python_risk_model.pkl")

# Function to get AST node types per line
def ast_nodes_by_line(code):
    """
    Returns a mapping: line number -> list of node types
    """
    try:
        tree = ast.parse(code)
    except:
        return {}
    line_nodes = defaultdict(list)
    for node in ast.walk(tree):
        if hasattr(node, "lineno"):
            line_nodes[node.lineno].append(type(node).__name__)
    return line_nodes

# Upgraded line-level risk computation
def compute_line_risk_smooth(code, clf, feature_columns, keywords=None):
    """
    Returns per-line risk scores and risky keywords.
    - More accurate handling of multiple calls & node types.
    - Smooth normalization of scores.
    """
    if keywords is None:
        keywords = ["eval", "exec", "input", "os.system"]

    # --- Extract AST features for the entire code ---
    feat_dict = defaultdict(int)
    tree = ast.parse(code)
    for node in ast.walk(tree):
        feat_dict[type(node).__name__] += 1

        # Function calls
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                feat_dict[f"call_{node.func.id}"] += 1
            elif isinstance(node.func, ast.Attribute):
                # handle obj.method()
                parts = []
                cur = node.func
                while isinstance(cur, ast.Attribute):
                    parts.append(cur.attr)
                    cur = cur.value
                if isinstance(cur, ast.Name):
                    parts.append(cur.id)
                feat_dict[f"call_{'.'.join(reversed(parts))}"] += 1

        # Loops and branches
        if isinstance(node, ast.For):
            feat_dict["for_count"] += 1
        if isinstance(node, ast.While):
            feat_dict["while_count"] += 1
        if isinstance(node, ast.If):
            feat_dict["if_count"] += 1
        if isinstance(node, ast.Try):
            feat_dict["try_count"] += 1
        if isinstance(node, ast.Constant):
            feat_dict["constant_count"] += 1

    # Align features with training columns
    x_vec = [feat_dict.get(col, 0) for col in feature_columns]
    overall_risk = clf.predict_proba([x_vec])[0][1]

    # --- Line-level risk ---
    line_nodes = ast_nodes_by_line(code)
    line_risks = {}
    lines = code.splitlines()

    for line_no, nodes in line_nodes.items():
        node_score = sum([feat_dict.get(node, 0) for node in nodes])

        # Keyword hits
        keyword_hits = [kw for kw in keywords if kw in lines[line_no - 1]]

        # More smooth calculation:
        # - Node score contributes proportionally
        # - Each keyword hit adds extra weight
        risk = 1 - np.exp(-0.1*node_score) + 0.25*len(keyword_hits)
        risk = min(risk, 1.0)  # normalize 0-1
        line_risks[line_no] = risk

    return overall_risk, line_risks


# Example usage

feature_columns = list(pd.read_csv("python_ast_features.csv").columns)
feature_columns.remove("label")

example_code = """
def risky_eval(user_input):
    eval(user_input)
    print("Done")
"""

overall_risk, line_risks = compute_line_risk_smooth(example_code, clf, feature_columns)

print("Overall risk score:", overall_risk)
print("Line-level risk:")
for line, score in line_risks.items():
    print(f"Line {line}: risk {score:.2f}")
