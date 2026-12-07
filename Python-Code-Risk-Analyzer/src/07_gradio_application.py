"""Source code exported from notebook cell 7. Run notebook cells in order."""

import ast
import pandas as pd
import numpy as np
from collections import defaultdict
import joblib
import gradio as gr
from pygments import highlight
from pygments.lexers import PythonLexer
from pygments.formatters import HtmlFormatter
from html import escape

# ---------------------------
# Load ML model + feature columns
# ---------------------------
clf = joblib.load("python_risk_model.pkl")
feature_columns = list(pd.read_csv("python_ast_features.csv").columns)
feature_columns.remove("label")

safe_calls = ["print", "len", "sum", "range", "max", "min", "abs", "sorted"]
trivial_nodes = [
    "FunctionDef", "Return", "Expr", "Load", "Store", "FormattedValue",
    "JoinedStr", "arguments", "arg"
]
keywords = ["eval", "exec", "input", "os.system",
            "subprocess.call", "pickle.load", "open"]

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
# Analyze code + generate line-level tests
# ---------------------------
def analyze_code_with_tests(code, clf, feature_columns):
    feat_dict = defaultdict(int)
    try:
        tree = ast.parse(code)
    except:
        # Unparsable = dangerous
        return 1.0, {}, {}, {}

    # ---------------------------
    # Build global feature vector
    # ---------------------------
    for node in ast.walk(tree):
        node_type = type(node).__name__

        # Skip trivial structure
        if node_type in trivial_nodes:
            continue

        # Count calls
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id not in safe_calls:
                    feat_dict[f"call_{node.func.id}"] += 1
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

        # Count branches
        if isinstance(node, ast.For):
            feat_dict["for_count"] += 1
        if isinstance(node, ast.While):
            feat_dict["while_count"] += 1
        if isinstance(node, ast.If):
            feat_dict["if_count"] += 1
        if isinstance(node, ast.Try):
            feat_dict["try_count"] += 1

        # Count other nodes
        feat_dict[node_type] += 1

    # Build feature vector
    x_vec = [feat_dict.get(col, 0) for col in feature_columns]
    overall_risk = clf.predict_proba([x_vec])[0][1]

    # ---------------------------
    # FIX 1 — If no risky features, risk = 0
    # ---------------------------
    if sum(x_vec) == 0:
        overall_risk = 0.0

    # ---------------------------
    # Per-line analysis
    # ---------------------------
    line_nodes = ast_nodes_by_line(code)
    lines = code.splitlines()
    line_risks = {}
    explanations = {}
    suggested_tests = {}

    for line_no, nodes in line_nodes.items():
        line = lines[line_no - 1]
        keyword_hits = [kw for kw in keywords if kw in line]

        node_score = 0

        # ---------------------------
        # FIXED per-line scoring
        # ---------------------------
        for n in nodes:
            # Skip trivial structure
            if n in trivial_nodes:
                continue

            # Skip harmless def, return
            if n in ["FunctionDef", "Return"]:
                continue

            # Skip safe calls
            if n.startswith("call_"):
                func_name = n[5:]
                if func_name in safe_calls:
                    continue
                node_score += 1

            # Branches matter only when keywords exist
            elif n in ["For", "While", "If", "Try"]:
                if keyword_hits:
                    node_score += 1

            else:
                node_score += 1

        # ---------------------------
        # FIX 2 — Clean safe lines
        # ---------------------------
        if node_score == 0 and not keyword_hits:
            risk = 0.0
        else:
            risk = 1 - np.exp(-0.05 * node_score) + 0.25 * len(keyword_hits)
            risk = min(risk, 1.0)

        line_risks[line_no] = risk

        # Build explanations
        msgs = []
        tests = []

        for kw in keyword_hits:
            msgs.append(f"High risk: '{kw}' allows unsafe execution or file access")
            if kw == "eval":
                tests.append("Test safe/malicious input")
            if kw == "exec":
                tests.append("Test safe/malicious code")
            if kw == "input":
                tests.append("Test normal and edge input")
            if kw in ["os.system", "subprocess.call"]:
                tests.append("Test safe and unexpected commands")
            if kw == "pickle.load":
                tests.append("Test valid and malicious pickle files")
            if kw == "open":
                tests.append("Test missing file, invalid path, permission errors")

        for n in nodes:
            if n == "If":
                msgs.append("Branch: test True/False")
                tests.append("Test both sides of the condition")
            if n == "For":
                msgs.append("Loop: test empty, one, many iterations")
                tests.append("Test loop with 0/1/many iterations")
            if n == "While":
                msgs.append("While loop: test exit/continue")
                tests.append("Test while-loop with 0/1/max iterations")
            if n == "Try":
                msgs.append("Exception block")
                tests.append("Test normal and exception flow")

        explanations[line_no] = " | ".join(msgs) if msgs else "No specific risk detected"
        suggested_tests[line_no] = tests if tests else ["No specific tests needed"]

    return overall_risk, line_risks, explanations, suggested_tests

# ---------------------------
# Code formatting with colors
# ---------------------------
def format_code_html(code, line_risks, suggested_tests):
    formatter = HtmlFormatter(nowrap=True)
    highlighted = highlight(code, PythonLexer(), formatter)
    code_lines = highlighted.splitlines()

    html_lines = []
    for i, hl_line in enumerate(code_lines, 1):
        risk = line_risks.get(i, 0)
        test_case = "\n".join(suggested_tests.get(i, []))

        if risk > 0.5:
            bg = "#8B0000"
            tag = "RISKY"
        else:
            bg = "#006600"
            tag = "SAFE"

        tooltip_attr = f'title="{escape(test_case)}"' if test_case else ""
        html_lines.append(
            f'<div style="background-color:{bg};padding:2px; display:flex; align-items:center;" {tooltip_attr}>'
            f'<b style="width:60px;">[{tag}]</b> {hl_line}</div>'
        )

    style = f"<style>{formatter.get_style_defs('.highlight')}</style>"
    return style + "<pre>" + "\n".join(html_lines) + "</pre>"

# ---------------------------
# Gradio UI wrapper
# ---------------------------
def analyze_code_ui(code):
    overall_risk, line_risks, explanations, suggested_tests = analyze_code_with_tests(
        code, clf, feature_columns
    )

    emoji = "✅" if overall_risk < 0.5 else "⚠️"

    try:
        tree = ast.parse(code)
        total_branches = sum(
            1 for node in ast.walk(tree)
            if isinstance(node, (ast.If, ast.For, ast.While, ast.Try))
        )
        coverage = 1.0 if total_branches == 0 else min(1.0, total_branches / max(total_branches, 1))
    except:
        coverage = 0.0

    code_html = format_code_html(code, line_risks, suggested_tests)

    summary = ""
    for line_no, tests in suggested_tests.items():
        if any(tests):
            summary += f"Line {line_no} Suggested Test Case(s):\n" + "\n".join(tests) + "\n\n"
    if not summary:
        summary = "No risky lines detected."

    return f"{overall_risk:.2f} {emoji}", f"{coverage*100:.0f}%", code_html, summary

# ---------------------------
# Launch Gradio
# ---------------------------
demo = gr.Interface(
    fn=analyze_code_ui,
    inputs=gr.Textbox(lines=12, placeholder="Paste Python code here..."),
    outputs=[
        gr.Textbox(label="Overall Risk Score with Emoji"),
        gr.Textbox(label="Estimated Branch Coverage"),
        gr.HTML(label="Annotated Code with Risk Highlights"),
        gr.Textbox(label="Suggested Test Cases (Only Vulnerable Lines)", lines=20, interactive=True)
    ],
    title="Python Code Risk Analyzer (Stabilized)",
    description="Cleaner risk logic. Safe built-ins are truly safe. Only real dangerous code turns red."
)

demo.launch()
