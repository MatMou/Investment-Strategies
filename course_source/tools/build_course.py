#!/usr/bin/env python3
"""Build the Investment Strategies course package.

For every week the source folder src/weekNN holds three files:
    notes.tex      body of the lecture notes
    problems.tex   body of the problem set, with \\solution{} answers
    notebook.py    worked examples in jupytext percent format

The script renders standalone .tex files, compiles them to PDF, converts and
executes the notebook, and writes everything to out/<package>/weekNN_<slug>/.

Usage:
    python build_course.py                 # everything
    python build_course.py --weeks 1 3     # selected weeks
    python build_course.py --parts notes   # only lecture notes
"""
import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

from refs import REFS

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"
SRC = ROOT / "src"
PACKAGE = "Investment_Strategies_Course"
OUT = ROOT / "out" / PACKAGE
COURSE = "Investment Strategies: Theory, Evidence and Implementation"

WEEKS = {
    1: ("foundations", "Foundations: Returns, Risk Premia and Performance Measurement"),
    2: ("passive", "Passive Investing and the Arithmetic of Active Management"),
    3: ("fundamental_valuation", "Fundamental Active Investing I: Valuation, Value and Growth"),
    4: ("active_management", "Fundamental Active Investing II: The Theory of Active Management"),
    5: ("factor_investing", "Systematic Factor Strategies"),
    6: ("trend_momentum", "Trend-Following and Momentum"),
    7: ("pairs_stat_arb", "Relative Value I: Pairs Trading and Statistical Arbitrage"),
    8: ("fixed_income_convertible_arb", "Relative Value II: Fixed-Income and Convertible Arbitrage"),
    9: ("event_driven", "Event-Driven Strategies"),
    10: ("global_macro", "Global Macro: Carry, Rates and Currencies"),
    11: ("income_yield", "Income and Yield Strategies"),
    12: ("asset_allocation", "Strategic and Tactical Asset Allocation"),
}

PSET_INSTRUCTIONS = (
    r"\textbf{Instructions.} Calculators and Python are permitted. Show all working, "
    r"since marks are awarded for method as well as for the final answer. Unless a "
    r"question states otherwise, returns are simple returns in decimal form, monthly "
    r"figures are annualised with 12 periods and daily figures with 252 periods, and "
    r"numerical answers should be reported to three significant figures."
)


def render(template, values):
    """Replace every {{KEY}} placeholder with its value."""
    text = template
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", value)
    return text


def cited_keys(body):
    """Return the set of citation keys used in a LaTeX body."""
    keys = set()
    for group in re.findall(r"\\cite[tp]?\*?(?:\[[^\]]*\])*\{([^}]+)\}", body):
        keys.update(k.strip() for k in group.split(","))
    for group in re.findall(r"\\nocite\{([^}]+)\}", body):
        keys.update(k.strip() for k in group.split(","))
    return keys


def bibliography(body):
    """Build a thebibliography block containing only the cited references."""
    keys = cited_keys(body)
    missing = sorted(k for k in keys if k not in REFS)
    if missing:
        raise KeyError(f"Unknown citation keys: {missing}")
    if not keys:
        return ""
    entries = sorted(keys, key=lambda k: REFS[k][1].lower())
    lines = [r"\begin{thebibliography}{99}", r"\setlength{\itemsep}{0.2em}", r"\small"]
    for key in entries:
        label, text = REFS[key]
        lines.append(rf"\bibitem[{label}]{{{key}}} {text}")
    lines.append(r"\end{thebibliography}")
    return "\n".join(lines)


def compile_tex(tex_path, runs=3):
    """Compile with pdflatex several times so references and page totals resolve."""
    for _ in range(runs):
        result = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
            cwd=tex_path.parent, capture_output=True, text=True,
        )
        if result.returncode != 0:
            errors = [ln for ln in result.stdout.splitlines() if ln.startswith("!")]
            context = result.stdout[-2500:]
            print(f"LaTeX failed for {tex_path}:\n" + "\n".join(errors) + "\n" + context, file=sys.stderr)
            return False
    log = (tex_path.with_suffix(".log")).read_text(errors="ignore")
    for pattern in ("Citation `", "undefined references", "Overfull \\hbox"):
        hits = [ln for ln in log.splitlines() if pattern in ln and "Overfull" not in pattern]
        if pattern.startswith("Overfull"):
            lines = log.splitlines()
            hits = [ln + " | " + lines[i + 1][:90] for i, ln in enumerate(lines)
                    if ln.startswith("Overfull \\hbox") and float(re.search(r"\(([\d.]+)pt", ln).group(1)) > 8]
        if hits:
            print(f"  warning in {tex_path.name}: {hits[:3]}")
    for ext in ("aux", "log", "out", "toc", "fls", "fdb_latexmk"):
        aux = tex_path.with_suffix("." + ext)
        if aux.exists():
            aux.unlink()
    return True


def week_dir(n):
    slug, _ = WEEKS[n]
    path = OUT / f"week{n:02d}_{slug}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def build_notes(n):
    _, title = WEEKS[n]
    body = (SRC / f"week{n:02d}" / "notes.tex").read_text(encoding="utf-8")
    refs = bibliography(body)
    template = (TOOLS / "notes_template.tex").read_text(encoding="utf-8")
    tex = render(template, {
        "COURSE": COURSE, "HEADER": f"Week {n}: Lecture notes",
        "TITLE": f"Week {n}: {title}", "SUBTITLE": "Lecture notes",
        "BODY": body, "REFERENCES": refs,
    })
    tex_path = week_dir(n) / f"week{n:02d}_lecture_notes.tex"
    tex_path.write_text(tex, encoding="utf-8")
    return compile_tex(tex_path)


def check_marks(body, total):
    marks = [int(m) for m in re.findall(r"\\question\{(\d+)\}", body)]
    if sum(marks) != total:
        print(f"  WARNING: marks add up to {sum(marks)}, not {total}")
    parts_ok = True
    return parts_ok


def build_pset(n, total=50):
    _, title = WEEKS[n]
    body = (SRC / f"week{n:02d}" / "problems.tex").read_text(encoding="utf-8")
    check_marks(body, total)
    template = (TOOLS / "pset_template.tex").read_text(encoding="utf-8")
    due = f"Due before the Week {n + 1} lecture" if n < 12 else "Due one week after the final lecture"
    ok = True
    for solutions, stem in ((False, "problem_set"), (True, "answer_set")):
        tex = render(template, {
            "SOLFLAG": r"\soltrue" if solutions else r"\solfalse",
            "COURSE": COURSE, "TITLE": f"Problem Set {n}", "TOPIC": title,
            "DUE": due, "TOTAL": str(total), "INSTRUCTIONS": PSET_INSTRUCTIONS,
            "BODY": body,
        })
        tex_path = week_dir(n) / f"week{n:02d}_{stem}.tex"
        tex_path.write_text(tex, encoding="utf-8")
        ok = compile_tex(tex_path) and ok
    return ok


def build_notebook(n):
    src = SRC / f"week{n:02d}" / "notebook.py"
    target = week_dir(n) / f"week{n:02d}_worked_examples.ipynb"
    subprocess.run(["jupytext", "--to", "ipynb", "--output", str(target), str(src)],
                   check=True, capture_output=True)
    result = subprocess.run(
        ["jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
         "--ExecutePreprocessor.timeout=600", str(target)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        print(f"Notebook failed for week {n}:\n{result.stderr[-3000:]}", file=sys.stderr)
        return False
    import nbformat
    nb = nbformat.read(str(target), 4)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata.setdefault("language_info", {"name": "python"})
    nbformat.write(nb, str(target))
    return True


def build_syllabus():
    body = (SRC / "syllabus.tex").read_text(encoding="utf-8")
    refs = bibliography(body)
    template = (TOOLS / "notes_template.tex").read_text(encoding="utf-8")
    tex = render(template, {
        "COURSE": COURSE, "HEADER": "Course syllabus", "TITLE": "Course Syllabus",
        "SUBTITLE": "Master's level, twelve weeks", "BODY": body, "REFERENCES": refs,
    })
    OUT.mkdir(parents=True, exist_ok=True)
    tex_path = OUT / "00_course_syllabus.tex"
    tex_path.write_text(tex, encoding="utf-8")
    return compile_tex(tex_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weeks", type=int, nargs="*", default=list(WEEKS))
    parser.add_argument("--parts", nargs="*", default=["syllabus", "notes", "pset", "nb"])
    args = parser.parse_args()

    status = {}
    if "syllabus" in args.parts and (SRC / "syllabus.tex").exists():
        status["syllabus"] = build_syllabus()
    for n in args.weeks:
        folder = SRC / f"week{n:02d}"
        if "notes" in args.parts and (folder / "notes.tex").exists():
            status[f"w{n} notes"] = build_notes(n)
        if "pset" in args.parts and (folder / "problems.tex").exists():
            status[f"w{n} pset"] = build_pset(n)
        if "nb" in args.parts and (folder / "notebook.py").exists():
            status[f"w{n} notebook"] = build_notebook(n)
    for key, ok in status.items():
        print(f"{'OK  ' if ok else 'FAIL'} {key}")
    for extra in ("README.md", "requirements.txt"):
        if (SRC / extra).exists():
            shutil.copy(SRC / extra, OUT / extra)
    sys.exit(0 if all(status.values()) else 1)


if __name__ == "__main__":
    main()
