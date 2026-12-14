#!/usr/bin/env python3
"""Build the GitHub Pages site for the course.

Reads the LaTeX sources in src/ and the compiled materials in out/, and writes a
static site to <repo>/docs, ready to be served by GitHub Pages ("Deploy from a
branch", folder /docs).

Usage:
    python build_site.py --repo /path/to/repo [--no-answers]
"""
import argparse
import html
import re
import shutil
import subprocess
from pathlib import Path

from refs import REFS
from build_course import WEEKS, COURSE, PACKAGE

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
OUT = ROOT / "out" / PACKAGE
ASSETS = Path(__file__).resolve().parent / "site_assets"

PARTS = [
    ("Foundations", [1, 2]),
    ("Security selection and systematic styles", [3, 4, 5, 6]),
    ("Arbitrage and corporate events", [7, 8, 9]),
    ("Macro, income and allocation", [10, 11, 12]),
]

BLURBS = {
    1: "How to measure returns, what the CAPM benchmark requires, and why a decade of data rarely proves skill.",
    2: "Why the average active euro must lag the index after costs, and what index funds really deliver.",
    3: "Dividend, cash flow and residual income valuation, and the competing explanations of the value premium.",
    4: "Turning forecasts into portfolios: Treynor and Black, the information ratio and the fundamental law.",
    5: "Building and testing value, momentum, profitability and low-risk factors, and the multiple-testing problem.",
    6: "Volatility-scaled trend-following across futures markets, its convex payoff and momentum crashes.",
    7: "Cointegration, Ornstein-Uhlenbeck spreads, statistical arbitrage and the limits of arbitrage.",
    8: "Yield-curve butterflies, repo financing, liquidity spirals, convertible bonds and smoothed returns.",
    9: "Merger arbitrage as a short put on the market, event studies and the Merton model of default.",
    10: "Interest parity, the carry trade and its crashes, carry across asset classes and policy rules.",
    11: "Credit spreads and expected losses, covered calls, put writing and the variance risk premium.",
    12: "Shrinkage, Black-Litterman, risk parity, rebalancing rules and combining the strategy families.",
}

# Payoff shape against the market of the strategy studied each week (used for the glyphs).
SHAPES = {1: "linear", 2: "linear", 3: "linear", 4: "linear", 5: "linear", 6: "convex",
          7: "concave", 8: "concave", 9: "concave", 10: "concave", 11: "concave", 12: "mixed"}

READINGS = {
    1: ["sharpe1964", "jensen1968", "lo2002", "grossmanstiglitz1980"],
    2: ["sharpe1991", "french2008", "berkgreen2004", "petajisto2011"],
    3: ["ohlson1995", "campbellshiller1988", "lsv1994", "piotroski2000"],
    4: ["treynorblack1973", "grinold1989", "clarke2002"],
    5: ["famafrench1993", "famafrench2015", "famamacbeth1973", "hlz2016"],
    6: ["jt1993", "mop2012", "danielmoskowitz2016"],
    7: ["ggr2006", "avellanedalee2010", "shleifervishny1997"],
    8: ["dly2007", "brunnermeierpedersen2009", "mitchellpulvino2012", "glm2004"],
    9: ["mitchellpulvino2001", "mackinlay1997", "merton1974"],
    10: ["fama1984", "lrv2011", "kmpv2018", "bnp2009"],
    11: ["egam2001", "carrwu2009", "coval2001", "hartzmarksolomon2019"],
    12: ["bhb1986", "ibbotsonkaplan2000", "blacklitterman1992", "afp2012"],
}

KATEX_MACROS = r"""{"\\E":"\\mathbb{E}","\\Var":"\\operatorname{Var}","\\Cov":"\\operatorname{Cov}","\\Corr":"\\operatorname{Corr}","\\SR":"\\mathit{SR}","\\IR":"\\mathit{IR}","\\bm":"\\boldsymbol{#1}"}"""


# --------------------------------------------------------------------------- LaTeX helpers

def cite_parts(key):
    label = REFS[key][0]
    m = re.match(r"(.*?)\((\d{4})\)", label)
    return m.group(1).replace("~", " "), m.group(2)


def replace_citations(text):
    def citet(m):
        note, keys = m.group(1), [k.strip() for k in m.group(2).split(",")]
        out = []
        for k in keys:
            who, year = cite_parts(k)
            out.append(f"{who} ({year}{', ' + note if note else ''})")
        return "; ".join(out)

    def citep(m):
        keys = [k.strip() for k in m.group(2).split(",")]
        return "(" + "; ".join(", ".join(cite_parts(k)) for k in keys) + ")"

    text = re.sub(r"\\citet(?:\[([^\]]*)\])?\{([^}]+)\}", citet, text)
    text = re.sub(r"\\citep(?:\[([^\]]*)\])?\{([^}]+)\}", citep, text)
    return text


def label_numbers(tex):
    """Map equation, figure and table labels to their printed numbers."""
    numbers, counters = {}, {"equation": 0, "figure": 0, "table": 0}
    for m in re.finditer(r"\\begin\{(equation|figure|table)\}(.*?)\\end\{\1\}", tex, re.S):
        env = m.group(1)
        counters[env] += 1
        lab = re.search(r"\\label\{([^}]+)\}", m.group(2))
        if lab:
            numbers[lab.group(1)] = counters[env]
    return numbers


def latex_to_html(fragment, numbers):
    t = replace_citations(fragment)
    t = re.sub(r"\\eqref\{([^}]+)\}", lambda m: f"({numbers.get(m.group(1), '?')}) of the lecture notes", t)
    t = re.sub(r"~?\\ref\{([^}]+)\}", lambda m: f" {numbers.get(m.group(1), '?')} of the lecture notes", t)
    t = t.replace(r"\begin{enumerate}[leftmargin=1.8em]", r"\begin{enumerate}")
    result = subprocess.run(["pandoc", "-f", "latex", "-t", "html", "--katex", "--wrap=none"],
                            input=t, capture_output=True, text=True, check=True)
    return result.stdout


def ref_to_html(key):
    t = REFS[key][1]
    t = re.sub(r"\\textit\{([^}]*)\}", r"<em>\1</em>", t)
    t = t.replace(r"\&", "&amp;").replace("--", "&ndash;").replace("~", "&nbsp;")
    t = t.replace(r'\"{\i}', "&iuml;").replace(r"\ldots\ ", "&hellip; ").replace(r"\ldots", "&hellip;")
    t = t.replace("`", "&lsquo;").replace("'", "&rsquo;")
    return t


def section_text(tex, title, starred=False):
    head = r"\section*{" + title + "}" if starred else r"\section{" + title + "}"
    if head not in tex:
        return ""
    rest = tex.split(head, 1)[1]
    end = re.search(r"\\section\*?\{", rest)
    return (rest[: end.start()] if end else rest).strip()


def parse_notes(week):
    tex = (SRC / f"week{week:02d}" / "notes.tex").read_text(encoding="utf-8")
    numbers = label_numbers(tex)
    objectives = section_text(tex, "Learning objectives", starred=True)
    lead, _, items = objectives.partition("(1)")
    items = [s.strip().rstrip(";").removesuffix(" and").strip() for s in re.split(r"\(\d+\)", "(1)" + items) if s.strip()]
    items = [re.sub(r";?\s*and$", "", s).rstrip(".;") for s in items]
    sections = [s for s in re.findall(r"\\section\{([^}]+)\}", tex) if s not in ("Summary", "Discussion questions")]
    return {
        "objectives_lead": lead.strip(),
        "objectives": [latex_to_html(s, numbers) for s in items],
        "sections": [latex_to_html(s, numbers).strip() for s in sections],
        "summary": latex_to_html(section_text(tex, "Summary"), numbers),
        "questions": latex_to_html(section_text(tex, "Discussion questions"), numbers),
        "further": latex_to_html(section_text(tex, "Further reading", starred=True), numbers),
    }


def strip_p(fragment):
    return re.sub(r"^<p>|</p>\s*$", "", fragment.strip())


# --------------------------------------------------------------------------- file helpers

def pdf_pages(path):
    out = subprocess.run(["pdfinfo", str(path)], capture_output=True, text=True).stdout
    m = re.search(r"Pages:\s+(\d+)", out)
    return int(m.group(1)) if m else 0


def human_size(path):
    size = path.stat().st_size
    return f"{size / 1e6:.1f} MB" if size >= 1e6 else f"{size / 1e3:.0f} kB"


# --------------------------------------------------------------------------- page chrome

def glyph(shape, size=(44, 28), cls="glyph"):
    w, h = size
    paths = {
        "linear": f"M2 {h - 3} L{w - 2} 3",
        "convex": f"M2 3 Q{w / 2} {2 * h - 6} {w - 2} 3",
        "concave": f"M2 {h - 3} C{w * 0.32} {h * 0.42} {w * 0.42} {h * 0.3} {w * 0.6} {h * 0.3} L{w - 2} {h * 0.3}",
    }
    labels = {"linear": "Payoff roughly linear in the market",
              "convex": "Convex payoff: gains in large moves",
              "concave": "Concave payoff: small gains, rare large losses",
              "mixed": "Combines linear, convex and concave payoffs"}
    if shape == "mixed":
        body = "".join(f'<path class="p-{s}" d="{paths[s]}"/>' for s in ("linear", "convex", "concave"))
    else:
        body = f'<path class="p-{shape}" d="{paths[shape]}"/>'
    axis = f'<path class="axis" d="M2 {h / 2} H{w - 2} M{w / 2} 2 V{h - 2}"/>'
    return (f'<svg class="{cls}" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
            f'aria-label="{labels[shape]}"><title>{labels[shape]}</title>{axis}{body}</svg>')


def page(title, body, depth=0, description="", active=""):
    up = "../" * depth
    nav = [("Schedule", f"{up}index.html#schedule", "schedule"),
           ("Syllabus", f"{up}syllabus.html", "syllabus"),
           ("Materials", f"{up}index.html#materials", "materials")]
    nav_html = "".join(f'<a href="{href}"{" aria-current=\"page\"" if key == active else ""}>{label}</a>'
                       for label, href, key in nav)
    desc = html.escape(description or "A twelve-week master's course on investment strategies: theory, evidence and implementation.")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<meta name="description" content="{desc}">
<meta property="og:title" content="{html.escape(title)}">
<meta property="og:description" content="{desc}">
<link rel="icon" href="{up}assets/favicon.svg" type="image/svg+xml">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Public+Sans:wght@400;500;600&family=Spectral:ital,wght@0,400;0,500;0,600;0,700;1,400&display=swap" rel="stylesheet">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<link rel="stylesheet" href="{up}assets/style.css">
</head>
<body>
<a class="skip" href="#main">Skip to content</a>
<header class="site-header">
  <div class="wrap header-inner">
    <a class="wordmark" href="{up}index.html">Investment Strategies</a>
    <nav aria-label="Main">{nav_html}</nav>
  </div>
</header>
<main id="main">
{body}
</main>
<footer class="site-footer">
  <div class="wrap footer-inner">
    <p><strong>{html.escape(COURSE)}</strong><br>Twelve weeks of lecture notes, problem sets, answer sets and Python notebooks.</p>
    <p>Notebooks use simulated data and run offline. Lecture notes list their references in full; please verify bibliographic details before formal citation.</p>
  </div>
</footer>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script>
window.KATEX_MACROS = {KATEX_MACROS};
</script>
<script defer src="{up}assets/site.js"></script>
</body>
</html>
"""


# --------------------------------------------------------------------------- pages

def hero_svg():
    return """<svg class="hero-figure" viewBox="0 0 540 390" role="img" aria-labelledby="hero-fig-title hero-fig-desc">
  <title id="hero-fig-title">Three payoff shapes</title>
  <desc id="hero-fig-desc">Strategy return plotted against market return: a straight line for passive investing, a U-shaped curve for trend-following, and a curve with limited upside and large downside for carry, credit and option writing.</desc>
  <g class="grid"><path d="M310 30 V370 M110 200 H515"/></g>
  <g class="ticks">
    <text x="515" y="224" text-anchor="end">market return</text>
    <text x="320" y="42">strategy return</text>
  </g>
  <path class="curve linear" d="M120 290 L500 110"/>
  <path class="curve convex" d="M120 75 Q310 345 500 75"/>
  <path class="curve concave" d="M120 352 C 210 212, 262 184, 330 180 S 450 178 500 178"/>
  <g class="curve-labels">
    <text class="l-convex" x="108" y="81" text-anchor="end">convex</text>
    <text class="l-linear" x="108" y="296" text-anchor="end">linear</text>
    <text class="l-concave" x="108" y="358" text-anchor="end">concave</text>
  </g>
</svg>"""


def build_index(weeks_data, materials_zip):
    rows = []
    for part, weeks in PARTS:
        items = []
        for w in weeks:
            items.append(f"""<li class="week-row">
  <a class="week-link" href="weeks/week{w:02d}.html">
    <span class="week-num" aria-hidden="true">{w}</span>
    <span class="week-text"><span class="week-title"><span class="visually-hidden">Week {w}: </span>{html.escape(WEEKS[w][1])}</span>
    <span class="week-blurb">{html.escape(BLURBS[w])}</span></span>
    {glyph(SHAPES[w])}
  </a>
</li>""")
        rows.append(f'<section class="part"><h3>{html.escape(part)}</h3><ol class="weeks" start="{weeks[0]}">{"".join(items)}</ol></section>')

    lenses = [
        ("Source of return", "Is the strategy paid for bearing a risk, for correcting a mispricing, or for supplying liquidity? The answer says whether the return should persist and who should hold it."),
        ("Counterparty", "Every expected return is someone else's cost. We identify the hedger, index fund, central bank or extrapolating investor on the other side of each trade."),
        ("Payoff shape", "Linear, convex or concave in the market. The shape decides how a strategy behaves in a crisis and how badly a Sharpe ratio can mislead."),
        ("Implementation", "Costs, capacity, leverage and financing. Many strategies that work on paper fail here, and the notebooks make the costs explicit."),
    ]
    lens_html = "".join(f"<div class=\"lens\"><h3>{t}</h3><p>{d}</p></div>" for t, d in lenses)

    body = f"""
<section class="hero">
  <div class="wrap hero-grid">
    <div class="hero-text">
      <h1>Investment Strategies</h1>
      <p class="hero-sub">A twelve-week master's course on the strategies used by asset managers and hedge funds: what each one is paid for, who is on the other side of the trade, and what happens to it in a crisis.</p>
      <div class="actions">
        <a class="button primary" href="weeks/week01.html">Start with Week 1</a>
        <a class="button" href="syllabus.html">Read the syllabus</a>
      </div>
    </div>
    <figure class="hero-art">
      {hero_svg()}
      <figcaption>Most strategies in the course fall into one of three payoff shapes against the market. The shape is the thread that ties the twelve weeks together.</figcaption>
    </figure>
  </div>
</section>

<section class="facts" aria-label="Course at a glance">
  <div class="wrap">
    <dl class="fact-grid">
      <div><dt>Level</dt><dd>Master's in finance; also suited to quantitative practitioners</dd></div>
      <div><dt>Length</dt><dd>Twelve weeks, plus project presentations in Week 13</dd></div>
      <div><dt>Each week</dt><dd>Lecture notes, a 50-mark problem set, an answer set and an executed notebook</dd></div>
      <div><dt>Prerequisites</dt><dd>Portfolio theory, regression, basic option pricing and introductory Python</dd></div>
    </dl>
  </div>
</section>

<section class="lenses-section">
  <div class="wrap">
    <h2>Four questions asked of every strategy</h2>
    <div class="lenses">{lens_html}</div>
  </div>
</section>

<section id="schedule" class="schedule">
  <div class="wrap">
    <div class="schedule-head">
      <h2>Schedule</h2>
      <p class="legend">The small chart beside each week shows the typical payoff of that week's strategy against the market:
        <span>{glyph("linear", (30, 20), "glyph inline")} linear</span>
        <span>{glyph("convex", (30, 20), "glyph inline")} convex</span>
        <span>{glyph("concave", (30, 20), "glyph inline")} concave</span>
      </p>
    </div>
    {"".join(rows)}
  </div>
</section>

<section id="materials" class="materials">
  <div class="wrap materials-grid">
    <div>
      <h2>Using the materials</h2>
      <p>Read the lecture notes before each session. Problem sets are designed to be submitted before the following week; answer sets include a marking scheme. Each week's notebook reproduces the lecture's key results on simulated data with known true parameters, so you can see exactly how estimation error, costs and tail risk affect what you measure.</p>
      <p>Notebooks need Python 3.10 or later with numpy, pandas, matplotlib, scipy and statsmodels. You can view them online, download them, or open them in Google Colab from each week's page.</p>
    </div>
    <div class="download-panel">
      <h3>Download everything</h3>
      <p>All PDFs, LaTeX sources and notebooks in one archive.</p>
      <a class="button primary" href="downloads/{materials_zip.name}">Download the course archive ({human_size(materials_zip)})</a>
      <p class="small"><a href="syllabus.html">Syllabus</a> &middot; <a href="materials/00_course_syllabus.pdf">Syllabus PDF</a></p>
    </div>
  </div>
</section>
"""
    return page(f"{COURSE}", body, depth=0, active="schedule")


def material_item(href, label, meta, kind):
    return f'<li class="mat mat-{kind}"><a href="{href}">{label}</a><span class="meta">{meta}</span></li>'


def build_week(w, data, folder, answers):
    slug, title = WEEKS[w]
    rel = f"../materials/week{w:02d}"
    notes = folder / f"week{w:02d}_lecture_notes.pdf"
    pset = folder / f"week{w:02d}_problem_set.pdf"
    ans = folder / f"week{w:02d}_answer_set.pdf"
    nb = folder / f"week{w:02d}_worked_examples.ipynb"
    items = [
        material_item(f"{rel}/{notes.name}", "Lecture notes", f"PDF, {pdf_pages(notes)} pages", "pdf"),
        material_item(f"{rel}/{pset.name}", "Problem set", f"PDF, {pdf_pages(pset)} pages, 50 marks", "pdf"),
    ]
    if answers:
        items.append(material_item(f"{rel}/{ans.name}", "Answer set", f"PDF, {pdf_pages(ans)} pages, with marking scheme", "pdf"))
    nb_items = [
        material_item(f"../notebooks/week{w:02d}.html", "View the notebook", "Rendered with outputs", "view"),
        material_item(f"{rel}/{nb.name}", "Download notebook", f"Jupyter, {human_size(nb)}", "ipynb"),
        f'<li class="mat mat-colab" data-colab="docs/materials/week{w:02d}/{nb.name}" hidden><a href="#">Open in Google Colab</a><span class="meta">Runs in the browser</span></li>',
    ]
    src_items = [
        material_item(f"{rel}/week{w:02d}_lecture_notes.tex", "Notes source", "LaTeX", "tex"),
        material_item(f"{rel}/week{w:02d}_problem_set.tex", "Problem set source", "LaTeX", "tex"),
    ]
    if answers:
        src_items.append(material_item(f"{rel}/week{w:02d}_answer_set.tex", "Answer set source", "LaTeX", "tex"))

    part = next(p for p, ws in PARTS if w in ws)
    objectives = "".join(f"<li>{strip_p(o)}</li>" for o in data["objectives"])
    topics = "".join(f"<li>{strip_p(s)}</li>" for s in data["sections"])
    readings = "".join(f"<li>{ref_to_html(k)}</li>" for k in READINGS[w])
    prev_link = f'<a class="pager prev" href="week{w - 1:02d}.html"><span>Previous</span>Week {w - 1}: {html.escape(WEEKS[w - 1][1])}</a>' if w > 1 else '<span></span>'
    next_link = f'<a class="pager next" href="week{w + 1:02d}.html"><span>Next</span>Week {w + 1}: {html.escape(WEEKS[w + 1][1])}</a>' if w < 12 else '<span></span>'

    body = f"""
<div class="wrap">
  <nav class="crumbs" aria-label="Breadcrumb"><a href="../index.html">Course</a> <span aria-hidden="true">/</span> <a href="../index.html#schedule">{html.escape(part)}</a> <span aria-hidden="true">/</span> <span>Week {w}</span></nav>
  <header class="week-header">
    <span class="big-num" aria-hidden="true">{w}</span>
    <div>
      <h1><span class="visually-hidden">Week {w}: </span>{html.escape(title)}</h1>
      <p class="week-lede">{html.escape(BLURBS[w])}</p>
    </div>
  </header>
  <div class="week-layout">
    <article class="week-main prose">
      <h2>Learning objectives</h2>
      <p>{html.escape(data["objectives_lead"]).replace("After this week students should be able to", "By the end of the week you should be able to")}</p>
      <ol class="objectives">{objectives}</ol>
      <h2>Key ideas</h2>
      {data["summary"]}
      <h2>Topics in the lecture notes</h2>
      <ol class="topics">{topics}</ol>
      <h2>Core readings</h2>
      <ul class="refs">{readings}</ul>
      <p class="further"><strong>Further reading.</strong> {strip_p(data["further"])}</p>
      <h2>Discussion questions</h2>
      {data["questions"]}
    </article>
    <aside class="week-side" aria-label="Materials for week {w}">
      <div class="side-block">
        <h2>Materials</h2>
        <ul class="mats">{"".join(items)}</ul>
      </div>
      <div class="side-block">
        <h2>Worked examples</h2>
        <ul class="mats">{"".join(nb_items)}</ul>
      </div>
      <div class="side-block quiet">
        <h2>Sources</h2>
        <ul class="mats">{"".join(src_items)}</ul>
      </div>
      <div class="side-block quiet shape">
        {glyph(SHAPES[w], (88, 56), "glyph large")}
        <p>{glyph_caption(SHAPES[w])}</p>
      </div>
    </aside>
  </div>
  <nav class="pagers" aria-label="Week navigation">{prev_link}{next_link}</nav>
</div>
"""
    return page(f"Week {w}: {title} | Investment Strategies", body, depth=1,
                description=f"Week {w} of {COURSE}: {BLURBS[w]}")


def glyph_caption(shape):
    return {"linear": "Typical payoff against the market: roughly linear.",
            "convex": "Typical payoff against the market: convex, gaining in large moves of either sign.",
            "concave": "Typical payoff against the market: concave, with steady gains and occasional large losses.",
            "mixed": "Combining strategies with linear, convex and concave payoffs."}[shape]


def build_syllabus():
    tex = (SRC / "syllabus.tex").read_text(encoding="utf-8")
    tex = tex.replace(r">{\raggedright\arraybackslash}", "")
    numbers = {}
    body_html = latex_to_html(tex, numbers)
    pdf = OUT / "00_course_syllabus.pdf"
    body = f"""
<div class="wrap">
  <nav class="crumbs" aria-label="Breadcrumb"><a href="index.html">Course</a> <span aria-hidden="true">/</span> <span>Syllabus</span></nav>
  <header class="week-header syllabus-header">
    <div>
      <h1>Syllabus</h1>
      <p class="week-lede">Course description, outcomes, assessment and the weekly schedule. <a href="materials/00_course_syllabus.pdf">Download the PDF</a> ({pdf_pages(pdf)} pages).</p>
    </div>
  </header>
  <article class="prose syllabus">{body_html}</article>
</div>
"""
    return page(f"Syllabus | {COURSE}", body, depth=0, active="syllabus")


def notebook_page(w, src_ipynb, target):
    tmp = target.with_suffix(".tmp.html")
    subprocess.run(["jupyter", "nbconvert", "--to", "html", "--template", "lab", "--output",
                    tmp.name, "--output-dir", str(target.parent), str(src_ipynb)],
                   check=True, capture_output=True)
    content = tmp.read_text(encoding="utf-8")
    tmp.unlink()
    bar = (f'<div style="position:sticky;top:0;z-index:100;background:#0E5B4B;color:#fff;'
           f'font:500 15px/1.4 \'Public Sans\',system-ui,sans-serif;padding:10px 20px;display:flex;'
           f'gap:24px;flex-wrap:wrap;align-items:center">'
           f'<a href="../weeks/week{w:02d}.html" style="color:#fff">Back to Week {w}: {html.escape(WEEKS[w][1])}</a>'
           f'<a href="../materials/week{w:02d}/{src_ipynb.name}" style="color:#E4EEEA">Download .ipynb</a></div>')
    content = re.sub(r"(<body[^>]*>)", r"\1" + bar.replace("\\", "\\\\"), content, count=1)
    content = re.sub(r"<title>.*?</title>", f"<title>Week {w} worked examples | Investment Strategies</title>", content, count=1, flags=re.S)
    target.write_text(content, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--no-answers", action="store_true", help="omit answer sets from the site")
    args = parser.parse_args()
    answers = not args.no_answers

    docs = Path(args.repo) / "docs"
    if docs.exists():
        shutil.rmtree(docs)
    for sub in ("assets", "weeks", "notebooks", "materials", "downloads"):
        (docs / sub).mkdir(parents=True, exist_ok=True)
    for f in ASSETS.iterdir():
        shutil.copy(f, docs / "assets" / f.name)
    (docs / ".nojekyll").write_text("")

    # Materials
    shutil.copy(OUT / "00_course_syllabus.pdf", docs / "materials")
    shutil.copy(OUT / "00_course_syllabus.tex", docs / "materials")
    for w, (slug, _) in WEEKS.items():
        folder = OUT / f"week{w:02d}_{slug}"
        dest = docs / "materials" / f"week{w:02d}"
        dest.mkdir(exist_ok=True)
        for f in folder.iterdir():
            if not answers and "answer_set" in f.name:
                continue
            shutil.copy(f, dest / f.name)

    archive_base = docs / "downloads" / "investment-strategies-course"
    staging = Path("/tmp/site_archive") / "investment-strategies-course"
    if staging.parent.exists():
        shutil.rmtree(staging.parent)
    shutil.copytree(OUT, staging, ignore=None if answers else shutil.ignore_patterns("*answer_set*"))
    archive = Path(shutil.make_archive(str(archive_base), "zip", staging.parent, staging.name))

    weeks_data = {}
    for w, (slug, _) in WEEKS.items():
        data = parse_notes(w)
        weeks_data[w] = data
        folder = OUT / f"week{w:02d}_{slug}"
        (docs / "weeks" / f"week{w:02d}.html").write_text(build_week(w, data, folder, answers), encoding="utf-8")
        notebook_page(w, folder / f"week{w:02d}_worked_examples.ipynb", docs / "notebooks" / f"week{w:02d}.html")
        print(f"week {w} done")

    (docs / "index.html").write_text(build_index(weeks_data, archive), encoding="utf-8")
    (docs / "syllabus.html").write_text(build_syllabus(), encoding="utf-8")
    (docs / "404.html").write_text(page("Page not found | Investment Strategies", """
<div class="wrap prose notfound"><h1>Page not found</h1><p>The page you asked for does not exist. Go to the <a href="index.html">course home page</a> or the <a href="index.html#schedule">schedule</a>.</p></div>""", 0), encoding="utf-8")
    print("site written to", docs)


if __name__ == "__main__":
    main()
