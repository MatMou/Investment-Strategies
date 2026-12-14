# Investment Strategies: Theory, Evidence and Implementation

A twelve-week master's course on the strategies used by asset managers and hedge funds, published as a static website with GitHub Pages.

Each week has lecture notes, a 50-mark problem set, an answer set with a marking scheme, and an executed Jupyter notebook of worked examples on simulated data.

## Repository layout

| Path | Contents |
|---|---|
| `docs/` | The published website (HTML, PDFs, notebooks). GitHub Pages serves this folder. |
| `course_source/src/` | LaTeX bodies of the notes, problem sets and syllabus, and the notebook sources (jupytext percent format). |
| `course_source/tools/` | Build scripts: `build_course.py` compiles PDFs and executes notebooks; `build_site.py` generates `docs/`. |

## Publishing on GitHub Pages

1. Create a new repository on GitHub, for example `investment-strategies`, without a README.
2. From this folder, commit and push the files:
   ```
   git init
   git add -A
   git commit -m "Publish course site"
   git remote add origin https://github.com/<your-username>/investment-strategies.git
   git branch -M main
   git push -u origin main
   ```
3. On GitHub, open **Settings > Pages**, set **Source** to *Deploy from a branch*, choose branch `main` and folder `/docs`, and save.
4. After a minute or two the site is live at `https://<your-username>.github.io/investment-strategies/`.

The "Open in Google Colab" links on each week's page are created automatically from the site address, so they work on any `github.io` URL without editing.

## Rebuilding after edits

Requirements: a TeX distribution with `pdflatex`, `pandoc`, and Python 3.10+ with the packages in `requirements.txt`.

```
pip install -r requirements.txt
cd course_source/tools
python build_course.py              # compile all PDFs and execute all notebooks into course_source/out
python build_site.py --repo ../..   # regenerate docs/
```

To publish the site without answer sets (for example during a live run of the course), use `python build_site.py --repo ../.. --no-answers`.

## Notes

The notebooks use simulated data only, are written with functions rather than classes, and each runs in under a minute. References are listed in full at the end of each set of lecture notes; please verify bibliographic details before citing them formally.
