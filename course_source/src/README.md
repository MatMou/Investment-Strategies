# Investment Strategies: Theory, Evidence and Implementation

Course materials for a twelve-week master's course on investment strategies.

## Contents

`00_course_syllabus.pdf` describes the course, assessment and weekly schedule.

Each `weekNN_<topic>` folder contains:

| File | Purpose |
|---|---|
| `weekNN_lecture_notes.pdf` / `.tex` | Lecture notes with references |
| `weekNN_problem_set.pdf` / `.tex` | Problem set (50 marks) for students |
| `weekNN_answer_set.pdf` / `.tex` | Worked answers and marking scheme for instructors |
| `weekNN_worked_examples.ipynb` | Executed Jupyter notebook with worked examples and exercises |

| Week | Topic |
|---|---|
| 1 | Foundations: returns, risk premia and performance measurement |
| 2 | Passive investing and the arithmetic of active management |
| 3 | Fundamental active investing I: valuation, value and growth |
| 4 | Fundamental active investing II: the theory of active management |
| 5 | Systematic factor strategies |
| 6 | Trend-following and momentum |
| 7 | Relative value I: pairs trading and statistical arbitrage |
| 8 | Relative value II: fixed-income and convertible arbitrage |
| 9 | Event-driven strategies |
| 10 | Global macro: carry, rates and currencies |
| 11 | Income and yield strategies |
| 12 | Strategic and tactical asset allocation |

## Notebooks

The notebooks use simulated data only, so they run offline and their results can be compared with known true parameters. They are written with functions rather than classes. Install the dependencies with

```
pip install -r requirements.txt
```

and open any notebook with Jupyter. Every notebook has a fixed random seed and runs in under a minute on a laptop.

## LaTeX sources

Each `.tex` file is self-contained and compiles with `pdflatex` (run it twice so that page references resolve). The problem set and answer set share the same body; the answer set is produced by the `\soltrue` switch near the top of the file.

## References

All references are listed at the end of each set of lecture notes. Bibliographic details were compiled from the author's knowledge rather than checked against a database during preparation, so please verify page numbers and editions before citing them formally.
