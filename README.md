# workVV

workVV watches a page of handwritten mathematics or physics through a webcam and marks the line where a mistake
appears. It names the kind of mistake, such as a wrong sign, but it never shows the right value, a hint or a next
step. A vision model on your PC reads the handwriting. A separate checker, built on computer algebra, judges it.

Everything runs on your PC. The program refuses any model server that is not local. Inside, it is called "Work
Verifier", and its Python package is `verifier`.

This is a personal project, built and used on one Windows 11 PC. Read [Known limits](#known-limits) first: how
well it reads handwriting has not been measured.

## What you need

- **Python.** Used with 3.14. The code is written for 3.11 or later, but older versions were not tried.
- **For the window: Windows, a webcam above the desk, and [Ollama](https://ollama.com)** with the model
  `qwen3-vl:8b-instruct` (about 6 GB). It was used with a 1080p webcam and a graphics card with 12 GB.
- **For typed lines, only Python.** The checker needs no camera and no model.

## Install and run

```bash
git clone https://github.com/anthonygsilver/workvv
cd workvv
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

Check a typed solution first. The example has one wrong sign:

```bash
python -m verifier check --problem examples/friction.problem.json --no-reference examples/friction.lines.txt
```

It answers after each line. After the fourth one it says `L4  doesn't follow from L3 — sign`. To type your own lines one
at a time, use `python -m verifier repl` with the same `--problem`, or describe the problem with `--given "m=2.0 kg"` and
`--target a`.

Then the window with the camera:

```bash
ollama pull qwen3-vl:8b-instruct
python run_app.py
```

## Using the window

Press `N`, type the problem or point the camera at it, and check the values that the program extracted. Then put an
empty page under the camera and write. The window stays on top and shows a confidence, how much is complete, up to
three messages, and how it read your last line. Click a symbol that it misread to choose another reading.

| Key | |
|---|---|
| `N` | new problem |
| `R` | scan the page again |
| `P` | pause |
| `I` | ignore the selected line |
| `C` | show the camera |
| `O` | turn the page, if the camera faces you from another side |
| `W`, `T` | hide or show the watch line and the reading |
| `Esc` | minimize |

If the page's outline is amber in the camera view, click its four corners. Box the final answer to have it checked.

## How it works

1. **Camera.** The page is found and flattened. Ink is whatever has become darker since the page was empty. A line is
   read once it is clear of the hand (`capture.py`).
2. **Reading.** The model copies the line as LaTeX, mistakes included, with a confidence and the runners-up. Below 0.6
   the line is not checked (`transcribe.py`).
3. **Checking.** The line is tested with three sets of sample values against the lines before it. If it fails, the checker
   tries small edits, such as a flipped sign, to name the mistake (`engine.py`, `world.py`, `slips.py`). Units and
   impossible values are checked as well (`dimcheck.py`).
4. **The final answer** needs a reference: a matching textbook exercise, or else several solutions by the local model.
   A textbook answer can contradict you. The model's cannot, because its majority answers were wrong about 40% of
   the time (`reference.py`).

The checker decides, never the model. Messages come from fixed templates, and tests fail if a value from the reference
appears that you have not written.

## Results

Measured in November 2026 with **typed** lines, not handwriting:

| Test | Result |
|---|---|
| 101 planted mistakes, one at a time | all caught: 95 on their own line, 6 on the next |
| Kind of mistake named correctly | 91 of the 95 |
| Correct lines marked by error | 0 of 33 |
| Time to check a line | 19 ms in the median |

`python -m eval.seeded` repeats the first three. The planted mistakes and the correct lines come from ten short
solutions in `eval/seeded.py`, written for this test.

## Known limits

- **How exactly it reads handwriting has not been measured.** The goal is at least 85% of lines without any error.
  `python -m eval.handwriting PHOTO_DIR` measures it on your own photos.
- **Some correct steps are marked as mistakes.** One example is putting x² back in for u at the end of a substitution.
- **Some mistakes pass.** A lost root does, such as x = 4 as the only answer to x² = 4x. So does a wrong starting formula
  that is followed consistently, unless a textbook answer exposes it.
- **Prose, sketches, inequalities, matrices and proofs get no verdict.**
- **The exercises are not included.** Without them, final answers are compared only with the local model's solutions.

## Adding textbook exercises

The program can look up your problem among exercises exported from
[localwiki](https://github.com/anthonygsilver/localwiki). After you have imported books there, run this in its folder:

```bash
python -m localwiki library export --what exercises --solved-only --out <workvv folder>/data/localwiki physics-1 physics-2 physics-3
```

Each book has its own license, and some allow only noncommercial use. `build_exe.ps1` copies this folder next to the
program it builds, so check the licenses before you pass that on.

## What it stores

In `%LOCALAPPDATA%\WorkVerifier`: your problems, the lines as it read them, its verdicts, and a picture of each line that
you corrected. Nothing is sent anywhere. Delete the folder to delete all of it.

## Settings

Environment variables: `WV_CAMERA` (camera number, or a video file), `WV_MODEL` (model for reading), `WV_SOLVER` (model for
reference solutions), `WV_OLLAMA_HOST` (local addresses only), `WV_DATA_DIR`, `WV_LOCALWIKI_EXPORT`, and `WV_DEBUG_DIR`,
which saves every picture that is sent for reading.

## Tests

```bash
python -m pytest
```

## Building the program file

```bash
pip install -e ".[exe]"
powershell -ExecutionPolicy Bypass -File build_exe.ps1
```

It expects the environment in `.venv` and writes `dist\WorkVerifier\WorkVerifier.exe`.

## Licenses

This project's own code is under the [MIT License](LICENSE). KaTeX 0.16.11 draws the formulas and is included in
`verifier/assets/katex`. Its code is under the MIT License (see `LICENSE` there), and its fonts are under the SIL Open
Font License 1.1 (see `fonts/OFL.txt` there). The libraries that `pip` installs and the model have their own licenses.
