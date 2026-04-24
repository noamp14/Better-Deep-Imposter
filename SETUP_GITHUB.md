# Pushing your Phase B code to GitHub

Before Colab can clone your repo, you need to push the current `phase_b/`
contents up. Your repo already exists at
`github.com/noamp14/Better-Deep-Imposter` — we're just getting the latest
code into it.

Pick **one** of the two options below.

---

## Option A — GitHub Desktop (easier, GUI-based)

1. **Install GitHub Desktop** from https://desktop.github.com if you don't
   have it.
2. **Clone the existing repo:** File → Clone repository → URL tab →
   paste `https://github.com/noamp14/Better-Deep-Imposter.git` → pick a
   local folder (e.g. `C:\Users\Jacob shulman\Desktop\Better-Deep-Imposter`).
3. **Copy in the code:** open the cloned folder, copy every file and
   subfolder from your current `phase_b/phase_b/` into it. Overwrite when
   asked.
4. **Verify `.gitignore` is present.** It's in the files I gave you —
   make sure it ended up in the repo root. Without it, Python `__pycache__`
   and `results/` folders get committed and bloat the repo.
5. **In GitHub Desktop:**
   * You'll see a list of changes in the left panel.
   * Bottom left: write a summary — "Phase 1+2 code" works.
   * Click **Commit to main**.
   * Top bar: click **Push origin**.
6. **Verify on GitHub:** open
   https://github.com/noamp14/Better-Deep-Imposter in a browser. You should
   see all your `.py` files, `corpora/*.txt`, `tests/`, etc.

---

## Option B — Git command line

Open PowerShell inside your `phase_b/phase_b/` folder (Shift+Right-click
→ "Open PowerShell window here") and run:

```powershell
# One-time setup
git init
git remote add origin https://github.com/noamp14/Better-Deep-Imposter.git
git branch -M main

# Merge whatever's already on the remote (in case repo isn't empty)
git fetch origin
git pull origin main --allow-unrelated-histories --no-edit

# Stage and commit everything the .gitignore allows
git add .
git commit -m "Phase 1+2 code"
git push -u origin main
```

The push will prompt for credentials. GitHub no longer accepts passwords —
use a **Personal Access Token** instead:
1. Visit https://github.com/settings/tokens
2. *Generate new token (classic)* → give it the `repo` scope → copy it
3. Paste it as the password in the git prompt

---

## What gets committed vs. ignored

The `.gitignore` keeps the repo clean:

**Committed (go to GitHub):**
* Every `.py` source file
* `corpora/*.txt` — the cleaned Hebrew impostor + Torah files (small,
  stable, saves Colab from re-fetching every session)
* `README.md`, `SETUP_GITHUB.md`
* `requirements.txt`
* `tests/` — all unit tests

**Ignored (stays local only):**
* `__pycache__/`, compiled bytecode
* `.venv/`, `.vscode/`, `.idea/` — local environment / IDE config
* `results/` — generated plot output (regenerated every pipeline run)
* `corpora/manifest.csv` — derived from the `.txt` files by `manifest.py`
* `models/`, `*.pt` — trained model checkpoints (too big for git)

---

## Making changes later

When you edit code locally and want it in Colab:

**GitHub Desktop:** Commit changes (bottom left) → Push origin (top).

**Command line:**
```powershell
git add .
git commit -m "describe what you changed"
git push
```

Then in Colab: re-run the "Pull latest" cell at the top of the notebook.

---

## If something goes wrong

**"Updates were rejected because the remote contains work..."** — run
`git pull origin main --allow-unrelated-histories --no-edit` first, then
push again.

**"Authentication failed"** — you're probably typing your password instead
of a Personal Access Token. See the token section above.

**Accidentally committed a file that shouldn't be there** (e.g. a heavy
`.pt` file): add it to `.gitignore`, then
`git rm --cached path/to/file && git commit -m "remove X" && git push`.
