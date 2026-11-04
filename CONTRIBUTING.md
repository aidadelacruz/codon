# Contributing

We all work on this at different times, so the repo has to explain itself: what's in progress, what was decided and what results we have. Write things down here rather than leaving them in a group chat.

## Coming back after a break

```bash
git checkout main
git pull
make requirements
make check
```

Then check [open issues](../../issues), [open pull requests](../../pulls), [docs/decisions.md](docs/decisions.md) and [reports/experiments.md](reports/experiments.md).

## Making a change

1. **Claim an issue.** Assign it to yourself so nobody duplicates your work. If there isn't one, open one. If you stall on it, unassign yourself so someone else can pick it up.
2. **Create a branch from up-to-date `main`,** named `<initials>/<short-topic>`:

   ```bash
   git checkout main && git pull
   git checkout -b mn/add-data-loader
   ```

3. **Keep it small.** A pull request that takes a few days is much easier to merge than one that takes two weeks. Push your branch early so others can see it.
4. **Open a pull request into `main`** and run `make check` first. CI runs the same checks.
5. **Get one teammate's review, then squash and merge.** Reviewers: try to respond within 48 hours, and say so if you can't. Authors: delete the branch afterwards.

Don't push directly to `main`.

If a commit fails with "files were modified by this hook", the git hooks fixed your formatting or stripped a notebook. Run `git add` on those files and commit again.

## Notebooks and code

- **Notebooks are for exploring.** Once code is reused, or a result depends on it, move it into `breast_cancer_mlp/` and import it.
- **Name notebooks** `<number>-<initials>-<description>.ipynb`, such as `1.0-mn-initial-data-exploration.ipynb`.
- **Don't edit a teammate's notebook.** Notebooks merge badly, so copy it under your own initials instead.
- **Notebook outputs are stripped on commit** to keep diffs readable. Save any figure you want to keep to `reports/figures/`.

To use the package in a notebook, with edits picked up automatically:

```python
%load_ext autoreload
%autoreload 2

from breast_cancer_mlp.config import PROCESSED_DATA_DIR, RANDOM_SEED
```

## Dependencies

Add packages with `uv add <package>` and commit both `pyproject.toml` and `uv.lock`. Don't use `pip install`, because your teammates won't get the package.

If `uv.lock` has a merge conflict, don't resolve it by hand. Take `main`'s version and regenerate it, then finish the merge:

```bash
git checkout --ours uv.lock    # during a rebase; use --theirs during a merge
uv lock
git add uv.lock
```

## Data and models

Never commit data, trained models or secrets. `.gitignore` blocks the standard folders, but check `git status` if you save files elsewhere. Put secrets in `.env`, and add the variable's name to `.env.example`.

Org rules block force-pushes to `main` and block deleting it, so anything merged by mistake stays in its history. If a secret gets merged, change that secret right away and tell the team. If it's restricted data, tell the team and the professor.

## Recording decisions and results

- **Decisions:** add an entry to [docs/decisions.md](docs/decisions.md) when the team picks something others depend on, such as the split strategy or the framework.
- **Results:** add a row to [reports/experiments.md](reports/experiments.md) for any run worth comparing, including failures.
