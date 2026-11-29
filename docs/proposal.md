# Project Proposal Template

**CSCI 1910: Deep Neural Networks and AI Applications, Fall 2026**  
**Submit:** commit the proposal to your team repository as `docs/proposal.md`, then upload a PDF of
it (or paste the link to the file on GitHub) to the Brightspace assignment for the proposal. One
submission per team.  
**Length:** about two pages of prose, plus the tables below; at most four pages in total.
**Already submitted your proposal?** Bring `docs/proposal.md` into this format and commit it before
Tuesday, December 1, 23:59 (not part of the November 24 checkpoint). Update the plan where it
has changed.

*Copy this file to `docs/proposal.md`. Keep every heading and table, replace each italicized
instruction with your own text, and delete the instructions. Write short and specific: a number,
a URL or a name beats a paragraph. The proposal is a plan that your checkpoint (November 24) and
final report (December 15) will be checked against, so promise only what you intend to do.
Requirements are in [Project Ideation and Team Formation](<../../Project Files/project_ideation_F26.md>) and the
[Final Project Assignment](<../../Project Files/project_assignment.md>).*

---

## Title

*One line naming the task, the data and the comparison. Not "Deep Learning Project".*

**Team:** *team name* (GitHub organization `csci1910-<callsign>`)  
**Repository:** *URL*  
**Date:** *submission date*

| Member | GitHub handle | Primary role | Work streams owned |
|---|---|---|---|
| *Full name* | *@handle* | *one of: infrastructure and reproducibility; experimentation; data engineering; analysis and documentation* | *for example: baselines; deep model 2; distribution-shift evaluation* |

*Every member owns at least one work stream from section 6. The six required parts of the project
(baselines, three deep models, ablation, distribution shift, uncertainty, interpretability) must
each have an owner.*

---

## 1. Question and stakeholder

*One paragraph each, about 150 words in total.*

- **Task:** *what goes in, what comes out, and what a correct prediction looks like, with one
  concrete example from your data.*
- **Stakeholder:** *who, by name or role, would change a decision because of your result, and
  which decision.*
- **Why deep learning:** *the structure in the data (images, signals, sequences, text, layout)
  that a linear model or gradient boosting cannot use well.*

## 2. Prior work

*At least three sources: papers, and the best public notebooks or benchmarks on this data. For each,
one or two sentences: what they did, on what data, and what number they report. End with one
sentence on what your project will show that they do not.*

| Source (with link) | Data | Method | Reported result |
|---|---|---|---|
| | | | |

## 3. Data

- **Source and license:** *dataset name, URL or DOI, version or download date, license.*
- **Downloaded:** *yes or no, size on disk, and who on the team has it.*
- **Size and format:** *number of examples, input shape or features, target classes or range.*
- **Labels:** *count per class and the imbalance ratio, or the target's range and distribution.*
- **Known problems:** *missing values, duplicates, label noise, related examples (the same patient,
  session, site or document appearing many times), and what you will do about each.*

## 4. Evaluation plan

- **Splits:** *training, validation and test proportions; the grouping rule that keeps related
  examples on one side; how the split is fixed (seeded script or saved index files).*
- **Held-out distribution-shift setting:** *the second setting (site, year, sensor, borough,
  population), its size, and why it differs from the training data. It is used for no training or
  model choice.*
- **Primary metric:** *one metric and why it matches the stakeholder's decision.*
- **Secondary metrics:** *for example per-class F1 and a confusion matrix, ROC-AUC or a
  precision-recall curve for imbalanced classes, or MAE and a residual plot.*
- **Uncertainty:** *number of seeds or folds per reported number (at least three).*

## 5. Baselines

| Baseline | Model | Input features or representation | Owner |
|---|---|---|---|
| Non-deep | *logistic regression, gradient boosting, ...* | | |
| Simple neural | *small MLP, or a frozen pretrained model with a linear head* | | |

*One sentence: what score would a trivial predictor (the majority class, or the training mean) get
on your primary metric?*

## 6. Planned deep models and ablation

*Three models that differ in kind (architecture family, pretraining, or input representation).
Different seeds, learning rates or widths of one network do not count.*

| Model | Architecture and input | Pretrained? (which checkpoint) | Why it suits this data | Owner |
|---|---|---|---|---|
| Deep model 1 | | | | |
| Deep model 2 | | | | |
| Deep model 3 | | | | |

**Ablation:** *at least two design factors you will vary one at a time against your best
configuration (augmentation, input representation, loss, depth, pretraining, context length), the
settings of each, and what you expect each to change.*

| Factor | Settings compared | Expected effect | Owner |
|---|---|---|---|
| | | | |
| | | | |

## 7. Interpretability plan

- **Expectation:** *what you expect the models to rely on, stated before any results, and what
  would count as a shortcut or a spurious feature in this data.*
- **Input-level method:** *for example SHAP or permutation importance (tabular); Grad-CAM,
  integrated gradients or occlusion (images); occlusion over time windows or tokens (sequences
  and text).*
- **Representation-level method:** *a linear probe on a named hidden layer, or a sparse
  autoencoder on its activations, and what you will probe for.*
- **Sanity checks:** *the weight-randomization test and the deletion or insertion test you will run.*
- **Link to errors:** *how you will connect what the explanations show to the model's failures and
  to the drop under distribution shift.*
- **Owner:** *member name.*

## 8. Responsible use

*Two or three sentences each.*

- **Distribution-shift risk:** *where a deployed model would most likely meet data unlike your
  training data.*
- **Foreseeable misuse:** *how the model or its outputs could be misused, and by whom.*
- **Data terms and privacy:** *what the license allows, and whether the data identifies people.*

## 9. Compute, risks and fallback

- **Compute:** *where you will train (Colab, a lab GPU, a laptop) and a rough training time per run
  for the largest model.*
- **Biggest risk:** *the one thing most likely to stop the project (data access, label quality,
  compute, a model that will not train), the date by which you will know, and the fallback.*

## 10. Timeline

| Date | Milestone | Owner |
|---|---|---|
| Tue Nov 24 | Checkpoint: pipeline runs end to end; baseline numbers on validation | |
| Tue Dec 1 | First deep model trained; responsible-AI post | |
| Tue Dec 8 | All models and ablations run; full draft deck for rehearsal | |
| Tue Dec 15 | Report, repository and presentation | |

*Add the intermediate steps your team needs (data cleaning done, split fixed, deep model 2 and 3
trained, interpretability plan committed).*

## 11. AI use and references

- **Planned AI use:** *which tools, for what (code drafts, debugging, editing), and how you will
  record it in `docs/ai-usage.md`.*
- **References:** *full citations, with links, for every source above.*

---

### Before you submit

- [ ] Every heading above is filled in; no italic instructions remain.
- [ ] Every member is in the table with a role and at least one work stream, and every required
      part of the project has an owner.
- [ ] The data URL works, the license is stated, and the data is already downloaded.
- [ ] The held-out distribution-shift setting is named and is not used for training or model choice.
- [ ] Three deep models differ in kind; two ablation factors are named.
- [ ] The interpretability expectation is written down before any results.
- [ ] `docs/proposal.md` is committed, and the PDF or link is submitted on Brightspace.
