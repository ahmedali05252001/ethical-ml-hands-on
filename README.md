# L20 — Ethical ML hands-on (UCI Adult)

**Repository:** [https://github.com/ahmedali05252001/ethical-ml-hands-on](https://github.com/ahmedali05252001/ethical-ml-hands-on)

Ky projekt demonstron një rrjedhë të plotë **EDA → model bazë → vlerësim “fairness-style” sipas grupeve → një mitigim i thjeshtë (ri-peshërim) → krahasim → diskutim** mbi datasetin publik **Adult** të UCI.

This is a **course-style fairness workflow** lab. It is **not** legal compliance advice.

---

## Dataset & label framing (read carefully)

- **UCI Adult:** [Adult dataset (UCI)](https://archive.ics.uci.edu/dataset/2/adult) — downloaded in the notebook from the classic `adult.data` mirror.
- **Original label:** `income` is **`>50K` vs `<=50K`** (not literally “hired vs not hired”).
- **Course mapping:** the notebook defines a binary target **`high_income = 1` if `income == ">50K"`** and uses it as a **stand-in positive outcome** for practicing the same slice metrics and mitigation mechanics you would use in a hiring-like setting. **State this limitation explicitly** in any report.

---

## What the notebook does (L20 checklist)

| Step | What happens |
|------|----------------|
| **EDA** | Counts/percentages for **`sex`**, **`race`**, **`age_group`** + bar charts; flags small groups (threshold configurable). |
| **Baseline model** | `ColumnTransformer` + **logistic regression**; optimize **overall accuracy** first (no fairness-aware training yet). |
| **Fairness-style checks** | For each slice (`sex`, `race`, `age_group`), compute **precision/recall for the positive class** (`high_income==1`) on the **held-out test** predictions. |
| **Mitigation** | **Row-level sample weights** on training data so each **`sex × race` intersection** contributes **equal total weight** in expectation (weights ∝ `1 / group_count`, mean-normalized). Retrain the same model pipeline. |
| **Compare** | Merge baseline vs mitigated slice tables; show deltas for precision/recall. |
| **Discuss** | Markdown prompts: **accuracy vs fairness trade-offs**, normative choices, dataset limitations. |

---

## Tools & pinned dependencies

```bash
python -m pip install -r requirements.txt
```

| Package | Version | Role |
|---------|---------|------|
| **pandas** / **numpy** | 2.2.3 / 2.1.3 | data + numerics |
| **scikit-learn** | 1.5.2 | preprocessing, logistic regression, metrics |
| **matplotlib** / **seaborn** | 3.9.2 / 0.13.2 | plots |
| **ipykernel** / **notebook** | 6.29.5 / 7.2.2 | run `.ipynb` |

---

## Local quickstart

```bash
cd ethical_ml_hands_on
python -m venv .venv
.\.venv\Scripts\activate          # Windows PowerShell
python -m pip install -r requirements.txt
```

Open `notebooks/l20_ethical_ml_adult.ipynb` and run **Run All**.

---

## Repository layout

```
notebooks/l20_ethical_ml_adult.ipynb
requirements.txt
.gitignore
tools/build_notebook.py          # regenerates the notebook JSON (optional)
```

---

## What “fairness” means here (for your discussion)

- The notebook measures **outcome disparities in model performance across slices** (precision/recall for the positive prediction). That is **one** lens, not a complete fairness audit.
- **Reweighting** can change who the model “listens to” during training; it may improve some slice metrics while **hurting overall accuracy** or other slices.
- Real deployments need **governance**, **baseline risk assessments**, **monitoring**, and often **legal review** beyond coursework.

---

## License

Educational / coursework. Cite UCI Adult and document limitations of the proxy label.
