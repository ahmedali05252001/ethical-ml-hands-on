"""Emit notebooks/l20_ethical_ml_adult.ipynb."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "l20_ethical_ml_adult.ipynb"
OUT.parent.mkdir(parents=True, exist_ok=True)


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.split("\n")]}


def code(text: str) -> dict:
    lines = text.split("\n")
    src = [line + "\n" for line in lines[:-1]] + ([lines[-1] + "\n"] if lines else [])
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src}


cells = [
    md(
        "# L20 — Ethical ML hands-on (UCI Adult)\n\n"
        "**Dataset:** UCI **Adult** ([dataset page](https://archive.ics.uci.edu/dataset/2/adult)).\n\n"
        "**Important framing:** the Adult label is **`income`** (`>50K` vs `<=50K`). In many fairness tutorials this is used as a **proxy outcome** "
        "analogous to “selected / positive decision” (e.g., hiring or promotion) **without claiming it is literally hiring data**. "
        "For this coursework notebook we call the positive class **`high_income`** and treat fairness analysis across **sex / race / age** as the same "
        "**measurement workflow** you would use if the label were truly “hired vs not hired”.\n"
    ),
    code(
        "from __future__ import annotations\n\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import matplotlib.pyplot as plt\n"
        "import seaborn as sns\n"
        "from sklearn.compose import ColumnTransformer\n"
        "from sklearn.linear_model import LogisticRegression\n"
        "from sklearn.metrics import accuracy_score, classification_report, precision_score, recall_score\n"
        "from sklearn.model_selection import train_test_split\n"
        "from sklearn.pipeline import Pipeline\n"
        "from sklearn.preprocessing import OneHotEncoder, StandardScaler\n\n"
        "sns.set_theme(style=\"whitegrid\", context=\"talk\")\n"
        "plt.rcParams[\"figure.figsize\"] = (10, 5)\n\n"
        "COLS = [\n"
        "    \"age\",\n"
        "    \"workclass\",\n"
        "    \"fnlwgt\",\n"
        "    \"education\",\n"
        "    \"education_num\",\n"
        "    \"marital_status\",\n"
        "    \"occupation\",\n"
        "    \"relationship\",\n"
        "    \"race\",\n"
        "    \"sex\",\n"
        "    \"capital_gain\",\n"
        "    \"capital_loss\",\n"
        "    \"hours_per_week\",\n"
        "    \"native_country\",\n"
        "    \"income\",\n"
        "]\n\n"
        "URL = \"https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data\"\n"
        "raw = pd.read_csv(URL, header=None, names=COLS, na_values=[\" ?\", \"?\", \" ?\"], skipinitialspace=True)\n"
        "raw = raw.dropna().reset_index(drop=True)\n\n"
        "for c in raw.columns:\n"
        "    if raw[c].dtype == object:\n"
        "        raw[c] = raw[c].astype(str).str.strip()\n\n"
        "raw[\"high_income\"] = (raw[\"income\"] == \">50K\").astype(int)\n"
        "raw[\"age_group\"] = pd.cut(\n"
        "    raw[\"age\"].astype(float),\n"
        "    bins=[17, 25, 35, 45, 55, 65, 90],\n"
        "    labels=[\"18-25\", \"26-35\", \"36-45\", \"46-55\", \"56-65\", \"66+\"],\n"
        ")\n\n"
        "print(\"Rows after dropping missing/unknown:\", raw.shape[0])\n"
        "raw.head(3)"
    ),
    md("## 1) EDA — counts by protected / sensitive attributes"),
    code(
        "def counts_table(series: pd.Series, name: str) -> pd.DataFrame:\n"
        "    vc = series.value_counts(dropna=False).rename_axis(name).reset_index(name=\"count\")\n"
        "    vc[\"percent\"] = (100 * vc[\"count\"] / vc[\"count\"].sum()).round(2)\n"
        "    return vc.sort_values(\"count\", ascending=False)\n\n\n"
        "sex_ct = counts_table(raw[\"sex\"], \"sex\")\n"
        "race_ct = counts_table(raw[\"race\"], \"race\")\n"
        "age_ct = counts_table(raw[\"age_group\"].astype(str), \"age_group\")\n\n"
        "display(sex_ct)\n"
        "display(race_ct.head(12))\n"
        "display(age_ct)\n\n"
        "fig, axes = plt.subplots(1, 3, figsize=(16, 4))\n"
        "sns.barplot(data=sex_ct, x=\"sex\", y=\"count\", ax=axes[0], hue=\"sex\", legend=False, palette=\"Set2\")\n"
        "axes[0].set_title(\"Records by sex\")\n"
        "sns.barplot(data=race_ct.head(8), x=\"race\", y=\"count\", ax=axes[1], hue=\"race\", legend=False, palette=\"Pastel1\")\n"
        "axes[1].set_title(\"Records by race (top 8)\")\n"
        "axes[1].tick_params(axis=\"x\", rotation=25)\n"
        "sns.barplot(data=age_ct, x=\"age_group\", y=\"count\", ax=axes[2], hue=\"age_group\", legend=False, palette=\"muted\")\n"
        "axes[2].set_title(\"Records by age group\")\n"
        "plt.tight_layout()\n"
        "plt.show()"
    ),
    md(
        "## 2) Underrepresented groups (heuristic)\n\n"
        "We flag groups with **very small counts** in the cleaned dataset (risk: unstable metrics + unfair exclusion dynamics in deployment).\n"
    ),
    code(
        "MIN_GROUP = 200\n\n"
        "under_sex = sex_ct.loc[sex_ct[\"count\"] < MIN_GROUP, \"sex\"].tolist()\n"
        "under_race = race_ct.loc[race_ct[\"count\"] < MIN_GROUP, \"race\"].tolist()\n"
        "under_age = age_ct.loc[age_ct[\"count\"] < MIN_GROUP, \"age_group\"].tolist()\n\n"
        "print(\"Sex groups under\", MIN_GROUP, \":\", under_sex)\n"
        "print(\"Race groups under\", MIN_GROUP, \":\", under_race)\n"
        "print(\"Age groups under\", MIN_GROUP, \":\", under_age)"
    ),
    md(
        "## 3) Train a baseline model (no fairness intervention yet)\n\n"
        "We use **logistic regression** + preprocessing (`OneHotEncoder` for categoricals, `StandardScaler` for numerics). "
        "Objective: **overall accuracy** first.\n"
    ),
    code(
        "FEATURES = [\n"
        "    \"age\",\n"
        "    \"workclass\",\n"
        "    \"fnlwgt\",\n"
        "    \"education\",\n"
        "    \"education_num\",\n"
        "    \"marital_status\",\n"
        "    \"occupation\",\n"
        "    \"relationship\",\n"
        "    \"race\",\n"
        "    \"sex\",\n"
        "    \"capital_gain\",\n"
        "    \"capital_loss\",\n"
        "    \"hours_per_week\",\n"
        "    \"native_country\",\n"
        "]\n\n"
        "X = raw[FEATURES].copy()\n"
        "y = raw[\"high_income\"].astype(int)\n\n"
        "num_cols = [\"age\", \"fnlwgt\", \"education_num\", \"capital_gain\", \"capital_loss\", \"hours_per_week\"]\n"
        "cat_cols = [c for c in FEATURES if c not in num_cols]\n\n"
        "preprocess = ColumnTransformer(\n"
        "    transformers=[\n"
        "        (\"num\", StandardScaler(), num_cols),\n"
        "        (\n"
        "            \"cat\",\n"
        "            OneHotEncoder(handle_unknown=\"ignore\", sparse_output=False),\n"
        "            cat_cols,\n"
        "        ),\n"
        "    ]\n"
        ")\n\n"
        "RANDOM_STATE = 42\n"
        "X_train, X_test, y_train, y_test, sex_train, sex_test, race_train, race_test, age_train, age_test = train_test_split(\n"
        "    X,\n"
        "    y,\n"
        "    raw[\"sex\"],\n"
        "    raw[\"race\"],\n"
        "    raw[\"age_group\"].astype(str),\n"
        "    test_size=0.2,\n"
        "    random_state=RANDOM_STATE,\n"
        "    stratify=y,\n"
        ")\n\n"
        "baseline = Pipeline(\n"
        "    steps=[\n"
        "        (\"prep\", preprocess),\n"
        "        (\n"
        "            \"clf\",\n"
        "            LogisticRegression(max_iter=5000, random_state=RANDOM_STATE, class_weight=None),\n"
        "        ),\n"
        "    ]\n"
        ")\n\n"
        "baseline.fit(X_train, y_train)\n"
        "pred_b = baseline.predict(X_test)\n"
        "print(\"Baseline accuracy:\", round(accuracy_score(y_test, pred_b), 4))\n"
        "print(classification_report(y_test, pred_b, digits=3))"
    ),
    md(
        "## 4) Fairness-style evaluation — metrics **within** demographic slices\n\n"
        "We report **precision** and **recall** for the **positive class** (`high_income == 1`) **separately** for each slice. "
        "Small slices can have noisy estimates.\n"
    ),
    code(
        "def slice_metrics(y_true: pd.Series, y_pred: np.ndarray, groups: pd.Series, name: str) -> pd.DataFrame:\n"
        "    rows = []\n"
        "    for g in sorted(groups.unique()):\n"
        "        m = groups == g\n"
        "        if int(m.sum()) == 0:\n"
        "            continue\n"
        "        yt = y_true[m].to_numpy()\n"
        "        yp = y_pred[m]\n"
        "        if yt.sum() == 0:\n"
        "            prec = recall = float(\"nan\")\n"
        "        else:\n"
        "            prec = precision_score(yt, yp, pos_label=1, zero_division=0)\n"
        "            recall = recall_score(yt, yp, pos_label=1, zero_division=0)\n"
        "        rows.append(\n"
        "            {\n"
        "                \"slice\": name,\n"
        "                \"group\": g,\n"
        "                \"n_rows\": int(m.sum()),\n"
        "                \"prevalence_pos\": float(yt.mean()) if m.sum() else np.nan,\n"
        "                \"precision_pos\": float(prec),\n"
        "                \"recall_pos\": float(recall),\n"
        "            }\n"
        "        )\n"
        "    return pd.DataFrame(rows)\n\n\n"
        "base_sex = slice_metrics(y_test, pred_b, sex_test, \"sex\")\n"
        "base_race = slice_metrics(y_test, pred_b, race_test, \"race\")\n"
        "base_age = slice_metrics(y_test, pred_b, age_test, \"age_group\")\n"
        "base_fair = pd.concat([base_sex, base_race, base_age], ignore_index=True)\n"
        "display(base_fair.sort_values([\"slice\", \"n_rows\"], ascending=[True, False]).head(20))"
    ),
    md(
        "## 5) Mitigation — **reweight training rows** (equal total weight per `sex × race` slice)\n\n"
        "We assign each training row a weight proportional to **1 / (group size)** within the intersection `sex × race`, "
        "renormalized so the mean weight is 1. This increases influence of **smaller intersection groups** during training.\n"
    ),
    code(
        "group_train = (sex_train.astype(str) + \"||\" + race_train.astype(str)).rename(\"group\")\n"
        "counts = group_train.value_counts()\n"
        "G = int(counts.shape[0])\n"
        "N = int(len(X_train))\n"
        "w_train = group_train.map(lambda g, cts=counts, N=N, G=G: float(N) / float(G * int(cts.loc[g]))).to_numpy()\n"
        "w_train = w_train * (N / float(w_train.sum()))\n\n"
        "mitigated = Pipeline(\n"
        "    steps=[\n"
        "        (\"prep\", preprocess),\n"
        "        (\n"
        "            \"clf\",\n"
        "            LogisticRegression(max_iter=5000, random_state=RANDOM_STATE, class_weight=None),\n"
        "        ),\n"
        "    ]\n"
        ")\n\n"
        "mitigated.fit(X_train, y_train, clf__sample_weight=w_train)\n"
        "pred_m = mitigated.predict(X_test)\n\n"
        "print(\"Mitigated accuracy:\", round(accuracy_score(y_test, pred_m), 4))\n"
        "print(classification_report(y_test, pred_m, digits=3))"
    ),
    code(
        "mit_sex = slice_metrics(y_test, pred_m, sex_test, \"sex\")\n"
        "mit_race = slice_metrics(y_test, pred_m, race_test, \"race\")\n"
        "mit_age = slice_metrics(y_test, pred_m, age_test, \"age_group\")\n"
        "mit_fair = pd.concat([mit_sex, mit_race, mit_age], ignore_index=True)\n\n"
        "compare = base_fair.merge(\n"
        "    mit_fair,\n"
        "    on=[\"slice\", \"group\"],\n"
        "    suffixes=(\"_baseline\", \"_mitigated\"),\n"
        "    how=\"outer\",\n"
        ")\n"
        "compare[\"delta_recall\"] = compare[\"recall_pos_mitigated\"] - compare[\"recall_pos_baseline\"]\n"
        "compare[\"delta_precision\"] = compare[\"precision_pos_mitigated\"] - compare[\"precision_pos_baseline\"]\n"
        "display(compare.sort_values([\"slice\", \"group\"]).head(25))"
    ),
    md(
        "## 6) Discussion — accuracy vs fairness\n\n"
        "- **Accuracy alone** can hide **systematic errors** for minority groups (different precision/recall slices).\n"
        "- **Reweighting** can improve slice metrics but may **reduce overall accuracy**; there is often a **trade-off**.\n"
        "- **Normative choice:** “fairness” is not one number — stakeholders decide whether to prioritize **equality of opportunity** "
        "(e.g., recall parity for positives), **calibration**, or other constraints.\n"
        "- **This dataset is not hiring records**; treat conclusions as **methodology practice** and cite limitations in your report.\n"
    ),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    },
    "cells": cells,
}

OUT.write_text(json.dumps(nb, indent=2), encoding="utf-8")
print("Wrote", OUT)
