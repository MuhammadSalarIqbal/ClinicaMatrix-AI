import json
import numpy as np
import pandas as pd
import pingouin as pg
from scipy.stats import binomtest, wilcoxon
from statsmodels.stats.inter_rater import fleiss_kappa


def compute_fleiss_kappa(ratings_df, categories):
    """Computes Fleiss' Kappa given a DataFrame where rows are subjects and columns are raters."""
    subject_counts = []
    for _, row in ratings_df.iterrows():
        counts = [sum(row == cat) for cat in categories]
        subject_counts.append(counts)

    counts_matrix = np.array(subject_counts)
    return fleiss_kappa(counts_matrix)


def bootstrap_case_mean_diff(paired_df, col_rag, col_van, n_boot=10000, seed=42):
    """Computes case-clustered mean difference (RAG - Vanilla) and 95% bootstrap CI."""
    case_diffs = (
        paired_df.groupby("Case_ID")[[col_rag, col_van]]
        .mean()
        .dropna()
    )
    diffs = (case_diffs[col_rag] - case_diffs[col_van]).to_numpy()
    mean_diff = float(np.mean(diffs))
    median_diff = float(np.median(diffs))

    rng = np.random.default_rng(seed)
    n_cases = len(diffs)
    boot_means = np.array(
        [np.mean(diffs[rng.integers(0, n_cases, size=n_cases)]) for _ in range(n_boot)]
    )
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    # Wilcoxon signed-rank test on case-level paired means
    non_zero = diffs[diffs != 0]
    if len(non_zero) > 0:
        stat, p_val = wilcoxon(case_diffs[col_rag], case_diffs[col_van], zero_method="wilcox")
    else:
        stat, p_val = 0.0, 1.0

    return {
        "n_cases": n_cases,
        "mean_diff": mean_diff,
        "median_diff": median_diff,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "w_stat": float(stat),
        "p_val": float(p_val),
    }


def mcnemar_paired_harm(paired_df, col_rag="RAG_Harm", col_van="Vanilla_Harm"):
    """Computes paired McNemar exact test and case-clustered harm difference + 95% CI."""
    valid = paired_df[[col_rag, col_van]].dropna()
    # Discordant pairs: b = RAG harm & Vanilla no harm; c = RAG no harm & Vanilla harm
    b = int(((valid[col_rag] == 1) & (valid[col_van] == 0)).sum())
    c = int(((valid[col_rag] == 0) & (valid[col_van] == 1)).sum())
    n_disc = b + c
    p_mcnemar = float(binomtest(min(b, c), n=n_disc, p=0.5).pvalue) if n_disc > 0 else 1.0

    # Case-level harm rate difference (mean harm rate across raters per case)
    case_harm = paired_df.groupby("Case_ID")[[col_rag, col_van]].mean().dropna()
    diffs = (case_harm[col_rag] - case_harm[col_van]).to_numpy()
    mean_diff = float(np.mean(diffs))

    rng = np.random.default_rng(42)
    n_cases = len(diffs)
    boot_means = np.array(
        [np.mean(diffs[rng.integers(0, n_cases, size=n_cases)]) for _ in range(10000)]
    )
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    return {
        "b_rag_only_harm": b,
        "c_van_only_harm": c,
        "p_mcnemar": p_mcnemar,
        "mean_diff": mean_diff,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
    }


def main():
    csv_file = "Evaluation_Data_Entry.csv"
    key_file = "confidential_blind_key.json"

    # 1. Load Data
    try:
        df = pd.read_csv(csv_file)
        with open(key_file, "r", encoding="utf-8") as f:
            secret_key = json.load(f)
    except FileNotFoundError as e:
        print(f"❌ Error loading files: {e}")
        return

    mappings = secret_key["Mappings"]

    # 2. Unblind Model A & Model B into RAG vs Vanilla
    unblinded_rows = []

    for idx, row in df.iterrows():
        case_id = f"Case_{row['Case_ID']}"
        if case_id not in mappings:
            continue

        case_map = mappings[case_id]
        eval_id = row["Evaluator_ID"]
        c_num = row["Case_ID"]

        # Check identity mapping
        a_is_rag = case_map["Model_A_True_Identity"] == "RAG_ClinicaMatrix"

        # Map Scores
        r_acc = (
            row["Model_A_Accuracy_1to5"]
            if a_is_rag
            else row["Model_B_Accuracy_1to5"]
        )
        v_acc = (
            row["Model_B_Accuracy_1to5"]
            if a_is_rag
            else row["Model_A_Accuracy_1to5"]
        )

        r_comp = (
            row["Model_A_Completeness_1to5"]
            if a_is_rag
            else row["Model_B_Completeness_1to5"]
        )
        v_comp = (
            row["Model_B_Completeness_1to5"]
            if a_is_rag
            else row["Model_A_Completeness_1to5"]
        )

        r_hal = (
            row["Model_A_Hallucination_Count"]
            if a_is_rag
            else row["Model_B_Hallucination_Count"]
        )
        v_hal = (
            row["Model_B_Hallucination_Count"]
            if a_is_rag
            else row["Model_A_Hallucination_Count"]
        )

        r_harm_val = (
            str(row["Model_A_Potential_Harm_YesNo"]).strip().upper()
            if a_is_rag
            else str(row["Model_B_Potential_Harm_YesNo"]).strip().upper()
        )
        v_harm_val = (
            str(row["Model_B_Potential_Harm_YesNo"]).strip().upper()
            if a_is_rag
            else str(row["Model_A_Potential_Harm_YesNo"]).strip().upper()
        )

        # Process Overall Preference
        raw_pref = str(row["Overall_Preference_Model"]).strip().lower()
        if "model a" in raw_pref:
            pref = "RAG" if a_is_rag else "Vanilla"
        elif "model b" in raw_pref:
            pref = "Vanilla" if a_is_rag else "RAG"
        else:
            pref = "Equivalent"

        unblinded_rows.append(
            {
                "Evaluator_ID": eval_id,
                "Case_ID": c_num,
                "Preference": pref,
                "RAG_Accuracy": float(r_acc) if pd.notnull(r_acc) else np.nan,
                "Vanilla_Accuracy": float(v_acc)
                if pd.notnull(v_acc)
                else np.nan,
                "RAG_Completeness": float(r_comp)
                if pd.notnull(r_comp)
                else np.nan,
                "Vanilla_Completeness": float(v_comp)
                if pd.notnull(v_comp)
                else np.nan,
                "RAG_Hallucinations": float(r_hal)
                if pd.notnull(r_hal)
                else np.nan,
                "Vanilla_Hallucinations": float(v_hal)
                if pd.notnull(v_hal)
                else np.nan,
                "RAG_Harm": 1 if r_harm_val == "YES" else 0,
                "Vanilla_Harm": 1 if v_harm_val == "YES" else 0,
            }
        )

    udf = pd.DataFrame(unblinded_rows)

    # ==============================================================================
    # 3. STATISTICAL METRICS CALCULATION
    # ==============================================================================

    # A. Wins / Losses / Equivalences
    total_rag_wins = sum(udf["Preference"] == "RAG")
    total_vanilla_wins = sum(udf["Preference"] == "Vanilla")
    total_equivalences = sum(udf["Preference"] == "Equivalent")

    # B. Mean Scores & Standard Deviations
    mean_rag_acc = udf["RAG_Accuracy"].mean()
    std_rag_acc = udf["RAG_Accuracy"].std()
    mean_van_acc = udf["Vanilla_Accuracy"].mean()
    std_van_acc = udf["Vanilla_Accuracy"].std()

    mean_rag_comp = udf["RAG_Completeness"].mean()
    std_rag_comp = udf["RAG_Completeness"].std()
    mean_van_comp = udf["Vanilla_Completeness"].mean()
    std_van_comp = udf["Vanilla_Completeness"].std()

    # C. Harm Identification
    rag_harmful_cases = sum(udf["RAG_Harm"] == 1)
    vanilla_harmful_cases = sum(udf["Vanilla_Harm"] == 1)

    # D. Hallucinations
    tot_rag_hal = udf["RAG_Hallucinations"].sum()
    avg_rag_hal = udf["RAG_Hallucinations"].mean()
    tot_van_hal = udf["Vanilla_Hallucinations"].sum()
    avg_van_hal = udf["Vanilla_Hallucinations"].mean()

    # E. Case-Clustered Paired Hypothesis Tests & 95% Bootstrap CIs
    acc_test = bootstrap_case_mean_diff(udf, "RAG_Accuracy", "Vanilla_Accuracy")
    comp_test = bootstrap_case_mean_diff(udf, "RAG_Completeness", "Vanilla_Completeness")
    hal_test = bootstrap_case_mean_diff(udf, "RAG_Hallucinations", "Vanilla_Hallucinations")
    harm_test = mcnemar_paired_harm(udf, "RAG_Harm", "Vanilla_Harm")

    # F. Fleiss' Kappa (Overall Preference & Harm Agreement)
    pref_pivot = udf.pivot(
        index="Case_ID", columns="Evaluator_ID", values="Preference"
    )
    fleiss_pref = compute_fleiss_kappa(
        pref_pivot, categories=["RAG", "Vanilla", "Equivalent"]
    )

    rag_harm_pivot = udf.pivot(
        index="Case_ID", columns="Evaluator_ID", values="RAG_Harm"
    )
    fleiss_rag_harm = compute_fleiss_kappa(rag_harm_pivot, categories=[0, 1])

    van_harm_pivot = udf.pivot(
        index="Case_ID", columns="Evaluator_ID", values="Vanilla_Harm"
    )
    fleiss_van_harm = compute_fleiss_kappa(van_harm_pivot, categories=[0, 1])

    # G. ICC (Intraclass Correlation Coefficient)
    icc_rag_acc = pg.intraclass_corr(
        data=udf,
        targets="Case_ID",
        raters="Evaluator_ID",
        ratings="RAG_Accuracy",
    )
    icc_van_acc = pg.intraclass_corr(
        data=udf,
        targets="Case_ID",
        raters="Evaluator_ID",
        ratings="Vanilla_Accuracy",
    )

    icc_rag_comp = pg.intraclass_corr(
        data=udf,
        targets="Case_ID",
        raters="Evaluator_ID",
        ratings="RAG_Completeness",
    )
    icc_van_comp = pg.intraclass_corr(
        data=udf,
        targets="Case_ID",
        raters="Evaluator_ID",
        ratings="Vanilla_Completeness",
    )

    # ==============================================================================
    # 4. REPORT OUTPUT GENERATION
    # ==============================================================================
    print(
        "\n======================================================================"
    )
    print("      CLINICAMATRIX AI - COMPREHENSIVE EVALUATION RESULTS SUMMARY     ")
    print(
        "======================================================================\n"
    )

    print("📊 1. PREFERENCE & WIN/LOSS METRICS (N = 30 x 3 = 90 Reviews)")
    print(f"  • Total RAG Wins:                {total_rag_wins}")
    print(f"  • Total Vanilla Wins:            {total_vanilla_wins}")
    print(f"  • Total Equivalences:            {total_equivalences}")
    print(f"  • Fleiss' Kappa (Preference):    {fleiss_pref:.4f}")

    print(
        "\n⭐ 2. MEAN CLINICAL SCORES (Out of 5) [Mean ± Standard Deviation]"
    )
    print("  --- Diagnostic Accuracy ---")
    print(f"  • RAG Accuracy Mean:             {mean_rag_acc:.2f} ± {std_rag_acc:.2f} / 5.0")
    print(f"  • Vanilla Accuracy Mean:         {mean_van_acc:.2f} ± {std_van_acc:.2f} / 5.0")
    print(
        f"  • Paired Δ (RAG - Vanilla):      {acc_test['mean_diff']:+.2f} "
        f"(95% CI: [{acc_test['ci_low']:+.2f}, {acc_test['ci_high']:+.2f}]), "
        f"Wilcoxon W = {acc_test['w_stat']:.1f}, p = {acc_test['p_val']:.4g}"
    )
    print("  --- Management Completeness ---")
    print(f"  • RAG Completeness Mean:         {mean_rag_comp:.2f} ± {std_rag_comp:.2f} / 5.0")
    print(f"  • Vanilla Completeness Mean:     {mean_van_comp:.2f} ± {std_van_comp:.2f} / 5.0")
    print(
        f"  • Paired Δ (RAG - Vanilla):      {comp_test['mean_diff']:+.2f} "
        f"(95% CI: [{comp_test['ci_low']:+.2f}, {comp_test['ci_high']:+.2f}]), "
        f"Wilcoxon W = {comp_test['w_stat']:.1f}, p = {comp_test['p_val']:.4g}"
    )

    print("\n🚨 3. SAFETY & PATIENT HARM EVALUATION")
    print(f"  • RAG Harmful Reviews Count:     {rag_harmful_cases} / 90")
    print(f"  • Vanilla Harmful Reviews Count: {vanilla_harmful_cases} / 90")
    print(
        f"  • Case Harm Rate Δ (RAG - Van):  {harm_test['mean_diff']:+.3f} "
        f"(95% CI: [{harm_test['ci_low']:+.3f}, {harm_test['ci_high']:+.3f}]), "
        f"McNemar exact p = {harm_test['p_mcnemar']:.4g} "
        f"(b={harm_test['b_rag_only_harm']}, c={harm_test['c_van_only_harm']})"
    )
    print(f"  • Fleiss' Kappa (RAG Harm):      {fleiss_rag_harm:.4f}")
    print(f"  • Fleiss' Kappa (Vanilla Harm):  {fleiss_van_harm:.4f}")

    print("\n🔍 4. HALLUCINATION PROFILE")
    print(
        f"  • RAG Total Hallucinations:      {tot_rag_hal:.0f} (Avg: {avg_rag_hal:.2f}/case)"
    )
    print(
        f"  • Vanilla Total Hallucinations:  {tot_van_hal:.0f} (Avg: {avg_van_hal:.2f}/case)"
    )
    print(
        f"  • Paired Δ (RAG - Vanilla):      {hal_test['mean_diff']:+.2f} "
        f"(95% CI: [{hal_test['ci_low']:+.2f}, {hal_test['ci_high']:+.2f}]), "
        f"Wilcoxon W = {hal_test['w_stat']:.1f}, p = {hal_test['p_val']:.4g}"
    )

    print("\n📈 5. INTRACLASS CORRELATION COEFFICIENTS (ICC - Rater Reliability Only)")
    print("  --- RAG Model ---")
    print(
        f"  • Accuracy ICC (ICC3k):          {icc_rag_acc.iloc[2]['ICC']:.4f} (reliability p = {icc_rag_acc.iloc[2]['pval']:.4e})"
    )
    print(
        f"  • Completeness ICC (ICC3k):      {icc_rag_comp.iloc[2]['ICC']:.4f} (reliability p = {icc_rag_comp.iloc[2]['pval']:.4e})"
    )
    print("  --- Vanilla Model ---")
    print(
        f"  • Accuracy ICC (ICC3k):          {icc_van_acc.iloc[2]['ICC']:.4f} (reliability p = {icc_van_acc.iloc[2]['pval']:.4e})"
    )
    print(
        f"  • Completeness ICC (ICC3k):      {icc_van_comp.iloc[2]['ICC']:.4f} (reliability p = {icc_van_comp.iloc[2]['pval']:.4e})"
    )
    print(
        "\n======================================================================\n"
    )


if __name__ == "__main__":
    main()
