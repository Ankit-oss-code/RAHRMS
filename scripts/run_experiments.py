import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hrag.database import init_database
from hrag.evaluator import run_controlled_experiments
from hrag.policies import load_policies


def main() -> None:
    db = init_database()
    policies = load_policies()
    df, optimal_meta = run_controlled_experiments(policies, db, save_outputs=True)
    print("=== HRAG Controlled Experiments (E1-E7) & Held-Out Validation ===")
    cols = [
        "experiment_id",
        "config_label",
        "precision_at_k",
        "recall_at_k",
        "mrr",
        "answer_correctness",
        "faithfulness",
        "citation_accuracy",
        "abstention_accuracy",
        "rbac_privacy_rate",
        "avg_total_ms",
    ]
    print(df[cols].to_string(index=False))
    print("\nOptimal configuration selected:")
    print(optimal_meta["optimal_config"])


if __name__ == "__main__":
    main()
