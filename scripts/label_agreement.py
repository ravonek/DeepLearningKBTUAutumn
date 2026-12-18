"""Agreement between the owner's audit labels and the AI labels.

Reads data/processed/label_audit.csv (owner_label filled by the owner in label_tool.py)
and data/processed/labeled.csv (suggested_label = AI label). Writes
results/audits/label_agreement.json and prints accuracy-style agreement and Cohen's kappa.
Status stays PENDING until the owner has labeled at least one row.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
from sklearn.metrics import cohen_kappa_score  # noqa: E402

from src.data import read_csv  # noqa: E402

OUT = ROOT / "results" / "audits" / "label_agreement.json"


def agreement(audit, labeled):
    """Return a dict with n, raw agreement, Cohen's kappa and a confusion table (owner x AI)."""
    done = audit[audit["owner_label"].str.strip() != ""]
    if done.empty:
        return {"status": "PENDING", "n_labeled": 0, "n_total": len(audit),
                "reason": "owner has not labeled the audit sample yet"}
    ai = labeled.set_index("id")["suggested_label"].replace("", "ambiguous_or_rejected")
    owner = done["owner_label"].replace({"ambiguous": "ambiguous_or_rejected",
                                         "rejected": "ambiguous_or_rejected"})
    ai_for_rows = ai.loc[done["id"]].to_numpy()
    agree = float((owner.to_numpy() == ai_for_rows).mean())
    # Kappa corrects raw agreement for the agreement expected by chance.
    kappa = float(cohen_kappa_score(owner.to_numpy(), ai_for_rows))
    table = pd.crosstab(pd.Series(owner.to_numpy(), name="owner"),
                        pd.Series(ai_for_rows, name="ai"))
    status = "COMPLETE" if len(done) == len(audit) else "PARTIAL"
    return {"status": status, "n_labeled": int(len(done)), "n_total": int(len(audit)),
            "agreement": round(agree, 4), "cohen_kappa": round(kappa, 4),
            "confusion_owner_x_ai": table.to_dict()}


def main():
    """Compute agreement, save it, print a short summary."""
    result = agreement(read_csv("data/processed/label_audit.csv"),
                       read_csv("data/processed/labeled.csv"))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "confusion_owner_x_ai"}, indent=2))


if __name__ == "__main__":
    main()
