"""Independent vs. chained compatibility, apples-to-apples: evaluates
both CompatibilityModel (independently fine-tuned backbone) and
ChainedCompatibilityModel (frozen similarity embeddings + small new
head) on the same uncapped VALIDATION split -- not test, since this is
a new exploratory comparison, not the one official number, and
touching test again here would reopen the sequential-overfitting risk
already avoided everywhere else in this project.

Run directly (after both scripts/train_compatibility_final.py and
scripts/train_compatibility_chained.py have produced their
checkpoints):
    python scripts/evaluate_compatibility_chaining_comparison.py
"""

import torch
from loguru import logger

from stylematch.compatibility.chained_model import ChainedCompatibilityModel
from stylematch.compatibility.evaluate import evaluate_compatibility
from stylematch.compatibility.model import CompatibilityModel
from stylematch.config import MODELS_DIR

SIMILARITY_CHECKPOINT_PATH = MODELS_DIR / "similarity_final.pt"
COMPATIBILITY_CHECKPOINT_PATH = MODELS_DIR / "compatibility_final.pt"
CHAINED_HEAD_CHECKPOINT_PATH = MODELS_DIR / "compatibility_chained_head.pt"


def main() -> None:
    independent_model = CompatibilityModel(embedding_dim=256, freeze_until_block=10)
    independent_model.load_state_dict(
        torch.load(COMPATIBILITY_CHECKPOINT_PATH, map_location=independent_model.device)
    )
    independent_results = evaluate_compatibility(independent_model, split="valid")
    logger.success(f"Independent (CompatibilityModel) validation results: {independent_results}")

    chained_model = ChainedCompatibilityModel(SIMILARITY_CHECKPOINT_PATH)
    chained_model.head.load_state_dict(
        torch.load(CHAINED_HEAD_CHECKPOINT_PATH, map_location=chained_model.device)
    )
    chained_results = evaluate_compatibility(chained_model, split="valid")
    logger.success(f"Chained (ChainedCompatibilityModel) validation results: {chained_results}")

    logger.success(
        "Comparison (validation split, both uncapped):\n"
        f"  fitb_accuracy:      independent={independent_results['fitb_accuracy']:.4f}  "
        f"chained={chained_results['fitb_accuracy']:.4f}\n"
        f"  compatibility_auc:  independent={independent_results['compatibility_auc']:.4f}  "
        f"chained={chained_results['compatibility_auc']:.4f}"
    )


if __name__ == "__main__":
    main()
