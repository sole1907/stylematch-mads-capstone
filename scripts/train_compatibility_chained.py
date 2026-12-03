"""Trains ChainedCompatibilityModel: a small new head on top of the
SIMILARITY engine's frozen embeddings, instead of an independently
fine-tuned backbone. Answers the report's "independent vs. shared
backbone" question -- does reuse do as well as training from scratch?

One exploratory config, not a tuned sweep -- num_steps=2000 is well
under 1 epoch (53,306 train outfits), deliberately light since only a
small head trains (no backbone forward/backward cost scaling this up
the way the main engines' training did).

Run directly:
    python scripts/train_compatibility_chained.py
"""

from loguru import logger

from stylematch.compatibility.chained_model import ChainedCompatibilityModel
from stylematch.compatibility.evaluate import evaluate_compatibility
from stylematch.compatibility.train import run_chained_training_loop
from stylematch.config import MODELS_DIR

SIMILARITY_CHECKPOINT_PATH = MODELS_DIR / "similarity_final.pt"
CHECKPOINT_PATH = MODELS_DIR / "compatibility_chained_head.pt"

NUM_STEPS = 2000
OUTFITS_PER_BATCH = 8
LEARNING_RATE = 1e-3
MARGIN = 0.1


def main() -> None:
    model, losses = run_chained_training_loop(
        similarity_checkpoint_path=SIMILARITY_CHECKPOINT_PATH,
        num_steps=NUM_STEPS,
        outfits_per_batch=OUTFITS_PER_BATCH,
        learning_rate=LEARNING_RATE,
        margin=MARGIN,
        checkpoint_path=CHECKPOINT_PATH,
    )
    logger.success(f"Chained training losses: first={losses[0]:.4f} last={losses[-1]:.4f}")

    # Sanity check only, not the real comparison number -- that's
    # scripts/evaluate_compatibility_chaining_comparison.py.
    sanity = evaluate_compatibility(model, split="valid", max_fitb_questions=50, max_compat_outfits=50)
    logger.success(f"Post-training validation sanity check: {sanity}")


if __name__ == "__main__":
    main()
