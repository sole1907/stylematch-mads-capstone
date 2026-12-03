"""Compatibility scoring chained on the SIMILARITY engine's frozen
embeddings, instead of an independently fine-tuned backbone. Answers
the report's open "independent vs. shared backbone" question: does
reusing the similarity model's learned representation do as well as
training compatibility from scratch (CompatibilityModel)?

No backbone fine-tuning happens here at all -- SimilarityModel loads
pretrained, frozen, eval-mode only. Just a small new head learns to
map its embedding into a compatibility-useful space. Deliberately
lighter-weight than CompatibilityModel: this is a single exploratory
comparison, not a tuned, from-scratch engine.
"""

import torch
from torch import nn, Tensor
import torch.nn.functional as F

from stylematch.similarity.model import SimilarityModel

# Matches the real similarity_final.pt checkpoint's own training
# config -- irrelevant to this class's behavior beyond letting
# SimilarityModel's state_dict load correctly (every param gets
# frozen below regardless of what freeze_until_block built).
SIMILARITY_FREEZE_UNTIL_BLOCK = 10


class ChainedCompatibilityModel(nn.Module):
    """Frozen SimilarityModel + a new, small trainable head, producing
    one L2-normalized embedding per item. Same score_outfit() mechanism
    as CompatibilityModel, for a direct, apples-to-apples comparison."""

    def __init__(
        self,
        similarity_checkpoint_path,
        similarity_embedding_dim: int = 256,
        embedding_dim: int = 256,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.device = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.similarity_model = SimilarityModel(
            embedding_dim=similarity_embedding_dim, freeze_until_block=SIMILARITY_FREEZE_UNTIL_BLOCK
        )
        self.similarity_model.load_state_dict(
            torch.load(similarity_checkpoint_path, map_location=self.device)
        )
        self.similarity_model.eval()
        for param in self.similarity_model.parameters():
            param.requires_grad = False
        self.preprocess_val = self.similarity_model.preprocess_val
        self.preprocess_train = self.similarity_model.preprocess_train

        self.head = nn.Sequential(
            nn.Linear(similarity_embedding_dim, 256),
            nn.ReLU(),
            nn.Linear(256, embedding_dim),
        )
        self.to(self.device)

    def forward(self, images: Tensor) -> Tensor:
        images = images.to(self.device)
        with torch.no_grad():
            similarity_embedding = self.similarity_model(images)
        embedding = self.head(similarity_embedding)
        return F.normalize(embedding, dim=-1)

    def score_outfit(self, item_embeddings: Tensor) -> Tensor:
        """Identical formula to CompatibilityModel.score_outfit --
        mean cosine similarity across every distinct pair."""
        num_items = item_embeddings.shape[0]
        if num_items < 2:
            raise ValueError(f"an outfit needs >= 2 items to score compatibility, got {num_items}")
        similarity_matrix = item_embeddings @ item_embeddings.T
        pair_mask = torch.triu(torch.ones_like(similarity_matrix, dtype=torch.bool), diagonal=1)
        return similarity_matrix[pair_mask].mean()
