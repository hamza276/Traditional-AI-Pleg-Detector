# models/

Scaffold directory for trained/exported model artifacts consumed by the
engine at runtime.

Intended contents:

- Serialized embedding models/checkpoints used by
  `stage4_semantic_search/embedding_engine.py`.
- Serialized ML fusion model weights used by
  `stage6_ml_fusion/ml_engine.py`, once the current deterministic smoke model
  is replaced by a trained one.
- Versioned model metadata (training run id, feature schema version) stored
  alongside each artifact.

Not intended contents:

- Do not commit large binary model weights directly to git. Everything in
  this directory is gitignored by default (see `.gitignore`) other than this
  README. Use a model registry or external artifact store and document the
  retrieval/versioning process here as models are added.
