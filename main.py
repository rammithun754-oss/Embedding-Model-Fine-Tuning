"""
Fine-tuning a Sentence-Transformer embedding model on a small
research-paper corpus using MultipleNegativesRankingLoss.
"""

from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader
from datasets import Dataset
from transformers import AutoTokenizer


# ====================================
# 1. Research Paper Corpus
# ====================================

research_papers = [
    "Transformers have revolutionized natural language processing "
    "through the use of self-attention mechanisms.",

    "Physics-Informed Neural Networks combine differential equations "
    "with deep learning models.",

    "Retrieval-Augmented Generation improves question answering "
    "using external knowledge retrieval.",

    "Large Language Models perform reasoning through "
    "autoregressive next-token prediction.",

    "Contrastive learning is widely used for learning "
    "semantic embedding representations.",
]

print("Number of Papers:")
print(len(research_papers))

print("\nFirst Paper:\n")
print(research_papers[0])


# ====================================
# 2. Load Pretrained Embedding Model
# ====================================

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

model = SentenceTransformer(MODEL_NAME)
print("\nEmbedding model loaded successfully!")


# ====================================
# 3. Prepare Training Dataset
# ====================================

dataset = Dataset.from_dict({"text": research_papers})

print(dataset)
print("\nFirst Example:\n")
print(dataset[0])


# ====================================
# 4. Load Tokenizer (optional inspection step)
# ====================================

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
print("\nTokenizer Loaded!")

sample_text = research_papers[0]
tokens = tokenizer(
    sample_text,
    truncation=True,
    padding="max_length",
    max_length=32,
    return_tensors="pt",
)
print(tokens)


# ====================================
# 5. Create Training Examples
# ====================================
# NOTE: InputExample(texts=[paper, paper]) treats each paper as its own
# positive pair, which is what MultipleNegativesRankingLoss expects
# (anchor, positive) — other papers in the batch act as negatives.

train_examples = [InputExample(texts=[paper, paper]) for paper in research_papers]


# ====================================
# 6. Create DataLoader
# ====================================

train_dataloader = DataLoader(
    train_examples,
    shuffle=True,
    batch_size=2,
)


# ====================================
# 7. Loss Function
# ====================================

train_loss = losses.MultipleNegativesRankingLoss(model)


# ====================================
# 8. Fine-Tune the Model
# ====================================

model.fit(
    train_objectives=[(train_dataloader, train_loss)],
    epochs=3,
    warmup_steps=10,
    show_progress_bar=True,
)

print("\nPost Training Completed!")


# ====================================
# 9. Save the Fine-Tuned Model
# ====================================

save_path = "post_trained_embedding_model"
model.save(save_path)
print("\nModel Saved Successfully!")


# ====================================
# 10. Load the Saved Model (sanity check)
# ====================================

post_trained_model = SentenceTransformer(save_path)
print("\nSaved Model Loaded Successfully!")
