"""Fine-tune all-MiniLM-L6-v2 on FiQA train (question, relevant answer) pairs with MNRL.

Usage:
    python -m air.finetune --epochs 3 --batch-size 64

Model selection: nDCG@10 on the dev split after every epoch; the best epoch is
kept and saved to models/minilm-fiqa. The test split is never touched here.
"""

import argparse

from datasets import Dataset
from sentence_transformers import (
    SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments, losses,
)
from sentence_transformers.evaluation import InformationRetrievalEvaluator
from sentence_transformers.training_args import BatchSamplers

from air.config import DENSE_MODELS, MODELS_DIR, SEED
from air.data import load_corpus, load_split


def build_pairs(queries, qrels, corpus) -> Dataset:
    """One (anchor, positive) pair per relevant document of each training question."""
    anchors, positives = [], []
    for qid, docs in qrels.items():
        for doc_id in docs:
            anchors.append(queries[qid])
            positives.append(corpus[doc_id])
    return Dataset.from_dict({"anchor": anchors, "positive": positives})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-5)
    args = p.parse_args()

    corpus = load_corpus()
    train_q, train_qrels = load_split("train")
    dev_q, dev_qrels = load_split("dev")

    train_ds = build_pairs(train_q, train_qrels, corpus).shuffle(seed=SEED)
    print(f"training pairs: {len(train_ds):,}")

    model = SentenceTransformer(DENSE_MODELS["minilm"])
    loss = losses.MultipleNegativesRankingLoss(model)  # other answers in the batch = negatives

    dev_evaluator = InformationRetrievalEvaluator(
        queries=dev_q, corpus=corpus,
        relevant_docs={q: set(d) for q, d in dev_qrels.items()},
        name="fiqa-dev", ndcg_at_k=[10], mrr_at_k=[10], accuracy_at_k=[1], precision_recall_at_k=[100],
        map_at_k=[100],
    )
    print("dev before fine-tuning:", dev_evaluator(model))

    out_dir = MODELS_DIR / "minilm-fiqa-checkpoints"
    train_args = SentenceTransformerTrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        batch_sampler=BatchSamplers.NO_DUPLICATES,  # duplicates would be false in-batch negatives
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_fiqa-dev_cosine_ndcg@10",
        logging_steps=50,
        seed=SEED,
    )
    trainer = SentenceTransformerTrainer(
        model=model, args=train_args, train_dataset=train_ds, loss=loss, evaluator=dev_evaluator,
    )
    trainer.train()

    print("dev after fine-tuning (best epoch):", dev_evaluator(model))
    model.save_pretrained(DENSE_MODELS["minilm-ft"])
    print(f"saved to {DENSE_MODELS['minilm-ft']}")


if __name__ == "__main__":
    main()
