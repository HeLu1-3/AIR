"""
Fine-tune all-MiniLM-L6-v2 on FiQA train (question, relevant answer) pairs with MNRL.

Usage:
    python -m air.finetune --epochs 3 --batch-size 128 --lr 2e-5   # = defaults, trains minilm-ft

Model selection: nDCG@10 on the dev split after every epoch; the best epoch is
kept and saved to models/<name> (default: the minilm-ft folder in config.py). The test split is never
touched here. For hyperparameter sweeps give every run its own --name; dev scores
per epoch are written to results/finetune_<name>_dev.json.
"""

import argparse
import json
from pathlib import Path

from datasets import Dataset
from sentence_transformers import (
SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments, losses,
)
from sentence_transformers.evaluation import InformationRetrievalEvaluator
from sentence_transformers.training_args import BatchSamplers

from air.config import DENSE_MODELS, MODELS_DIR, RESULTS_DIR, SEED
from air.data import load_corpus, load_split



def build_pairs(queries, qrels, corpus) -> Dataset:
    """One (anchor, positive) pair per relevant document of each training question."""
    anchors, positives = [], []
    for qid, docs in qrels.items(): # for each training question
        for doc_id in docs: # for each right answer
            anchors.append(queries[qid]) # question
            positives.append(corpus[doc_id]) # right answer
    return Dataset.from_dict({"anchor": anchors, "positive": positives})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--name", default=Path(DENSE_MODELS["minilm-ft"]).name, help="output folder in models/")
    p.add_argument("--skip-extra-evals", action="store_true",
                   help="only evaluate after each epoch, not before and after training (faster sweeps)")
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
    if not args.skip_extra_evals:
        print("dev before fine-tuning:", dev_evaluator(model))

    out_dir = MODELS_DIR / f"{args.name}-checkpoints"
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

    if not args.skip_extra_evals:
        print("dev after fine-tuning (best epoch):", dev_evaluator(model))
    save_dir = MODELS_DIR / args.name
    model.save_pretrained(str(save_dir))
    print(f"saved to {save_dir}")

    summary = {
        "name": args.name, "lr": args.lr, "batch_size": args.batch_size, "epochs": args.epochs, "seed": SEED,
        "best_dev_ndcg@10": trainer.state.best_metric,
        "dev_per_epoch": [
            {"epoch": h["epoch"], **{m: h[f"eval_fiqa-dev_cosine_{m}"] for m in ("ndcg@10", "recall@100", "mrr@10")}}
            for h in trainer.state.log_history if "eval_fiqa-dev_cosine_ndcg@10" in h
        ],
    }
    (RESULTS_DIR / f"finetune_{args.name}_dev.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
