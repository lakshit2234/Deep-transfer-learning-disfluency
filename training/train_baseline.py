"""
training/train_baseline.py
==========================
PyTorch Lightning training script for the Baseline CNN.

Trains on log-Mel spectrograms, logs to MLflow,
saves best checkpoints by macro F1.

Usage:
    python training/train_baseline.py
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
import numpy as np
import mlflow
import mlflow.pytorch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    LearningRateMonitor,
    RichProgressBar,
)
from pytorch_lightning.loggers import MLFlowLogger
from omegaconf import OmegaConf
from sklearn.metrics import f1_score

from data.dataset import make_dataloaders, CLASS_WEIGHTS, IDX_TO_CLASS
from models.baseline_cnn import BaselineCNN
from utils.metrics import compute_metrics, collect_predictions
from utils.save_preds import save_preds


# ──────────────────────────────────────────────────────────
class DisfluencyLightningModule(pl.LightningModule):
    """
    Lightning wrapper for BaselineCNN.
    Handles training, validation, testing, and metric logging.
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg   = cfg
        self.model = BaselineCNN(
            n_classes   = cfg.dataset.n_classes,
            in_channels = cfg.features.input_channels,
            fc_hidden   = cfg.baseline.fc_hidden,
            dropout     = cfg.baseline.dropout,
        )
        self.save_hyperparameters(OmegaConf.to_container(cfg, resolve=True))

        # Standard CrossEntropyLoss — NO class weights here.
        # WeightedRandomSampler already balances batches.
        # Using both causes class collapse (model predicts only minority class).
        self.loss_fn = nn.CrossEntropyLoss()

        # Buffers for epoch-end metric computation
        self._val_preds  = []
        self._val_labels = []
        self._test_preds  = []
        self._test_labels = []
        self._test_probs  = []

    # ── Forward ────────────────────────────────────────────
    def forward(self, x):
        return self.model(x)

    # ── Training ───────────────────────────────────────────
    def training_step(self, batch, batch_idx):
        mel, labels = batch
        logits = self(mel)
        loss   = self.loss_fn(logits.float(), labels)

        preds = logits.argmax(dim=-1)
        acc   = (preds == labels).float().mean()

        self.log("train/loss", loss,  on_step=True,  on_epoch=True, prog_bar=True)
        self.log("train/acc",  acc,   on_step=False, on_epoch=True, prog_bar=True)
        return loss

    # ── Validation ─────────────────────────────────────────
    def validation_step(self, batch, batch_idx):
        mel, labels = batch
        logits = self(mel)
        loss   = self.loss_fn(logits.float(), labels)

        preds = logits.argmax(dim=-1)
        self._val_preds.append(preds.cpu())
        self._val_labels.append(labels.cpu())

        self.log("val/loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def on_validation_epoch_end(self):
        if not self._val_preds:
            return

        y_pred = torch.cat(self._val_preds).numpy()
        y_true = torch.cat(self._val_labels).numpy()

        macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        uar      = np.mean([
            (y_pred[y_true == c] == c).mean()
            for c in np.unique(y_true)
        ])
        acc = (y_pred == y_true).mean()

        self.log("val/macro_f1", macro_f1, prog_bar=True)
        self.log("val/UAR",      uar,      prog_bar=True)
        self.log("val/acc",      acc,      prog_bar=False)

        self._val_preds.clear()
        self._val_labels.clear()

    # ── Test ───────────────────────────────────────────────
    def test_step(self, batch, batch_idx):
        mel, labels = batch
        logits = self(mel)
        probs  = torch.softmax(logits.float(), dim=-1)
        preds  = probs.argmax(dim=-1)

        self._test_preds.append(preds.cpu())
        self._test_labels.append(labels.cpu())
        self._test_probs.append(probs.cpu())

    def on_test_epoch_end(self):
        y_pred = torch.cat(self._test_preds).numpy()
        y_true = torch.cat(self._test_labels).numpy()
        y_prob = torch.cat(self._test_probs).numpy()

        print("\n" + "=" * 60)
        print("  BASELINE CNN — FINAL TEST RESULTS")
        print("=" * 60)
        results = compute_metrics(y_true, y_pred, y_prob, verbose=True)

        # Log all metrics to MLflow
        for k, v in results.items():
            self.log(f"test/{k}", float(v))

        self._test_preds.clear()
        self._test_labels.clear()
        self._test_probs.clear()

    # ── Optimiser ──────────────────────────────────────────
    def configure_optimizers(self):
        tc = self.cfg.baseline.training
        opt = torch.optim.AdamW(
            self.parameters(),
            lr           = tc.learning_rate,
            weight_decay = tc.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt,
            T_max  = tc.epochs - tc.warmup_epochs,
            eta_min = tc.learning_rate * 0.01,
        )
        return {
            "optimizer": opt,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val/macro_f1",
            },
        }


# ──────────────────────────────────────────────────────────
def main():
    # ── Config ─────────────────────────────────────────────
    cfg = OmegaConf.load("config/config.yaml")
    SEED = int(os.environ.get("SEED", cfg.project.seed))
    pl.seed_everything(SEED, workers=True)
    torch.set_float32_matmul_precision("high")

    os.makedirs(cfg.paths.models_dir, exist_ok=True)
    os.makedirs(cfg.paths.logs_dir,   exist_ok=True)
    os.makedirs(cfg.paths.output_dir, exist_ok=True)

    print("\n" + "=" * 60)
    print("  Deep Transfer Learning for Speech Disfluency")
    print("  Phase 1 — Baseline CNN")
    print("=" * 60)
    print(f"\n  GPU      : {torch.cuda.get_device_name(0)}")
    print(f"  VRAM     : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"  Precision: {cfg.baseline.training.precision}")

    # ── DataLoaders ────────────────────────────────────────
    print("\nBuilding dataloaders...")
    train_loader, val_loader, test_loader = make_dataloaders(
        manifest_path = cfg.paths.manifest,
        cfg           = cfg,
        seed          = SEED,
        num_workers   = 0,      # Windows: must be 0 (no fork)
    )
    print(f"  Train batches : {len(train_loader)}")
    print(f"  Val   batches : {len(val_loader)}")
    print(f"  Test  batches : {len(test_loader)}")

    # ── Model ──────────────────────────────────────────────
    module = DisfluencyLightningModule(cfg)
    total_params = module.model.count_parameters()
    print(f"\n  Model params  : {total_params:,}")

    # ── Callbacks ──────────────────────────────────────────
    checkpoint_cb = ModelCheckpoint(
        dirpath    = cfg.paths.models_dir,
        filename   = f"baseline_cnn_s{SEED}" + "-{epoch:02d}-{val/macro_f1:.4f}",
        monitor    = "val/macro_f1",
        mode       = "max",
        save_top_k = cfg.logging.save_top_k,
        verbose    = True,
    )
    early_stop_cb = EarlyStopping(
        monitor  = "val/macro_f1",
        patience = cfg.baseline.training.early_stopping_patience,
        mode     = "max",
        verbose  = True,
    )
    lr_monitor  = LearningRateMonitor(logging_interval="epoch")
    progress_cb = RichProgressBar()

    # ── Logger ─────────────────────────────────────────────
    mlflow_uri = "file:///" + os.path.abspath(
        os.path.join(cfg.paths.logs_dir, "mlruns")
    ).replace("\\", "/")
    mlflow_logger = MLFlowLogger(
        experiment_name = cfg.logging.experiment_name,
        tracking_uri    = mlflow_uri,
        run_name        = f"baseline_cnn_s{SEED}",
    )

    # ── Trainer ────────────────────────────────────────────
    trainer = pl.Trainer(
        max_epochs        = cfg.baseline.training.epochs,
        accelerator       = "gpu",
        devices           = 1,
        precision         = cfg.baseline.training.precision,
        callbacks         = [checkpoint_cb, early_stop_cb, lr_monitor, progress_cb],
        logger            = mlflow_logger,
        log_every_n_steps = cfg.logging.log_every_n_steps,
        gradient_clip_val = cfg.baseline.training.grad_clip,
        deterministic     = False,   # faster with bf16
        enable_progress_bar = True,
    )

    # ── Train ──────────────────────────────────────────────
    print("\nStarting training...\n")
    trainer.fit(module, train_loader, val_loader)

    # ── Test on best checkpoint ────────────────────────────
    print(f"\nBest model: {checkpoint_cb.best_model_path}")
    print(f"Best val macro F1: {checkpoint_cb.best_model_score:.4f}")

    trainer.test(module, test_loader, ckpt_path="best")

    # ── Save val/test probabilities from the best checkpoint ──
    module.to("cuda").eval()
    def _probs(loader):
        ys, ps = [], []
        with torch.no_grad():
            for x, y in loader:
                ps.append(torch.softmax(module(x.cuda()).float(), -1).cpu())
                ys.append(y)
        return torch.cat(ys).numpy(), torch.cat(ps).numpy()
    yt, pt = _probs(test_loader)
    yv, pv = _probs(val_loader)
    save_preds(os.path.join(cfg.paths.output_dir, f"preds_cnn_s{SEED}_test.npz"),
               yt, pt, test_loader.dataset.df["clip_path"].values)
    save_preds(os.path.join(cfg.paths.output_dir, f"preds_cnn_s{SEED}_val.npz"),
               yv, pv, val_loader.dataset.df["clip_path"].values)

    print("\n[DONE] Baseline CNN training complete.")
    print(f"  Models saved → {cfg.paths.models_dir}")
    print(f"  MLflow logs  → {cfg.paths.logs_dir}/mlruns")
    print("\nNext: Say 'Start Phase 2' to begin transfer learning.\n")


if __name__ == "__main__":
    main()