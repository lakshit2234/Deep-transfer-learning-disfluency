"""
training/train_transformer.py
==============================
Phase 2 — Transfer Learning with correct 2-stage unfreezing.

Key fix: Uses optimizer.add_param_group() to correctly add
backbone parameters in Stage 2 — the previous approach of
rebuilding the optimizer in Lightning was silently failing.

Stage 1 (epochs 0 to freeze_epochs-1):
    Backbone frozen. Only head trained at LR=1e-3.
    Optimizer created with head params only.

Stage 2 (epoch freeze_epochs onwards):
    Backbone params added via add_param_group() at LR=3e-5.
    All 12 transformer layers unfrozen for maximum adaptation.

Usage:
    python training/train_transformer.py --model wav2vec2
    python training/train_transformer.py --model hubert
    python training/train_transformer.py --model whisper
"""

import os
import sys
import argparse
import warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
import numpy as np
import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    ModelCheckpoint, EarlyStopping, RichProgressBar,
)
from pytorch_lightning.loggers import MLFlowLogger
from omegaconf import OmegaConf
from sklearn.metrics import f1_score

from data.dataset_raw import make_raw_dataloaders
from models.wav2vec2_classifier import Wav2Vec2Classifier
from models.hubert_classifier    import HubertClassifier
from models.whisper_classifier   import WhisperClassifier
from utils.metrics import compute_metrics

FREEZE_EPOCHS = {"wav2vec2": 2, "hubert": 2, "whisper": 0}
MAX_EPOCHS    = {"wav2vec2": 25, "hubert": 25, "whisper": 15}
PATIENCE      = {"wav2vec2": 7,  "hubert": 7,  "whisper": 5}
BACKBONE_LR   = {"wav2vec2": 3e-5, "hubert": 3e-5, "whisper": 0.0}


def build_model(model_key, cfg):
    if model_key == "wav2vec2":
        tc = cfg.transfer.wav2vec2
        return Wav2Vec2Classifier(
            model_id=tc.model_id, n_classes=cfg.dataset.n_classes,
            freeze_feature_extractor=tc.freeze_feature_extractor,
            unfreeze_layers=12,   # unfreeze ALL transformer layers
        )
    elif model_key == "hubert":
        tc = cfg.transfer.hubert
        return HubertClassifier(
            model_id=tc.model_id, n_classes=cfg.dataset.n_classes,
            freeze_feature_extractor=tc.freeze_feature_extractor,
            unfreeze_layers=12,
        )
    elif model_key == "whisper":
        tc = cfg.transfer.whisper
        return WhisperClassifier(
            model_id=tc.model_id, n_classes=cfg.dataset.n_classes,
            freeze_encoder=tc.freeze_all,
        )
    raise ValueError(f"Unknown model: {model_key}")


class TransformerModule(pl.LightningModule):

    def __init__(self, model_key, model, cfg):
        super().__init__()
        self.model_key     = model_key
        self.model         = model
        self.cfg           = cfg
        self.freeze_epochs = FREEZE_EPOCHS[model_key]
        self.backbone_lr   = BACKBONE_LR[model_key]
        self.loss_fn       = nn.CrossEntropyLoss()
        self._stage        = 1
        self._backbone_added = False

        self._val_preds  = []; self._val_labels  = []
        self._test_preds = []; self._test_labels = []; self._test_probs = []

    def _get_backbone_params(self):
        """Return all non-head trainable params (for add_param_group)."""
        head_ids = set(id(p) for p in self.model.head.parameters())
        return [p for p in self.model.parameters()
                if p.requires_grad and id(p) not in head_ids]

    def _freeze_backbone(self):
        for name, p in self.model.named_parameters():
            if "head" not in name:
                p.requires_grad = False
        n = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"\n[Stage 1] Backbone FROZEN — trainable: {n:,} (head only)")

    def _unfreeze_backbone(self):
        key = self.model_key
        if key == "wav2vec2":
            for p in self.model.wav2vec2.feature_projection.parameters():
                p.requires_grad = True
            for layer in self.model.wav2vec2.encoder.layers:
                for p in layer.parameters():
                    p.requires_grad = True
            for p in self.model.wav2vec2.encoder.layer_norm.parameters():
                p.requires_grad = True
        elif key == "hubert":
            for p in self.model.hubert.feature_projection.parameters():
                p.requires_grad = True
            for layer in self.model.hubert.encoder.layers:
                for p in layer.parameters():
                    p.requires_grad = True
            for p in self.model.hubert.encoder.layer_norm.parameters():
                p.requires_grad = True
        n = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"\n[Stage 2] Backbone UNFROZEN — trainable: {n:,}")

    def on_train_epoch_start(self):
        if self.current_epoch == 0:
            self._freeze_backbone()
            self._stage = 1

        elif (self.current_epoch == self.freeze_epochs
              and self._stage == 1
              and not self._backbone_added):
            self._unfreeze_backbone()
            self._stage = 2
            self._backbone_added = True

            # KEY FIX: add backbone params to existing optimizer as new param group
            backbone_params = self._get_backbone_params()
            opt = self.trainer.optimizers[0]
            opt.add_param_group({
                "params":       backbone_params,
                "lr":           self.backbone_lr,
                "weight_decay": 1e-2,
            })
            print(f"[Stage 2] Added {len(backbone_params):,} backbone tensors "
                  f"to optimizer at LR={self.backbone_lr:.0e}")

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        x, labels = batch
        logits = self(x)
        loss = self.loss_fn(logits.float(), labels)
        acc  = (logits.argmax(-1) == labels).float().mean()
        self.log("train/loss", loss, on_step=True,  on_epoch=True, prog_bar=True)
        self.log("train/acc",  acc,  on_step=False, on_epoch=True, prog_bar=True)
        self.log("train/stage", float(self._stage), on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, labels = batch
        logits = self(x)
        loss = self.loss_fn(logits.float(), labels)
        self._val_preds.append(logits.argmax(-1).cpu())
        self._val_labels.append(labels.cpu())
        self.log("val/loss", loss, on_step=False, on_epoch=True, prog_bar=True)

    def on_validation_epoch_end(self):
        if not self._val_preds:
            return
        y_pred = torch.cat(self._val_preds).numpy()
        y_true = torch.cat(self._val_labels).numpy()
        f1  = f1_score(y_true, y_pred, average="macro", zero_division=0)
        acc = (y_pred == y_true).mean()
        self.log("val/macro_f1", f1,  prog_bar=True)
        self.log("val/acc",      acc, prog_bar=False)
        self._val_preds.clear(); self._val_labels.clear()

    def test_step(self, batch, batch_idx):
        x, labels = batch
        probs = torch.softmax(self(x).float(), dim=-1)
        self._test_preds.append(probs.argmax(-1).cpu())
        self._test_labels.append(labels.cpu())
        self._test_probs.append(probs.cpu())

    def on_test_epoch_end(self):
        y_pred = torch.cat(self._test_preds).numpy()
        y_true = torch.cat(self._test_labels).numpy()
        y_prob = torch.cat(self._test_probs).numpy()
        print(f"\n{'='*60}\n  {self.model_key.upper()} — FINAL TEST RESULTS\n{'='*60}")
        results = compute_metrics(y_true, y_pred, y_prob, verbose=True)
        for k, v in results.items():
            self.log(f"test/{k}", float(v))
        out = os.path.join(self.cfg.paths.output_dir, f"{self.model_key}_test_results.txt")
        os.makedirs(self.cfg.paths.output_dir, exist_ok=True)
        with open(out, "w") as f:
            f.write(f"{self.model_key.upper()} Results\n{'='*40}\n")
            for k, v in results.items():
                f.write(f"{k}: {v:.4f}\n")
        print(f"\n  Results saved → {out}")
        self._test_preds.clear(); self._test_labels.clear(); self._test_probs.clear()

    def configure_optimizers(self):
        # Stage 1: head params only at high LR
        # Backbone params added later via add_param_group in on_train_epoch_start
        head_params = list(self.model.head.parameters())
        optimizer = torch.optim.AdamW(
            head_params, lr=1e-3, weight_decay=1e-4
        )
        return optimizer


def main(model_key):
    cfg = OmegaConf.load("config/config.yaml")
    pl.seed_everything(cfg.project.seed, workers=True)
    torch.set_float32_matmul_precision("high")
    os.makedirs(cfg.paths.models_dir, exist_ok=True)
    os.makedirs(cfg.paths.logs_dir,   exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Phase 2 — {model_key.upper()}  |  2-Stage (add_param_group fix)")
    print(f"  Stage 1: {FREEZE_EPOCHS[model_key]} epochs (head LR=1e-3)")
    print(f"  Stage 2: up to {MAX_EPOCHS[model_key]-FREEZE_EPOCHS[model_key]} epochs (backbone LR={BACKBONE_LR[model_key]:.0e})")
    print(f"{'='*60}")
    print(f"  GPU  : {torch.cuda.get_device_name(0)}")
    print(f"  VRAM : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB\n")

    train_loader, val_loader, test_loader = make_raw_dataloaders(
        manifest_path=cfg.paths.manifest, cfg=cfg,
        model_key=model_key, seed=cfg.project.seed, num_workers=0,
    )

    model = build_model(model_key, cfg)
    total, trainable = model.count_parameters()
    print(f"  Total params : {total:,}")
    print(f"  Trainable    : {trainable:,}  ({100*trainable/total:.1f}%)\n")

    module = TransformerModule(model_key, model, cfg)

    ckpt_cb = ModelCheckpoint(
        dirpath=cfg.paths.models_dir,
        filename=f"{model_key}-{{epoch:02d}}-{{val/macro_f1:.4f}}",
        monitor="val/macro_f1", mode="max", save_top_k=2, verbose=True,
    )
    early_stop = EarlyStopping(
        monitor="val/macro_f1", patience=PATIENCE[model_key], mode="max", verbose=True,
    )

    mlflow_uri = "file:///" + os.path.abspath(
        os.path.join(cfg.paths.logs_dir, "mlruns")
    ).replace("\\", "/")
    logger = MLFlowLogger(
        experiment_name=cfg.logging.experiment_name,
        tracking_uri=mlflow_uri, run_name=f"{model_key}_fixed",
    )

    trainer = pl.Trainer(
        max_epochs=MAX_EPOCHS[model_key],
        accelerator="gpu", devices=1, precision="bf16-mixed",
        callbacks=[ckpt_cb, early_stop, RichProgressBar()],
        logger=logger,
        log_every_n_steps=20,
        gradient_clip_val=1.0,
        accumulate_grad_batches=2,
        deterministic=False,
    )

    print(f"Starting {model_key} training...\n")
    trainer.fit(module, train_loader, val_loader)
    print(f"\nBest checkpoint : {ckpt_cb.best_model_path}")
    print(f"Best val F1     : {ckpt_cb.best_model_score:.4f}")
    trainer.test(module, test_loader, ckpt_path="best")
    print(f"\n[DONE] {model_key.upper()} complete.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["wav2vec2","hubert","whisper"], default="wav2vec2")
    main(parser.parse_args().model)