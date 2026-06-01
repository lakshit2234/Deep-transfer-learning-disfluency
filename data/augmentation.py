"""
data/augmentation.py
====================
Two-stage augmentation pipeline:
  Stage 1 — Waveform-level : time stretch, pitch shift, noise injection
  Stage 2 — Spectrogram-level : SpecAugment (freq + time masking)

Designed to be applied only during training.
"""

import random
import numpy as np
import torch
import torchaudio.transforms as T
import audiomentations as A


class DisfluencyAugmentor:
    """
    Wraps audiomentations (waveform) + torchaudio (spectrogram) augmentations.

    Args:
        cfg : OmegaConf config with augmentation section
    """

    def __init__(self, cfg):
        aug_cfg = cfg.augmentation
        transforms = []

        # ── Waveform augmentations ──────────────────────────
        if aug_cfg.time_stretch.enabled:
            transforms.append(
                A.TimeStretch(
                    min_rate   = aug_cfg.time_stretch.min_rate,
                    max_rate   = aug_cfg.time_stretch.max_rate,
                    p          = aug_cfg.time_stretch.p,
                )
            )

        if aug_cfg.pitch_shift.enabled:
            transforms.append(
                A.PitchShift(
                    min_semitones = aug_cfg.pitch_shift.min_semitones,
                    max_semitones = aug_cfg.pitch_shift.max_semitones,
                    p             = aug_cfg.pitch_shift.p,
                )
            )

        if aug_cfg.add_noise.enabled:
            transforms.append(
                A.AddGaussianSNR(
                    min_snr_db = aug_cfg.add_noise.min_snr_db,
                    max_snr_db = aug_cfg.add_noise.max_snr_db,
                    p          = aug_cfg.add_noise.p,
                )
            )

        self.waveform_pipeline = A.Compose(transforms) if transforms else None

        # ── SpecAugment ─────────────────────────────────────
        sc = aug_cfg.spec_augment
        if sc.enabled:
            self.freq_masking = T.FrequencyMasking(freq_mask_param=sc.freq_mask_param)
            self.time_masking = T.TimeMasking(time_mask_param=sc.time_mask_param)
            self.n_freq_masks = sc.n_freq_masks
            self.n_time_masks = sc.n_time_masks
            self.spec_aug_p   = sc.p
        else:
            self.freq_masking = None
            self.time_masking = None
            self.spec_aug_p   = 0.0

    def waveform_augment(self, waveform: torch.Tensor, sr: int) -> torch.Tensor:
        """
        Apply waveform-level augmentations.

        Args:
            waveform : (1, N) float32 tensor
            sr       : sample rate (16000)
        Returns:
            augmented waveform (1, N) — same length
        """
        if self.waveform_pipeline is None:
            return waveform

        # audiomentations expects numpy (N,) float32
        wav_np = waveform.squeeze(0).numpy().astype(np.float32)
        aug_np = self.waveform_pipeline(samples=wav_np, sample_rate=sr)

        # Re-pad or trim to original length
        n_orig = wav_np.shape[0]
        if aug_np.shape[0] < n_orig:
            aug_np = np.pad(aug_np, (0, n_orig - aug_np.shape[0]))
        elif aug_np.shape[0] > n_orig:
            aug_np = aug_np[:n_orig]

        return torch.from_numpy(aug_np).unsqueeze(0)

    def spec_augment(self, mel: torch.Tensor) -> torch.Tensor:
        """
        Apply SpecAugment to log-mel spectrogram.

        Args:
            mel : (1, n_mels, time_frames) tensor
        Returns:
            augmented mel spectrogram — same shape
        """
        if self.freq_masking is None or random.random() > self.spec_aug_p:
            return mel

        for _ in range(self.n_freq_masks):
            mel = self.freq_masking(mel)
        for _ in range(self.n_time_masks):
            mel = self.time_masking(mel)

        return mel