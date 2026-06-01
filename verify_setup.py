# verify_setup.py
import torch
import torchaudio
import transformers
import librosa
import soundfile
import pytorch_lightning as pl
import sklearn
import xgboost
import mlflow
import audiomentations

print("=" * 50)
print(f"PyTorch          : {torch.__version__}")
print(f"Torchaudio       : {torchaudio.__version__}")
print(f"Transformers     : {transformers.__version__}")
print(f"PyTorch Lightning: {pl.__version__}")
print(f"Librosa          : {librosa.__version__}")
print(f"Scikit-learn     : {sklearn.__version__}")
print(f"XGBoost          : {xgboost.__version__}")
print(f"MLflow           : {mlflow.__version__}")
print("=" * 50)
print(f"CUDA Available   : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU              : {torch.cuda.get_device_name(0)}")
    print(f"VRAM             : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"CUDA Version     : {torch.version.cuda}")
print("=" * 50)
print("All systems GO.")