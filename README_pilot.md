# Pilot go/no-go — does the truncation-error signal separate clean vs QCB?

Everything here runs in the `qcb` conda env (torch 2.x). No MQBench / torch 1.10 needed.

## 0. Env (once)
```powershell
conda activate qcb
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install numpy matplotlib scikit-learn tqdm
```

## 1. Train a CLEAN ResNet18-CIFAR10 (the negative class)
The Dropbox pack has only POISONED checkpoints, so we need at least one clean model.
```powershell
cd src
python train_clean.py --epochs 50 --seed 0
```
-> saves `../checkpoints/clean/resnet18_cifar10_clean0.pth` (~90%+ acc).
On the P1000 this is ~30-45 min. (Train seeds 1,2,... later for a real FPR curve.)

## 2. Run the detector on clean vs the 3 QCB attacks
```powershell
python detector.py `
  clean=../checkpoints/clean/resnet18_cifar10_clean0.pth `
  pq=../checkpoints/malicious/pq_cifar_ckpt.pth `
  ca=../checkpoints/malicious/ca_cifar_fp_4.pth `
  qu="../checkpoints/malicious/backdoor_square_0_84_0.5_0.5_wpls_apla-optimize_50_Adam_0.0001.pth" `
  --bits 4 --out ../results/pilot
```

## 3. Read the result
- Table prints `z_rel (S2)` per model + a histogram at `results/pilot.png`.
- **GO** if poisoned `z_rel` >> clean `z_rel` (clear separation / outlier carrier neurons).
- **NO-GO** if clean and poisoned `z_rel` overlap -> the core detector hypothesis fails;
  stop and rethink before committing the topic.

## Notes
- Quantizer matches EFRAP's attack config `r18_4_4.yaml`: 4-bit, per-channel, asymmetric, RTN.
- Detector reads raw weight tensors from the state_dict — architecture-agnostic.
- `ca` also has an 8-bit variant (`ca_cifar_fp_8.pth`); rerun with `--bits 8` to check that path.
- This pilot only tests SEPARATION of the signal. Confirming the checkpoints are truly
  poisoned (high ASR after quantization) needs the torch-1.10 + MQBench env — a later step.
