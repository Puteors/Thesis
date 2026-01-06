Phase 1 – Training only (no ensemble)

Dataset structure:
data/
 ├── train/
 ├── val/
 └── test/

Run training:
- python train.py
- python evalute.py --model convnext

Multi-GPU:
- torchrun --nproc_per_node=4 train.py
- torchrun --nproc_per_node=2 evalute.py --model efficientnet