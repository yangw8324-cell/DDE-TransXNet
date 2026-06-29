# DDE-TransXNet

Official implementation of **“Context-Aware Dynamic Discriminative Enhancement for Action Recognition in Complex Scenes”**.

DDE-TransXNet is a frame-based 2D action-recognition model built on TransXNet. It introduces:

* **MCA**: Multi-scale Contextual Attention
* **MUDD**: Multi-way Dynamic Dense Connection
* **DA**: Differential Attention

> Each forward pass processes one RGB frame (`T=1`). Frames from the same video are processed independently, and their logits are averaged for video-level prediction.

Repository Structure
DDE-TransXNet/
├── models/
│   ├── transxnet.py
│   ├── transxnet\_mca.py
│   ├── transxnet\_mca\_mudd.py
│   └── dde\_transxnet.py
├── tools/
│   ├── build\_ucf101\_bg\_complex.py
│   └── model\_complexity.py
├── README.md
└── requirements.txt

## Installation

The experiments were conducted with Python 3.8, PyTorch 2.0, and CUDA 11.8.
pip install torch==2.0.0 torchvision
pip install timm mmcv numpy pandas matplotlib tqdm thop fvcore

Use `num\_classes=51` for HMDB51 and `num\_classes=29` for UCF101-BG-Complex.

## UCF101-BG-Complex

The subset contains 29 UCF101 categories selected from four background-intensive scene types:

* sports-field background interference;
* human–human and multi-person interference;
* human–object interaction with background interference;
* outdoor environment and scene-texture interference.

Run the subset-construction script after setting the dataset paths:
python tools/build\_ucf101\_bg\_complex.py


The official UCF101 train-test assignments should be retained.

## Complexity Analysis


python tools/model\_complexity.py \\
  --single transxnet\_ggg \\
  --num\_classes 101 \\
  --input\_size 1 3 224 224 \\
  --device cuda


The manuscript reports per-frame FLOPs and latency at `224 × 224` resolution with batch size 1.

Temporal sampling: 2 fps
Clip length: 1
Input resolution: 224 × 224
Optimizer: AdamW
Learning rate: 1e-4
Weight decay: 1e-4
Batch size: 16
Maximum epochs: 200
Main seed: 42
Repeated-run seeds: 42, 123, 456


