# QIXI-HBI research references

These are research citations and upstream inspiration. They are not runtime
dependencies, and QIXI-HBI does not claim to reproduce their published results.

## Part 1 — Sensorimotor perception
- [Thousand Brains Project — Monty](https://github.com/thousandbrainsproject/tbp.monty)
- [Thousand Brains Project](https://thousandbrains.org/)

## Part 2 — Predictive world models
- [V-JEPA 2 official code](https://github.com/facebookresearch/vjepa2)
- [V-JEPA 2 paper, arXiv:2506.09985](https://arxiv.org/abs/2506.09985)

## Part 3 — Efficient computation and spiking networks
- [Microsoft T-MAC](https://github.com/microsoft/T-MAC)
- [Microsoft BitNet](https://github.com/microsoft/BitNet)
- [SpikingJelly](https://github.com/fangwei123456/spikingjelly)
- [Spiking neural networks survey](https://arxiv.org/abs/1904.09934)

## Parts 4 and 8 — Belief states and active inference
- [pymdp](https://github.com/infer-actively/pymdp)
- [Active Inference Institute](https://www.activeinference.org/)
- [OpenSpiel](https://github.com/google-deepmind/open_spiel)

## Part 5 — Fast and long-term memory
- [Titans: Learning to Memorize at Test Time, arXiv:2501.00663](https://arxiv.org/abs/2501.00663)
- [lucidrains/titans-pytorch](https://github.com/lucidrains/titans-pytorch)
- [pafos-ai/titans-trainer](https://github.com/pafos-ai/titans-trainer) — independent community project, not Google's official code.

## Part 6 — External knowledge and retrieval
- [SQLite](https://www.sqlite.org/)
- [FAISS](https://github.com/facebookresearch/faiss)
- [NetworkX](https://github.com/networkx/networkx)
- [SimHash reference](https://github.com/1e0ng/simhash)

## Part 7 — Continuous thought and symbolic reasoning
- [Sakana AI — Continuous Thought Machines](https://github.com/SakanaAI/continuous-thought-machines)
- [CTM technical report, arXiv:2505.05522](https://arxiv.org/abs/2505.05522)
- [SymPy](https://github.com/sympy/sympy)

## Part 9 — Computational affect and safety
- [OCC model of emotion — Ortony, Clore and Collins](https://doi.org/10.1017/CBO9780511571299)
- [Ornstein–Uhlenbeck process](https://en.wikipedia.org/wiki/Ornstein%E2%80%93Uhlenbeck_process)

## Part 10 — Complementary learning systems
- [Complementary learning systems within the hippocampus, Philosophical Transactions B (2026)](https://doi.org/10.1098/rstb.2025.0243)
- [meta-CLS implementation](https://github.com/schapirolab/meta-CLS) — related 2025 meta-learning work, not an implementation of the separate 2026 review.
- [La-MAML](https://github.com/montrealrobotics/La-MAML)

## Implementation boundary

The current portable core uses small original Python mechanisms inspired by
these concepts. It does not import or reproduce Monty, V-JEPA, Titans,
SpikingJelly, pymdp, FAISS, NetworkX, SymPy or Continuous Thought Machines.
The exploratory emotionist-ai and viva_emotion repositories are omitted from
this research reference list. No third-party source code or model weights are
bundled by this repository.


## 3D cortical lattice and semantic indexing
- [PyTorch Conv3d](https://pytorch.org/docs/stable/generated/torch.nn.Conv3d.html) — optional tensor backend.
- [NumPy](https://numpy.org/doc/stable/) — default vectorized CPU backend.
- [NetworkX](https://networkx.org/documentation/stable/) — optional in-memory semantic graph mirror.
- [Plotly 3D scatter](https://plotly.com/python/3d-scatter-plots/) — interactive cube and semantic-memory inspector.


## QIXI-2B training and model assembly
- [PyTorch meta device](https://docs.pytorch.org/docs/main/meta.html) — metadata-only model construction and shape auditing.
- [PyTorch on Cloud TPU / TorchTPU](https://docs.pytorch.org/xla/master/learn/pytorch-on-xla-devices.html) — current PyTorch-native TPU backend and distributed APIs.
- [TorchTitan on TPU](https://github.com/google-pytorch/torchtitan) — reference training recipes and FSDP2-oriented TPU examples.
- [Cloud TPU v5e specifications](https://docs.cloud.google.com/tpu/docs/v5e) — per-chip HBM and host configuration.
- [Kaggle TPU v5e-8 announcement](https://www.kaggle.com/discussions/product-announcements/607202) — availability announcement for Kaggle notebooks.

- [PyTorch TorchTPU additional platform guide](https://docs.pytorch.org/get-started/additional-platforms/) — current package installation and native TPU backend.
- [Hugging Face Transformers TPU guide](https://github.com/huggingface/transformers/blob/main/docs/source/en/google_tpu.md) — documented set_tpu_launch_env wrapper before calling torchrun.
- [TorchTPU public API index](https://github.com/google-pytorch/torch_tpu/blob/main/docs/public_apis.md) — public set_tpu_launch_env API.
