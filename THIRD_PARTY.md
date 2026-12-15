# Third-party source map

QIXI-HBI tracks the following upstream projects as **pinned Git submodules**.
The gitlink in the parent commit records the exact upstream commit; `.gitmodules`
records the canonical source URL. The upstream source is materialized locally when
you clone with `--recurse-submodules` or run `bash scripts/bootstrap_oss.sh`.

| QIXI area | Upstream source | Pinned revision | Upstream licence | Purpose / notes |
|---|---|---|---|---|
| Part 1 | [`thousandbrainsproject/tbp.monty`](https://github.com/thousandbrainsproject/tbp.monty) | `b1cfa9886724` | MIT | Sensorimotor perception and reference-frame learning. Core source; large repository. |
| Part 2 | [`facebookresearch/vjepa2`](https://github.com/facebookresearch/vjepa2) | `204698b45b37` | MIT (repository also carries APACHE-LICENSE) | Official V-JEPA 2, V-JEPA 2-AC and V-JEPA 2.1 codebase. Source only; pretrained weights and datasets are not bundled. |
| Part 3 | [`microsoft/T-MAC`](https://github.com/microsoft/T-MAC) | `b7dd3dc51e69` | MIT | Low-bit lookup-table inference on CPU/NPU. Has nested TVM, llama.cpp and ExecuTorch submodules; recursive initialization is required. |
| Part 3 | [`microsoft/BitNet`](https://github.com/microsoft/BitNet) | `0b341e582afb` | MIT | Official BitNet inference and tooling. Has a nested llama.cpp submodule; recursive initialization is required. |
| Part 3 | [`fangwei123456/spikingjelly`](https://github.com/fangwei123456/spikingjelly) | `b034ae0d3efd` | Apache-2.0 | Spiking neural network framework. Preserve LICENSES and NOTICE files shipped by upstream. |
| Parts 4 and 8 | [`infer-actively/pymdp`](https://github.com/infer-actively/pymdp) | `744bb2a7cc2f` | MIT | Active inference and POMDP belief-state/policy code. One upstream copy covers both references in the architecture. |
| Part 5 | [`lucidrains/titans-pytorch`](https://github.com/lucidrains/titans-pytorch) | `c88e0ffce030` | MIT | Unofficial PyTorch Titans research implementation. Community implementation, not Google's official release. |
| Part 5 | [`pafos-ai/titans-trainer`](https://github.com/pafos-ai/titans-trainer) | `63d86f8b4140` | MIT | Community training framework for Titans. Independent community implementation; not affiliated with Google Research. |
| Part 6 | [`facebookresearch/faiss`](https://github.com/facebookresearch/faiss) | `c6ec6b1ce6a6` | MIT | Vector similarity search and indexing. Large native-code project; a platform-compatible build/wheel is still required. |
| Part 6 | [`networkx/networkx`](https://github.com/networkx/networkx) | `11b12b537175` | BSD-3-Clause | Causal and knowledge graph structures. Large source checkout; may be simpler to install as a Python package for runtime use. |
| Part 6 | [`1e0ng/simhash`](https://github.com/1e0ng/simhash) | `78f3b8d5b810` | MIT | SimHash implementation reference. Small, older community repository; review before production adoption. |
| Part 7 | [`sympy/sympy`](https://github.com/sympy/sympy) | `3de2294ddce7` | BSD-3-Clause | Symbolic algebra and exact reasoning. Large source checkout; optional for the lightweight runtime. |
| Part 7 | [`SakanaAI/continuous-thought-machines`](https://github.com/SakanaAI/continuous-thought-machines) | `4a6c9c3a7fb5` | Apache-2.0 | Continuous internal time and neural synchronisation research. Research code; not a drop-in replacement for the current symbolic thought core. |
| Part 8 | [`google-deepmind/open_spiel`](https://github.com/google-deepmind/open_spiel) | `4956843d7375` | Apache-2.0 | Game/search algorithms including MCTS research code. Reference implementation; its build and game dependencies are platform-specific. |
| Part 10 | [`schapirolab/meta-CLS`](https://github.com/schapirolab/meta-CLS) | `50f4eab5eb84` | Apache-2.0 | Related complementary-learning-systems meta-learning implementation. Implements a 2025 meta-CLS paper, not the separate Singh & Schapiro 2026 review/replay paper. |
| Part 10 (supporting) | [`montrealrobotics/La-MAML`](https://github.com/montrealrobotics/La-MAML) | `cff3524b0f23` | Apache-2.0 | Base continual-learning code referenced by meta-CLS. Included as the upstream foundation identified by meta-CLS documentation. |
| Part 9 | [`aron166/emotionist-ai`](https://github.com/aron166/emotionist-ai) | `2640c8b39dcc` | MIT | OCC appraisal-based computational emotion reference. Optional model/backend-oriented reference; not a low-power standalone emotion engine. |
| Part 9 | [`gabrielmaialva33/viva_emotion`](https://github.com/gabrielmaialva33/viva_emotion) | `e09b23f114fd` | MIT | PAD state and Ornstein-Uhlenbeck dynamics reference. Written in Gleam, not Python; retained as a language-independent research reference. |

## How to fetch

```bash
git submodule sync --recursive
git submodule update --init --recursive --depth 1
git submodule status --recursive
```

The root repository tracks references, not duplicated copies of upstream source.
This keeps attribution and upstream history intact. A normal clone without
`--recurse-submodules` will show the submodule directories as uninitialized.

## Licence and provenance rules

- Read the `LICENSE`, `NOTICE`, `LICENSES/` and any model/dataset-specific terms
  inside each upstream checkout before redistributing or shipping derived binaries.
- V-JEPA 2 also carries an `APACHE-LICENSE` file; retain both licence/notice files.
- SpikingJelly contains additional third-party notices/licence material under
  `LICENSES/`; retain that directory.
- T-MAC and BitNet declare nested submodules. Recursive fetching downloads their
  referenced upstream dependencies too; those nested projects have their own terms.
- TITANS repos are community implementations, not Google Research official code.
  `pafos-ai/titans-trainer` explicitly describes itself as an independent project.
- `meta-CLS` implements the 2025 meta-learning paper *A Gradient of Complementary
  Learning Systems Emerges Through Meta-Learning*. It is related work, not an
  implementation of the distinct 2026 Singh & Schapiro paper.
- The Singh & Schapiro 2026 paper, *Evidence for complementary learning systems
  within the hippocampus*, is recorded here as research context:
  https://doi.org/10.1098/rstb.2025.0243. No exact official companion repository
  for that paper was identified during this import.
- `viva_emotion` is a Gleam PAD/Ornstein-Uhlenbeck implementation, not a Python
  dependency of the current agent.
- `emotionist-ai` is an OCC appraisal reference and may require an LLM/backend;
  it is not loaded into the low-power runtime.
- SQLite is used through Python's standard-library `sqlite3`; the separate upstream
  SQLite source repository is intentionally omitted because it is not needed to use
  this API.
- The zero-BPE byte bridge, OCC theory itself, OU equations, and some causal
  hypergraph patterns are concepts/algorithms rather than unique repositories.
  QIXI-HBI's own implementation must be evaluated and tested separately.

## Download size

The 18 upstream repositories' GitHub size metadata totals approximately 986 MiB
before nested submodules, Git metadata, large-file assets, datasets and model
checkpoints. On a phone or constrained network, do not fetch every submodule:
use the path-filtered form of `git submodule update`, for example:

```bash
git submodule update --init --depth 1 third_party/perception/tbp-monty
```

## Integration status

A submodule being present means its source is pinned and can be fetched; it does
**not** mean its APIs have been integrated into QIXI-HBI, its dependencies installed,
its model weights downloaded, or its performance validated. Each integration needs
a separate compatibility review and test run.
