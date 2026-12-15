# QIXI-HBI

Brain-first cognitive architecture research prototype.

## Current code

The ten original integration modules are in the repository root:

1. `01_perception_frames.py` — sensorimotor/reference-frame perception
2. `02_world_predictor.py` — abstract transition predictor
3. `03_low_power_ops.py` — ternary arithmetic and LIF primitives
4. `04_working_buffer.py` — bounded working memory
5. `05_episodic_forgetting.py` — surprise-gated episodic memory
6. `06_permanent_graph.py` — SQLite facts and causal-rule store
7. `07_fluid_thought_core.py` — bounded deliberation and exact arithmetic
8. `08_active_planner.py` — grid navigation/planning
9. `09_drives_affect_safety.py` — drives, affect and hard action allowlist
10. `10_life_loop_and_lang.py` — wake/idle/sleep orchestration and grounded retrieval

This is a research prototype, not a claim of AGI, consciousness, biological equivalence,
or a proven ultra-low-power system. The upstream repositories below are research
sources; they are not all wired into the ten runtime modules yet.

## Download the upstream source repositories

The upstream projects are tracked as Git submodules pinned to exact commit SHAs.
This preserves each project's own history, licence and attribution rather than
copying source files into QIXI-HBI and losing provenance.

For a fresh clone (private-repository authentication may be required):

```bash
git clone --recurse-submodules https://github.com/lion36508/Qixi-HBI.git
cd Qixi-HBI
```

For an existing checkout:

```bash
bash scripts/bootstrap_oss.sh
```

To inspect the exact pinned revisions:

```bash
git submodule status --recursive
```

See [THIRD_PARTY.md](THIRD_PARTY.md) and [THIRD_PARTY.json](THIRD_PARTY.json)
for the source map, commit pins, licences and integration notes.

## Important setup notes

- The full source checkout is large (the upstream GitHub size metadata totals about
  986 MiB-equivalent before nested submodules, Git metadata, datasets or model weights).
  Download only the submodules you need on constrained devices.
- T-MAC and BitNet have their own nested submodules. The bootstrap script initializes
  recursively.
- Model checkpoints, training datasets and Git-LFS assets are not downloaded by this
  source-only setup.
- V-JEPA 2, FAISS, OpenSpiel, SpikingJelly and Titans have substantial native,
  accelerator or platform-specific requirements. A source checkout does not mean
  they can run on every Android/ARM CPU.
- Do not install every research dependency into one environment blindly. Follow each
  upstream project's own installation instructions and choose only the components
  needed for the target device.
- Python's `sqlite3` module already exposes SQLite in the standard library. The
  separate SQLite engine source tree is therefore not vendored here.
- The zero-BPE/byte bridge, OU equations and some appraisal/causal logic are research
  concepts to integrate in QIXI-HBI; there is no single upstream repository for each
  of those ideas.

## Quick smoke demo

The ten-module prototype uses the Python standard library:

```bash
python 10_life_loop_and_lang.py
```

Optional upstream projects have their own licences. QIXI-HBI has not relicensed
any of them. No project-level licence is asserted for the original QIXI-HBI code
in this README.
