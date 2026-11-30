<div align="center">

<p align="center">
  <img src="docs/static/images/title.svg" width="390" alt="PlayCompass">
</p>

<h3 align="center">Recursive Self-Improvement for Game Generation with Visually Grounded Evolving Rubrics</h3>

<p align="center"><a href="https://fuxiangzhai.github.io/">Fuxiang Zhai</a><sup>1</sup>, &nbsp;<a href="https://ephemeral182.github.io/">Sixiang Chen</a><sup>1</sup>, &nbsp;Tengjun Huang<sup>1</sup>, &nbsp;<a href="https://sites.google.com/site/indexlzhu/home?authuser=0">Lei Zhu</a><sup>1,2,*</sup></p>

<p align="center"><sup>1</sup>The Hong Kong University of Science and Technology (Guangzhou)<br><sup>2</sup>The Hong Kong University of Science and Technology</p>

<p align="center"><sup>*</sup>Corresponding author</p>

<p align="center"><a href="https://fuxiangzhai.github.io/PlayCompass/"><img src="https://img.shields.io/badge/Project-Page-2A6F97.svg" alt="Project Page"></a> <a href="https://arxiv.org/abs/2611.36378"><img src="https://img.shields.io/badge/arXiv-2611.36378-b31b1b.svg" alt="arXiv"></a> <a href="https://fuxiangzhai.github.io/PlayCompass/static/PlayCompass.pdf"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b.svg" alt="Paper PDF"></a> <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-green.svg" alt="License: Apache-2.0"></a></p>

<p align="center"><a href="#overview">Overview</a> · <a href="#results">Results</a> · <a href="#installation">Installation</a> · <a href="#reproduce-the-paper-results">Reproduce</a> · <a href="#citation">Citation</a></p>

</div>

## Overview

<p align="center">
  <img src="docs/static/images/pipeline.webp" width="95%" alt="PlayCompass pipeline: play and inspect, evolve rubric, revise, present">
</p>

**PlayCompass** is a training-free framework for recursive Godot game development. Each round, it pairs a fixed **anchor rubric** for core requirements with an **evolving rubric** of visually grounded improvement targets:

- **Play and inspect.** Replays player inputs in a sandbox and captures gameplay frames to inspect the current build.
- **Evolve the target rubric.** Proposes and verifies improvement targets from gameplay frames, ranking open items with a frozen theme library distilled outside the evaluation set.
- **Develop and present.** Implements selected targets, retains verified revisions, and records showcase demos to supply fresh visual evidence for the next round.
- **Training-free & self-contained.** Runs a single model across all roles without fine-tuning, checkpoints, or external image/3D generators.

Visit the [project page](https://fuxiangzhai.github.io/PlayCompass/) for visual comparisons and more examples.

## Results

Task-mean official scores on the 55 main tasks of GameCraft-Bench (all methods start from the Native game and use `gpt-5.6-sol`):

| Method | Overall | Core mech. (0.15) | Content depth (0.35) | Func. visuals (0.15) | Art & pres. (0.35) | Δ vs. Native | Tokens / task | Hours / run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Native (Codex) | 52.6 | 69.5 | 47.7 | 50.9 | 50.8 | – | 0.12M | – |
| Native+Demos | 56.5 | 76.5 | 52.4 | 56.3 | 52.1 | +4.0 | 0.28M | 0.7 |
| Fixed-Verify | 61.2 | 78.5 | 58.1 | 59.8 | 57.3 | +8.6 | 2.62M | 2.5 |
| **PlayCompass** | **66.6** | **81.2** | **59.8** | **63.9** | **68.1** | **+14.0** | **1.77M** | **1.7** |

<br>

<p align="center">
  <img src="docs/static/images/radar_readme.webp" width="75%" alt="Category profiles on the 55 main tasks and round-by-round progression">
</p>

## Installation

**Requirements:** Linux (x86-64/ARM64) with `bubblewrap` user namespaces, Python 3.10 & 3.12, and ~7 GB disk space for assets.

~~~sh
git clone https://github.com/fuxiangzhai/PlayCompass.git && cd PlayCompass
bash scripts/setup.sh
cp .env.example .env   # set PLAYCOMPASS_BASE_URL and PLAYCOMPASS_API_KEY
bin/playcompass --config configs/playcompass.yaml doctor --require-api
~~~

<details>
<summary>System packages (Debian/Ubuntu) &amp; optional flags</summary>

~~~sh
# Required system packages
sudo apt-get install python3 python3-venv python3.10 python3.10-venv python3.12 python3.12-venv \
  bubblewrap xvfb ripgrep curl xauth git ffmpeg xdotool \
  ca-certificates fontconfig fonts-dejavu-core \
  libgl1-mesa-dri libgl1 libegl1 libxrender1 libxi6 libxrandr2 libxcursor1 libxinerama1

bash scripts/setup.sh --minimal      # Python package + Godot only
bash scripts/setup.sh --skip-assets  # Skip the ~7 GB asset libraries
bin/playcompass --mode mock develop  # Offline smoke test (no API key)
~~~

</details>

## Reproduce the Paper Results

All four methods start from the same Native game; every method except Native shares one frozen round-zero package written by `Native+Demos`.

| Method | Configuration | Description |
|---|---|---|
| Native | imported | Initial Codex submission from the official Harbor harness, scored with its own demos |
| Native+Demos | [`configs/gamecraft/native-demos.yaml`](configs/gamecraft/native-demos.yaml) | Same game with presenter showcase demos; writes the shared round-zero package |
| Fixed-Verify | [`configs/gamecraft/fixed-verify.yaml`](configs/gamecraft/fixed-verify.yaml) | Three rounds with fixed anchor rubric and verified acceptance (2 runs/task) |
| PlayCompass | [`configs/gamecraft/playcompass.yaml`](configs/gamecraft/playcompass.yaml) | Three rounds of evolving rubrics with theme ranking (2 runs/task) |

Run the full 55-task pipeline (judge defaults to `gpt-5.6` and falls back to `PLAYCOMPASS_*` from `.env`):

~~~sh
# 1. Import the 55 main tasks
.venv/bin/python scripts/gamecraft/batch.py prepare

# 2. Generate Native games via Harbor + Codex (NATIVE_MODEL=gpt-5.6-sol, NATIVE_EFFORT=high)
bash scripts/gamecraft/run_native.sh batch results/gamecraft/native-jobs 6

# 3. Run round zero (Native+Demos), then development rounds (Fixed-Verify & PlayCompass)
.venv/bin/python scripts/gamecraft/batch.py run --methods native-demos --jobs 8
.venv/bin/python scripts/gamecraft/batch.py run --methods fixed-verify playcompass --jobs 8

# 4. Official scoring and analysis
.venv/bin/python scripts/gamecraft/score.py base
.venv/bin/python scripts/gamecraft/score.py classify
.venv/bin/python scripts/gamecraft/score.py methods
.venv/bin/python scripts/gamecraft/analyze.py --out results/gamecraft/analysis/main
~~~

<details>
<summary>Quick trial on a single task (~4 hours, 1 run)</summary>

~~~sh
T=puzzle-sokoban-dungeon
.venv/bin/python scripts/gamecraft/batch.py prepare
bash scripts/gamecraft/run_native.sh batch results/gamecraft/native-jobs 1 $T
.venv/bin/python scripts/gamecraft/batch.py run \
  --methods native-demos fixed-verify playcompass --tasks $T --seeds 0 --jobs 3
.venv/bin/python scripts/gamecraft/score.py base --tasks $T
.venv/bin/python scripts/gamecraft/score.py classify --tasks $T
.venv/bin/python scripts/gamecraft/score.py methods --tasks $T
.venv/bin/python scripts/gamecraft/analyze.py --out results/gamecraft/analysis/main
~~~

</details>

## Citation

If you use PlayCompass in your research, please cite:

```bibtex
@article{zhai2026playcompass,
  title   = {PlayCompass: Recursive Self-Improvement for Game Generation with Visually Grounded Evolving Rubrics},
  author  = {Zhai, Fuxiang and Chen, Sixiang and Huang, Tengjun and Zhu, Lei},
  journal = {arXiv preprint arXiv:2611.36378},
  year    = {2026}
}
```

## Acknowledgements

We build on [GameCraft-Bench](https://github.com/FreedomIntelligence/gamecraft-bench) and the [Godot Engine](https://godotengine.org/). The promotion and stopping rules are adapted from [Recursive Game Creator](https://github.com/IMBALDY/RecursiveGameCreator) and [RSIGame](https://github.com/WenyiWU0111/RSIGame), and we also thank [SWE-Game](https://arxiv.org/abs/2609.33678) for its open-source contributions to agentic game development.

## License

PlayCompass is released under the [Apache License 2.0](LICENSE). Third-party source and license notices are listed in [third_party/README.md](third_party/README.md). This repository does not redistribute any upstream game assets.
