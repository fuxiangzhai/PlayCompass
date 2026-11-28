# Third-party notices

Two small upstream components are included in this project, and one benchmark is patched locally.

- **Recursive Game Creator**, copyright (c) 2026 Recursive Game Creator contributors, MIT.
  Source: https://github.com/IMBALDY/RecursiveGameCreator/blob/8284caeac655e8c6c08354a759b97b1599d426fd/src/game_agent_lite/loop.py
  The promotion function is extracted unchanged into `src/playcompass/vendor/rgc_selection.py`.
  License: [licenses/RecursiveGameCreator.txt](licenses/RecursiveGameCreator.txt).
- **RSIGame**, copyright 2026 The RSIGame authors, Apache-2.0.
  Source: https://github.com/WenyiWU0111/RSIGame/blob/1214b342fce22e97fe19bfc56be189d06f44634b/src/rsigame/monitor/value_stop.py
  The Stop dataclass and value_stop function are adapted in `src/playcompass/vendor/rsi_stop.py`.
  Changes remove CLI/environment dependencies and validate positive patience.
  License: [licenses/RSIGame.txt](licenses/RSIGame.txt). Upstream notice: [RSIGame.NOTICE](RSIGame.NOTICE).
- **GameCraft-Bench**, Apache-2.0. Not vendored: `scripts/setup_gamecraft.sh` checks out
  https://github.com/FreedomIntelligence/gamecraft-bench at commit a43347534374df9a0c1a6c001aa9380862783f6d.
  [patches/gamecraft-bench-local_env.patch](patches/gamecraft-bench-local_env.patch) modifies
  `gamecraft_bench/local_env.py` in the local runtime copy: `/tmp` paths map to the per-trial temporary directory, and
  read-only bind mounts are remounted with `nosuid,nodev` so they work inside a nested bubblewrap namespace.
  Its asset libraries are downloaded by its own fetchers and keep their per-pack licenses.

All other code is original to PlayCompass. No upstream game assets are redistributed in this repository.
