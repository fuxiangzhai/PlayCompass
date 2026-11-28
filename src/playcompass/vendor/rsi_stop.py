# Copyright 2026 The RSIGame authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Adapted from RSIGame 1214b342fce22e97fe19bfc56be189d06f44634b.
# Removed CLI/environment defaults; added explicit positive-patience validation.
from dataclasses import dataclass

@dataclass
class Stop:
    """Where the saturation stop would have ended one game."""
    game: str
    checkpoint: int       # index into the checkpoint list
    round: int            # the round that checkpoint corresponds to
    champion: int         # the round whose build would be delivered
    saturated: bool       # False = never settled; the full budget was used


def value_stop(trace: list[dict], k: int | None = None, game: str = '') -> Stop:
    k = 3 if k is None else k
    if k < 1:
        raise ValueError("Saturation patience must be positive")
    champs = [(int(r['round']), r.get('champion')) for r in trace]
    for i in range(k, len(champs)):
        window = [c for _, c in champs[i - k:i + 1]]
        if window[0] is not None and all(c == window[0] for c in window):
            return Stop(game, i, champs[i][0], int(window[0]), True)
    last = champs[-1] if champs else (0, 0)
    return Stop(game, len(champs) - 1, last[0], int(last[1] or 0), False)
