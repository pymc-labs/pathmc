#   Copyright 2025 - 2026 The PyMC Labs Developers
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
"""Shared stdlib-only candidate policy for the dead-code report and reporter."""


def is_candidate(path: str, name: str, kind: str, confidence: int) -> bool:
    """Return whether a Vulture finding belongs in the PathMC review list."""
    if not path.startswith("pathmc/"):
        return False
    underscored = name.startswith("_") and not name.startswith("__")
    return confidence == 100 or (
        underscored and kind in {"function", "method", "class"}
    )
