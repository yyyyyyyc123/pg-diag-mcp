"""The m1-freeze contract (DESIGN.md 4.1): the texts the model sees from the harness never change.

The pinned values were computed at the final m1-freeze commit (feee5c1). A failure here means a
frozen text changed: that is not allowed for this benchmark version (disclose a defect instead).
"""

from __future__ import annotations

import hashlib
import json

from pg_diag_mcp.bench.agent_runner import (
    LAST_TURN_NOTICE,
    NUDGE_TEXT,
    SYSTEM_PROMPT,
    submit_tool_schema,
    system_prompt_sha256,
)

SYSTEM_PROMPT_SHA256 = "6037d59edd9ceaa191d2dc88cb2a0b11cfa4d54fb22ace29e01ff2a4762a05b7"
SUBMIT_SCHEMA_SHA256 = "c48016ec04b773ae5fa4d0d15ee88514d912a4038aead5fb26b424e1cad55f83"
LAST_TURN_NOTICE_SHA256 = "750d0cd9a090ffec69f40cb9320a2d98a650c3af2b80f94566031aa047268d88"
NUDGE_SHA256 = "87d11cedca3e82fd902eac1253dc560cf0b521e3a629a38218bf80d5adeef756"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_system_prompt_is_frozen() -> None:
    assert system_prompt_sha256() == SYSTEM_PROMPT_SHA256
    assert _sha(SYSTEM_PROMPT) == SYSTEM_PROMPT_SHA256


def test_submit_schema_is_frozen() -> None:
    assert _sha(json.dumps(submit_tool_schema(), sort_keys=True)) == SUBMIT_SCHEMA_SHA256


def test_harness_messages_are_frozen() -> None:
    assert _sha(LAST_TURN_NOTICE) == LAST_TURN_NOTICE_SHA256
    assert _sha(NUDGE_TEXT) == NUDGE_SHA256
