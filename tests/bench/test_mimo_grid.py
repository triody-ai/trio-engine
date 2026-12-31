"""The action loop advances only on a single valid move and click for this frame."""

import asyncio
import json
import runpy
from pathlib import Path

import pytest

exercise = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/mimo_grid.py"))["exercise"]


class Socket:
    def __init__(self, answers):
        self.answers = iter(answers)
        self.inputs = []
        self.events = []

    async def send(self, data):
        message = json.loads(data)
        self.inputs.append(message)
        i = message["input_id"]
        if message["type"] == "finish":
            self.events.append(dict(type="done", input_id=i))
            return
        for text in next(self.answers):
            self.events.append(dict(type="delta", input_id=i, text=text))
        self.events.append(dict(type="paused", input_id=i))

    async def recv(self):
        return json.dumps(self.events.pop(0))


def test_audio_is_referenced_across_a_real_reply(capsys):
    socket = Socket([["move156,208", "\nc", "lick"], ["move468,791\nclick"]])
    cue = {"type": "input_audio", "input_audio": {"format": "wav", "data": ""}}
    assert asyncio.run(exercise(socket, 2, cue))
    first, second, final = socket.inputs
    assert first["messages"][1]["content"][0] == cue
    assert second["messages"][1]["content"] == [{"type": "media_ref", "index": i} for i in range(2)]
    assert second["messages"][2] == {"role": "assistant", "content": "move156,208\nclick"}
    assert final == {"type": "finish", "input_id": 1}
    for line in capsys.readouterr().out.splitlines():
        row = json.loads(line)
        assert row["hit"]
        assert 0 <= row["first_ms"] <= row["move_ms"] <= row["action_ms"] <= row["complete_ms"]


@pytest.mark.parametrize("reply", ["move156,208", "move156,208\nclick\nclick", "move1,1\nclick", ""])
def test_invalid_actions_never_advance(reply):
    socket = Socket([[reply]])
    assert not asyncio.run(exercise(socket, 2))
    assert len(socket.inputs) == 1
