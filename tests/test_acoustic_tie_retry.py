from types import SimpleNamespace

import numpy as np
import pytest
import torch

from muscriptor.acoustic_tie_retry import AcousticTieRetry, DecodedChunk, PitchedNote
from muscriptor.events import ChunkBoundary, ProgressEvent
from muscriptor.tokenizer.mt3 import MT3Tokenizer
from muscriptor.transcription_model import TranscriptionModel
from tests.test_prelude_forcing import _encode, _EOS, _on, _tok


def _unexpected(*args):
    pytest.fail("Unexpected additional decode")


def _notes(times, pitch):
    return [PitchedNote(t, t + 0.08, pitch, "acoustic_piano") for t in times]


def test_regular_acoustically_supported_notes_are_kept():
    rate = 16000
    sine = 0.2 * np.sin(2 * np.pi * 440 * np.arange(10 * rate) / rate)
    repair = AcousticTieRetry(sine, rate, 5)
    initial = DecodedChunk([1], _notes([5 + 0.2 * i for i in range(20)], 69), True)
    selected = repair.select(
        5, 10, (("acoustic_piano", 69),), initial, _unexpected, _unexpected
    )
    assert selected is initial


def test_silencing_a_loop_without_restoring_onsets_is_rejected():
    rate = 16000
    repair = AcousticTieRetry(np.zeros(10 * rate), rate, 5)
    initial = DecodedChunk([1], _notes([5 + 0.2 * i for i in range(20)], 69), True)
    empty = DecodedChunk([2], [], True)
    selected = repair.select(
        5,
        10,
        (("acoustic_piano", 69),),
        initial,
        lambda origins: [empty for _ in origins],
        lambda ties: empty,
    )
    assert selected is initial
    assert not repair.follow_up


def test_supported_retry_is_selected():
    rate = 16000
    repair = AcousticTieRetry(np.zeros(15 * rate), rate, 5)
    initial = DecodedChunk([1], _notes([5 + 0.2 * i for i in range(20)], 69), True)
    confirmed = _notes([5.1, 5.3, 7.9], 65)
    retry = DecodedChunk([2], confirmed, True)
    selected = repair.select(
        5,
        10,
        (("acoustic_piano", 69),),
        initial,
        lambda origins: [
            DecodedChunk([], confirmed[:2], True),
            DecodedChunk([], confirmed[2:], True),
        ],
        lambda ties: retry,
    )
    assert selected is retry
    assert repair.follow_up


@pytest.mark.parametrize("accept_retry", [False, True])
def test_only_selected_tokens_supply_next_prompt(monkeypatch, accept_retry):
    tokenizer = MT3Tokenizer(
        instrument_vocabulary="MT3_FULL_PLUS", max_shift_steps=1001
    )
    prompts = []
    scripts = [
        _encode([_on(0.1, 0, 60)]),
        [_tok("shift", 20), _tok("velocity", 1), _tok("pitch", 64)],
        _encode([_on(0.2, 0, 67)]),
        [],
    ]

    def generate(prompt, **kwargs):
        index = len(prompts)
        prompts.append(None if prompt is None else prompt[0].tolist())
        for token in [*(prompts[-1] or []), *scripts[index], _EOS]:
            yield torch.tensor([token])

    class TestDecision:
        def __init__(self, *args):
            pass

        def select(self, start, end, held, initial, decode_witnesses, decode_retry):
            if start != 5:
                return initial
            retry = decode_retry(None)
            return retry if accept_retry else initial

    monkeypatch.setattr("muscriptor.transcription_model.AcousticTieRetry", TestDecision)
    model = SimpleNamespace(
        _model=SimpleNamespace(generate=generate),
        _tokenizer=tokenizer,
        _device=torch.device("cpu"),
        _instrument_for_program=lambda _: "acoustic_piano",
    )
    tokens = list(
        TranscriptionModel._generate_acoustic_token_stream(
            model,
            torch.zeros(1, 240000),
            [object()] * 3,
            [0.0, 5.0, 10.0],
            None,
            64,
            False,
            1.0,
            1.0,
            True,
            1,
            None,
        )
    )

    assert prompts[1] == tokenizer.tie_section_token_ids([(0, 60)])
    assert prompts[2] is None
    expected = [(0, 67)] if accept_retry else [(0, 60), (0, 64)]
    assert prompts[3] == tokenizer.tie_section_token_ids(expected)
    assert tokens.count(ChunkBoundary(5.0, 10.0)) == 1
    assert [item.completed for item in tokens if isinstance(item, ProgressEvent)] == [
        1,
        2,
        3,
    ]
