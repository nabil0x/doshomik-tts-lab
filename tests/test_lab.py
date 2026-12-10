import json
from pathlib import Path

import numpy as np
import pytest

from tts_lab import audio
from tts_lab.compare import build_page, expected
from tts_lab.engines import ENGINES
from tts_lab.engines.base import Engine
from tts_lab.pack import PackError, load_pack
from tts_lab.plan import Pause, plan_dialogue, plan_lines
from tts_lab.score import missing_answers, wer

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "sample-pack.json"


def test_loads_the_sample_pack():
    pack = load_pack(SAMPLE)
    assert [it.id for it in pack.items] == ["sample-dialogue", "sample-lines"]
    assert pack.item("sample-dialogue").speakers() == ["gb-f", "au-m"]
    assert pack.pauses["turn"] == 0.45


def test_rejects_unknown_personas(tmp_path):
    data = json.loads(SAMPLE.read_text())
    data["items"][0]["lines"][1]["persona"] = "nobody"
    (tmp_path / "pack.json").write_text(json.dumps(data))
    with pytest.raises(PackError):
        load_pack(tmp_path)


def test_line_plan_uses_production_pauses():
    pack = load_pack(SAMPLE)
    plan = plan_lines(pack.item("sample-dialogue"), pack.pauses)
    pauses = [s.seconds for s in plan.segments if isinstance(s, Pause)]
    assert pauses == [1.2, 0.45, 0.45]  # after narrator, then two speaker changes
    assert len(plan.units) == 4 and all(len(u.turns) == 1 for u in plan.units)


def test_dialogue_plan_groups_turns_and_keeps_the_narrator_alone():
    pack = load_pack(SAMPLE)
    plan = plan_dialogue(pack.item("sample-dialogue"), pack.pauses, max_chars=1000)
    assert [u.personas for u in plan.units] == [["narrator"], ["gb-f", "au-m"]]
    small = plan_dialogue(pack.item("sample-dialogue"), pack.pauses, max_chars=60)
    assert len(small.units) == 4


def test_wer_and_answer_check():
    assert wer("we open at 8 30", "We open at 8.30.") == 0.0
    assert wer("a b c d", "a b x d") == 0.25
    assert missing_answers("That's L-O-W-E, 15 pounds", "that's L O W E, fifteen pounds") == ["15"]
    assert missing_answers("Call 07731 520 864", "Call 07731 520864.") == []


class FakeEngine(Engine):
    name = "fake"

    def render(self, units, seeds):
        return {u.id: np.full(int(audio.SR * 0.5), 0.1, dtype=np.float32) for u in units if "flat" not in u.text}


def test_render_assembles_writes_and_reports_missing(tmp_path, monkeypatch):
    from tts_lab import render as render_mod

    monkeypatch.setitem(ENGINES, "fake", FakeEngine)
    pack = load_pack(SAMPLE)
    vdir = tmp_path / "voices"
    vdir.mkdir()
    for persona in pack.personas:
        audio.write_wav(np.zeros(100, dtype=np.float32), vdir / f"{persona}.wav")
        (vdir / f"{persona}.txt").write_text("ref")
    edir = render_mod.render(pack, "fake", tmp_path, fmt="wav")
    manifest = json.loads((edir / "manifest.json").read_text())
    assert set(manifest) == {"sample-dialogue", "sample-lines/l2"}  # l1 ("flat") failed
    joined = audio.read(edir / manifest["sample-dialogue"])
    assert abs(audio.duration(joined) - (4 * 0.5 + 1.2 + 0.45 + 0.45)) < 0.05
    summary = json.loads((edir / "summary.json").read_text())
    assert summary["missing"] == {"sample-lines/l1": ["sample-lines/l1"]}


def test_compare_page_is_blind_by_default(tmp_path, monkeypatch):
    from tts_lab import render as render_mod

    monkeypatch.setitem(ENGINES, "fake", FakeEngine)
    pack = load_pack(SAMPLE)
    vdir = tmp_path / "voices"
    vdir.mkdir()
    for persona in pack.personas:
        audio.write_wav(np.zeros(100, dtype=np.float32), vdir / f"{persona}.wav")
        (vdir / f"{persona}.txt").write_text("ref")
    render_mod.render(pack, "fake", tmp_path, fmt="wav")
    page = build_page(pack, tmp_path).read_text()
    assert 'src="fake/sample-dialogue.wav"' in page
    assert ".who{display:none" in page
    assert set(expected(pack)) == {"sample-dialogue", "sample-lines/l1", "sample-lines/l2"}


def test_loads_a_pack_zip(tmp_path):
    import zipfile

    z = tmp_path / "pack.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.write(SAMPLE, "bakeoff.json")
    assert load_pack(z).item("sample-lines").kind == "lines"


def _lab_module():
    import importlib.machinery
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "lab"
    loader = importlib.machinery.SourceFileLoader("lab_cli", str(path))
    spec = importlib.util.spec_from_loader("lab_cli", loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def test_lab_writes_the_settings_cell():
    lab = _lab_module()
    nb = lab.build_notebook({"MODE": "generate", "GENERATE_ENGINE": "dia2", "ITEMS": "a,b", "REF": "abc"})
    src = nb["cells"][1]["source"]
    assert '"GENERATE_ENGINE": "dia2"' in src and '"REF": "abc"' in src
    assert src.count("SETTINGS = {") == 1 and "globals().update(SETTINGS)" in src
    compile(src, "settings", "exec")
