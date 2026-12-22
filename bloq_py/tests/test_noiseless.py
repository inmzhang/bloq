"""Noiseless physical execution and bounded logical-state inspection."""

import json

import pytest

import bloq


def test_noiseless_report_preserves_json_records_and_arrays():
    program = bloq.compile(bloq.GalleryItem.T_GATE.load(), distance=3, prepare_t_with_mpps=True)
    report = bloq.run_noiseless(program, shots=2, seed=17, include_signature=True)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert set(report) == {
        "execution", "ideal_boundary_capture", "input_state", "shots", "discarded",
        "peak_rank", "all_detectors_constant", "detectors", "output_ports", "samples",
    }
    assert report["input_state"] == "plus"
    assert report["output_ports"] == [[0, 0, 2]]
    assert report["detectors"]
    for detector in report["detectors"]:
        assert set(detector) == {"constant", "value", "per_shot"}
        assert detector["constant"] is True
        if detector["per_shot"]:
            assert isinstance(detector["value"], bool)
            assert all(bit is detector["value"] for bit in detector["per_shot"])
        else:
            assert detector["value"] is None
    assert len(report["samples"]) == 2
    for shot, sample in enumerate(report["samples"]):
        assert set(sample) == {
            "shot", "logical_bloch", "logical_signature", "captured_output_ports", "named_selectors",
        }
        assert sample["shot"] == shot
        assert sample["captured_output_ports"] == []
        assert sample["named_selectors"]
        assert all(
            isinstance(name, str) and isinstance(bit, bool)
            for name, bit in sample["named_selectors"]
        )


def test_ideal_t_source_returns_corrected_joint_signature():
    program = bloq.compile(bloq.GalleryItem.T_GATE.load(), distance=3, prepare_t_with_mpps=True)
    report = bloq.run_noiseless(program, shots=3, seed=17, input_state="plus", include_signature=True)
    assert report["execution"] == "noiseless"
    assert report["ideal_boundary_capture"]
    assert report["discarded"] == 0
    assert report["all_detectors_constant"]
    assert report["peak_rank"] > 1
    assert len(report["samples"]) == 3
    for sample in report["samples"]:
        assert sample["logical_signature"] == pytest.approx([2**-0.5, 2**-0.5, 0], abs=1e-8)
        assert sample["logical_bloch"][0] == pytest.approx(sample["logical_signature"], abs=1e-8)


def test_noiseless_input_state_and_optional_signature():
    program = bloq.compile(bloq.GalleryItem.T_GATE.load(), distance=3, prepare_t_with_mpps=True)
    report = bloq.run_noiseless(program, input_state="zero")
    assert report["samples"][0]["logical_bloch"][0] == pytest.approx((0, 0, 1), abs=1e-8)
    assert report["samples"][0]["logical_signature"] is None
    with pytest.raises(bloq.InvalidArgumentError, match="positive"):
        bloq.run_noiseless(program, shots=0)
    with pytest.raises(bloq.InvalidArgumentError, match="input_state"):
        bloq.run_noiseless(program, input_state="one")


def test_joint_signature_also_supplies_each_output_bloch_vector():
    program = bloq.compile(bloq.GalleryItem.CNOT.load(), distance=3)
    joint = bloq.run_noiseless(program, seed=17, include_signature=True)["samples"][0]
    local = bloq.run_noiseless(program, seed=17)["samples"][0]
    assert len(joint["logical_signature"]) == 15
    assert len(local["logical_bloch"]) == 2
    for actual, expected in zip(joint["logical_bloch"], local["logical_bloch"], strict=True):
        assert actual == pytest.approx(expected)


def test_joint_signature_limit_rejects_before_physical_execution():
    graph = bloq.BlockGraph()
    for wire in range(7):
        for z, kind, role in ((0, "Port", "input"), (1, "ZXX", "auto"), (2, "Port", "output")):
            graph.add_block(bloq.Block((3 * wire, 0, z), kind, role=role))
        for z in (0, 1):
            graph.add_pipe(bloq.Pipe((3 * wire, 0, z), "+Z"))
    program = bloq.compile(graph, distance=3)
    with pytest.raises(bloq.InvalidArgumentError, match="six logical outputs"):
        bloq.run_noiseless(program, include_signature=True)
