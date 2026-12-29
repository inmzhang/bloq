"""Dynamic VM lowering and execution through the small Python surface."""

import json
import math

import pytest

import bloq


@pytest.fixture(scope="module")
def vm():
    # Ordinary VM behavior uses compact magic preparation; cultivation is tested separately.
    ir = bloq.compile(bloq.GalleryItem.THTH.load(), distance=3, prepare_t_with_mpps=True)
    return bloq.lower_vm(
        ir,
        source_release_time=23,
        factory_release_time=7,
    )


def test_lower_once_run_and_inspect(vm):
    sources = vm.sources
    assert json.dumps(sources) == json.dumps(vm.sources)
    assert {source["role"] for source in sources} >= {
        "logical_input",
        "prepared_y",
        "clifford",
    }
    assert all(source["role"] != "factory" for source in sources)
    assert all(
        source["release"] == 23
        for source in sources
        if source["role"] in {"logical_input", "clifford"}
    )
    lowered = json.loads(vm.to_json())
    assert json.loads(vm.to_json(indent=2)) == lowered
    assert sources == [
        {"task": i, "role": task["source"], "release": task["release"], "duration": task["duration"]}
        for i, task in enumerate(lowered["tasks"])
        if task["source"] is not None
    ]
    quantum = [
        task["instruction"]["Quantum"]
        for task in lowered["tasks"]
        if "Quantum" in task["instruction"]
    ]
    assert quantum
    assert any(
        moment["operations"]
        for task in quantum
        for alternative in task["alternatives"]
        for moment in alternative["stream"]["moments"]
    )
    assert any(
        task["source"] == "clifford" and task["release"] == 23
        for task in lowered["tasks"]
    )

    shot = vm.run(
        seed=17,
        input_state="plus",
        decoder_acceptance=1,
        accepted_accuracy=1,
        rejected_accuracy=1,
    )
    trace = shot.trace
    assert not shot.discarded
    assert "discarded=False" in repr(shot)
    assert trace["metadata"]["seed"] == 17
    assert trace["metadata"]["backend"] == "bloq_sim"
    assert trace["events"] and trace["timing"]
    assert shot.finished_at >= max(span["end"] for span in trace["timing"])
    assert shot.peak_rank > 1
    assert json.loads(shot.to_json()) == trace
    assert json.loads(shot.to_json(indent=2)) == trace
    assert shot.logical_bloch() == pytest.approx((math.sqrt(0.5), 0.5, 0.5))


@pytest.mark.parametrize(("prepare", "expected_z"), [("", 1), ("feedback X 1 -> +Z", -1)])
def test_shared_balanced_rotation_waits_for_neighbor_readout(prepare, expected_z):
    # The first patch's named Z result controls the surviving patch. They
    # share a corridor during growth, then only the survivor needs to wait.
    graph = bloq.BlockGraph.from_text(f"""BLOG 1.0
        0: Port [0,0,0]
        1: rotate X balanced Y [0,0,1]
        2: Z [0,0,2]
        3: Port [0,2,0]
        4: rotate Z balanced Y [0,2,1]
        5: Port [0,2,2]
        0 -> 1
        1 -> 2
        3 -> 4
        4 -> 5
        {prepare}
        m = measure 2
        feedback X 4 -> +Z if m
    """)
    vm = bloq.lower_vm(bloq.compile(graph, distance=3), noise=0, decoder_latency_rounds=4)
    shot = vm.run(input_state="zero", decoder_acceptance=1, accepted_accuracy=1)
    assert shot.logical_bloch() == pytest.approx((0, 0, expected_z))
    assert any(event.get("memory_kind") == "dynamic_wait" for event in shot.trace["events"])


def test_input_release_and_idle_rate_units():
    ir = bloq.compile(bloq.GalleryItem.THTH.load(), distance=3, prepare_t_with_mpps=True)
    timed = bloq.lower_vm(
        ir,
        noise=0.002,
        gate_duration=0.25,
        decoder_latency_rounds=3,
        source_release_time=23,
        input_release_time=11,
        factory_release_time=7,
    )
    logical_input = next(source for source in timed.sources if source["role"] == "logical_input")
    assert logical_input["release"] == 11
    assert timed.decoder_latency_rounds == 3

    derived = timed.run(seed=17)
    trace = derived.trace
    assert trace == json.loads(derived.to_json())
    assert trace["metadata"]["decoder_latency_rounds"] == 3
    assert trace["metadata"]["idle_error_rate"] == pytest.approx(0.008)
    ordinary_deadlines = [
        event
        for event in trace["events"]
        if event["kind"] == "decoder_deadline" and not event["factory"]
    ]
    assert ordinary_deadlines
    assert all(
        event["ready_at"] == pytest.approx(
            max(event["requested_at"], event["measurements_ready_at"] + 4.5)
        )
        for event in ordinary_deadlines
    )
    assert any(
        event["ready_at"] - event["measurements_ready_at"] == pytest.approx(4.5)
        for event in ordinary_deadlines
    )
    overridden = timed.run(seed=18, idle_error_rate=1.25)
    assert overridden.trace["metadata"]["idle_error_rate"] == 1.25


def test_native_cultivation_factory_release_gap_and_retry_discard():
    # This test specifically exercises native cultivation and its RUS protocol.
    ir = bloq.compile(bloq.GalleryItem.T_GATE.load(), distance=3, prepare_t_with_mpps=False)
    native = bloq.lower_vm(
        ir, gate_duration=0.25, decoder_latency_rounds=3, factory_release_time=7,
    )
    factories = [source for source in native.sources if source["role"] == "factory"]
    assert len(factories) == 1
    assert factories[0]["release"] == 7
    accepted = native.run(seed=17, decoder_acceptance=1, accepted_accuracy=1, rejected_accuracy=1)
    assert not accepted.discarded
    factory_gap = [
        event
        for event in accepted.trace["events"]
        if event["kind"] == "memory_round" and event["memory_kind"] == "factory_gap"
    ]
    assert {event["round"] for event in factory_gap} == {0, 1, 2}
    for task in {event["task"] for event in factory_gap}:
        rounds = [event["round"] for event in factory_gap if event["task"] == task]
        assert rounds == [0, 1, 2] * (len(rounds) // 3)
    discarded = native.run(
        seed=18, accepted_accuracy=0, rejected_accuracy=0, max_attempts=1,
    )
    assert discarded.discarded
    for result in (accepted, discarded):
        assert result.trace == json.loads(result.to_json())
    with pytest.raises(bloq.RuntimeError):
        discarded.logical_bloch()


def test_vm_arguments_are_checked(vm):
    ir = bloq.compile(bloq.GalleryItem.X_MEMORY.load(), distance=3, prepare_t_with_mpps=True)
    for noise in (-0.1, float("nan"), float("inf"), 1.5):
        with pytest.raises(bloq.InvalidArgumentError, match="noise must be finite and in"):
            bloq.lower_vm(ir, noise=noise)
    with pytest.raises(bloq.InvalidArgumentError):
        bloq.lower_vm(ir, gate_duration=1e-9)
    thth = bloq.compile(bloq.GalleryItem.THTH.load(), distance=3, prepare_t_with_mpps=True)
    with pytest.raises(bloq.LowerError):
        bloq.lower_vm(thth, max_quantum_variants=1)
    with pytest.raises(bloq.InvalidArgumentError):
        vm.run(input_state="one")
    with pytest.raises(bloq.InvalidArgumentError):
        vm.run(max_steps=0)
    with pytest.raises(bloq.RuntimeError):
        vm.run(max_steps=1)
    shot = vm.run()
    with pytest.raises(bloq.InvalidArgumentError):
        shot.to_json(indent=4)
    with pytest.raises(bloq.InvalidArgumentError):
        vm.to_json(indent=4)
    with pytest.raises(bloq.InvalidArgumentError):
        shot.logical_bloch(output=vm.output_count)
