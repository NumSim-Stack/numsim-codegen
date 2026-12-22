"""Evaluate inspected expressions and compare with compiled CLI fixtures."""

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile


TOOL, PROBE = sys.argv[1:]
FIXTURES = Path(__file__).resolve().parent
STEP = 1e-5


def inspect(law, *options):
    return subprocess.check_output([TOOL, "--stateful", law, "--inspect", *options])


def evaluate(report, values):
    result = []
    for node in report["nodes"]:
        indices = node.get("args", [])
        assert all(0 <= index < len(result) for index in indices), node
        args = [result[index] for index in indices]
        op = node["op"]
        if op == "symbol":
            value = values[node["name"]]
        elif op == "constant":
            value = node["value"]
        elif op == "add":
            value = sum(args)
        elif op == "mul":
            value = math.prod(args)
        elif op == "neg":
            (arg,) = args
            value = -arg
        elif op == "pow":
            base, exponent = args
            value = base**exponent
        else:
            raise AssertionError(f"Unsupported expression node {node}")
        result.append(value)
    return result


def close(actual, expected):
    assert math.isclose(actual, expected, abs_tol=1e-8, rel_tol=1e-8), (
        actual,
        expected,
    )


def difference(fn, value):
    return (fn(value + STEP) - fn(value - STEP)) / (2 * STEP)


def check_jacobians(report, values):
    at_trial = evaluate(report, values)
    for system in report["systems"]:
        residuals, jacobian = system["residuals"], system["jacobian"]
        assert len(residuals) == len(jacobian) == len(system["unknowns"])
        for residual, row in zip(residuals, jacobian):
            assert len(row) == len(system["unknowns"])
            for variable, entry in zip(system["unknowns"], row):
                slope = difference(
                    lambda trial: evaluate(report, {**values, variable: trial})[residual],
                    values[variable],
                )
                close(at_trial[entry], slope)


def check_kernel(case, report, expected_systems, expected_updates):
    assert [system["unknowns"] for system in report["systems"]] == expected_systems
    assert {update["state"] for update in report["updates"]} == expected_updates
    assert all(update["newton"] is False for update in report["updates"])
    (tangent,) = report["tangents"]
    assert tangent["status"] == "available", tangent

    states = ("q", "r", "s") if case == "mixed" else ("q",)
    samples = [(0.75, 0.5, (0.125, 0.25, 0.5)), (-0.3, 1.3, (0.2, -0.5, 0.175))]
    for strain, dt, history in samples:
        committed = history[: len(states)]

        def run(input_strain):
            args = map(str, (input_strain, dt, *committed))
            return list(map(float, subprocess.check_output([PROBE, case, *args]).split()))

        _, compiled_tangent, *trial = run(strain)
        values = {"strain": strain, "dt": dt, "E": 10.0, "tau": 2.0}
        values.update({f"{name}_old": value for name, value in zip(states, committed)})
        values.update(zip(states, trial))
        at_solution = evaluate(report, values)
        for system in report["systems"]:
            for residual in system["residuals"]:
                close(at_solution[residual], 0.0)
        inspected_tangent = at_solution[tangent["expression"]]
        close(inspected_tangent, difference(lambda x: run(x)[0], strain))
        if case != "mixed":
            close(inspected_tangent, compiled_tangent)

        # An arbitrary trial must not affect a step that uses committed history.
        off_solution = {**values, **{name: values[name] + 0.2 for name in states}}
        off_trial = evaluate(report, off_solution)
        for update in report["updates"]:
            close(off_trial[update["expression"]], values[update["state"]])
        for system in report["systems"]:
            (unknown,) = system["unknowns"]
            (residual,) = system["residuals"]
            driver = strain if unknown == "q" else values["q_old"]
            current = off_solution[unknown]
            expected_residual = (
                current - values[f"{unknown}_old"] - dt * (driver - current) / values["tau"]
            )
            close(off_trial[residual], expected_residual)
        check_jacobians(report, off_solution)


def main():
    relaxation = FIXTURES / "relaxation.matlaw"
    coupled = FIXTURES / "mixed.matlaw"
    stress = ("--tangent", "stress:strain")
    response = ("--tangent", "response:strain")
    backward_json = inspect(relaxation, *stress)
    assert backward_json == inspect(relaxation, *stress)
    backward = json.loads(backward_json)
    assert backward["schema_version"] == 1 and backward["compiler_version"]
    assert backward["branch"] == "smooth-on-domain"
    assert backward["tensor_convention"] == "scalar"
    assert backward["held_fixed_history"] == ["q_old"]
    assert "nonsingular-local-jacobian" in backward["assumptions"]
    symbols = {(s["role"], s["name"]): s for s in backward["symbols"]}
    assert symbols["time-step", "dt"]["units"] == [0, 0, 1, 0, 0, 0, 0]
    assert symbols["committed", "q_old"]["units"] == symbols["state", "q"]["units"]
    (equation,) = backward["equations"]
    assert equation["id"] == "Relaxation.rate.q"
    assert (equation["line"], equation["column"], equation["end_column"]) == (7, 1, 27)
    assert backward["tangents"][0]["units"] == [1, -1, -2, 0, 0, 0, 0]
    forward = json.loads(inspect(relaxation, *stress, "--scheme", "forward-euler"))
    assert "nonsingular-local-jacobian" not in forward["assumptions"]
    assert forward["equations"][0]["id"] == equation["id"]
    assert backward["source_fingerprint"] == forward["source_fingerprint"]
    assert backward["plan_fingerprint"] != forward["plan_fingerprint"]
    check_kernel("be", backward, [["q"]], set())
    check_kernel("fe", forward, [], {"q"})

    mixed_json = inspect(coupled, *response, "--equation", "r=forward-euler")
    assert mixed_json == inspect(coupled, *response, "--equation", "q=forward-euler")
    mixed = json.loads(mixed_json)
    check_kernel("mixed", mixed, [["s"]], {"q", "r"})

    implicit = json.loads(inspect(coupled, *response))
    assert implicit["source_fingerprint"] == mixed["source_fingerprint"]
    assert implicit["plan_fingerprint"] != mixed["plan_fingerprint"]
    assert any(system["unknowns"] == ["q", "r"] for system in implicit["systems"])
    assert not implicit["updates"]
    (tangent,) = implicit["tangents"]
    assert tangent["status"] == "unavailable" and tangent["expression"] is None
    values = {"q": 0.2, "r": 0.4, "s": 0.6, "q_old": 0.1, "r_old": -0.2,
              "s_old": 0.5, "dt": 0.5, "tau": 2.0, "strain": 0.75}
    check_jacobians(implicit, values)

    with tempfile.TemporaryDirectory() as work:
        fixed = Path(work) / "history_only.matlaw"
        fixed.write_text(relaxation.read_text().replace("E*(strain - q)", "E*old(q)"))
        report = json.loads(inspect(fixed, *stress))
    assert report["source_fingerprint"] != backward["source_fingerprint"]
    (zero,) = report["tangents"]
    assert zero["status"] == "proven-zero"
    values = {"strain": 0.75, "E": 10.0, "tau": 2.0, "dt": 0.5,
              "q": 0.25, "q_old": 0.125}
    assert evaluate(report, values)[zero["expression"]] == 0.0


if __name__ == "__main__":
    main()
