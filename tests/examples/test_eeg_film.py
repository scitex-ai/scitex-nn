"""Exercise the film's EDF reader without downloading recordings."""

import ast
import importlib.util
import re
from pathlib import Path

import numpy as np


def test_read_edf_preserves_channel_and_record_order():
    # Arrange
    example = Path(__file__).resolve().parents[2] / "examples" / "17_eeg_film"
    spec = importlib.util.spec_from_file_location(
        "eeg_film_recordings", example / "recordings.py"
    )
    recordings = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(recordings)

    names = tuple(f"E{channel:02d}" for channel in range(64))
    fields = (*[f"{name}." for name in names], "EDF Annotations")
    signal_count = len(fields)
    header_bytes = 256 * (signal_count + 1)
    header = bytearray(b" " * header_bytes)
    header[184:192] = f"{header_bytes:<8}".encode("ascii")
    header[236:256] = f"{61:<8}{1:<8}{signal_count:<4}".encode("ascii")
    header[256 : 256 + signal_count * 16] = "".join(
        f"{label:<16}" for label in fields
    ).encode("ascii")
    sample_offset = 256 + signal_count * 216
    header[sample_offset : sample_offset + signal_count * 8] = (
        b"160     " * 64 + b"1       "
    )

    # Each sample encodes its channel, second and position within the second.
    records = np.full((61, 64 * 160 + 1), -1, dtype="<i2")
    records[:, :-1] = (
        100 * np.arange(64).repeat(160)
        + np.tile(np.arange(160), 64)
        + 200 * np.arange(61)[:, None]
    )
    payload = bytes(header) + records.tobytes()

    # Act
    samples, labels = recordings.read_edf(payload)

    # Assert
    assert (
        labels,
        samples.shape,
        tuple(
            int(samples[channel, sample])
            for channel, sample in [(0, 159), (0, 160), (63, 9599)]
        ),
    ) == (names, (64, 9600), (159, 200, 18259))


def test_results_version_fields_match_readme():
    # Arrange
    root = Path(__file__).resolve().parents[2]
    readme = (root / "README.md").read_text()
    script = ast.parse((root / "examples/17_eeg_film/run.py").read_text())

    # Act
    declared = re.search(
        r"The version fields in `eeg-film/results\.json` are ([^.]+)\.", readme
    )
    documented = set(re.findall(r"`([a-z_]+)`", declared[1]))
    report = next(
        node.value
        for node in ast.walk(script)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "report"
            for target in node.targets
        )
    )
    recorded = {
        key.value
        for key, value in zip(report.keys, report.values)
        if isinstance(value, ast.Attribute) and value.attr == "__version__"
    }

    # Assert
    assert recorded == documented
