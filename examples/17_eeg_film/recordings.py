"""Read the two resting runs from PhysioNet EEGMMIDB 1.0.0 (ODC-BY 1.0)."""

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np

DATASET = "https://physionet-open.s3.amazonaws.com/eegmmidb/1.0.0"
SAMPLE_RATE = 160
SECONDS = 60
PEOPLE = 109
CHANNELS = 64


def read_edf(payload):
    """Read digital samples from this dataset's one-second EDF records."""
    if len(payload) < 256:
        raise ValueError("Incomplete EDF header")

    header_bytes = int(payload[184:192])
    records = int(payload[236:244])
    duration = float(payload[244:252])
    signals = int(payload[252:256])
    if signals < CHANNELS or header_bytes != 256 * (signals + 1):
        raise ValueError("Unexpected EDF header size or channel count")

    def field(offset, width):
        start = 256 + signals * offset
        return [
            payload[i : i + width].decode("ascii").strip()
            for i in range(start, start + signals * width, width)
        ]

    samples = [int(value) for value in field(216, 8)]
    if (
        records < SECONDS
        or duration != 1
        or samples[:CHANNELS] != [SAMPLE_RATE] * CHANNELS
    ):
        raise ValueError("Expected at least 60 seconds of EEG at 160 Hz")
    if len(payload) != header_bytes + 2 * records * sum(samples):
        raise ValueError("EDF data length does not match its header")

    labels = tuple(re.sub(r"\.+$", "", label) for label in field(0, 16)[:CHANNELS])
    data = np.frombuffer(payload, dtype="<i2", offset=header_bytes)
    eeg = data.reshape(records, sum(samples))[:SECONDS, : CHANNELS * SAMPLE_RATE]
    eeg = eeg.reshape(SECONDS, CHANNELS, SAMPLE_RATE).transpose(1, 0, 2)
    return eeg.reshape(CHANNELS, SECONDS * SAMPLE_RATE), labels


def fetch_recording(person, run):
    subject = f"S{person:03d}"
    url = f"{DATASET}/{subject}/{subject}R{run:02d}.edf"
    for attempt in range(3):
        try:
            with urlopen(url, timeout=30) as response:
                return read_edf(response.read())
        except OSError as error:
            if attempt == 2:
                raise RuntimeError(f"Could not read {url}") from error


def fetch_pair(person):
    return fetch_recording(person, 1), fetch_recording(person, 2)


def load_recordings(cache):
    """Use the saved archive or download the open- and closed-eye recordings."""
    shape = (PEOPLE, 2, CHANNELS, SECONDS * SAMPLE_RATE)
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as saved:
            data, labels = saved["x"], tuple(saved["ch"].tolist())
        if data.shape != shape or data.dtype != np.int16 or len(labels) != CHANNELS:
            raise ValueError(f"Unexpected shape, dtype or channel names in {cache}")
        return data, labels

    data = np.empty(shape, dtype=np.int16)
    labels = None
    with ThreadPoolExecutor(max_workers=4) as downloads:
        for person, pair in enumerate(
            downloads.map(fetch_pair, range(1, PEOPLE + 1)), start=1
        ):
            for run, (signal, names) in enumerate(pair, start=1):
                if labels is None:
                    labels = names
                if names != labels:
                    raise ValueError(
                        f"Unexpected electrode order for S{person:03d} R{run}"
                    )
                data[person - 1, run - 1] = signal
            if person % 10 == 0 or person == PEOPLE:
                print(f"Downloaded {person}/{PEOPLE} participants", flush=True)

    cache.parent.mkdir(parents=True, exist_ok=True)
    # Publish the cache only after all 218 recordings have been read.
    with TemporaryDirectory(dir=cache.parent) as staging:
        staged_path = Path(staging) / "resting-eeg.npz"
        np.savez_compressed(staged_path, x=data, ch=labels)
        staged_path.replace(cache)
    return data, labels
