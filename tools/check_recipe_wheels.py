"""Check that the core and optional Whisper wheels own the expected reference inputs."""
import argparse
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


def check_wheels(directory):
    core, = directory.glob("inferenced-*.whl")
    whisper, = directory.glob("inferenced_recipe_whisper-*.whl")
    with ZipFile(core) as archive:
        paths = {PurePosixPath(name) for name in archive.namelist()}
        unexpected = [str(p) for p in paths if p.suffix == ".wav" or p.name == "whisper-cases.json"]
        if unexpected:
            raise ValueError(f"Core wheel contains Whisper fixtures {unexpected}")

    with ZipFile(whisper) as archive:
        prefix = "inferenced_recipe_whisper/fixtures/"
        expected = {prefix + name for name in
                    ("speech-0.wav", "speech-1.wav", "speech-es.wav", "speech-fr.wav", "silence.wav")}
        wavs = {name for name in archive.namelist() if name.endswith(".wav")}
        cases = json.loads(archive.read(prefix + "whisper-cases.json"))
        referenced = {prefix + case["audio"] for case in cases}
        if wavs != expected or referenced != expected or prefix + "README.md" not in archive.namelist():
            raise ValueError("Whisper wheel must contain the five expected WAVs, their cases and provenance")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    check_wheels(parser.parse_args().directory)
