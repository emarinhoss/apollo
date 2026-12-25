"""A run folder of `python3 -m apollo run`, read without the prototype that wrote
it, and that command itself."""

import json
import os
import re
import subprocess
import sys

from apollo.config import schema
from apollo.io import frames
from apollo.verify.oracle import REPO


def apollo(*args, cores=None, check=True):
    """What `python3 -m apollo ...` answers, from a process of its own that may
    use only `cores`. A refusal is an error unless `check` is off."""
    alone = ['taskset', '-c', ','.join(map(str, cores))] if cores else []
    r = subprocess.run([*alone, sys.executable, '-m', 'apollo', *map(str, args)], cwd=REPO,
                       capture_output=True, text=True)
    if check and r.returncode:
        raise RuntimeError(f'apollo {" ".join(map(str, args))}: {(r.stdout + r.stderr)[-1500:]}')
    return json.loads(r.stdout)


def read_configuration(path):
    with open(path, encoding='utf-8') as fh:
        return schema.Configuration.model_validate(json.load(fh))


class Folder:
    def __init__(self, folder):
        self.folder = os.path.abspath(folder)
        self.configuration = read_configuration(os.path.join(folder, 'configuration.json'))
        with open(os.path.join(folder, 'run.json')) as fh:
            self.status = json.load(fh)
        self.indices = sorted(int(m[1]) for f in os.listdir(folder)
                              if (m := re.fullmatch(r'frame_(\d{4,})\.npz', f)))

    def frame(self, index=None):
        index = self.indices[-1] if index is None else index
        stored = frames.read(os.path.join(self.folder, f'frame_{index:04d}.npz'))
        if stored.provenance['configuration_hash'] != self.configuration.hash() or (
                stored.frame.index != index):
            raise ValueError(f'frame {index} of {self.folder} is of another run')
        return stored.frame
