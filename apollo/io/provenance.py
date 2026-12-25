"""Where a result came from (Constitution, V): gathered in one place, and
refused by every writer unless complete."""

import datetime
import hashlib
import json
import os
import platform
import subprocess

import numpy as np

FIELDS = ('commit', 'configuration_hash', 'device', 'driver', 'precision', 'versions', 'date')
VERSIONS = ('python', 'jax', 'jaxlib', 'numpy')

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class ProvenanceError(ValueError):
    """Provenance or a configuration that cannot be recorded."""


class IncompleteProvenance(ProvenanceError):
    """`missing` names every field that is absent or empty."""

    def __init__(self, missing):
        self.missing = tuple(missing)
        super().__init__('the provenance block is incomplete, missing or empty: '
                         + ', '.join(self.missing))


def canonical(configuration):
    """The one JSON text of a configuration; refused if reading it back would
    not give the configuration again (NaN, tuples, keys that are not strings)."""
    if not isinstance(configuration, dict) or not configuration:
        raise ProvenanceError('the configuration must be a non-empty dict')
    try:
        text = json.dumps(configuration, sort_keys=True, separators=(',', ':'), allow_nan=False)
    except (TypeError, ValueError) as e:
        raise ProvenanceError(f'the configuration is not JSON: {e}') from None
    if json.loads(text) != configuration:
        raise ProvenanceError('the configuration does not survive JSON: use lists, not '
                              'tuples, and strings as keys')
    return text


def configuration_hash(configuration):
    return hashlib.sha256(canonical(configuration).encode()).hexdigest()


def sha256(path):
    with open(path, 'rb') as fh:
        return hashlib.file_digest(fh, 'sha256').hexdigest()


def _commit():
    """HEAD of the repository this package is in, marked if the tree differs."""
    def git(*args):
        return subprocess.run(('git', '-C', _REPO) + args, check=True, capture_output=True,
                              text=True).stdout.strip()
    try:
        top = git('rev-parse', '--show-toplevel')
        if os.path.realpath(top) != os.path.realpath(_REPO):
            raise ProvenanceError(f'no commit to record: {_REPO} is not the top of a git '
                                  f'repository, {top} is')
        return git('rev-parse', 'HEAD') + ('-dirty' if git('status', '--porcelain') else '')
    except (OSError, subprocess.CalledProcessError) as e:
        why = getattr(e, 'stderr', None) or e
        raise ProvenanceError(f'no commit to record, git failed in {_REPO}: {why}') from None


def _cpu_model():
    try:
        with open('/proc/cpuinfo') as fh:
            for line in fh:
                if line.startswith('model name'):
                    return line.split(':', 1)[1].strip()
    except OSError:
        pass                     # not Linux
    return platform.processor() or platform.machine()


def _device(d):
    """(device, driver) of a JAX device; a driver that cannot be read is left
    empty, which the writers refuse."""
    if d.platform == 'cpu':
        return f'cpu {_cpu_model()}', 'none: the CPU is used without a device driver'
    driver = ''
    try:
        out = subprocess.run(('nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'),
                             check=True, capture_output=True, text=True).stdout.split()
        driver = ' '.join(sorted(set(out)))
    except (OSError, subprocess.CalledProcessError):
        pass
    return f'{d.platform} {d.device_kind}', driver


def _only_device(state):
    import jax
    devices = list(state.devices()) if isinstance(state, jax.Array) else []
    if len(devices) != 1:
        raise ProvenanceError('the device is read from the state: give the jax array the run '
                              'produced, on one device')
    return devices[0]


def device_of(state):
    """The name, as recorded in every output, of the device `state` is on."""
    return _device(_only_device(state))[0]


def gather(configuration, state):
    """The provenance of `state`, a JAX array as the run produced it."""
    import jax
    import jaxlib
    device, driver = _device(_only_device(state))
    return {
        'commit': _commit(),
        'configuration_hash': configuration_hash(configuration),
        'device': device,
        'driver': driver,
        'precision': str(state.dtype),
        'versions': {'python': platform.python_version(), 'jax': jax.__version__,
                     'jaxlib': jaxlib.__version__, 'numpy': np.__version__},
        'date': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
    }


def require_complete(block):
    """Refuse a block in which any field is absent, empty or not text."""
    def empty(d, k):
        v = d.get(k) if isinstance(d, dict) else None
        return not (isinstance(v, str) and v.strip())
    missing = [k for k in FIELDS if k != 'versions' and empty(block, k)]
    versions = block.get('versions') if isinstance(block, dict) else None
    missing += [f'versions.{k}' for k in VERSIONS if empty(versions, k)]
    if missing:
        raise IncompleteProvenance(missing)


def stamp(configuration, block):
    """(configuration JSON, provenance JSON) for a writer to embed, or a refusal."""
    require_complete(block)
    text = canonical(configuration)
    if block['configuration_hash'] != configuration_hash(configuration):
        raise ProvenanceError('the provenance was gathered for another configuration: '
                              'its hash does not match')
    if block['precision'] != 'float64':
        raise ProvenanceError(f"precision is {block['precision']!r}, not float64")
    return text, json.dumps(block, sort_keys=True)
