"""Read-only packaged data and independently writable generated assets."""
import os
from pathlib import Path


def resource_root():
    override = os.environ.get('PANDA_PLANNER_RESOURCES')
    if not override:
        raise RuntimeError('Code-only delivery: set PANDA_PLANNER_RESOURCES to the existing resources directory before importing panda_planner.')
    return Path(override).expanduser().resolve()


def cache_root():
    override = os.environ.get('PANDA_PLANNER_CACHE')
    return Path(override).expanduser().resolve() if override else Path.home()/'.cache/panda_planner_v2'


def weights_root():
    override = os.environ.get('PANDA_PLANNER_WEIGHTS')
    if override:
        return Path(override).expanduser().resolve()
    source = Path(__file__).resolve().parents[2] / 'weights'
    return source if (source/'default/checkpoint.pt').exists() else Path(__file__).parent/'weights'


def resolve_weights(value='default'):
    path = weights_root()/'default/checkpoint.pt' if str(value) == 'default' else Path(value).expanduser().resolve()
    if path.is_dir():
        path = path/'checkpoint.pt'
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def case_path(case):
    # No arbitrary path traversal through a case name.
    if case not in available_cases():
        raise ValueError(f'Unknown case {case!r}; choose from {available_cases()}')
    return resource_root()/'cases'/case


def available_cases():
    return sorted(p.name for p in (resource_root()/'cases').iterdir() if p.is_dir())
