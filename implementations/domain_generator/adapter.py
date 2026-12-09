"""Vendor-redirect adapter for the A-domain generator dependencies (gap 1, M0 prerequisite).

``reports/v2_domain_binding_preparation.md`` gap 1: the A-domain generator depends on
two files that historically lived outside the E4 tree, reached through the sibling
path ``ROOT.parent / 'R6_E3'`` (see ``implementations/domain_v2/bind_full_index.py``
lines 18-22). This adapter redirects those references to byte-pinned copies carried
inside the E4 tree under ``implementations/domain_generator/vendor/``.

Fail-closed contract:

* vendor bytes are hashed before any module code is executed;
* a missing file, a SHA-256 mismatch, or a resolved path escaping the vendor
  directory raises :class:`VendorIntegrityError` and nothing is executed;
* there is no fallback to the historical tree-external E3 paths.

Loading a module is not model generation. Calling ``generate_rmt_fms`` remains an
M0-signed hosted action and is never performed by this adapter.
"""
from __future__ import annotations

import hashlib
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VENDOR = Path(__file__).resolve().parent / 'vendor'
GENERATOR = VENDOR / 'benchmarks' / 'rmt_fms_generator.py'
TPN = VENDOR / 'model' / 'tpn.py'
# SHA-256 pins, identical to bind_full_index.PINNED and the preparation report.
PINNED = {
    'benchmarks/rmt_fms_generator.py': '4ab74687b1593bd002f07b9b9af99259f822773db6ff060b732d2856fc3892fb',
    'model/tpn.py': 'ecdc47f6939fd5176f3bd4367caa17d9fa6dfb1dbce32456ed90072fe6ef4086',
}
PACKAGE = 'e4_domain_vendor'
# Synthetic module name -> vendor-relative source, in dependency order (tpn first).
MODULE_SOURCES = (
    (f'{PACKAGE}.model.tpn', 'model/tpn.py'),
    (f'{PACKAGE}.benchmarks.rmt_fms_generator', 'benchmarks/rmt_fms_generator.py'),
)


class VendorIntegrityError(ValueError):
    """A vendor file is missing, escapes the vendor tree, or fails its SHA-256 pin."""


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _confined(base: Path, rel: str) -> Path:
    candidate = (base / rel).resolve()
    if not candidate.is_relative_to(base):
        raise VendorIntegrityError(f'vendor path escapes vendor directory: {rel}')
    return candidate


def verified_bytes(vendor_dir=None):
    """Return ``{vendor-relative name: bytes}`` after verifying every SHA-256 pin.

    The returned bytes are exactly the bytes that were hashed (no
    check-then-reread gap). Any integrity failure raises
    :class:`VendorIntegrityError` before any content is returned.
    """
    base = Path(vendor_dir).resolve() if vendor_dir is not None else VENDOR
    content = {}
    for rel, expected in PINNED.items():
        candidate = _confined(base, rel)
        if not candidate.is_file():
            raise VendorIntegrityError(f'vendor file missing: {candidate}')
        data = candidate.read_bytes()
        actual = sha(data)
        if actual != expected:
            raise VendorIntegrityError(
                f'vendor sha256 mismatch for {rel}: expected {expected}, got {actual}')
        content[rel] = data
    return content


def vendor_status(vendor_dir=None):
    """Read-only integrity report: ``{rel: {path, expected_sha256, actual_sha256, ok, error?}}``."""
    base = Path(vendor_dir).resolve() if vendor_dir is not None else VENDOR
    status = {}
    for rel, expected in PINNED.items():
        entry = {'path': None, 'expected_sha256': expected, 'actual_sha256': None, 'ok': False}
        try:
            candidate = _confined(base, rel)
            entry['path'] = str(candidate)
            if not candidate.is_file():
                entry['error'] = 'vendor file missing'
            else:
                actual = sha(candidate.read_bytes())
                entry['actual_sha256'] = actual
                entry['ok'] = actual == expected
                if not entry['ok']:
                    entry['error'] = 'vendor sha256 mismatch'
        except VendorIntegrityError as exc:
            entry['error'] = str(exc)
        status[rel] = entry
    return status


def load_generator(vendor_dir=None):
    """Load ``generate_rmt_fms`` from verified vendor bytes only.

    Mirrors the synthetic-package injection of
    ``implementations/domain_v2/bind_full_index.py`` (its ``e4_domain_source``
    package) so the generator's ``from ..model.tpn import ...`` resolves to the
    vendored data layer. Module code is executed only after every pin verifies.
    """
    content = verified_bytes(vendor_dir)
    base = Path(vendor_dir).resolve() if vendor_dir is not None else VENDOR
    for name in (PACKAGE, f'{PACKAGE}.model', f'{PACKAGE}.benchmarks'):
        module = types.ModuleType(name)
        module.__path__ = []
        sys.modules[name] = module
    for name, rel in MODULE_SOURCES:
        source_path = base / rel
        module = types.ModuleType(name)
        module.__file__ = str(source_path)
        module.__package__ = name.rpartition('.')[0]
        sys.modules[name] = module
        exec(compile(content[rel], str(source_path), 'exec'), module.__dict__)
    return sys.modules[f'{PACKAGE}.benchmarks.rmt_fms_generator'].generate_rmt_fms
