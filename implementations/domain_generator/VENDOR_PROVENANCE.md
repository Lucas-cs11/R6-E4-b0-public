# Vendor provenance — A-domain generator dependencies (gap 1 migration)

Migration date: 2026-12-02. This is the M0 hard-block prerequisite for the A-domain
generator: the two dependency files of `implementations/domain_v2/bind_full_index.py`
lived outside the E4 tree (gap 1 of `reports/v2_domain_binding_preparation.md`).
Byte-identical copies are now carried in-tree under
`implementations/domain_generator/vendor/`. The originals are untouched (read-only
in the E3 checkout); no existing file in E4 was modified.

## Files

| Vendor path | Source path (relative to E4 root) | Role | Bytes | SHA-256 |
| --- | --- | --- | --- | --- |
| `vendor/benchmarks/rmt_fms_generator.py` | `../R6_E3/baseline_readonly/e2/implementations/generator_compat/src/benchmarks/rmt_fms_generator.py` | RMT-FMS benchmark generator; provides `generate_rmt_fms` | 31918 | `4ab74687b1593bd002f07b9b9af99259f822773db6ff060b732d2856fc3892fb` |
| `vendor/model/tpn.py` | `../R6_E3/baseline_readonly/e2/implementations/generator_compat/src/model/tpn.py` | TPN compatibility data layer imported by the generator via `from ..model.tpn import ...` | 1344 | `ecdc47f6939fd5176f3bd4367caa17d9fa6dfb1dbce32456ed90072fe6ef4086` |

Absolute source root at migration time:
`/Users/lucas/Downloads/results1005/theory_validation/R6_E3/baseline_readonly/e2/implementations/generator_compat/src/`.

## Relationship to the E3 workspace

* Both SHA-256 values match the pins recorded in `reports/v2_domain_binding_preparation.md`
  (available-source section and gap 1) and in `implementations/domain_v2/bind_full_index.py`
  (`PINNED`, lines 25-30). They were reverified against the E3 checkout before copying
  and against the vendor copies after copying.
* `vendor/model/tpn.py` self-identifies in its header as a reconstructed compatibility
  data layer, **not** the lost original package; vendoring preserves those exact bytes
  and claims no historical-original recovery.
* The vendor copies are read-only (`0444`), mirroring the E3 originals. The E3
  originals remain the historical record; the copies remove only the E4 runtime
  dependence on the sibling `../R6_E3` path.

## Consumption

`implementations/domain_generator/adapter.py` loads the generator exclusively from
these vendor bytes, fail-closed on any SHA-256 mismatch or missing file
(`VendorIntegrityError`), with no fallback to tree-external paths. Smoke coverage:
`hosted_smoke/test_domain_generator_vendor_v2.py`. Loading module bytes is not model
generation; calling `generate_rmt_fms` remains an M0-signed hosted action and is not
performed by the adapter, the tests, or this migration.

Manual verification from the E4 root:

```sh
shasum -a 256 implementations/domain_generator/vendor/benchmarks/rmt_fms_generator.py \
              implementations/domain_generator/vendor/model/tpn.py
```
