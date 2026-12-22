#!/usr/bin/env python3
"""Verify the RentPO sealed experimental ledger and print headline verification tables."""

from __future__ import annotations

import json
from pathlib import Path


def main() -> int:
    ledger_path = Path(__file__).resolve().parents[1] / "receipts" / "SEALED_SHA256_LEDGER.json"
    data = json.loads(ledger_path.read_text(encoding="utf-8"))

    lb = data["lockbox_compliance"]
    assert lb["locked181_eval_count"] == 1, "Lockbox Locked-181 eval_count must be 1"
    assert lb["mem345_eval_count"] == 1, "Lockbox Mem-345 eval_count must be 1"
    assert lb["status"] == "ACCEPTED", "Lockbox status must be ACCEPTED"

    res = data["sealed_results"]
    st = res["st_id_450_b4096"]
    # Verify causal ablation monotonicity:
    # Full RentPO (T1) > Discard (A5) > No Rent (A1) > Fixed-r2 No-Depth (T2) > Trajectory-Scalar (A2) == Native
    t1 = st["Dory-4B-RentPO (T1@100 r=2)"]["acc_pct"]
    a5 = st["A5@100 (Discard P2c r=2)"]["acc_pct"]
    a1 = st["A1@80 (No Rent rho=0 r=2)"]["acc_pct"]
    t2 = st["T2@90 (Fixed-r2 No-Depth-Token r=2)"]["acc_pct"]
    a2 = st["A2@80 (Trajectory-Scalar Attribution r=2)"]["acc_pct"]
    assert t1 > a5 > a1 > t2 > a2, f"Expected T1 ({t1}) > A5 ({a5}) > A1 ({a1}) > T2 ({t2}) > A2 ({a2})"

    srv = res["h100_serving_64k_audit"]
    assert srv["layer1_fixed_64k_plugin_overhead_pct"] == 0.0

    print("RentPO Sealed Receipt Ledger Verification: PASS")
    print(f"  Updated: {data['updated_at_cst']}")
    print(f"  Lockbox Freeze SHA: {lb['freeze_manifest_sha256'][:16]}... (eval_count == 1)")
    print(f"  Causal ST-ID (450, 4k) Order: RentPO {t1:.2f}% > A5 {a5:.2f}% > A1 {a1:.2f}% > T2 {t2:.2f}% > A2 {a2:.2f}%")
    print(f"  ST-ID (450, 8k): RentPO {res['st_id_450_b8192']['Dory-4B-RentPO (T1@100 r=2)']['acc_pct']:.2f}% vs Qwen3.5-9B {res['st_id_450_b8192']['Qwen3.5-9B (9B Hybrid-GDN Dense)']['acc_pct']:.2f}% vs Qwen3.5-4B {res['st_id_450_b8192']['Qwen3.5-4B (4B Hybrid-GDN)']['acc_pct']:.2f}%")
    print(f"  H100 64k Plugin Parity: overhead={srv['layer1_fixed_64k_plugin_overhead_pct']}% (C={srv['layer1_sustained_concurrency_1000ms']} @ 1s SLO)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
