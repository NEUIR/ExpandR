#!/usr/bin/env python3
"""BEIR-14 zero-shot aggregation & Quora failure-boundary audit for ExpandR.

Reference numbers come directly from the official EMNLP 2025 Main (Oral) paper:
  "ExpandR: Teaching Dense Retrievers Beyond Queries with LLM Guidance"
  ACL Anthology: https://aclanthology.org/2025.emnlp-main.963/
  DOI: 10.18653/v1/2025.emnlp-main.963 | arXiv:2502.17057v3

Usage:
  # Built-in paper-reference sanity check + synthetic BEIR-14 aggregator self-test:
  python tests/audit_beir14_quora.py

  # Audit a real BEIR evaluation output directory produced by scripts/eval_beir_15.sh:
  python tests/audit_beir14_quora.py --results_dir outputs/beir_eval_q2d \
      --raw_results_dir outputs/beir_eval_raw
"""

import argparse
import json
import re
import tempfile
from pathlib import Path
from typing import Dict, Optional, Tuple

BEIR14_DATASETS: Tuple[str, ...] = (
    "trec-covid",
    "nfcorpus",
    "nq",
    "hotpotqa",
    "fiqa",
    "arguana",
    "webis-touche2020",
    "cqadupstack",
    "quora",
    "dbpedia-entity",
    "scidocs",
    "fever",
    "climate-fever",
    "scifact",
)

DATASET_DIR_ALIASES: Dict[str, Tuple[str, ...]] = {
    "dbpedia-entity": ("dbpedia-entity", "dbpedia", "dbpeida"),
}

# Verified EMNLP 2025 reference numbers (0-100 scale)
EMNLP2025_REFERENCE = {
    "table2_joint_anchordr_ndcg10": {
        "beir14_raw": 38.39,
        "beir14_sft": 42.72,
        "beir14_expandr": 49.28,
        "quora_raw": 83.49,
        "quora_sft": 85.06,
        "quora_expandr": 79.34,
        "expected_beir14_delta_vs_raw": 10.89,
        "expected_quora_delta_vs_raw": -4.15,
        "expected_quora_delta_vs_sft": -5.72,
    },
    "table6_joint_anchordr_recall100": {
        "quora_raw": 95.71,
        "quora_expandr": 96.15,
        "expected_quora_delta_vs_raw": 0.44,
    },
    "table8_transfer_frozen_anchordr_ndcg10": {
        "beir14_raw": 38.4,
        "beir14_vanilla_qe": 43.3,
        "beir14_expandr": 44.1,
        "quora_raw": 83.5,
        "quora_vanilla_qe": 63.2,
        "quora_expandr": 66.4,
        "expected_beir14_delta_vs_raw": 5.7,
        "expected_quora_delta_vs_raw": -17.1,
        "expected_quora_delta_vs_vanilla_qe": 3.2,
    },
    "table8_transfer_frozen_bge_large_ndcg10": {
        "beir14_raw": 52.8,
        "beir14_vanilla_qe": 55.1,
        "beir14_expandr": 56.1,
        "quora_raw": 89.0,
        "quora_vanilla_qe": 87.9,
        "quora_expandr": 88.0,
        "expected_beir14_delta_vs_raw": 3.3,
        "expected_quora_delta_vs_raw": -1.0,
        "expected_quora_delta_vs_vanilla_qe": 0.1,
    },
}

_LOG_METRIC_RE = re.compile(r":\s*(NDCG@\d+|Recall@\d+|MAP@\d+|P@\d+|MRR@\d+)\s*:\s*([0-9]+(?:\.[0-9]+)?)")


def load_dataset_metrics(dataset_dir: Path) -> Optional[Dict[str, float]]:
    """Load metrics for a single BEIR dataset from metrics.json (preferred) or run.log."""
    metrics_json = dataset_dir / "metrics.json"
    if metrics_json.is_file():
        payload = json.loads(metrics_json.read_text(encoding="utf-8"))
        metrics = payload.get("metrics", payload)
        return {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}

    run_log = dataset_dir / "run.log"
    if run_log.is_file():
        parsed: Dict[str, float] = {}
        for line in run_log.read_text(encoding="utf-8", errors="replace").splitlines():
            match = _LOG_METRIC_RE.search(line)
            if match:
                parsed[match.group(1)] = float(match.group(2))
        return parsed or None

    return None


def resolve_dataset_dir(results_dir: Path, dataset: str) -> Optional[Path]:
    candidates = DATASET_DIR_ALIASES.get(dataset, (dataset,))
    for name in candidates:
        candidate = results_dir / name
        if candidate.is_dir():
            return candidate
    return None


def aggregate_beir14(results_dir: Path) -> Dict[str, object]:
    """Aggregate zero-shot BEIR-14 metrics (and optional in-domain msmarco)."""
    per_dataset: Dict[str, Dict[str, float]] = {}
    missing = []

    for dataset in BEIR14_DATASETS:
        ds_dir = resolve_dataset_dir(results_dir, dataset)
        metrics = load_dataset_metrics(ds_dir) if ds_dir is not None else None
        if metrics is None:
            missing.append(dataset)
        else:
            per_dataset[dataset] = metrics

    ndcg10_vals = [m["NDCG@10"] for m in per_dataset.values() if "NDCG@10" in m]
    recall100_vals = [m["Recall@100"] for m in per_dataset.values() if "Recall@100" in m]

    msmarco_dir = resolve_dataset_dir(results_dir, "msmarco")
    msmarco_metrics = load_dataset_metrics(msmarco_dir) if msmarco_dir is not None else None

    return {
        "results_dir": str(results_dir),
        "found_count": len(per_dataset),
        "expected_count": len(BEIR14_DATASETS),
        "missing_datasets": missing,
        "beir14_avg_ndcg10": (
            round(sum(ndcg10_vals) / len(ndcg10_vals), 4) if len(ndcg10_vals) == len(BEIR14_DATASETS) else None
        ),
        "beir14_avg_recall100": (
            round(sum(recall100_vals) / len(recall100_vals), 4)
            if len(recall100_vals) == len(BEIR14_DATASETS)
            else None
        ),
        "partial_avg_ndcg10": (
            round(sum(ndcg10_vals) / len(ndcg10_vals), 4) if ndcg10_vals else None
        ),
        "quora_ndcg10": per_dataset.get("quora", {}).get("NDCG@10"),
        "quora_recall100": per_dataset.get("quora", {}).get("Recall@100"),
        "msmarco": msmarco_metrics,
        "per_dataset": per_dataset,
    }


def verify_paper_reference_audit() -> Dict[str, object]:
    """Verify EMNLP 2025 Table 2 / Table 6 / Table 8 Quora boundary math & BEIR-14 aggregator."""
    t2 = EMNLP2025_REFERENCE["table2_joint_anchordr_ndcg10"]
    t6 = EMNLP2025_REFERENCE["table6_joint_anchordr_recall100"]
    t8_anchor = EMNLP2025_REFERENCE["table8_transfer_frozen_anchordr_ndcg10"]
    t8_bge = EMNLP2025_REFERENCE["table8_transfer_frozen_bge_large_ndcg10"]

    assert round(t2["beir14_expandr"] - t2["beir14_raw"], 2) == t2["expected_beir14_delta_vs_raw"]
    assert round(t2["quora_expandr"] - t2["quora_raw"], 2) == t2["expected_quora_delta_vs_raw"]
    assert round(t2["quora_expandr"] - t2["quora_sft"], 2) == t2["expected_quora_delta_vs_sft"]

    assert round(t6["quora_expandr"] - t6["quora_raw"], 2) == t6["expected_quora_delta_vs_raw"]
    assert (t6["quora_expandr"] - t6["quora_raw"]) > 0 and (t2["quora_expandr"] - t2["quora_raw"]) < 0

    assert round(t8_anchor["beir14_expandr"] - t8_anchor["beir14_raw"], 1) == t8_anchor["expected_beir14_delta_vs_raw"]
    assert round(t8_anchor["quora_expandr"] - t8_anchor["quora_raw"], 1) == t8_anchor["expected_quora_delta_vs_raw"]
    assert (
        round(t8_anchor["quora_expandr"] - t8_anchor["quora_vanilla_qe"], 1)
        == t8_anchor["expected_quora_delta_vs_vanilla_qe"]
    )

    assert round(t8_bge["beir14_expandr"] - t8_bge["beir14_raw"], 1) == t8_bge["expected_beir14_delta_vs_raw"]
    assert round(t8_bge["quora_expandr"] - t8_bge["quora_raw"], 1) == t8_bge["expected_quora_delta_vs_raw"]
    assert (
        round(t8_bge["quora_expandr"] - t8_bge["quora_vanilla_qe"], 1)
        == t8_bge["expected_quora_delta_vs_vanilla_qe"]
    )

    # Verify aggregator end-to-end on synthetic 14-BEIR (+ in-domain msmarco) outputs
    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        raw_dir = base / "raw"
        exp_dir = base / "expandr"

        for idx, ds in enumerate(BEIR14_DATASETS):
            r_ds = raw_dir / ds
            e_ds = exp_dir / ds
            r_ds.mkdir(parents=True, exist_ok=True)
            e_ds.mkdir(parents=True, exist_ok=True)

            if ds == "quora":
                raw_ndcg, exp_ndcg = t2["quora_raw"], t2["quora_expandr"]
                raw_r100, exp_r100 = t6["quora_raw"], t6["quora_expandr"]
            else:
                raw_ndcg = 35.0 + idx
                exp_ndcg = 46.0 + idx
                raw_r100 = 70.0 + idx
                exp_r100 = 80.0 + idx

            # Mix metrics.json and run.log to verify both loaders
            if idx % 2 == 0:
                (r_ds / "metrics.json").write_text(
                    json.dumps({"dataset": ds, "metrics": {"NDCG@10": raw_ndcg, "Recall@100": raw_r100}}),
                    encoding="utf-8",
                )
                (e_ds / "metrics.json").write_text(
                    json.dumps({"dataset": ds, "metrics": {"NDCG@10": exp_ndcg, "Recall@100": exp_r100}}),
                    encoding="utf-8",
                )
            else:
                (r_ds / "run.log").write_text(
                    f"[01/01/2025 00:00:00] INFO - {ds} : NDCG@10: {raw_ndcg}\n"
                    f"[01/01/2025 00:00:00] INFO - {ds} : Recall@100: {raw_r100}\n",
                    encoding="utf-8",
                )
                (e_ds / "run.log").write_text(
                    f"[01/01/2025 00:00:00] INFO - {ds} : NDCG@10: {exp_ndcg}\n"
                    f"[01/01/2025 00:00:00] INFO - {ds} : Recall@100: {exp_r100}\n",
                    encoding="utf-8",
                )

        # In-domain msmarco must NOT pollute BEIR-14 zero-shot average
        ms_dir = exp_dir / "msmarco"
        ms_dir.mkdir(parents=True, exist_ok=True)
        (ms_dir / "metrics.json").write_text(
            json.dumps({"dataset": "msmarco", "metrics": {"NDCG@10": 99.9, "Recall@100": 99.9}}),
            encoding="utf-8",
        )

        raw_agg = aggregate_beir14(raw_dir)
        exp_agg = aggregate_beir14(exp_dir)

        assert raw_agg["found_count"] == 14 and not raw_agg["missing_datasets"]
        assert exp_agg["found_count"] == 14 and not exp_agg["missing_datasets"]
        assert exp_agg["msmarco"]["NDCG@10"] == 99.9
        assert exp_agg["beir14_avg_ndcg10"] > raw_agg["beir14_avg_ndcg10"]
        assert round(exp_agg["quora_ndcg10"] - raw_agg["quora_ndcg10"], 2) == -4.15
        assert round(exp_agg["quora_recall100"] - raw_agg["quora_recall100"], 2) == 0.44

    return {
        "status": "PASS",
        "beir14_datasets_count": len(BEIR14_DATASETS),
        "reference": EMNLP2025_REFERENCE,
    }


def print_reference_summary() -> None:
    t2 = EMNLP2025_REFERENCE["table2_joint_anchordr_ndcg10"]
    t6 = EMNLP2025_REFERENCE["table6_joint_anchordr_recall100"]
    t8a = EMNLP2025_REFERENCE["table8_transfer_frozen_anchordr_ndcg10"]
    t8b = EMNLP2025_REFERENCE["table8_transfer_frozen_bge_large_ndcg10"]

    print("=== ExpandR EMNLP 2025 BEIR-14 & Quora Boundary Audit ===")
    print(f"Canonical zero-shot BEIR-14 ({len(BEIR14_DATASETS)} datasets): {', '.join(BEIR14_DATASETS)}")
    print("\nPaper Reference Check (nDCG@10, 0-100 scale):")
    print(
        f"  [Table 2 | Joint AnchorDR]    BEIR-14: Raw {t2['beir14_raw']:.2f} -> SFT {t2['beir14_sft']:.2f} "
        f"-> ExpandR {t2['beir14_expandr']:.2f} ({t2['beir14_expandr'] - t2['beir14_raw']:+.2f} vs Raw)"
    )
    print(
        f"  [Table 2 | Joint AnchorDR]    Quora:   Raw {t2['quora_raw']:.2f} -> SFT {t2['quora_sft']:.2f} "
        f"-> ExpandR {t2['quora_expandr']:.2f} ({t2['quora_expandr'] - t2['quora_raw']:+.2f} vs Raw, "
        f"{t2['quora_expandr'] - t2['quora_sft']:+.2f} vs SFT)"
    )
    print(
        f"  [Table 6 | Joint AnchorDR]    Quora Recall@100: Raw {t6['quora_raw']:.2f} "
        f"-> ExpandR {t6['quora_expandr']:.2f} ({t6['quora_expandr'] - t6['quora_raw']:+.2f} vs Raw)"
    )
    print(
        f"  [Table 8 | Frozen AnchorDR]   BEIR-14: Raw {t8a['beir14_raw']:.1f} -> Vanilla QE {t8a['beir14_vanilla_qe']:.1f} "
        f"-> ExpandR {t8a['beir14_expandr']:.1f} ({t8a['beir14_expandr'] - t8a['beir14_raw']:+.1f} vs Raw)"
    )
    print(
        f"  [Table 8 | Frozen AnchorDR]   Quora:   Raw {t8a['quora_raw']:.1f} -> Vanilla QE {t8a['quora_vanilla_qe']:.1f} "
        f"-> ExpandR {t8a['quora_expandr']:.1f} ({t8a['quora_expandr'] - t8a['quora_raw']:+.1f} vs Raw, "
        f"{t8a['quora_expandr'] - t8a['quora_vanilla_qe']:+.1f} vs Vanilla QE)"
    )
    print(
        f"  [Table 8 | Frozen BGE-large]  BEIR-14: Raw {t8b['beir14_raw']:.1f} -> Vanilla QE {t8b['beir14_vanilla_qe']:.1f} "
        f"-> ExpandR {t8b['beir14_expandr']:.1f} ({t8b['beir14_expandr'] - t8b['beir14_raw']:+.1f} vs Raw) | "
        f"Quora: Raw {t8b['quora_raw']:.1f} -> ExpandR {t8b['quora_expandr']:.1f} "
        f"({t8b['quora_expandr'] - t8b['quora_raw']:+.1f} vs Raw)"
    )
    print("\nAll EMNLP 2025 Table 2 / Table 6 / Table 8 arithmetic & BEIR-14 aggregator assertions PASSED.")


def test_paper_reference_and_aggregator():
    res = verify_paper_reference_audit()
    assert res["status"] == "PASS"
    assert res["beir14_datasets_count"] == 14


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate BEIR-14 results and run ExpandR Quora failure-boundary diagnostics."
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default=None,
        help="Path to an OUTPUT_DIR_BASE produced by scripts/eval_beir_15.sh.",
    )
    parser.add_argument(
        "--raw_results_dir",
        type=str,
        default=None,
        help="Optional raw-query baseline OUTPUT_DIR_BASE to compute Quora & BEIR-14 deltas.",
    )
    parser.add_argument(
        "--json_out",
        type=str,
        default=None,
        help="Optional path to write the aggregated audit JSON report.",
    )
    args = parser.parse_args()

    verify_paper_reference_audit()
    print_reference_summary()

    if args.results_dir:
        exp_agg = aggregate_beir14(Path(args.results_dir))
        print(f"\n=== Audited Results: {args.results_dir} ===")
        print(
            f"Found {exp_agg['found_count']}/{exp_agg['expected_count']} BEIR-14 datasets "
            f"(missing: {exp_agg['missing_datasets'] or 'none'})"
        )
        print(f"BEIR-14 Avg NDCG@10:    {exp_agg['beir14_avg_ndcg10']}")
        print(f"BEIR-14 Avg Recall@100: {exp_agg['beir14_avg_recall100']}")
        print(
            f"Quora NDCG@10: {exp_agg['quora_ndcg10']} | Quora Recall@100: {exp_agg['quora_recall100']}"
        )
        if exp_agg["msmarco"]:
            print(f"MS MARCO (in-domain, excluded from BEIR-14): NDCG@10={exp_agg['msmarco'].get('NDCG@10')}")

        report = {"expanded": exp_agg}
        if args.raw_results_dir:
            raw_agg = aggregate_beir14(Path(args.raw_results_dir))
            report["raw"] = raw_agg
            if exp_agg["quora_ndcg10"] is not None and raw_agg["quora_ndcg10"] is not None:
                delta_ndcg = exp_agg["quora_ndcg10"] - raw_agg["quora_ndcg10"]
                print(f"\nQuora Failure-Boundary Delta (Expanded - Raw): NDCG@10 {delta_ndcg:+.2f}")
            if exp_agg["quora_recall100"] is not None and raw_agg["quora_recall100"] is not None:
                delta_r100 = exp_agg["quora_recall100"] - raw_agg["quora_recall100"]
                print(f"Quora Failure-Boundary Delta (Expanded - Raw): Recall@100 {delta_r100:+.2f}")
            if exp_agg["beir14_avg_ndcg10"] is not None and raw_agg["beir14_avg_ndcg10"] is not None:
                delta_avg = exp_agg["beir14_avg_ndcg10"] - raw_agg["beir14_avg_ndcg10"]
                print(f"BEIR-14 Avg Delta (Expanded - Raw):            NDCG@10 {delta_avg:+.2f}")

        if args.json_out:
            out_path = Path(args.json_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
