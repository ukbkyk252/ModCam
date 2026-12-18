"""
Privacy-preserving 14-day longitudinal trend tracker and auto-purge module for ModCam.
Implements:
1) One-way salted SHA-256 pseudonymized student tokens (zero PII / zero raw media).
2) Automatic deletion of numerical records older than 14 days.
3) Rolling baseline (days 1-5) and Z-score deviation triage (days 6-14) for counselor support.
"""

from datetime import date, timedelta
import hashlib
import math


def generate_pseudonym_token(student_identifier, salt="modcam_school_salt_2027"):
    """Return an irreversible 8-char pseudonym token (e.g., ID_a1b2c3d4) with zero PII."""
    digest = hashlib.sha256(f"{salt}:{student_identifier}".encode("utf-8")).hexdigest()
    return f"ID_{digest[:8]}"


def purge_expired_records(records, reference_date, retention_days=14):
    """Remove all records strictly older than retention_days relative to reference_date."""
    cutoff = reference_date - timedelta(days=retention_days)
    kept = []
    purged_count = 0
    for rec in records:
        rec_date = date.fromisoformat(rec["date"]) if isinstance(rec["date"], str) else rec["date"]
        if rec_date >= cutoff:
            kept.append(rec)
        else:
            purged_count += 1
    return kept, purged_count


def _mean_std(values):
    if not values:
        return 0.0, 0.0
    mu = sum(values) / len(values)
    var = sum((v - mu) ** 2 for v in values) / len(values)
    return mu, math.sqrt(var)


def evaluate_student_trend(records, baseline_days=5, z_threshold=1.5):
    """
    Evaluate a pseudonymized student's longitudinal distress trend over a 14-day window.
    Days 1..baseline_days establish the personal baseline; subsequent days are scored via Z-score.
    """
    ordered = sorted(
        records,
        key=lambda r: date.fromisoformat(r["date"]) if isinstance(r["date"], str) else r["date"],
    )
    if len(ordered) <= baseline_days:
        return {
            "status": "Baseline Calibration In Progress",
            "elevated_days": 0,
            "total_days": len(ordered),
            "daily_z": [],
        }

    base = ordered[:baseline_days]
    follow = ordered[baseline_days:]

    neg_mu, neg_sd = _mean_std([r["neg_ratio"] for r in base])
    ten_mu, ten_sd = _mean_std([r["mean_tension"] for r in base])
    bpm_mu, bpm_sd = _mean_std([r["mean_bpm"] for r in base])

    neg_sd = max(neg_sd, 0.05)
    ten_sd = max(ten_sd, 0.02)
    bpm_sd = max(bpm_sd, 3.0)

    daily_z = []
    elevated_days = 0
    for r in follow:
        z_neg = (r["neg_ratio"] - neg_mu) / neg_sd
        z_ten = (r["mean_tension"] - ten_mu) / ten_sd
        z_bpm = (r["mean_bpm"] - bpm_mu) / bpm_sd
        composite_z = 0.50 * z_neg + 0.30 * z_ten + 0.20 * z_bpm
        is_elevated = composite_z >= z_threshold or r["neg_ratio"] >= 0.60
        if is_elevated:
            elevated_days += 1
        daily_z.append({"date": str(r["date"]), "composite_z": round(composite_z, 2), "elevated": is_elevated})

    if elevated_days >= 5 or (len(follow) > 0 and (elevated_days / len(follow)) >= 0.65):
        status = "Priority Counselor Support"
    elif elevated_days >= 1:
        status = "Single-Day Watch"
    else:
        status = "Normal"

    return {
        "status": status,
        "elevated_days": elevated_days,
        "follow_days": len(follow),
        "total_days": len(ordered),
        "daily_z": daily_z,
    }


def run_unit_tests():
    ref = date(2026, 12, 18)

    # 1. Pseudonymization check (deterministic, non-reversible)
    t1 = generate_pseudonym_token("student_1042")
    t2 = generate_pseudonym_token("student_1042")
    assert t1 == t2 and t1.startswith("ID_") and "1042" not in t1

    # 2. 14-day auto-purge check (records older than 14 days must be deleted)
    sample_records = [
        {"date": (ref - timedelta(days=18)).isoformat(), "neg_ratio": 0.1, "mean_tension": 0.14, "mean_bpm": 68},
        {"date": (ref - timedelta(days=15)).isoformat(), "neg_ratio": 0.2, "mean_tension": 0.15, "mean_bpm": 70},
        {"date": (ref - timedelta(days=14)).isoformat(), "neg_ratio": 0.1, "mean_tension": 0.14, "mean_bpm": 67},
        {"date": ref.isoformat(), "neg_ratio": 0.1, "mean_tension": 0.14, "mean_bpm": 68},
    ]
    kept, purged = purge_expired_records(sample_records, ref, retention_days=14)
    assert purged == 2 and len(kept) == 2

    # 3. Single-day dip vs sustained multi-day distress triage check
    base_days = [
        {"date": (ref - timedelta(days=13 - i)).isoformat(), "neg_ratio": 0.10 + (i % 2) * 0.04, "mean_tension": 0.14, "mean_bpm": 68}
        for i in range(5)
    ]
    single_dip = base_days + [
        {"date": (ref - timedelta(days=8 - i)).isoformat(), "neg_ratio": 0.65 if i == 3 else 0.12, "mean_tension": 0.22 if i == 3 else 0.14, "mean_bpm": 82 if i == 3 else 68}
        for i in range(9)
    ]
    res_single = evaluate_student_trend(single_dip)
    assert res_single["status"] == "Single-Day Watch" and res_single["elevated_days"] == 1

    sustained = base_days + [
        {"date": (ref - timedelta(days=8 - i)).isoformat(), "neg_ratio": 0.68 if i < 7 else 0.15, "mean_tension": 0.24 if i < 7 else 0.14, "mean_bpm": 84 if i < 7 else 69}
        for i in range(9)
    ]
    res_sustained = evaluate_student_trend(sustained)
    assert res_sustained["status"] == "Priority Counselor Support" and res_sustained["elevated_days"] == 7

    print("longitudinal_tracker.py: ALL 4 UNIT TESTS PASSED")


if __name__ == "__main__":
    run_unit_tests()
