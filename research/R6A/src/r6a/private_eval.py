"""Private paired evaluation. It runs only after inference outputs are frozen."""

from __future__ import annotations

import numpy as np

from .access import SeparationGate
from .cohort import comparison_pairs, fingerprint_path, metadata_path, primary_banks
from .inference import joint_template_evidence, projection_score, rank_report, spatial_center
from .schedule import schedule_blocks


def _scores_for(fingerprint: np.ndarray, templates: list[np.ndarray]) -> dict:
    scores = [projection_score(fingerprint, template) for template in templates]
    report = rank_report(scores)
    report["scores"] = scores
    return report


def _seed_audit(gate: SeparationGate, bank: dict, hypothesis: list[int]) -> list[dict]:
    rows = []
    for recording in bank["recordings"]:
        payload = gate.load_metadata(metadata_path(bank["device"], recording, "E1"))
        frames = payload["frames"]
        seeds = [int(frame["seed"]) for frame in frames]
        compared = seeds[: len(hypothesis)]
        mismatch = next((index for index, (left, right) in enumerate(zip(compared, hypothesis)) if left != right), None)
        if len(seeds) != len(hypothesis):
            agreement = False
            if mismatch is None:
                mismatch = min(len(seeds), len(hypothesis))
        else:
            agreement = mismatch is None and seeds == hypothesis
        grain_frames = sum(1 for frame in frames if int(frame.get("film_grain_present", 0)) == 1 and int(frame.get("num_y_points", 0)) > 0)
        point_counts = sorted({int(frame.get("num_y_points", -1)) for frame in frames})
        e0_payload = gate.load_metadata(metadata_path(bank["device"], recording, "E0"))
        e0_frames = e0_payload["frames"]
        e0_grain_frames = sum(
            1 for frame in e0_frames if int(frame.get("film_grain_present", 0)) == 1 and int(frame.get("num_y_points", 0)) > 0
        )
        rows.append(
            {
                "bank_id": bank["bank_id"],
                "recording_id": f"{bank['device']}_{recording}",
                "historical_frame_count": len(frames),
                "hypothesis_frame_count": len(hypothesis),
                "seed_sequence_agreement": agreement,
                "first_mismatch_index": "" if mismatch is None else mismatch,
                "e1_frames_with_grain": grain_frames,
                "e1_num_y_points": " ".join(str(value) for value in point_counts),
                "e0_historical_frame_count": len(e0_frames),
                "e0_frames_with_grain": e0_grain_frames,
                "sequence_realigned": False,
            }
        )
    return rows


def _competition_rank(values: list[float]) -> list[int]:
    return [1 + sum(other > value for other in values) for value in values]


def evaluate_private(
    gate: SeparationGate,
    templates_by_sessions: dict[int, list[np.ndarray]],
    joint_template: np.ndarray,
    observed_scores: dict,
    observed_joints: list[dict],
) -> dict:
    if gate.phase != "private":
        raise RuntimeError("private evaluation started before the inference freeze")
    from .schedule import load_historical_recurrence

    banks = primary_banks()
    recurrence = load_historical_recurrence().recurrence
    blocks = schedule_blocks(recurrence)
    primary_seeds = next(block["seeds"] for block in blocks if block["role"] == "primary")
    paired_rows = []
    seed_rows = []
    alignment_rows = []
    loaded = {}
    for bank in banks:
        templates = templates_by_sessions[bank["sessions"]]
        representations = {}
        reports = {}
        for representation in ("N", "B", "G", "E0"):
            array = gate.load_fingerprint(fingerprint_path(bank["stem"], representation, bank["suffix"]), "private")
            representations[representation] = array
            reports[representation] = _scores_for(array, templates)
        loaded[bank["bank_id"]] = representations
        observed = observed_scores[bank["bank_id"]]
        if reports["G"]["scores"] != observed["scores"]:
            raise RuntimeError(f"private rescoring changed the frozen inference scores for {bank['bank_id']}")
        alias = bool(np.array_equal(representations["B"], representations["E0"]))
        change = np.array(representations["G"], dtype=np.float64) - np.array(representations["B"], dtype=np.float64)
        alignment = projection_score(change, templates[0])
        defined = alignment is not None
        energy = None if alignment is None else float(alignment) ** 2
        seed_rows.extend(_seed_audit(gate, bank, primary_seeds))
        bank_seed_rows = [row for row in seed_rows if row["bank_id"] == bank["bank_id"]]
        seed_agreement = all(bool(row["seed_sequence_agreement"]) for row in bank_seed_rows)
        grain_available = all(int(row["e1_frames_with_grain"]) == 96 for row in bank_seed_rows)
        for representation in ("N", "B", "G", "E0"):
            report = reports[representation]
            paired_rows.append(
                {
                    "bank_id": bank["bank_id"],
                    "device": bank["device"],
                    "kind": bank["kind"],
                    "sessions": bank["sessions"],
                    "representation": representation,
                    "status": report["status"],
                    "q": report["primary_score"],
                    "rank": report["rank"],
                    "max_alternative_score": report["max_alternative_score"],
                    "margin": report["margin"],
                    "tie": report["tie"],
                    "positive_unique_rank_one": report["positive_unique_rank_one"],
                    "q_g_minus_q_b": None
                    if reports["G"]["primary_score"] is None or reports["B"]["primary_score"] is None
                    else reports["G"]["primary_score"] - reports["B"]["primary_score"],
                    "e0_alias_of_b": alias,
                    "historical_e1_grain_available_all_frames": grain_available,
                    "historical_seed_sequence_agreement": seed_agreement,
                }
            )
        alignment_rows.append(
            {
                "bank_id": bank["bank_id"],
                "status": "DEFINED" if defined else "UNDEFINED",
                "alignment_d": alignment,
                "directional_energy_fraction": energy,
                "e0_alias_of_b": alias,
                "template_revised_from_d": False,
            }
        )
        loaded[bank["bank_id"]]["D"] = change
        loaded[bank["bank_id"]]["reports"] = reports

    joints = []
    frozen_lookup = {(row["reference_bank"], row["probe_bank"]): row for row in observed_joints}
    for pair in comparison_pairs():
        reference = loaded[pair["reference_bank"]]
        probe = loaded[pair["probe_bank"]]
        values = {}
        for label, representation in (("GG", "G"), ("BB", "B"), ("NN", "N")):
            values[label] = joint_template_evidence(reference[representation], probe[representation], joint_template)
        true_joint = float(np.inner(spatial_center(reference["D"]).ravel(), spatial_center(probe["D"]).ravel()))
        frozen = frozen_lookup[(pair["reference_bank"], pair["probe_bank"])]
        if float(frozen["j_template"]) != values["GG"]:
            raise RuntimeError(
                f"frozen GG joint changed for {pair['reference_bank']} vs {pair['probe_bank']}"
            )
        joints.append(
            {
                **pair,
                "j_template_gg": values["GG"],
                "j_template_bb": values["BB"],
                "j_template_nn": values["NN"],
                "j_true": true_joint,
                "absolute_discrepancy_gg": abs(values["GG"] - true_joint),
            }
        )
    rank_template = _competition_rank([row["j_template_gg"] for row in joints])
    rank_true = _competition_rank([row["j_true"] for row in joints])
    for index, row in enumerate(joints):
        row["rank_j_template"] = rank_template[index]
        row["rank_j_true"] = rank_true[index]
        row["tie_j_template"] = rank_template.count(row["rank_j_template"]) > 1
        row["tie_j_true"] = rank_true.count(row["rank_j_true"]) > 1
    return {"paired_rows": paired_rows, "seed_rows": seed_rows, "alignment_rows": alignment_rows, "joints": joints}
