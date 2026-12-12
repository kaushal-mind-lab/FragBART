"""Create deterministic six-GPU job queues and the frozen sweep protocol."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
P_FULL = (0, 15, 35, 50, 60)
MASK = (15, 30, 50, 60, 75)
SEEDS = (42, 43, 44)

jobs = []
for p_full in P_FULL:
    for mask in MASK:
        label = f"pfull{p_full:03d}_mask{mask:03d}"
        for training_seed in SEEDS:
            jobs.append(
                {
                    "condition_label": label,
                    "p_full": p_full / 100,
                    "mask_fraction": mask / 100,
                    "training_seed": training_seed,
                    "generation_seeds": list(SEEDS),
                }
            )

queues = [[] for _ in range(6)]
for index, job in enumerate(jobs):
    queues[index % len(queues)].append(job)
for gpu, queue in enumerate(queues):
    (HERE / f"queue_gpu{gpu}.json").write_text(json.dumps(queue, indent=2) + "\n")

protocol = {
    "protocol_id": "cascade_first10000_attempts_distribution_first10000_valid_validation_v1",
    "purpose": "validation-only selection across the 25 p_full x mask_fraction conditions",
    "selection_rule": (
        "For each checkpoint average validation FCD across generation seeds 42-44; "
        "for each condition average those checkpoint means across training seeds 42-44; "
        "select the condition with the lowest unrounded mean validation FCD. "
        "Do not select an individual checkpoint from the 75."
    ),
    "p_full": [value / 100 for value in P_FULL],
    "mask_fraction": [value / 100 for value in MASK],
    "training_seeds": list(SEEDS),
    "generation_seeds": list(SEEDS),
    "streams": 225,
    "generation": {
        "minimum_raw_attempts_per_stream": 20_000,
        "extend_same_stream_if_distribution_shortfall": True,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 50,
        "maximum_total_sequence_length": 202,
        "generation_batch_size": 256,
    },
    "cascade_window": {
        "population": "first 10,000 raw attempts",
        "largest_component_selected_before_validity": True,
        "metrics": [
            "validity",
            "uniqueness",
            "novelty",
            "yield",
            "genuine_yield",
            "seed_recovery",
            "molecular_IntDiv",
            "scaffold_IntDiv",
        ],
        "duplicates_retained_for_IntDiv": True,
        "accounting_identity": "yield + seed_recovery + duplicates + invalid = 10000",
    },
    "distribution_window": {
        "population": "first 10,000 valid largest-component molecules from the same stream",
        "metrics": ["raw_FCD_vs_validation", "KL_vs_train"],
        "generated_duplicates_retained": True,
        "novelty_filter": False,
        "fcd_reference": "fixed 10,000-molecule GuacaMol validation draw, seed 42",
        "kl_reference": "fixed 10,000-molecule GuacaMol training draw, seed 42",
    },
    "genuine_yield": {
        "threshold": "maximum Morgan Tanimoto to full TRAIN strictly below 0.7",
        "fingerprint": "Morgan radius 2, 2048 bits",
        "full_train_rows": 1_227_883,
    },
    "empty_scaffold_distance_convention": {
        "empty_empty": 0,
        "empty_nonempty": 1,
        "nonempty_nonempty": "1 - Morgan Tanimoto(radius=2,bits=2048)",
    },
}
(HERE / "PROTOCOL.json").write_text(json.dumps(protocol, indent=2) + "\n")
print(
    json.dumps(
        {
            "jobs": len(jobs),
            "streams": len(jobs) * len(SEEDS),
            "queue_sizes": [len(queue) for queue in queues],
        }
    )
)
