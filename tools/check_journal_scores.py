"""Compare a built SenseBench leaderboard with the lexEN v2 journal Table 5."""

from __future__ import annotations

from argparse import ArgumentParser
from csv import DictReader
from pathlib import Path

from sensebench.leaderboard.baselines import MFS_BASELINE_LABEL
from sensebench.leaderboard.schemes import SCHEME_IDS
from sensebench.paths import (
    LEADERBOARD_JSON_PATH,
    LEXEN_V2_RELEASE_ID,
    SITE_DATA_DIRNAME,
    SITE_OUTPUT_DIR,
)
from sensebench.site.build import SiteData

TABLE_DIR = Path("data/lexen-v2/table-5")
FINE_COLUMNS = {
    "lexen_fine": "lexen_correct",
    "maru2022_fine": "maru_correct",
    "raganato_fine": "raganato_correct",
}


def check(*, leaderboard: Path, reference_dir: Path) -> None:
    site = SiteData.model_validate_json(leaderboard.read_bytes())
    entries = {entry.run_id: entry for entry in site.entries}
    baselines = {baseline.label: baseline for baseline in site.baselines}
    with (reference_dir / "scores.tsv").open(encoding="utf-8", newline="") as handle:
        expected = {row["system"]: row for row in DictReader(handle, delimiter="\t")}
    count = int(expected["MFS"]["n"])
    for name, row in [*entries.items(), *baselines.items()]:
        if (
            row.dataset_version != LEXEN_V2_RELEASE_ID
            or row.item_count != count
            or set(row.scheme_scores) != set(SCHEME_IDS)
            or any(score.item_count != count for score in row.scheme_scores.values())
        ):
            raise ValueError(f"inconsistent scoring set for {name}")

    # The paper's manifest identifies the exact run (including prompt and effort).
    # SANDWiCH is paper-only. Glite LENS is leaderboard-only.
    systems = {"MFS": baselines[MFS_BASELINE_LABEL].scheme_scores}
    with (reference_dir / "inputs.tsv").open(encoding="utf-8", newline="") as handle:
        for source in DictReader(handle, delimiter="\t"):
            if source["repository"] != "sensebench":
                continue
            system = source["system"]
            path = Path(source["path"])
            if path.suffix == ".jsonl":
                systems[system] = entries[path.parent.name].scheme_scores
            else:
                systems[system] = baselines[system].scheme_scores

    if set(systems) != set(expected) - {"SANDWiCH"}:
        raise ValueError("Table 5 system coverage differs from the published input manifest")
    for system, scores in systems.items():
        for scheme, column in FINE_COLUMNS.items():
            target = int(expected[system][column])
            observed = scores[scheme].correct_count
            if observed != target:
                raise ValueError(f"{system} {scheme}: expected {target}, observed {observed}")
    print(
        f"Verified {len(systems) * len(FINE_COLUMNS)} journal counts and all scoring denominators."
    )


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("lexen_checkout", type=Path, help="Checkout of the lexen-v2 release.")
    parser.add_argument(
        "--leaderboard",
        type=Path,
        default=SITE_OUTPUT_DIR / SITE_DATA_DIRNAME / LEADERBOARD_JSON_PATH,
    )
    args = parser.parse_args()
    check(leaderboard=args.leaderboard, reference_dir=args.lexen_checkout / TABLE_DIR)


if __name__ == "__main__":
    main()
