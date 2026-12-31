"""Optional local evidence extraction from respondent-only transcripts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from tcag.anchors import anchors
from tcag.data import EVIDENCE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--view", choices=["first", "second", "anchors"], default="first"
    )
    parser.add_argument(
        "--transcripts",
        type=Path,
        help="Private CSV with participant_id,segment_id,text",
    )
    a = parser.parse_args()
    if a.output.exists():
        parser.error("Choose a fresh output file")
    if a.view != "anchors":
        if not a.transcripts:
            parser.error("--transcripts is required for this view")
        d = pd.read_csv(a.transcripts, keep_default_na=False, dtype={"text": str})
        if (
            list(d) != ["participant_id", "segment_id", "text"]
            or d.empty
            or d.duplicated(["participant_id", "segment_id"]).any()
            or not all(
                pd.api.types.is_integer_dtype(d[c])
                for c in ["participant_id", "segment_id"]
            )
        ):
            parser.error(
                "Require nonempty input with unique integer participant and segment keys"
            )
    from tcag.evidence import load, predict

    tokenizer, model = load(a.model)

    def scores(seq, second):
        return predict(tokenizer, model, seq, second)[1] @ np.arange(4)

    if a.view == "anchors":
        z = np.array(
            [
                [[scores(seq, flag) for seq in pair] for pair in anchors()]
                for flag in [False, True]
            ]
        )
        with a.output.open("xb") as f:
            np.save(f, z)
    else:
        rows = []
        for pid, group in d.groupby("participant_id"):
            seq = [s.strip() or "[EMPTY]" for s in group.sort_values("segment_id").text]
            rows.append([pid, *scores(seq, a.view == "second")])
        pd.DataFrame(rows, columns=["participant_id", *EVIDENCE]).to_csv(
            a.output, index=False, mode="x"
        )


if __name__ == "__main__":
    main()
