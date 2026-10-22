"""Compare completed E2E transcripts against a baseline; not a WER/DER evaluator."""

import argparse
from collections import Counter
from difflib import SequenceMatcher
import itertools
import json
from pathlib import Path
import unicodedata


def characters(segments):
    text, labels = [], []
    for segment in segments:
        for char in segment["text"]:
            # Compare speech text without punctuation/spacing; preserve Han and
            # Latin letters/numbers. Labels follow characters for diagnostics.
            if unicodedata.category(char)[0] in "LN":
                text.append(char.lower())
                labels.append(segment["speaker"])
    return "".join(text), labels


def compare(reference, candidate):
    a, a_labels = characters(reference["segments"])
    b, b_labels = characters(candidate["segments"])
    matcher = SequenceMatcher(None, a, b, autojunk=False)
    counts = Counter()
    for i, j, n in matcher.get_matching_blocks():
        counts.update(zip(a_labels[i:i + n], b_labels[j:j + n]))
    ref_speakers = sorted(set(a_labels))
    cand_speakers = sorted(set(b_labels))
    # Global label permutation: "Speaker 1" need not name the same person in
    # independent runs. Extra speakers remain unmatched rather than merged.
    options = ref_speakers + [None] * max(0, len(cand_speakers) - len(ref_speakers))
    best_score, best = 0, {}
    if max(len(ref_speakers), len(cand_speakers)) <= 8:
        for permutation in itertools.permutations(options, len(cand_speakers)):
            mapping = dict(zip(cand_speakers, permutation))
            score = sum(n for (r, c), n in counts.items() if mapping[c] == r)
            if score > best_score:
                best_score, best = score, mapping
    matched = sum(counts.values())
    edits = []
    for tag, i, k, j, m in matcher.get_opcodes():
        if tag != "equal":
            edits.append(dict(kind=tag, reference=a[i:k], candidate=b[j:m],
                              reference_context=a[max(0, i-12):min(len(a), k+12)]))
    return dict(
        reference_window_sec=reference["window_sec"], candidate_window_sec=candidate["window_sec"],
        reference_e2e_seconds=reference["e2e_seconds"], candidate_e2e_seconds=candidate["e2e_seconds"],
        time_reduction_percent=100 * (1 - candidate["e2e_seconds"] / reference["e2e_seconds"]),
        same_original_input=reference["input_sha256"] == candidate["input_sha256"],
        same_enhanced_input=reference["asr_audio_sha256"] == candidate["asr_audio_sha256"],
        hit_token_limit=candidate["hit_token_limit"],
        normalized_text_similarity_not_accuracy=matcher.ratio(),
        speaker_agreement_on_matched_characters_not_der=best_score / matched if matched and best else None,
        speaker_mapping=best,
        reference_chars=len(a), candidate_chars=len(b), matched_chars=matched,
        reference_speaker_count=len(ref_speakers), candidate_speaker_count=len(cand_speakers),
        final_timestamp=max((s["end_time"] for s in candidate["segments"]), default=0),
        invalid_timestamp_segments=sum(s["end_time"] < s["start_time"] for s in candidate["segments"]),
        edits=edits,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text())
    rows = summary["runs"]
    if not rows:
        parser.error("No completed runs")
    reference = rows[0]
    report = {
        "warning": "Reference output is not ground truth. Similarity and speaker agreement are diagnostics, not accuracy or DER.",
        "comparisons": [compare(reference, row) for row in rows[1:]],
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    for row in report["comparisons"]:
        print(json.dumps({k: v for k, v in row.items() if k != "edits"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
