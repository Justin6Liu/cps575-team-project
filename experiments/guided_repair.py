"""Supply one reproduced training-source failure when the teacher cannot find one unaided."""

from experiments.distill_multitask import TEACHER, tested_code
from experiments.repair_code import (
    ROOT, SEED, info, PARENT, read_jsonl, reference_code, sample_jobs, split_rows,
    witness_asserts, write_jsonl,
)


def main():
    rows = {r["id"]: r for r in split_rows("training")}
    initial = read_jsonl(ROOT / "candidates.jsonl")
    known = {r["id"] for r in initial}
    hard = [r for r in rows.values() if r["id"] not in known]
    jobs = [(r["id"], r["prompt"], 1024, 0.85, SEED + 10000 + i * 6 + j)
            for i, r in enumerate(hard) for j in range(6)]
    extra = sample_jobs(jobs, ROOT / "extra_draws.jsonl", info(PARENT)["checkpoint_path"])
    first = read_jsonl(ROOT / "draws.jsonl")
    existing = {}
    for draw in first + extra:
        existing.setdefault(draw["id"], []).append(draw)
    for r in hard:
        good, bad = [], []
        for s in sorted(existing[r["id"]], key=lambda s: s["output_tokens"]):
            if s["stop"] == "length":
                continue
            text = tested_code(s["text"], r["tests"][:2])
            if text:
                (good if tested_code(text, r["tests"]) else bad).append(text)
        if good and bad:
            initial.append({"id": r["id"], "control": good[0], "weak": bad[0]})
    write_jsonl(ROOT / "guided_candidates.jsonl", initial)
    done = {w["id"]: w for w in read_jsonl(ROOT / "witnesses.jsonl")}
    cohort = []
    for c in initial:
        r = rows[c["id"]]
        if c["id"] in done or c["weak"] == c["control"]:
            continue
        if not tested_code(reference_code(r), r["tests"]):
            continue
        failure = next((t for t in r["tests"][2:] if not tested_code(c["weak"], [t])), None)
        if failure:
            cohort.append((r, c, failure))
    jobs = []
    for r, c, failure in cohort:
        prompt = (r["prompt"] + "\n\nStudent code that fails a source check:\n" + c["weak"]
                  + "\n\nReproduced failure:\n" + failure + "\n\nSource reference:\n" + reference_code(r)
                  + "\n\nDiagnose the error and propose up to three new in-spec input/output asserts "
                  "using literal arguments. Then implement a general fix in a single fenced Python "
                  "block without embedding tests. Avoid hard-coding the exhibited cases.")
        jobs.append((r["id"], prompt, 1400, 0, SEED))
    responses = sample_jobs(jobs, ROOT / "guided_teacher.jsonl", TEACHER, teacher=True)
    for (r, c, failure), s in zip(cohort, responses, strict=True):
        if s["stop"] == "length":
            continue
        target = tested_code(s["text"], r["tests"])
        if not target:
            continue
        extra_cases = []
        for case in witness_asserts(s["text"], r):
            if (tested_code(reference_code(r), [case]) and not tested_code(c["weak"], [case])
                    and tested_code(target, [case])):
                extra_cases.append(case)
        done[r["id"]] = {"id": r["id"], "witnesses": [failure], "additional": extra_cases,
                         "target": target, "method": "one disclosed source failure"}
    write_jsonl(ROOT / "guided_witnesses.jsonl", list(done.values()))
    print("Source-guided attempts", len(jobs), "verified total including unaided", len(done), flush=True)


if __name__ == "__main__":
    main()

