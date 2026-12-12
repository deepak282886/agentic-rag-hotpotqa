"""Manual labels for the 100-answer audit of the 3B + v2-prompt configuration.

Read by hand against the cited articles and the gold supporting titles, same rules as the 1.5B audit:
  citation_correct : at least one cited passage belongs to a gold supporting article
  claim_supported  : the answer is substantively correct AND citation_correct
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "results" / "citation_sample_100_3b.jsonl"

LABELS = {
 1:(0,1), 2:(0,0), 3:(1,1), 4:(1,1), 5:(0,0), 6:(0,1), 7:(1,1), 8:(1,1), 9:(1,1), 10:(1,1),
 11:(0,0), 12:(0,0), 13:(0,0), 14:(0,0), 15:(1,1), 16:(1,1), 17:(0,0), 18:(1,1), 19:(0,1), 20:(1,1),
 21:(0,1), 22:(1,1), 23:(0,1), 24:(1,1), 25:(1,1), 26:(0,0), 27:(0,1), 28:(0,0), 29:(1,1), 30:(0,1),
 31:(1,1), 32:(0,1), 33:(0,1), 34:(1,1), 35:(1,1), 36:(0,0), 37:(0,0), 38:(0,1), 39:(0,0), 40:(0,1),
 41:(1,1), 42:(1,1), 43:(0,1), 44:(1,1), 45:(0,1), 46:(0,1), 47:(0,1), 48:(0,0), 49:(0,1), 50:(0,0),
 51:(0,1), 52:(1,1), 53:(0,1), 54:(0,1), 55:(0,1), 56:(1,1), 57:(1,1), 58:(1,1), 59:(0,1), 60:(1,1),
 61:(1,1), 62:(0,1), 63:(1,1), 64:(1,1), 65:(0,1), 66:(0,1), 67:(0,0), 68:(0,1), 69:(1,1), 70:(1,1),
 71:(0,1), 72:(1,1), 73:(0,1), 74:(0,1), 75:(0,1), 76:(0,1), 77:(0,1), 78:(0,0), 79:(0,0), 80:(0,1),
 81:(1,1), 82:(1,1), 83:(1,1), 84:(0,1), 85:(0,1), 86:(0,1), 87:(0,1), 88:(1,1), 89:(0,1), 90:(0,1),
 91:(1,1), 92:(0,0), 93:(1,1), 94:(0,0), 95:(0,1), 96:(0,0), 97:(0,1), 98:(0,0), 99:(0,1), 100:(0,0),
}


def main() -> None:
    rows = [json.loads(l) for l in SAMPLE.open(encoding="utf-8")]
    for i, r in enumerate(rows, 1):
        sup, cit = LABELS[i]
        r["claim_supported"], r["citation_correct"] = bool(sup), bool(cit)
    SAMPLE.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    n = len(rows)
    sup = sum(1 for r in rows if r["claim_supported"])
    cit = sum(1 for r in rows if r["citation_correct"])

    # how often the answer is just a passage index (a failure mode the "always cite" prompt introduced)
    allrows = [json.loads(l) for l in (ROOT / "results" / "preds_3b_agentic_verify.jsonl").open(encoding="utf-8")]
    echo = sum(1 for r in allrows if re.fullmatch(r"\s*[1-9]\s*", r.get("answer") or ""))
    out = {"n": n, "claim_supported": sup, "claim_supported_rate": round(sup / n, 3),
           "citation_correct": cit, "citation_correct_rate": round(cit / n, 3),
           "index_echo_answers": echo, "index_echo_rate": round(echo / len(allrows), 3),
           "sampled_echo": sum(1 for r in rows if re.fullmatch(r"\s*[1-9]\s*", r.get("answer") or ""))}
    (ROOT / "results" / "manual_citation_labels_3b.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
