"""Use case: stop running paid checks once the verdict is locked.

Illustrative only: the check names, trust weights and answers are made up.
The stopping rule is the real one from lastask.decide.
"""
import sys, time
sys.path.insert(0, __import__("pathlib").Path(__file__).resolve().parent.parent.as_posix())
from lastask import decide

checks = [("unit tests pass", 9), ("matches reference answer", 8),
          ("safety filter passes", 7), ("LLM judge A approves", 5),
          ("human review approves ($)", 4), ("type check passes", 3),
          ("LLM judge B approves", 3), ("output format valid", 2)]
weights = [w for _, w in checks]
bias = -1  # with no evidence, lean to "reject"

def run(name, answers):
    print(f"\n{name}: should this model answer ship? ({len(checks)} checks available)")
    def ask(i):
        time.sleep(0.6)
        print(f"  running: {checks[i][0]:28} -> {'yes' if answers[i] > 0 else 'no'}")
        return answers[i]
    r = decide(bias, weights, ask)
    skipped = len(checks) - len(r["asked"])
    verdict = "SHIP" if r["decision"] == 1 else "REJECT"
    print(f"  receipt: final score in [{r['lower']}, {r['upper']}] -> {verdict}")
    print(f"  ran {len(r['asked'])} of {len(checks)}; skipped {skipped}: "
          f"none of their {2**skipped} answer patterns can flip it")

run("Answer A", [1, 1, 1, 1, 1, 1, 1, 1])
run("Answer B", [-1, -1, 1, -1, 1, 1, 1, 1])
