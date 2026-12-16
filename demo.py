"""Interactive example. Uses invented weights, not MovieLens data."""
from lastask import decide

questions = [
    "Would you enjoy a slow, dialogue-heavy mystery?",
    "Do you prefer nonstop action?",
    "Do you like unreliable narrators?",
    "Do you enjoy historical settings?",
    "Do you dislike ambiguous endings?",
    "Do you enjoy small ensemble casts?",
]


def ask(i):
    while True:
        s = input(questions[i]+" [y/n] ").strip().lower()
        if s in ("y","n"):
            return 1 if s=="y" else -1


if __name__ == "__main__":
    print("Should we recommend a fictional slow-burn mystery? Illustrative weights.")
    p = decide(1,[9,-5,6,1,-4,2],ask)
    print("Recommend" if p["decision"]==1 else "Skip")
    print(f"Asked {len(p['asked'])} of 6. Possible final score: [{p['lower']}, {p['upper']}].")
    print("Every remaining answer pattern gives the same decision. Zero counts as recommend.")
