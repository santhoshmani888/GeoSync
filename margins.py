"""Exploratory symmetric margins in raw PLRS score units."""
from replay import mesh


def reversals(rows, margin):
    strengths = []
    for row in rows:
        phases = [row[f"phase{i}"] for i in range(5)]
        strengths.append(min(-min(phases), max(phases)))
    return sum(s > margin for s in strengths)


if __name__ == "__main__":
    rows = mesh()
    strict = [r for r in rows if r["strict"]]
    print("margin,accepted,strict")
    for margin in (0, .0001, .0005, .001, .002, .005):
        print(margin, reversals(rows, margin), reversals(strict, margin), sep=",")
