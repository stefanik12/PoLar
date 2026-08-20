"""Rank maps for the CoT+PP bagged run: rank r = each task's config-cr winner route."""
import json
idx = json.load(open("data/bag_winner_index.json"))
tasks = sorted(open("data/cotbag_tasks.txt").read().split())
for r in range(15):
    m = {t: idx[f"{t}::c{r}"] for t in tasks if f"{t}::c{r}" in idx}
    json.dump(m, open(f"data/cotbag_rank{r}.json", "w"))
print("cotbag rank maps written:", 15)
