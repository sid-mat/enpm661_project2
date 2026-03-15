# ENPM661 Project 2 — Backward BFS & Dijkstra

**Course:** ENPM661 Planning for Autonomous Robots, Spring 2026  
**GitHub:** *[ENPM661 Project2](https://github.com/sid-mat/enpm661_project2.git)*

---

## What this does

Implements **Backward BFS** and **Backward Dijkstra** for a point robot on a 180x50 mm map. The obstacle space is the rendered text `SM7687` (initials + last 4 UID digits) plus a 2 mm border wall, both bloated by a 2 mm clearance margin.

Both algorithms initialize at the **goal** and expand outward. Search stops when the **start** node is dequeued. Following parent pointers from start naturally traces the path to goal.

---

## Files

| File | Description |
|------|-------------|
| `BW-BFS_Sidharth_Mathur.py` | Backward BFS (all moves cost 1) |
| `BW-dijkstra_Sidharth_Mathur.py` | Backward Dijkstra (cardinal=1.0, diagonal=1.4) |
| `bfs_output.mp4` | BFS animation - exploration + optimal path |
| `dijkstra_output.mp4` | Dijkstra animation - exploration + optimal path |

---

## Dependencies

```
python >= 3.8
numpy
opencv-python
```

```bash
pip install numpy opencv-python
```

---

## Running

Inputs are in the **world frame** — origin at the bottom-left corner of the map.  
Valid range: `x ∈ [0, 179]`, `y ∈ [0, 49]`.

```bash
python3 BW-BFS_Sidharth_Mathur.py
# > start (x y): 5 25
# > goal  (x y): 175 25
```

```bash
python3 BW-dijkstra_Sidharth_Mathur.py
# > start (x y): 5 25
# > goal  (x y): 175 25
```

If either point lands in an obstacle or clearance zone the script re-prompts. After the algorithm finishes the animation is saved to an mp4 in the working directory.

---

## Algorithm notes

**Action set** (8-connected):

| Direction | dx, dy | BFS cost | Dijkstra cost |
|-----------|--------|----------|---------------|
| Cardinal  | (±1,0), (0,±1) | 1.0 | 1.0 |
| Diagonal  | (±1,±1) | 1.0 | 1.4 |

**Backward search:** the data structure is seeded at the goal (cost = 0 for Dijkstra, front of queue for BFS). Each node's parent pointer records the node from which it was reached during backward expansion — i.e., one step closer to the goal. When the start is popped, following parent pointers from start → ... → goal gives the path in the correct order with no reversal needed.

**Duplicate handling:**  
- BFS: visited set, duplicates ignored on first encounter.  
- Dijkstra: closed set with lazy heap deletion - stale entries discarded on pop.
