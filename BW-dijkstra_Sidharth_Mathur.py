#!/usr/bin/env python3
"""
BW-dijkstra_Sid_Mathur.py
ENPM661 Project 02

Backward Dijkstra for a point robot. Search seeds at the goal (cost 0)
and expands in order of cost-to-come from the goal. The first time the
start node is popped, its cost is globally optimal. Backtracking parent
pointers from start yields the path in start to goal order.
"""

import cv2
import numpy as np
import heapq
import time
import sys

MAP_W    = 180
MAP_H    = 50
CLEAR    = 2
SCALE    = 8

OBS_TEXT = "SM7687"

COST_CARD = 1.0
COST_DIAG = 1.4   # spec says 1.4 for diagonal moves

C_FREE     = (245, 245, 245)
C_OBS      = (30,  30,  30)
C_CLEAR_Z  = (180, 180, 180)
C_EXPLORED = (255, 180,  60)
C_PATH     = (0,    0,  220)
C_START    = (0,  200,   0)
C_GOAL     = (0,   60, 220)

# (dx, dy, cost)
ACTIONS = [
    ( 1,  0, COST_CARD), (-1,  0, COST_CARD),
    ( 0,  1, COST_CARD), ( 0, -1, COST_CARD),
    ( 1,  1, COST_DIAG), (-1,  1, COST_DIAG),
    ( 1, -1, COST_DIAG), (-1, -1, COST_DIAG),
]


def build_map():
    """
    Render text obstacles (OBS_TEXT) and a 1-pixel border wall, then dilate
    both by CLEAR pixels to account for robot clearance.

    Returns
    -------
    canvas : (MAP_H, MAP_W, 3) uint8 BGR image
    obs    : (MAP_H, MAP_W) bool mask — True means the cell is not navigable
    """
    font  = cv2.FONT_HERSHEY_SIMPLEX
    thick = 3

    fs = 1.0
    (tw, th), bl = cv2.getTextSize(OBS_TEXT, font, fs, thick)
    fs = fs * int(MAP_H * 0.80) / (th + bl)
    (tw, th), bl = cv2.getTextSize(OBS_TEXT, font, fs, thick)

    x_off = max(0, (MAP_W - tw) // 2)
    y_off = MAP_H - int((MAP_H - th) * 0.15) - bl

    text_mask = np.zeros((MAP_H, MAP_W), np.uint8)
    cv2.putText(text_mask, OBS_TEXT, (x_off, y_off),
                font, fs, 255, thick, cv2.LINE_AA)

    border = np.zeros((MAP_H, MAP_W), np.uint8)
    border[0, :]  = 255
    border[-1, :] = 255
    border[:, 0]  = 255
    border[:, -1] = 255

    raw_obs   = cv2.bitwise_or(text_mask, border)
    kernel    = np.ones((2 * CLEAR + 1, 2 * CLEAR + 1), np.uint8)
    clear_reg = cv2.dilate(raw_obs, kernel)

    canvas = np.full((MAP_H, MAP_W, 3), C_FREE, dtype=np.uint8)
    canvas[clear_reg > 0] = C_CLEAR_Z
    canvas[raw_obs  > 0]  = C_OBS

    return canvas, clear_reg > 0


def world_to_cv(x, y):
    return (x, MAP_H - 1 - y)


def dijkstra_backward(start, goal, obs):
    """
    Standard Dijkstra seeded at the goal. Closed set prevents revisiting.
    Stale heap entries are discarded on pop (lazy deletion).
    """
    INF    = float('inf')
    costs  = {goal: 0.0}
    parent = {goal: None}
    closed = set()
    explored = []

    heap = [(0.0, goal)]

    while heap:
        g, curr = heapq.heappop(heap)

        if curr in closed:
            continue
        closed.add(curr)
        explored.append(curr)

        if curr == start:
            return parent, explored, costs, True

        cx, cy = curr
        for dx, dy, w in ACTIONS:
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < MAP_W and 0 <= ny < MAP_H):
                continue
            if obs[ny, nx]:
                continue
            nb = (nx, ny)
            if nb in closed:
                continue
            new_g = g + w
            if new_g < costs.get(nb, INF):
                costs[nb]  = new_g
                parent[nb] = curr
                heapq.heappush(heap, (new_g, nb))

    return parent, explored, costs, False


def backtrack(parent, start):
    path, node = [], start
    while node is not None:
        path.append(node)
        node = parent.get(node)
    return path


def upscale(frame):
    return cv2.resize(frame, (MAP_W * SCALE, MAP_H * SCALE),
                      interpolation=cv2.INTER_NEAREST)


def save_video(canvas, explored, path, start, goal, out="dijkstra_output.mp4"):
    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*'mp4v'),
                             60, (MAP_W * SCALE, MAP_H * SCALE))
    frame = canvas.copy()
    frame[start[1], start[0]] = C_START   
    frame[goal[1],  goal[0]]  = C_GOAL    

    batch = max(1, len(explored) // 800)
    for i, (ex, ey) in enumerate(explored):
        frame[ey, ex] = C_EXPLORED
        if i % batch == 0:
            writer.write(upscale(frame))
    writer.write(upscale(frame))

    for px, py in path:
        frame[py, px] = C_PATH
        writer.write(upscale(frame))

    final = upscale(frame)
    for pt, color in [(start, C_START), (goal, C_GOAL)]:
        cx = pt[0] * SCALE + SCALE // 2
        cy = pt[1] * SCALE + SCALE // 2
        cv2.circle(final, (cx, cy), SCALE, color, -1)
    for _ in range(180):
        writer.write(final)

    writer.release()
    print(f"  saved to {out}")


def get_point(prompt, obs):
    while True:
        try:
            x, y = map(int, input(prompt).split())
            if not (0 <= x < MAP_W and 0 <= y < MAP_H):
                print(f"  out of bounds — x in [0,{MAP_W-1}], y in [0,{MAP_H-1}]")
                continue
            cx, cy = world_to_cv(x, y)
            if obs[cy, cx]:
                print("  point is inside an obstacle or clearance zone, try again")
                continue
            return (cx, cy), (x, y)
        except (ValueError, IndexError):
            print("  enter two integers, e.g.  10 25")


def main():
    print(f"ENPM661 P2 — Backward Dijkstra   map {MAP_W}x{MAP_H} mm  clearance {CLEAR} mm")
    canvas, obs = build_map()

    print("coordinates: world frame, origin = bottom-left")
    start_cv, sw = get_point("  start (x y): ", obs)
    goal_cv,  gw = get_point("  goal  (x y): ", obs)
    print(f"  {sw} -> {gw}")

    t0 = time.time()
    parent, explored, costs, found = dijkstra_backward(start_cv, goal_cv, obs)
    print(f"  runtime: {time.time()-t0:.4f}s   explored: {len(explored)} nodes")

    if not found:
        print("  no path found")
        sys.exit(1)

    path = backtrack(parent, start_cv)
    print(f"  path: {len(path)} nodes   cost: {costs[start_cv]:.2f}")
    save_video(canvas, explored, path, start_cv, goal_cv)


if __name__ == "__main__":
    main()
