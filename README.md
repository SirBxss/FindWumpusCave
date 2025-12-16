#  Wumpus-Finding Agent — README

This document explains:

- Overview of the assignment & approach  
- Map semantics and physics model  
- Observation model (vision + echo)  
- Posterior computation (Bayesian belief over starting cells)  
- Plan evaluation: success chance, expected time, rating  
- Search algorithms (exhaustive vs beam search)  
- Server interaction protocol  
- How to run the code (requirements + commands)  
- Repository structure  

Everything below describes precisely how the agent works internally.

---

# 1. Problem Overview

The goal is to build a **Wumpus-finding agent** that:

- Receives a map, observations, and a time limit (`max-time`).
- Computes a **posterior probability distribution** over all possible starting cells.
- Generates and evaluates multiple possible **movement plans** (north/east/south/west).
- For each plan, computes:
  - **Probability of success** → probability of reaching water (`W`)
  - **Expected time**, conditional on success
  - A **rating** defined by the assignment
- Selects the **best** movement plan.
- Sends the plan back to the server using the correct protocol.

Search logic:

- **Small maps (env-1..4)** → exhaustive search  
- **Large map (env-5)** → beam search  

The entire solution is implemented in **one Python file**, using deterministic simulation.

---

# 2.  Map Representation & Movement Model

The map is a grid of characters:

| Symbol | Meaning |
|--------|---------|
| **M** | Meadow / normal terrain |
| **B** | Bush |
| **C** | Cottage |
| **P** | Pit |
| **W** | Water (Goal) |

Coordinates use `(row, col)` format.

Movement directions:

```python
DIRS = {
    "north": (-1, 0),
    "south": (1, 0),
    "west":  (0, -1),
    "east":  (0, 1),
}
```

A helper function:

```python
cell_at(rows, r, c)
```

safely returns map contents, counting out-of-bounds cells as meadow **M**.

---

# 3.  Physics Simulation (Movement Timing Rules)

The core function:

```python
simulate_plan_from(start_r, start_c, rows, plan_dirs, max_time)
```

simulates a plan from the starting cell.

### Movement timing rules (from assignment)

| Movement | Time Cost |
|----------|-----------|
| Non-pit → Non-pit | **+1.0 h** |
| Non-pit → Pit | **+0.5 h** |
| Pit → Pit | **+0.5 h** |
| Pit → Water | **+4.0 h**, end (success) |
| Pit → Non-water (M, B, C) | **+4.5 h** |
| Non-pit → Water | **+0.5 h**, end (success) |

If simulation time exceeds `max-time` → **failure**.

---

# 4.  Observation Model

The agent receives two types of observations:

- **Vision**
- **Echo**

---

## 4.1 Vision Observation Model

Bush/Cottage classification is noisy:

### If observation is `B`:

- True **B** → 0.8  
- True **C** → 0.2  
- Else → 0.0  

### If observation is `C`:

- True **C** → 0.8  
- True **B** → 0.2  
- Else → 0.0  

Implemented in:

```python
obs_weight(cell_char, obs_char)
```

---

## 4.2 Echo Observation Model

If the agent hears an echo (`True`/`False`):

- Standing **on a pit** → `P(echo=True) = 1.0`
- If **no pits exist** → `P(echo=True) = 0.0`
- Otherwise:
  - Let `d` = distance to nearest pit  
  - `P(echo=True) = 1 / d²`

Implemented in:

```python
echo_prob_true(rows, r, c)
echo_weight(rows, r, c, echo_obs)
```

---

# 5.  Posterior Over Starting Cells

Compute:

P(cell | observations)

For each cell `(r, c)`:

1. Vision likelihood  
2. Echo likelihood  
3. Multiply → weight  
4. Normalize → posterior  

---

# 6.  Plan Evaluation

## 6.1 Success Chance

Sum posterior probabilities for cells whose simulation ends in water.

## 6.2 Expected Time

E[T | success] = sum(p(c) * t(c)) / sum(p(c))

## 6.3 Rating

rating = sc * et + (1 - sc) * max_time

---

# 7.  Plan Search Algorithms

## 7.1 Exhaustive Search (env-1..4)

| Max-Time | Depth |
|----------|-------|
| ≤ 2.1 | 4 |
| ≤ 6.1 | 6 |
| else | 7 |

## 7.2 Beam Search (env-5)

- Beam width: 80  
- Depth: min(max_time, map diameter)

---

# 8.  Server Interaction Protocol

Two requests:

## Step 1 — Request task  
## Step 2 — Submit plan  

---

# 9.  Repository Structure

```
.
├── agent.py
├── agent-configs/
│   ├── env-1.json
│   ├── env-2.json
│   ├── env-3.json
│   ├── env-4.json
│   └── env-5.json
└── README.md
```

---

# 10.  How to Run

## Install:

pip install requests

## Run:

python agent.py --config env-3.json  
python agent.py --config env-5.json

---

#  Summary

Fully implements Wumpus agent with posterior, simulation, plan search, and server protocol.

