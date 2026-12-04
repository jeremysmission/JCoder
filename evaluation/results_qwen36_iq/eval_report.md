# Agent Evaluation Report

## Overall

| Metric | Value |
|--------|-------|
| Total questions | 20 |
| Passed | 11 |
| Pass rate | 55.0% |
| Avg score | 0.4732 |
| Min score | 0.0000 |
| Max score | 1.0000 |
| Avg latency | 90.716s |
| Avg tokens | 391 |

## Per Category

| Category | Count | Avg Score | Pass Rate |
|----------|-------|-----------|-----------|
| spatial_reasoning | 7 | 0.0000 | 0.0% |
| verbal_analogy | 7 | 0.7500 | 85.7% |
| word_problem | 6 | 0.7024 | 83.3% |

## Worst 5 Questions

- **iq_word_006**: 0.0000
- **iq_spatial_001**: 0.0000
- **iq_spatial_002**: 0.0000
- **iq_spatial_003**: 0.0000
- **iq_spatial_004**: 0.0000

## Failed Question Details

### iq_word_006 (score: 0.0000)

**Question:** You are in a room with two doors. One leads to freedom, the other to death. Two guards stand in front of the doors. One always tells the truth, one always lies, but you don't know which is which. You can ask one guard one question. What do you ask to find the door to freedom?

**Subscores:** {'has_code': 0.0, 'has_correct_api': 0.0, 'has_imports': 1.0, 'is_runnable': 0.0, 'cites_source': 0.0, 'weighted_total': 0.0}

**Answer preview:** [ERROR: timed out]

### iq_spatial_001 (score: 0.0000)

**Question:** If you fold a square piece of paper in half diagonally, what shape do you get? Just name the shape.

**Subscores:** {'has_code': 0.0, 'has_correct_api': 0.0, 'has_imports': 1.0, 'is_runnable': 0.0, 'cites_source': 0.0, 'weighted_total': 0.0}

**Answer preview:** [ERROR: timed out]

### iq_spatial_002 (score: 0.0000)

**Question:** A cube has 6 faces, 8 vertices, and how many edges? Just give the number.

**Subscores:** {'has_code': 0.0, 'has_correct_api': 0.0, 'has_imports': 1.0, 'is_runnable': 0.0, 'cites_source': 0.0, 'weighted_total': 0.0}

**Answer preview:** [ERROR: timed out]

### iq_spatial_003 (score: 0.0000)

**Question:** You are facing North. You turn 90 degrees clockwise, then 180 degrees counterclockwise, then 45 degrees clockwise. What direction are you now facing? Just name the direction.

**Subscores:** {'has_code': 0.0, 'has_correct_api': 0.0, 'has_imports': 1.0, 'is_runnable': 0.0, 'cites_source': 0.0, 'weighted_total': 0.0}

**Answer preview:** [ERROR: timed out]

### iq_spatial_004 (score: 0.0000)

**Question:** You have a 3x3x3 Rubik's cube made of 27 small cubes. If you paint the outside entirely red, how many small cubes have exactly one face painted red? Just give the number.

**Subscores:** {'has_code': 0.0, 'has_correct_api': 0.0, 'has_imports': 1.0, 'is_runnable': 0.0, 'cites_source': 0.0, 'weighted_total': 0.0}

**Answer preview:** [ERROR: timed out]

### iq_spatial_005 (score: 0.0000)

**Question:** If you cut a Mobius strip down the middle lengthwise, what do you get? Describe the result.

**Subscores:** {'has_code': 0.0, 'has_correct_api': 0.0, 'has_imports': 1.0, 'is_runnable': 0.0, 'cites_source': 0.0, 'weighted_total': 0.0}

**Answer preview:** [ERROR: timed out]

### iq_spatial_006 (score: 0.0000)

**Question:** A 4-dimensional hypercube (tesseract) has 16 vertices, 32 edges, 24 faces. How many 3D cubic cells does it have? Just give the number.

**Subscores:** {'has_code': 0.0, 'has_correct_api': 0.0, 'has_imports': 1.0, 'is_runnable': 0.0, 'cites_source': 0.0, 'weighted_total': 0.0}

**Answer preview:** [ERROR: timed out]

### iq_spatial_007 (score: 0.0000)

**Question:** You have a solid sphere. You drill a cylindrical hole straight through the center. The hole is exactly 6 inches long (measured along the inside of the hole, not the drill bit length). What is the remaining volume of the sphere? Just give the answer in cubic inches, using pi.

**Subscores:** {'has_code': 0.0, 'has_correct_api': 0.0, 'has_imports': 1.0, 'is_runnable': 0.0, 'cites_source': 0.0, 'weighted_total': 0.0}

**Answer preview:** [ERROR: timed out]

### iq_verbal_005 (score: 0.3333)

**Question:** Complete the analogy: Archipelago is to Islands as Mountain Range is to ___

**Subscores:** {'has_code': 1.0, 'has_correct_api': 0.3333333333333333, 'has_imports': 1.0, 'is_runnable': 1.0, 'cites_source': 1.0, 'weighted_total': 0.3333}

**Answer preview:** The answer is **Mountains**.

### Explanation
An **archipelago** is a group or chain of **islands**. Similarly, a **mountain range** is a group or chain of **mountains**.

*   **Archipelago** : **Islands** :: **Mountain Range** : **Mountains**

### Code Example (Python)
If you were modeling this rel...

