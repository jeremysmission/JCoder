# Agent Evaluation Report

## Overall

| Metric | Value |
|--------|-------|
| Total questions | 20 |
| Passed | 16 |
| Pass rate | 80.0% |
| Avg score | 0.7364 |
| Min score | 0.2500 |
| Max score | 1.0000 |
| Avg latency | 6.935s |
| Avg tokens | 0 |

## Per Category

| Category | Count | Avg Score | Pass Rate |
|----------|-------|-----------|-----------|
| spatial_reasoning | 7 | 0.7653 | 71.4% |
| verbal_analogy | 7 | 0.6786 | 71.4% |
| word_problem | 6 | 0.7702 | 100.0% |

## Worst 5 Questions

- **iq_verbal_007**: 0.2500
- **iq_spatial_003**: 0.2500
- **iq_spatial_007**: 0.2500
- **iq_verbal_006**: 0.3333
- **iq_verbal_001**: 0.5000

## Failed Question Details

### iq_verbal_007 (score: 0.2500)

**Question:** Complete the analogy: Apocryphal is to Authenticity as Specious is to ___

**Subscores:** {'has_code': 0.0, 'has_correct_api': 0.25, 'has_imports': 1.0, 'is_runnable': 0.0, 'cites_source': 0.0, 'weighted_total': 0.25}

**Answer preview:** **Validity**

*Apocryphal* describes something of doubtful authenticity → it undermines **authenticity**.
*Specious* describes something that appears correct but is actually flawed → it undermines **validity**.

### iq_spatial_003 (score: 0.2500)

**Question:** You are facing North. You turn 90 degrees clockwise, then 180 degrees counterclockwise, then 45 degrees clockwise. What direction are you now facing? Just name the direction.

**Subscores:** {'has_code': 0.0, 'has_correct_api': 0.25, 'has_imports': 1.0, 'is_runnable': 0.0, 'cites_source': 0.0, 'weighted_total': 0.25}

**Answer preview:** Northwest.

### iq_spatial_007 (score: 0.2500)

**Question:** You have a solid sphere. You drill a cylindrical hole straight through the center. The hole is exactly 6 inches long (measured along the inside of the hole, not the drill bit length). What is the remaining volume of the sphere? Just give the answer in cubic inches, using pi.

**Subscores:** {'has_code': 0.0, 'has_correct_api': 0.25, 'has_imports': 1.0, 'is_runnable': 0.0, 'cites_source': 0.0, 'weighted_total': 0.25}

**Answer preview:** 36π cubic inches.

### iq_verbal_006 (score: 0.3333)

**Question:** Complete the analogy: Palimpsest is to Manuscript as Pentimento is to ___

**Subscores:** {'has_code': 0.0, 'has_correct_api': 0.3333333333333333, 'has_imports': 1.0, 'is_runnable': 0.0, 'cites_source': 0.0, 'weighted_total': 0.3333}

**Answer preview:** **Painting**.

A **palimpsest** is a manuscript where earlier text has been scraped off and written over, with traces of the original remaining. **Pentimento** is the same concept in painting — where earlier layers of paint become visible through the surface as the top layers become transparent over...

