# Literature Review & Methodological Lineage

This document maps the academic literature behind **Expected Points (EP) for Basketball (`expected-points-for-basketball`)**, tracing how foundational NBA spatial tracking papers inspired soccer pitch control and how modern spatial modeling informs every component of this package.

---

## 1. The Foundational Harvard / Bornn NBA Tracking Trio (2014-2016)

1. **Miller, Bornn, Adams & Goldsberry (2014)** - *"Factorized Point Process Intensities: A Spatial Analysis of Professional Basketball"* (ICML 2014)
   - **Core idea:** Models NBA shot charts as Log-Gaussian Cox Processes and applies Non-Negative Matrix Factorization (NMF) to decompose player spatial shooting habits into low-dimensional spatial bases so sparse court locations borrow strength from correlated zones.
   - **How I leverage & test it (`priors.py`, `metrics.py`):** I implement both NMF (`nmf5`, `nmf8`) and Direct Exogenous Empirical Bayes (`FT%`, `3PAr`, `RimAr`, `C&S share`, `log 3PA/g`) across 283 leave-out games, benchmarking all prior variants via paired-bootstrap 10-fold leave-one-game-out CV.

2. **Cervone, D'Amour, Bornn & Goldsberry (2014 SSAC; 2016 JASA)** - *"POINTWISE: Predicting Points and Valuing Decisions in Real Time with NBA Optical Tracking Data"* / *"A Multiresolution Stochastic Process Model for Predicting Basketball Possession Outcomes"*
   - **Core idea:** Introduced **Expected Possession Value (EPV)**, assigning continuous expected points at every frame of a possession to credit passes, holds, and off-ball decisions beyond box-score assists.
   - **How I leverage it (`xpts.py`, `metrics.py`):** Rather than collapsing a possession into one scalar EPV, I decompose **Team EP = sum_i (Individual EP_i x Next-Shot Probability_i)** across all five offensive players every frame.

3. **Franks, Miller, Bornn & Goldsberry (2015 AOAS / SSAC)** - *"Characterizing the Spatial Structure of Defensive Skill in Professional Basketball (Counterpoints)"*
   - **Core idea:** Demonstrated that basketball defense separates into two distinct, weakly correlated axes: **Shot Suppression** (eliminating open looks through positioning and closeouts) vs. **Shot Contest** (lowering opponent efficiency on shots taken).
   - **How I leverage it (`metrics.py`):** I separate defensive evaluation into closeout value (in-flight and post-catch EP erased minus blowby risk) and shot-contest dPOE, replicating Counterpoints' orthogonality in Liga ACB.

---

## 2. The Soccer Spatial Bridge & Voronoi Ownership (1996-2021)

4. **Voronoi (1908)** & **Taki, Hasegawa & Fukumura (1996, IEEE ICIP)** - *"Development of Motion Analysis System for Quantitative Evaluation of Teamwork in Soccer Games"*
   - **Core idea:** Introduced Voronoi tessellations and motion-aware "dominant regions" to partition the playing surface by which player can reach each coordinate first.
   - **How I leverage it (`xpts.py`, `viz.py`):** Dotted Voronoi lines divide live offensive ownership across the five players on the half-court.

5. **Spearman, Basye, Dick, Hotovy & Pop (2017 SSAC)** & **Spearman (2018 SSAC)** - *"Physics-Based Modeling of Pass Probabilities in Soccer"* / *"Beyond Expected Goals"*
   - **Core idea:** Formulated physics-based arrival-time Pitch Control (ball flight time + player reaction lag + sprint speed) and Off-Ball Scoring Opportunity (OBSO).
   - **How I leverage it (`closeout.py`):** Instead of borrowing soccer constants, I fit pass flight time (with 3D ball height), pass completion, and individualized player reaction/change-of-direction times and closing speeds empirically on SkillCorner ACB tracking data.

6. **Fernandez & Bornn (2018 SSAC)** - *"Wide Open Spaces: A Statistical Technique for Measuring Space Creation in Professional Soccer"*
   - **Core idea:** Introduced continuous velocity-aware spatial influence surfaces to value off-ball space creation.
   - **How I leverage it (`xpts.py`, `viz.py`):** I project physics-reachable floor space across every `(x, y)` coordinate on the basketball half-court weighted by player-specific shooting value and arrival physics.

7. **Fernandez, Bornn & Cervone (2019 SSAC; 2021 Machine Learning)** - *"Decomposing the Immeasurable Sport: A Deep Learning Expected Possession Value Framework for Soccer"*
   - **Core idea:** Unified EPV across pass, drive, and shot value surfaces for coaches.

---

## 3. Basketball Spatial, 3D & Allocative Literature (2014-2026)

| Paper | Venue | Core Contribution | Relevance to `expected-points-for-basketball` |
|---|---|---|---|
| **Shortridge, Goldsberry & Adams (2014)** - *Creating Space to Shoot* | JQAS | Continuous kernel-smoothed spatial relative FG% surfaces | Motivates smooth 2PT/3PT spatial prior blending while preserving the 3PT arc cliff |
| **Chang, Maheswaran, Su et al. (2014)** - *Quantifying Shot Quality in the NBA* | MIT SSAC | Effective Shot Quality (ESQ) separating shot difficulty from shooting skill | Parallels player-agnostic vs. player-prior POE decomposition |
| **McQueen, Wiens & Guttag (2014)** & **McIntyre et al. (2016)** | MIT SSAC | Automated ball-screen detection & defensive PnR coverage classification | Motivates PnR coverage analysis (`switch`, `show`, `soft`) across direct and secondary picks |
| **Wu & Bornn (2018)** - *Modeling Offensive Player Movement* | Am. Stat. | Blueprint for 25 Hz optical basketball tracking pipelines | Guides orientation normalization, velocity computation, and frame-level feature design |
| **Sicilia, Pelechrinis & Goldsberry (2019)** - *DeepHoops* | KDD | Spatio-temporal valuation of basketball micro-actions (screens, cuts, passes) | Motivates valuing secondary screens and off-ball actions via live EP changes |
| **Daly-Grafstein & Bornn (2019 JQAS; 2020 JSA)** - *Rao-Blackwellizing FG%* & *3D Shot Trajectories* | JQAS / JSA | Variance-reduced shooting estimators & perimeter defensive impact on 3D shot arc | Directly informs 3D ball-height usage and replicated in `evaluate_shot_arc_closeout` |
| **Sandholtz, Mortensen & Bornn (2020)** - *Measuring Spatial Allocative Efficiency in Basketball* (circulated 2019) | JQAS | Bayesian hierarchical spatial FG% model measuring lineup shot-allocation efficiency and opportunity cost | Directly informs 8-zone Bayesian shooting baselines and passing vision gap |
| **Sandholtz & Bornn (2020)** - *MDPs with Dynamic Transition Probabilities* | AOAS | Evaluates team shot-allocation policy against optimal spatial baselines | Connects to shot capture ratio and passing decision metrics |
| **Terner & Franks (2021)** - *Modeling Player and Team Performance in Basketball* | Annu. Rev. Stat. | Synthesis of spatial tracking, shrinkage priors, and EPV limitations | Frames honest sample-size discipline (10-game tracking vs. 283-game priors) |
| **Supola, Hoch & Baca (2023)** - *Modeling the Formation of Defensive Gaps in Basketball* | PLoS ONE | Tree-based tracking model identifying spatial gaps created on teammate drives for off-ball cuts | Connects to drive paint-collapse creation and off-ball cut valuation |
| **Kono & Fujii (2024)** - *Mathematical Models for Off-Ball Scoring Prediction in Basketball* (arXiv:2406.08749) | MLSA / arXiv | Adapts soccer Pitch Control / OBSO to basketball (`BMOS` / `BIMOS`) with role-level kinematics and 2D interception | Key basketball spatial baseline extended here with per-player Empirical Bayes speeds, 3D ball height, and player-specific 8-zone priors |
| **Blommesteyn (2026)** - *Holes in the Defense: A Geometric Currency for Basketball Advantage* (`lukeblom.fyi`) | Open Research | Probabilistic arrival-time advantage surface multiplied by baseline open-shot expected points on SkillCorner ACB data | Closest recent spatial currency baseline; extended here with individualized shooting priors, per-defender closeout physics, 3D ball-height lob diagnostics, and 5-player next-shot Team EP decomposition |
| **Barron, Sitaraman & Arias** - *Density-Functional Fluctuation Theory (DFFT) & Player Gravity* | MIT SSAC | Physics-based deconfounding of teammate spacing to isolate shooter gravity | Implemented in `evaluate_offball_gravity` and noted as a future-work extension |
