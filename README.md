# Artificial Worlds Lab · Settlement recovery

**When does a better-informed agent make a worse decision?** Three residents need to keep their village fed after a crossing breaks. They can repair the crossing or take a detour. The planner is identical in each run. What changes is the estimate of how reliable the crossing will be.

Across 24 matched worlds, the policy that kept updating its forecast missed **71 meals**. Freezing the estimate at the checkpoint reduced that count to **13**.

| Forecast supplied to the planner | Meals missed out of 1,656 | Worlds with a repair |
|---|---:|---:|
| Fixed | 17 | 19 |
| Updated with recent experience | 71 | 11 |
| Frozen at the checkpoint | 13 | 22 |

## See the decision

[Open the interactive replay](https://240ms.github.io/artificial-worlds-settlement-recovery/) or download [the offline version](replay.html?raw=true). Select **7206** and **Different decision**. After the failure, the updating policy estimates that a detour costs 3.75 units of work per unit of food. A repair costs 3.78. That small gap changes the route. Choose **Final outcome** to see the effect on meals.

## Reproduce the study

Use CPython 3.13.14 in a fresh virtual environment. From the repository root, run these commands.

```bash
python -m pip install --no-deps -r requirements.txt
python -m unittest discover -s tests -v
python -m artificial_worlds_lab.civilization.recovery_study
```

Pass the directory printed by the last command to the verifier, replacing PATH_TO_RUN below.

```bash
python -m artificial_worlds_lab.civilization.recovery_study --verify PATH_TO_RUN
```

The verifier reruns the experiment, compares the results and replay, and checks the schemas and contents of three Parquet tables with DuckDB. Expect **72 outcomes, 40,813 events and 29,664 decisions**. Add `--pilot` to the generation command for a smaller development run.

## Read the code

| Question | Entry point |
|---|---|
| Which evidence can each agent use? | [Policy and forecast updates](artificial_worlds_lab/civilization/recovery_policy.py) |
| What happens at a checkpoint? | [Trial construction and event accounting](artificial_worlds_lab/civilization/recovery_trials.py) |
| How do we know the groups are comparable? | [Matched histories and stratified bootstrap](artificial_worlds_lab/civilization/recovery_analysis.py) |
| Can the results be independently checked? | [Export and verification](artificial_worlds_lab/civilization/recovery_study.py) · [Regression tests](tests/test_civilization_recovery.py) |

## Interpretation

The updating policy missed 2.42 more meals per world than the frozen policy. A descriptive 95% paired bootstrap interval spans 1.38 to 3.63. The unit of resampling is a world within its layout family. The 1,656 meal opportunities per policy are correlated.

The study measures the consequences of feeding different estimates into a particular planner. A changed route can also change the evidence available for future updates. These results apply to the specified layouts, disturbance schedule and decision rule. They do not establish that learning is harmful in general.

This standalone research release contains the simulation code needed for this experiment, extracted from Artificial Worlds Lab. All inputs are synthetic. The larger project's parallel performance benchmarks are separate experiments.

[Experimental protocol](docs/project/settlement-recovery-protocol.md) · [Detailed results and SQL](docs/project/settlement-recovery-study.md)
