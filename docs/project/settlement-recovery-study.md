# When learning made a settlement miss more meals

Artificial Worlds Lab tests decisions in a simulated village by letting matched copies of its history continue under different policies. In this experiment, three residents had to keep eating after their original builder died and a public crossing failed.

**The policy that kept learning missed 71 meals.** The fixed policy missed 17 and a policy that froze its earlier experience missed 13. Each policy had 1,656 scheduled meal slots across 24 reserved worlds. The updating policy missed more meals than fixed on 13 maps and tied on 11. All 72 checkpoint residents in each condition survived the measurement window.

## A decision you can inspect

Open the offline report and choose **Different decision** in seed **7206**. At tick 76, residents 2 and 3 face the same local alternatives in the fixed and updating histories. After observing the plate failure at tick 53, their private estimate of bridge-trip reliability fell to about 53%. The fixed policy estimates 75%. The updating policy ranks the ford just ahead of fitting the plate, at 3.75 versus 3.78 predicted work units per food unit.

Resident 2 under the fixed policy fits the original part at tick 78, after the founder died at tick 52. This restores the route and the village finishes the window with all 69 meal slots filled. The village with the updating forecast leaves the plate loose, gathers 37 food units versus 56 and misses 13 meals. The comparison with a frozen estimate records three missed meals on the same layout. Seed 7102 is a useful check on generality. Fixed and updating tie there with five missed meals, and frozen fills every slot.

## Results across all reserved worlds

| Policy | Missed meals / 1,656 | Work units | Food gathered | Repairs | Worlds with a repair |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed forecast | 17 | 4,890 | 1,419 | 59 | 19 |
| Updating private forecast | 71 | 4,823 | 1,205 | 15 | 11 |
| Frozen private forecast | 13 | 4,916 | 1,434 | 79 | 22 |

The updating forecast saved 67 units of work versus fixed while missing 54 additional meals. The average difference was **2.25 additional missed meals per world** for updating versus fixed, with a descriptive paired 95% interval of **1.17 to 3.54**. Against frozen it was **2.42 additional missed meals per world**, with an interval of **1.38 to 3.63**. The bootstrap resamples worlds within the three controlled bypass families. See the [frozen protocol](settlement-recovery-protocol.md).

## What the engineering makes testable

- **One physical state and one timing loop.** The plate provides the walkable deck through the coupled terrain resolver. The settlement engine still owns movement, life, meals, food gathering, depletion and renewal. The event ledger reconciles stocks every tick.
- **Matched history.** A fixed policy drives the common prefix while private forecasts observe the same outcomes. At the checkpoint, the three branches run fixed, updating, or frozen predictions. The verifier checks exact equality of the common prefix and matching meal denominators.
- **Evidence from action to result.** A run identity links the outcome table, ordered action decisions, option estimates and physical events. The offline report opens directly on the same intervention or decision in both histories.

The result applies to this recency rule, cost model, time horizon and family of 12 × 12 layouts. The plate, shelter and first fit are supplied, and environmental disturbances are prescribed. The comparison holds the planner fixed and measures the joint effect of feeding it these forecasts, including decisions that give an agent fewer chances to gather new evidence. Spatial crowding and load-bearing interactions follow the simplified settlement model. Relocation, knowledge transfer between generations, and comparisons with an option-value learner or neural policy remain open.

## Reproduce the evidence

Use the repository's pinned runtime and dependencies.

```text
python -m artificial_worlds_lab.civilization.recovery_study
python -m artificial_worlds_lab.civilization.recovery_study --verify <printed-directory>
```

Open `index.html` in the printed directory. The reserved report includes 72 run outcomes, the ordered event and decision tables, the paired differences and selected synchronized replays. Use `--pilot` for the separate development panel. The verifier regenerates the values and the HTML and compares the Parquet schemas and rows.

```sql
SELECT family, seed,
       max(missed_meals) FILTER (WHERE mode = 'fixed') AS fixed,
       max(missed_meals) FILTER (WHERE mode = 'learned') AS updating,
       max(missed_meals) FILTER (WHERE mode = 'frozen') AS frozen
FROM read_parquet('outcomes.parquet')
GROUP BY family, seed
ORDER BY family, seed;
```

## Learning checkpoint

In seed 7206, look up Resident 2 at tick 76. Explain why the bridge decision changes before any new physical action changes that world. Then compare the 67 work units saved with the 54 additional missed meals and explain what selecting a policy by work alone would hide.
