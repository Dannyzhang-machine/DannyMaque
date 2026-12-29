# Mahjong experiments

These studies use the original experiment names. Start with the [training guide](../docs/training.md) for current build and model paths. Individual runs may require older opponents, simulation outputs or local replay datasets. Only the research code, configuration and selected method notes are included here.

| Question | Code |
|---|---|
| What information is visible to a player? | [Decision points](decisions.py), [reader](reader.py), [information](information.py), [replay studies](v12_reading/) |
| How do alternative decisions change the rest of a hand? | [Continuations](continuations.py), [endgame](endgame.py), [paired games](matches.py) |
| What changes when the opponent pool or scoring rule changes? | [Transfer](v6_transfer/), [composition](v8_composition/), [score sweep](v9_scoring/), [ladder](v13_ladder/) |
| How do policies compare across tables? | [Round robin](v14_elo/), [policy comparisons](v15_body/), [strategy space](v16_mahjong_space/) |
| Which rule changes affect payoffs? | [Controlled games](v3_rules/), [rule variants](v11_rules/), [nonlinear games](v17_nonlinear/), [predictions](v18_predict/), [targeting](v20_harm_price/) |
| How did the league change after round 35? | [Round 35](v21_pool_elo/), [round 150 comparison](v22_pool_elo150/) |

See also [analysis scripts](../reproduction/README.md) and [formal proofs](../theory/README.md). Filenames in the historical notes may refer to output archives kept separately.
