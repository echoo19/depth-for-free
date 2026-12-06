# The interactive

The leaderboard and model dashboards from the top of the post. `#/` is the leaderboard and `#/model/<id>` is one model (`A`, `B`, `C`, `D`, `E`, `C_gate_only`).

```sh
pnpm install
pnpm build    # writes dist/
pnpm test
```

`src/data.json` is checked in. It holds the rounded numbers and per-token values the page shows, taken from `results/`.
