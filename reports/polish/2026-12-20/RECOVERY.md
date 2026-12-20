# V6 recovery index (2026-12-20)

The V6 rig and its experimental bundles are binary `.k2d` artifacts kept in
`outputs/studio/knight_operator_v6/` (gitignored). This index preserves
their identity and purpose; the tracked manifest records the history.

Current rig: `D:\ChatGPT-Work\knight\knight-2d-lab\outputs\studio\knight_operator_v6\knight_operator_v6.k2d` - sha `8e98119b2e` - 1599270 bytes

## Rollback bundles

| file | sha | bytes | mtime |
|---|---|---|---|
| `knight_operator_v6.k2d.pre_hairpolish_20261220_062626` | `7ddfbfe1aa` | 1602748 | 2026-12-20 06:01 |
| `knight_operator_v6.mouthinterior.k2d` | `7ddfbfe1aa` | 1602748 | 2026-12-20 06:01 |
| `knight_operator_v6.k2d.pre_mouthinterior_20261220_060102` | `ce34db5ed0` | 1602618 | 2026-12-20 05:58 |
| `knight_operator_v6.hairpolished.k2d` | `37baac764f` | 1601740 | 2026-12-20 04:47 |
| `knight_operator_v6.k2d.pre_mouthinterior_20261220_055835` | `37baac764f` | 1601740 | 2026-12-20 04:47 |
| `knight_operator_v6.k2d.pre_hairpolish_20261220_051740` | `a3499348b6` | 1445600 | 2026-12-20 02:30 |

## Manifest history (tracked)

- `2026-12-20 02:04:10` **init** art=D:\ChatGPT-Work\knight\knight-2d-lab\outputs\studio\knight_operator_v6\art.png origin=inputs\v6_converted.png
- `2026-12-20 02:04:26` **prep** file=D:\ChatGPT-Work\knight\knight-2d-lab\outputs\studio\knight_operator_v6\rgba.png
- `2026-12-20 02:24:42` **decompose** profile=balanced device=alonso total_sec=1142.9 cache=off structure_opt=False
- `2026-12-20 02:28:04` **open_mouth** 
- `2026-12-20 02:28:59` **rig** k2d=D:\ChatGPT-Work\knight\knight-2d-lab\outputs\studio\knight_operator_v6\knight_operator_v6.k2d sha256=0e176d50ac cache=off identical_sha=False
- `2026-12-20` **hybrid_bundle_patch** kept=True
- `2026-12-20 02:30:22` **register** 
- `20261220_051740` **hair_polish** mode=partial compare=False iou=0.9882
- `2026-12-20 05:18:11` **register** 
- `20261220_055835` **mouth_interior** sha256=ce34db5ed0
- `2026-12-20 05:58:38` **register** 
- `20261220_060102` **mouth_interior** sha256=7ddfbfe1aa
- `2026-12-20 06:01:03` **register** 
- `20261220_062626` **hair_polish** mode=partial compare=False iou=0.9882
- `2026-12-20 06:26:28` **register** 

## Experimental comparison runs (local, gitignored)

- `D:\ChatGPT-Work\knight\knight-2d-lab\outputs\studio\knight_operator_v6\hair_gen_compare` - 59 entries
- `D:\ChatGPT-Work\knight\knight-2d-lab\outputs\studio\knight_operator_v6\polish_bench` - 26 entries
- `D:\ChatGPT-Work\knight\knight-2d-lab\outputs\studio\knight_operator_v6\hair_polish` - 65 entries
- `D:\ChatGPT-Work\knight\knight-2d-lab\outputs\studio\knight_operator_v6\mouth_interior` - 12 entries
- `D:\ChatGPT-Work\knight\knight-2d-lab\outputs\studio\knight_operator_v6\p2l_diag` - 23 entries
- `D:\ChatGPT-Work\knight\knight-2d-lab\outputs\studio\knight_operator_v6\hybrid` - 186 entries

Curated review copies of the most important comparisons are tracked in
`reports/polish/2026-12-20/` so they survive outside this machine.
