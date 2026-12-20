# Character naming standard

Date: 2026-12-20. Applies to Anime Studio and Live2D Forge.

## The three dimensions

Every name now carries three separate facts:

| Dimension | Meaning | Example |
|---|---|---|
| **identity** | character family, stable forever | `knight_operator` |
| **artwork version** | which illustration, follows display V1..V5 | `v5` |
| **production revision** | which rig/build, the directory suffix / bundle sha | `rev6` (`knight_operator_v6`) |

**The V5/V6 clarification:** the flagship is `knight_operator_v6` = production
revision 6 = artwork v5 = display **V5**. The directory `knight_operator_v5` is a
*different build*: production revision 5 = artwork v4 = display **V4**.
`v6` never means artwork v6 - artwork versions stop at v5.

An exact production id always wins over an alias when resolving a name.

## Canonical characters

| Production id | Family | Artwork | Display | Revision | Aliases |
|---|---|---|---|---|---|
| `knight_operator` | knight_operator | v1 | KNIGHT Operator V1 | rev1 | `V1`, `knight_operator_v1`, `operator-v2-artwork` |
| `knight_operator_v3` | knight_operator | v2 | KNIGHT Operator V2 | rev3 | `V2`, `knight_operator_v2_display` |
| `knight_operator_v4` | knight_operator | v3 | KNIGHT Operator V3 | rev4 | `V3` |
| `knight_operator_v5` | knight_operator | v4 | KNIGHT Operator V4 | rev5 | `V4`, `knight_operator_v4_display` |
| `knight_operator_v6` | knight_operator | v5 | KNIGHT Operator V5 | rev6 | `V5`, `v5-flagship`, `v5-art`, `flagship`, `knight_operator_art5`, `v6` |
| `knight_operator_v5legacy` | knight_operator | v4 | KNIGHT Operator V4 (legacy candidate) | rev5-legacy | `v5legacy` |
| `claymore` | claymore | v1 | Claymore | rev1 |  |
| `second_char` | silver_engineer | v1 | Silver Engineer | rev1 | `silver_engineer` |
| `oc_celeste` | celeste | reference | Celeste (Forge reference) | forge-demo | `celeste` |

## Source picture migration

Canonical source names describe identity + artwork version. Old names are kept
as **hardlink aliases** (same bytes, no copy) so existing tools keep working.

| Old name | Canonical name | sha256 (prefix) | Status |
|---|---|---|---|
| `operator-v2-converted.png` | `knight_operator_art_v1.png` | `83b8761a50d8` | reused |
| `operator-v2.png` | `knight_operator_art_v1_raw.png` | `0f8795369118` | reused |
| `knight_operator_v3.png.png` | `knight_operator_art_v2.png` | `5ccbad7b1024` | reused |
| `knight_operator_v4.png` | `knight_operator_art_v3.png` | `6876bfce9d6f` | reused |
| `knight_operator_v5.png` | `knight_operator_art_v4.png` | `8b6d5305bd39` | reused |
| `v5_converted.png` | `knight_operator_art_v4_converted.png` | `8b6d5305bd39` | reused |
| `v6_converted.png` | `knight_operator_art_v5.png` | `41b46d439385` | reused |
| `v6.png` | `knight_operator_art_v5_raw.png` | `e8d188a64929` | reused |
| `Claymore.png` | `claymore_master_multiview.png` | `0c594718b1fd` | reused |

Mapping file: `naming/MIGRATION-2026-12-20.json` (recoverable, idempotent).

### Not migrated (no manifest reference; kept untouched)

- `v5.png` (present)
- `face_master.png` (present)
- `female-angels.webp` (present)

## What was deliberately not renamed

- Character output directories and `.k2d` bundle filenames: stage entries, the
  workspace routes, tests and external tools reference these ids. They are the
  stable production identity; renaming them would rebuild references for no
  artistic gain.
- Git history, historical k2d backups and original artwork contents.
- No rig was rebuilt and no texture regenerated for this migration.

## Where the standard is consumed

- `scripts/naming_registry.py` - registry build, alias resolver, migration.
- `workspace_server.py` - alias-aware routes (`/workspace/V5` resolves to the
  flagship) and library labels show display + revision + id.
- `production_sheets.py` / `character_compare.py` - display versions come from
  the registry.
- `studio/<id>/character.json` - each manifest has a `naming` block
  (family, artworkVersion, displayName, productionRevision, aliases).
- `forge-src/stage/manifest.json` - stage entries keep their ids, labels and
  k2d paths and now also carry the naming fields.
- `reports/visual-baselines.json` - legacy `version_map` kept; structured
  `naming` block added.

## Verification

```powershell
python scripts\naming_registry.py --resolve V5      # -> knight_operator_v6
python scripts\naming_registry.py --resolve knight_operator_v5  # -> itself (V4)
python scripts\naming_registry.py --audit
python -m pytest scripts\naming_registry_test.py -q
```
