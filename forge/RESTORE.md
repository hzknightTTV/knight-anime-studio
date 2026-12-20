# Recovering `forge-src/` on another machine

`forge-src/` is a local clone of [pengx17/live2d-forge](https://github.com/pengx17/live2d-forge)
plus KNIGHT's stage/QA modifications.  It is gitignored in this lab, so the
tracked overlay in `forge/` is the recovery source:

| Overlay | Contents |
|---|---|
| `FORGE-STATE.json` | upstream URL, pinned commit, local HEAD, binary hash, toolchain pin |
| `patches/0001-local-stage-and-qa.patch` | every tracked local modification (stage JS, manifest, QA scripts) |
| `archive/` | untracked assets the stage needs: archived probe bundles, voice-track JSON, QA scripts and QA page |
| `MANIFEST.json` | sha256 + size of every archived file |

## Restore

```powershell
cd D:\ChatGPT-Work\knight\knight-2d-lab
powershell -File forge\restore_forge.ps1            # clone + patch + archive
powershell -File forge\restore_forge.ps1 -Build     # also rebuild live2d-forge.exe
```

The script clones the pinned upstream commit, applies the patch, copies the
archive back, and verifies every hash against `MANIFEST.json`.  Building the
binary needs the MinGW/Pion toolchain described in `BUILD.md`; without it the
restored source is still complete and the previously built binary can be
copied in separately.

Voice `.wav` files and `live2d-forge.exe.bak-20261219` are intentionally not
archived: the WAVs regenerate with `scripts/make_voice_track.py`, and the old
binary is a local rollback artifact, not a source input.

## Refresh after changing forge-src

```powershell
python scripts\forge_capture.py
python scripts\forge_capture.py --verify
```
