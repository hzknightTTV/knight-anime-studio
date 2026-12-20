# PSD2Live 4.0.0 - evaluation and integration (2026-12-20)

Source: <https://github.com/tsunehimatoi/psd2live> (GPL-3.0 app; the
`p2l-runtime`, `format-model`, `format-eval`, `format-compile` and most export
targets are MIT - see the repo's license table). Upstream: v4.0.0, released
2026-12-20, commit `1e7d879`.

## 1. Installation (verified)

| Item | Value |
|---|---|
| Package | `PSD2Live-4.0.0-windows-x64-headless.zip` (self-contained runtime, no Java 25 needed) |
| Location | `D:\ChatGPT-Work\Tools\psd2live\PSD2Live-headless` |
| SHA-256 | `fcea707bcf7aedbfb7f368e58db21e53f82b96fc26dd82cae23be81c43886bab` - matches the release `SHA256SUMS.txt` |
| Entry | `bin\psd2live-headless.bat` |

The cross-platform fat JAR needs Java 25; this machine has Java 17, so the
headless bundle with its bundled runtime is the correct artifact. The desktop
portable ZIP remains an option if the GUI canvas is ever wanted.

## 2. MCP integration (verified)

- Headless daemon: `server start --daemon --profile full --scope all`
  (full tool profile = flat shape: one tool per operation, exact schemas).
- OpenCode entry in `~/.config/opencode/opencode.json`:
  `cmd.exe /c ...\bin\psd2live-headless.bat mcp stdio --shape flat --scope all`.
- Local authentication is automatic: the daemon publishes its bearer token in
  `~/.psd2live/instances`; the stdio bridge reads it. The token is never
  committed or printed.
- Tool discovery: a JSON-RPC probe over stdio returned
  `serverInfo psd2live 4.0.0` and **379 tools**. The session also received the
  live `psd2live` namespace after the config entry was written.

## 3. Capability evaluation (against our Forge pipeline and Celeste)

| Capability | PSD2Live | Our existing implementation | Verdict |
|---|---|---|---|
| PSD ingestion + semantic layer handling | auto-classifies CN/EN/JP/KR layer names, roles (face, eyewhite, irides, eyelash, front/back hair, headwear...) | See-through decomposition + `layer_semantics` | PSD2Live reads our assembled PSDs correctly (25 layers from Claymore's Forge PSD) |
| Automatic rigging | full VTS-standard rig on import: 86 parameters, 28 deformers, 26 meshes, see-through bangs, face deformers, eye gaze and iris retention | Forge rig (31 layers for Claymore) + stage animation | **Substantially richer automatic rig** |
| Mesh generation/deformation | adaptive streamline meshing, warp/rotation deformers, Bezier controls, topology ops | Forge meshes + stage deformers | Comparable; PSD2Live exposes far more editing operations |
| Facial animation | blink, eye jelly, smile, brow Y, mouth A/I/U/E/O blend shapes, jaw, cheek puff | stage blink/mouth/expression curves + our semantic layers | **PSD2Live generates more expression parameters automatically** |
| Eye tracking / blinking | EyeBallX/Y, eye-open with bounce physics, iris 2D retention | stage eye curves | PSD2Live wins on generated structure |
| Mouth articulation | 8 mouth blend shapes + corners + funnel + press + jaw; Talk motion | mouth atlas + visemes | PSD2Live wins on parameter vocabulary |
| Hair physics | 4 generated hair chains (front + 3 back) with 26 pendulum groups, arm swing, bust, breath, eye bounce, mouth spring | stage-side physics (no generated groups) | **New capability we do not have** |
| Body movement / idle | Idle (12 s), Nod, Shake, Blink, Talk motions generated | stage idle/motions | Comparable |
| Export | moc3/cmo3/vtube/p2lrt/web/spine/dragonbones/gltf/unity/PSD/GIF/MP4/PNG sequence |
| Rendering | `view_render_model`, `view_render_poses`, `view_render_motion` |

## 4. Verification performed on Claymore

Imported `outputs/studio/claymore/forge_work/claymore.psd`:

- project created: `25 layers`, canvas 2048x2048;
- rest render and a 9-pose sheet (neutral, blink, half blink, mouth A/O/I,
  AngleX +30/-30, AngleY +20) rendered correctly - the blink and head-turn
  visibly deform;
- an edit (create + delete a motion clip) committed as history nodes with
  advancing state (`:1:0 -> :1:1 -> :1:2`);
- project saved as `claymore.psd2live`;
- exports: **`moc3` completed** (moc3 + model3/q2 physics + texture), **PNG
  sequence completed**; **`p2lrt` and `web` failed** with
  `invalid_argument: Unknown parameter: ParamBrowLAngle` - an upstream export
  defect on its own generated parameter set, not a configuration error.

Honest summary: inspection, editing, rendering and two export targets verified;
the runtime export target is blocked by an upstream bug.

## 5. What we adopt

1. **Hair physics and facial parameter vocabulary as a reference design.** Its
   auto-generated hair chains (segments with per-chain parameters) and mouth
   blend-shape set are the structural target our K2D rigs lack. We do not
   replace the Forge stage; we use PSD2Live to *generate and inspect* candidate
   rigs and export them for comparison.
2. **A second opinion for rig structure**: importing the same PSD into both
   pipelines gives an independent mesh/parameter inventory.
3. **Export path**: `moc3` gives us a Cubism-compatible artifact for external
   tools; `p2lrt` is blocked upstream until fixed.

What we do not adopt: its canvas/atlas as our production texture source - our
K2D bundle plus the stage remains the delivery path, and the p2lrt export
defect means it cannot be the runtime yet.

## 6. Coordination

- SCULTA shares the same MCP/agent infrastructure; the install path and the
  full-profile MCP entry are reusable for it.
- Recorded in MNEMOSYNE as a decision record with the verified facts above.
