# ALONSO access - verified working method (2026-12-20)

Canonical address and authentication for the ALONSO workstation. **No key
material, token or credential is stored in this repository.**

## Verified connection

```powershell
ssh -o BatchMode=yes -o ConnectTimeout=8 1@100.70.231.35 "echo OK"
# -> OK
```

- **Host:** `1@100.70.231.35` (Tailscale). This is the address hard-coded in
  `scripts/studio.py` (`ALONSO`).
- **Authentication:** the existing OpenSSH default identity / agent on
  HZKNIGHT. No new key was generated and nothing was copied.
- **Not ALONSO:** `100.100.107.71` is HZKNIGHT's own Tailscale address (the
  NATS host). Using it as ALONSO gives "Permission denied (publickey)" even
  though ALONSO is online - that was the earlier false alarm.
- **`~/.ssh` is ACL-restricted** on HZKNIGHT; agents must use `ssh`/`scp`
  directly and must not try to read or rewrite the key directory.

## Remote layout

| What | Path |
|---|---|
| Lab root | `C:\Users\1\knight-anime-studio` |
| CUDA env | `C:\Users\1\knight-anime-studio\env-cuda\Scripts\python.exe` |
| Worker jobs | `C:\Users\1\knight-anime-studio\studio\_worker\jobs` |
| Worker task | `KnightDecomposeWorker` (scheduled task) |

## Verified GPU state (2026-12-20)

```
0, NVIDIA GeForce RTX 2060, 12288 MiB total, 12061 MiB free, 0%
1, NVIDIA GeForce RTX 4060,  8188 MiB total,  5992 MiB free, 0%
torch 2.8.0+cu128  cuda True
torch device order: 0 = RTX 4060, 1 = RTX 2060
```

nvidia-smi order and CUDA order disagree: resolve the 12 GB card by a torch
probe (`studio.alonso_cuda_index()`), never by nvidia-smi index.

## Running scripts remotely

Use stdin, not nested quotes:

```powershell
$script = @'
nvidia-smi --query-gpu=index,name,memory.free --format=csv,noheader
'@
$script | ssh -o BatchMode=yes 1@100.70.231.35 "powershell -NoProfile -Command -"
```

File transfer:

```powershell
scp -q local.png 1@100.70.231.35:C:/Users/1/knight-anime-studio/studio/<id>/in/
scp -q -r 1@100.70.231.35:C:/Users/1/knight-anime-studio/studio/<id>/out ./outputs/
```

## Scheduler / heavy workloads

- `python scripts/studio.py decompose <id> --device auto` ranks the fleet and
  applies the owner policy (ALONSO RTX 2060 for the 10.4 GB full pass; the RX
  6700 XT is excluded unless `--device local`).
- The persistent worker is started/stopped with `studio.py worker start|stop`
  (Windows scheduled task, survives SSH sessions).
- NATS job fabric: `scripts/nats_bridge.py` and `scripts/nats_jobs.py`
  (server `nats://127.0.0.1:4222`, token from the per-machine token file).
- GPU work on this machine is serialized with HYDRA leases
  (`%LOCALAPPDATA%\KNIGHT\gpu-leases`) for local work; ALONSO jobs use the
  worker's own `worker.lock`.

## Coordination

Connectivity status is announced on NATS. Recovery notices use
`knight.events.connectivity.alonso.*`; media/model availability uses
`knight.events.hydra.media.>` and `polish.capabilities.available`.
Publish with `scripts/nats_notify.py`.

## Rules

- Reuse this address and the existing identity. Do not regenerate keys,
  change network configuration or restart ALONSO services to "fix" access.
- If `ssh` fails, first check the address, then `Test-NetConnection
  <host> -Port 22`, then coordinate with the connectivity recovery session
  over NATS. Report the error, not credentials.
