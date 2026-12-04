# Counterparts memory-generation harness (FrontierMemory)

The adapter is `agent.py` (`MemoryAgent`): its docstring has the generation command, the two auth options (a Claude
Code OAuth token or an API key, read from the host environment) and the trace layout. `driver/` runs inside the
memory-generation container; `atif.py` writes `agent/trajectory.json`; `evidence.py` prints a checked summary of a
finished or partial memory trial (`python3 evidence.py jobs/<memory job>`).

- **Checkpoints:** while reading, after each completed wave and at least every `checkpoint_min` (30) minutes, the
  store is snapshotted (sqlite backup) to `agent/counterparts/checkpoints/store/` and exported into `/memory`, swapped
  in only when valid. A crash, a timeout or a stop leaves the latest valid memory. SIGTERM to the pipeline makes a
  fast final export.
- **Never official:** `--ak probe=true` (a preflight: credential check and a sandbox self-test session, no memory)
  and `--ak resume_from=... --ak debug=true` (night and export on an earlier snapshot).

## License

This package is contributed under this repository's Apache-2.0 license. Counterparts itself is not included: setup
fetches it at one pinned commit from https://github.com/mlapeter/counterparts, where it stays under its own license
(Business Source License 1.1).
