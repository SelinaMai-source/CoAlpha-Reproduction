# CogAlpha · Search archive 03

This branch contains **one model-generated initial parent** from a bounded CSI300 search. It passed the code and logic reviews and the initial fitness threshold. The run stopped before child review. The final evolutionary pool was empty.

| Artifact | What to inspect |
|---|---|
| [Formula](factors.json) | `exhaustion_d`, daily OHLC, one observation, computed separately for each instrument at the close |
| [Trial and evaluation](parent-evidence.json) | Generation ID, bound reviews, raw and oriented training metrics, and partial out-of-period diagnostic |
| [Manifest](archive-manifest.json) | Source fingerprint, file digests and compatible reader |

For each security the raw value is (close + open − high − low) / (abs(close) + high − low + 1e−12). The training direction is −1. The standalone rolling Ridge evaluation has negative test Rank IC. This archive makes no claim of a successful full reproduction.

Use the main repository's `python -m coalpha verify-archive --archive ../archive-factor-v3` command with this branch checked out alongside it. The input for diagnostic computation is a date and instrument_id panel with open, high, low, close and a Boolean scope_member column.
