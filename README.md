# Beat Audit

A heartbeat classifier for day-long ECG recordings, plus a method that tells you how many
short strips a person must check before a patient's abnormal-beat percentage can be trusted,
with an honest error range.

**Research project. Not a medical device. Not for diagnosis.**

Status: project skeleton. No results have been measured yet.

## Set up

Needs Linux, an NVIDIA GPU, [uv](https://docs.astral.sh/uv) and Node.js.

```bash
make setup       # install Python packages
make preflight   # check tools, GPU, disk and network
make verify      # lint, type check and tests
make time-epoch  # time one training epoch on random data
```
