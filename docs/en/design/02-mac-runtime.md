<!-- translation-of: docs/design/02-mac-runtime.md sha256:580317071f30bd703a4065f57fe22bd35a49a46293b334b41ccbaa68025abdfb -->
> English translation of [docs/design/02-mac-runtime.md](../../design/02-mac-runtime.md). The Japanese original is canonical; if they differ, the original is right.

# MacBook execution conditions and resource policy

> Split out of CLAUDE.md §3 (2026-11-14). Part of the canonical source of the purpose and constraints; the summary is in CLAUDE.md.

A path that completes on the CPU is mandatory. Apple Silicon arm64 is the primary target; for Intel Macs, compatibility of the CPU path is checked. Python starts from the 3.12 series; support for the OS, wheels and dependencies is confirmed in the initial tasks and then pinned. The machine model, RAM, macOS and free space are measured by `doctor` at run time.

| Profile | Assumed machine | Target total RSS of the Factory processes | Training and search limits | Use |
|---|---|---|---|---|
| `lite` | RAM 8 GiB or more | 2 GiB, 2 CPU threads | 1 training job, 10 min per trial, 3 trials and 30 min per request | Confirm the stages of the six cases on small samples |
| `standard` | RAM 16 GiB or more | 6 GiB, 4 CPU threads | 1 training job, 30 min per trial, 8 trials and 120 min per request | Standard data and comparative evaluation |
| `extended` | RAM 32 GiB or more | 10 GiB, 4 CPU threads | 1 training job, 60 min per trial, 12 trials and 240 min per request | Multiple seeds, additional verification of image transfer learning |

The numbers are initial design values that have not been measured. Before start-up, it checks whether memory for the OS and a minimum of 5 GiB of free space can be kept; if not, a smaller profile is chosen explicitly. For the first setup, 15 GiB of free space is recommended, including dependencies and the weight cache. The storage limit of `.factory` is 3/10/20 GiB respectively, and new runs are stopped before it is exceeded. External shared caches are not deleted without permission.

PyTorch MPS can be selected only when its availability and the target operations have been checked. A trial that failed on MPS is not silently continued as the same trial on the CPU. It is recorded as a new trial on the CPU. It is not assumed that PyTorch MPS can be passed transparently into an ordinary Linux container on the Mac; MPS training is done natively on macOS. [PyTorch MPS](https://docs.pytorch.org/docs/stable/notes/mps.html), [Docker's scope of GPU support](https://docs.docker.com/desktop/features/gpu/)

Training and load measurement are mutually exclusive, and six models are not kept running at all times. One case at a time, and at most two models (Blue/Green), are started. The default for deep learning is FP32, and the DataLoader workers start from 0. The thread counts of each library are also limited. Processing does not progress while the Mac is asleep, and continuous operation or HA is not guaranteed.

Claude Code is a local development client, but using the model requires communication with an external service. ML training, inference and records run locally, and the normal checks and the replay demo can be run without a connection to Claude. What is sent externally is limited to permitted code, specifications and anonymised aggregates; raw SMS, images, customer histories and evaluation labels are not put into prompts or tool output.

**Processes added in M7 (implemented, measured in Q05)**: the Temporal dev server (loopback), the pipeline worker, the management console (FastAPI), and the inference worker for asynchronous inference (`--jobs on`). In Q05 the sum of the peak RSS of the components was 883.2 MiB, 43.1% of the lite target (2 GiB). However, the measurement was at fixture scale, and MLflow, the router and the supervisor were not measured, so whether the whole Factory is within the target is not known (within the measured range there was no excess). If it does not fit, it does not silently continue; a revision of the budget is reported as a human decision. The measurement conditions are not changed to make the target pass ([ADR-0067](../../dev/adr/0067-m7-plan.md), [m7-results](../../dev/report/m7-results.md) chapters 2 and 7).
