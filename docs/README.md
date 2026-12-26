# spule documentation

Task-oriented guides and references for spule. The [project README](../README.md) remains the entry point for supported models, installation, quick-start commands, and benchmark results.

| Guide | Use it for |
|---|---|
| [CLI reference](cli.md) | Subcommands, options, defaults, and environment variables |
| [HTTP API](api.md) | OpenAI-compatible requests, streaming, authentication, queues, and errors |
| [Architecture](architecture.md) | The Rust/C++ split, C ABI, model loading, and tensor parallelism |
| [Operation & troubleshooting](troubleshooting.md) | Diagnostics and solutions for startup, server, cache, and RDMA problems |
| [Development & testing](development.md) | Source builds, CPU-only tests, GPU tests, and model parity checks |

Unless a guide says otherwise, commands are run from the repository root. Examples use `build/rocm10`; substitute `build/rocm7` when using the ROCm 7.2.4 preset.
