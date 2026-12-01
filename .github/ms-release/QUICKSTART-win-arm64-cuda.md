# Run MS models on an NVIDIA RTX Spark (N1X) or DGX Spark (Windows on ARM)

You need Windows 11 on ARM and the NVIDIA driver (preinstalled on RTX Spark machines). The CUDA, C++ and OpenMP runtime
libraries are in this zip.

## Run it

Open PowerShell in this folder and run the file you want. Every tier fits in an RTX Spark's or DGX Spark's memory.

Highest quality: **MS5**, 19.4 GB

```powershell
.\llama-server.exe -hf devvexus/Qwen3.8-27B-MS:MS5 --spec-type draft-mtp -c 32768 -np 1 --port 8080
```

**MS4.3**, 17.3 GB

```powershell
.\llama-server.exe -hf devvexus/Qwen3.8-27B-MS:MS4.3 --spec-type draft-mtp -c 32768 -np 1 --port 8080
```

Smallest and fastest: **MS2.7**, 10.6 GB

```powershell
.\llama-server.exe -hf devvexus/Qwen3.8-27B-MS:MS2.7 --spec-type draft-mtp -c 32768 -np 1 --port 8080
```

The first run downloads the file and the MTP file (0.3 GB) from Hugging Face into its cache; later runs start right away.
`-c 32768` gives a 32k-token context; every tier has room for much more on a Spark. `-np 1` serves one chat at a time: every extra parallel slot needs its own copy of the model's recurrent state, which can push layers off the GPU and slow generation down a lot. Then open **http://localhost:8080** for the chat page. Stop the server with Ctrl+C; run the same line to start it again.

Any other file by name: `-hf devvexus/Qwen3.8-27B-MS --hf-file MS3.7/Qwen3.8-27B-MS3.7.gguf` (MS3, MS3.5, MS3.7 and MS4
go this way). A .gguf you downloaded yourself: `-m <file>.gguf -md mtp-Qwen3.8-27B-MS.gguf --spec-type draft-mtp`.

## Images (optional)

The vision encoder, `vision/mmproj-Qwen3.8-27B-F16.gguf` (0.93 GB, F16), lets the model read images. `-hf` does not load
it by itself: add `--mmproj-url` with its address, or `--mmproj <file>` for a downloaded copy. It works with every MS file
and with MTP, and adds about 1.1-1.4 GiB of GPU memory when on (nothing when off). The vision encoder is not MS-encoded
and was not part of our evaluation; MS-encoding it is future work. For example:

```powershell
.\llama-server.exe -hf devvexus/Qwen3.8-27B-MS:MS5 --spec-type draft-mtp -c 32768 -np 1 --port 8080 --mmproj-url https://huggingface.co/devvexus/Qwen3.8-27B-MS/resolve/main/vision/mmproj-Qwen3.8-27B-F16.gguf
```

## MTP: faster answers, same model

`--spec-type draft-mtp` turns on the MTP file (0.3 GB): the model drafts a few tokens ahead and checks them in one step. One
MTP file works with every tier and adds about 1 GB of GPU memory while MTP is on (nothing when it is off). The model checks every drafted token: with greedy decoding the answers follow the answers without MTP almost
everywhere (99.9% same top token in our test). To run without it, leave out `--spec-type draft-mtp`.

## Use it in your apps

With the server running:

- **Claude Code:** `$env:ANTHROPIC_BASE_URL="http://localhost:8080"; $env:ANTHROPIC_AUTH_TOKEN="local"; claude` Claude Code's own prompt is large (about 24k tokens in our test with Claude Code 2.1.325), so give the server more context for it: `-c 49152` instead of `-c 32768` (with `-np 1`, MS2.7 still fits a 16 GB card whose GPU isn't busy with other apps).
- **OpenAI-compatible apps:** base URL `http://localhost:8080/v1`, any API key.
- **Apps that run llama.cpp themselves:** point them at this folder.
- **Terminal chat:** `.\llama-cli.exe -hf devvexus/Qwen3.8-27B-MS:MS2.7` (or the tag you picked)

## Thinking on or off

Qwen3.8 thinks before it answers, and the chat page shows that reasoning. For direct answers, add `--reasoning off`.

## Notes

- After the first run, you can add `--offline` so the server starts without checking Hugging Face; that check can take a few minutes.
- On Windows the first download may print 'failed to create symlink ... switching to degraded mode'; it is harmless: the Hugging Face cache just can't use symlinks, so updated files may take extra disk space.
- MS files need this engine (ms-llama.cpp, the MS fork of llama.cpp). Ollama, LM Studio and stock llama.cpp cannot load them.
- Since ms-v1.1 the engine also runs MS files of Qwen's mixture-of-experts models, such as Qwen3.6-35B-A3B. MS files made for
  ms-v1.1 (new MS type ids, per-expert widths) need ms-v1.1 or newer. `VERSION.txt` names the release and commit of this build.
- On RTX Spark and DGX Spark the engine uses the accuracy setting our published numbers were measured with (f32 sums) by default.
- If Windows SmartScreen warns about the downloaded program, choose "More info" and then "Run anyway".
- Not affiliated with or endorsed by NVIDIA.
- Other product names are trademarks of their owners, named only to describe compatibility.
