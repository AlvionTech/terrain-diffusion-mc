# Terrain Diffusion MC — NeoForge builds (Minecraft 1.21.1)

These are the **same mod jars** as the Fabric release, made to load natively on a
**NeoForge** server/client through **Sinytra Connector** + **Forgified Fabric API**.
No NeoForge-specific source fork is needed — the only change required was relaxing the
mod's declared minimum Fabric Loader version (see "How this works" below), so a single
jar runs on both Fabric and NeoForge.

## What's in this folder

| Jar | ONNX execution provider | Use on |
|-----|-------------------------|--------|
| `terrain-diffusion-mc-2.2.0-cpu+1.21.1.jar`     | CPU (onnxruntime)         | Any OS, no GPU needed |
| `terrain-diffusion-mc-2.2.0-windows+1.21.1.jar` | DirectML (onnxruntime-dml)| Windows w/ any DX12 GPU |
| `terrain-diffusion-mc-2.2.0-cuda+1.21.1.jar`    | CUDA (onnxruntime_gpu)    | Linux/Windows w/ NVIDIA CUDA |

Pick **one** variant — do not install more than one at a time.

## Required companion mods (tested versions)

| Component | Version |
|-----------|---------|
| NeoForge                | **21.1.233** (1.21.1) |
| Sinytra Connector       | **2.0.0-beta.14+1.21.1** (bundles Fabric Loader 0.18.4) |
| Forgified Fabric API    | **0.116.7+2.2.4+1.21.1** |
| Chunky (optional, for pre-gen) | 1.4.23 |

## Install (server)

1. Install NeoForge 21.1.233 server.
2. Drop into `mods/`:
   - `connector.jar` (Sinytra Connector 2.0.0-beta.14)
   - `forgified-fabric-api-0.116.7+2.2.4+1.21.1.jar`
   - exactly **one** `terrain-diffusion-mc-*.jar` from this folder
3. In `server.properties` set the worldgen:
   ```
   level-type=terrain-diffusion-mc:terrain_diffusion
   ```
4. Configure inference in `config/terrain-diffusion-mc.properties` (created on first run),
   e.g. for the CPU jar:
   ```
   inference.device=cpu
   inference.offload_models=true
   ```
   For the CUDA jar use `inference.device=cuda`; for the DirectML jar `inference.device=dml`.
5. Start the server. On first launch the ONNX models (~2 GB) download from HuggingFace.

Client install is identical (NeoForge client + the same three mods in `mods/`).

## How this works (why no separate source build)

Sinytra Connector runs Fabric mods on NeoForge by bridging the mod loader and remapping
at runtime. The blocker was metadata, not code: Connector bundles **Fabric Loader 0.18.4**,
but the mod previously declared `fabricloader >=0.19.3`, so Connector refused to load it.

The fix is a single decoupled property in `gradle.properties`:

```
loader_version=0.19.3      # compile-time loader (Fabric dev env)
fabricloader_dep=0.16.0    # the minimum the mod *declares* it needs (in fabric.mod.json)
```

`fabric.mod.json` now requires `fabricloader >=0.16.0`, which Connector's 0.18.4 satisfies,
while the Fabric dev/run env still uses 0.19.3. The result is **one jar per variant that
loads on both Fabric and NeoForge** — these jars are byte-for-byte the Fabric jars.

All performance work (persistent ONNX sessions, freeing optimized-model bytes, tile-size
hoisting) is in the shared code, so NeoForge gets the same optimizations as Fabric.

## Benchmarks (Chunky square pre-gen, CPU variant, seed 12345)

Same machine, `inference.device=cpu`, `offload_models=true`, tile_size=256.

| Radius | Chunks | NeoForge (Connector) | Fabric (native) |
|--------|--------|----------------------|-----------------|
| 48     | 49     | 57.8 s               | 43.0 s          |
| 500    | 4225   | 233.3 s (3.89 min)   | 207.7 s (3.46 min) |

Both runs completed with **0 worldgen errors** and the persistent-CPU-session path active
(coarse/base/decoder all "loaded on CPU"). NeoForge is ~12–25% slower than native Fabric;
that gap is Sinytra Connector's runtime bridging/remap overhead, not the mod itself. If you
don't need NeoForge, the native Fabric jar is faster.

For reference, the CPU-optimization work cut native-Fabric generation ~20% vs the
unoptimized baseline (radius 500: 258.9 s → 207.7 s) and freed ~1 GB RSS by holding only
one model copy per session.
