# Qwen4 on one or two B70s in v1.10.30

The release contains a Docker image archive, a SHA-256 checksum and an engine source archive. Model weights and drafters are downloaded separately. Existing W8A16 split and TP2 presets select the g64 engine. The one-card preset enables the prompt improvements. The g128 engine is selected explicitly.

## Load and run Swift

Download the image archive and its checksum from the GitHub release, then run these commands in their folder.

```bash
sha256sum -c grimoire-b70-v1.10.30.tar.gz.sha256
gunzip -c grimoire-b70-v1.10.30.tar.gz | docker load
```

Prepare the Swift checkpoint using `swift-download.py` with the included `swift-tree.json`, then `swift-repack.py` on the tower. The repacker requires NumPy and the original Qwen4 tokenizer under the tower paths it names. The downloaded directory must remain alongside the converted directory because the PLE files are symlinks. The converter verifies the integer codes and scales after repacking. Read its paths before using it on a different host.

This launch uses the tower's second B70. Change the PCI path to select another card. It requires the tower's converted Swift and DFlash directories.

```bash
docker run --rm --init --name grimoire-swift-one --stop-timeout 300 \
  -p 8018:8000 --shm-size=128m \
  --mount type=bind,src=/dev/dri/by-path/pci-0000:07:00.0-render,dst=/dev/dri/renderD128 \
  --device-cgroup-rule='c 226:* rwm' \
  -v /mnt/models:/mnt/models:ro \
  -v /mnt/models/Swift-Qwen4-35B-A3B-W4A16-AutoRound-xen-g128:/models/qwen4-xen:ro \
  -v /mnt/models/Qwen4-35B-A3B-DFlash2-incoai:/models/Qwen4-35B-A3B-DFlash2-incoai:ro \
  -e GRIMOIRE_QWEN4=1 -e GRIMOIRE_QWEN4_MODE=one -e GRIMOIRE_QWEN4_GROUP=128 \
  -e GRIMOIRE_QWEN4_PLE_RAM=0 -e XEN_PLE_DIR=/models/qwen4-xen \
  -e UR_L0_USM_RESIDENT=0x001 -e ZE_AFFINITY_MASK=0 \
  grimoire-b70:v1.10.30 server --context 1048576 --kv-pool-tokens 1048576
```

Since v1.10.30 the g128 engine reads the PLE n-gram table (~19 GiB) into host RAM when it starts (about 23 s), so the host needs about 20 GiB of free RAM. Before, prompts read the table from the drive: the first 64K prompt after a start ran 6,712 tokens/s instead of 10,252, and hosts with little free RAM stayed slow. Set `-e XEN_PLE_RAM=0` to read it from the drive as before. The one-card preset serves 4 requests at once and drafts with adaptive depth, draft cutting and draft trees again ([v1.10.30 measurements](RESULTS-1214.md)).

Keep the default group 64 when using the original g64 model or W8A16. W8A16 retains the existing [dual-card setup](../W8A16.md). The [expanded dual-card comparison](DUAL-W8A16.md) found no consistent TG regression. The earlier advice to retain a separate version for dual W8A16 is withdrawn.

## Build

The release's `grimoire-qwen4-source-v1.10.28.tar.gz` contains the complete engine source, including its licenses and Basalt attribution. The incremental patch here applies to engine commit `83a0b32f38dae0d7acedec249f9b5e9bb795615c`. It includes changes already present in that engine baseline through the complete source archive.

With Intel oneAPI and the engine dependencies installed, unpack the source archive and configure with `scripts/oneapi-env.sh`, CMake Release, `icpx`, SYCL target `spir64_gen` and device `bmg`. Build `xenithium-server` once with `-DXEN_W4_SGROUP=64` and once with `-DXEN_W4_SGROUP=128` in separate build directories. Copy the g64 executable and library to `xenithium-server` and `libxenithium_kernels_xl.so` in the Docker context. Copy the g128 pair to `swift128-server` and `swift128-xl.so`. Add the repository’s `qwen4-one.env`, `one-b70.env`, `grimoire-pp.patch`, `RESULTS.md`, the source archive and the repository's `docker-entrypoint.sh`. Run `docker build -f docker/Dockerfile.v1.10.28 -t grimoire-b70:v1.10.29 .` with the base v1.10.27 image loaded.

The [results](RESULTS.md) state the tested arithmetic, settings, accuracy checks and limitations. The checkpoint name W4A16 does not describe every arithmetic path in the Grimoire preset. The measured prefill uses W4A8 experts and W8A8 row-scaled dense projections. Test equality is relative to the same Grimoire settings.

The one-card preset also retains the measured fixed DFlash chain settings, with adaptive depth, draft cutting and draft trees disabled. Dual-card presets retain their existing settings.

v1.10.30 replaces only the g128 server (built with `grimoire-ple-ram-v1.10.30.patch`), the entrypoint and `qwen4-one.env`; build it from v1.10.29 with docker/Dockerfile.v1.10.30. The v1.10.29 image inherits the complete v1.10.28 runtime. Its Docker archive includes all required base layers. Users do not need to download or run another image version. The engine source archive is unchanged. To build v1.10.29 from an existing v1.10.28 base, add DUAL-W8A16.md to the build context and use docker/Dockerfile.v1.10.29.
