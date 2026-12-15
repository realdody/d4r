# d3daco: preset K's HIP layers as D3D12 pipelines

`d3daco` runs preset K's native HIP layer kernels (`engine/k/hipnet.bin`, `hip/*.hsaco`) as D3D12 compute pipelines
recorded into the game's own command list, between the engine's front and back stages. There is no HIP runtime, no
second queue, no fence or flag hand-off and no command-list split (d3dhip needs all of them; a failed split is what
made d3dhip fall back to the DXIL network).

## How

AMD's D3D12 driver extension (`amdxc64.dll`, `IAmdExtD3DDevice5::CreateComputePipelineFromElf`) creates a compute
pipeline from a PAL ELF. `engine/d3d12/aco_net_d3d12.cpp` builds one per HIP kernel, the way dlssg-to-xefg's AcoPal does
for ACO kernels (OpenRR's NRPAL records):

1. `vkhip::Module` (engine/vkhip) parses the code object: `.text`, the kernel descriptors, and the data image
   (`.rodata`/`.data`/`.bss`, which the kernels reach PC-relative; the `s_getpc` triples are rewritten to the address of a
   D3D12 buffer holding that image).
2. The NRPAL003 record carries the code behind a branch to the entry, the descriptor's rsrc1/2/3, the LDS size and the
   workgroup dimensions, and maps the kernarg pointer (`s[0:1]`) to user data entries 4 and 5.
3. The record is spliced into the PAL container AMD's Vulkan driver compiles from a tiny template
   (`aco_template.h`; `aco_pal_binary.h` is OpenRR's splice, MIT), with a prologue moving the user data where the kernel
   expects it.
4. Root signature: one root UAV. Each dispatch's root descriptor is its 176-byte parameter block (`hip_net.cpp`'s
   `LayerParamsK`), in a device buffer written once. The kernels reach weights, activations, tokens and head by GPU
   address.

Preset K has 11 layers: 14 dispatches (the bottleneck layer's post phases) and 8 window phases, one per evaluation. The
weight images (each layer's `prep` kernel) are built at creation on a queue of its own.

## Use

On by default for preset K on RDNA3 in the fast set when the model folder has `hipnet.bin`; falls through to d3dhip, then the
DXIL network, when anything is missing (`d4r_nvngx.log`: `engine backend (D3D12, d3daco): ...`).

- `D4R_D3DACO_K=0` never, `1` on any RDNA3 GPU even with `PreferAccuracy`, `2` (default) auto.
- gfx11 only (the code objects' machine is checked against the GPU); kernels must not spill (no scratch).
- Needs AMD's Vulkan driver at creation (the container) and `amdxc64.dll`'s extension.

## Checks (RX 7800 XT, gfx1101, 26.11)

The full network on the shipped gfx1101 code objects, HIP launch against D3D12 pipelines, identical inputs: 0 bytes
differ at 1080p, 1440p and 2160p, on window phases 0, 1, 3, 5, 6. GPU time of the 14 dispatches, serialized by UAV barriers
(timestamps): 1080p 738 -> 718 us, 1440p 1199 -> 1131 us, 2160p 2319 -> 2293 us (HIP / D3D12). The DXIL network is about 1.47 ms
at 1440p in Cyberpunk (docs/windows-k-d3dhip.md).
