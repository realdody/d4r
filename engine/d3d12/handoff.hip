// d3dhip's flag hand-off (D4R_D3DHIP_SYNC=spin, hip_net_d3d12.cpp): the HIP stream's side. `p` is a small D3D12 buffer
// shared with HIP: word 0 the frame whose front has written the tokens, word 16 the frame whose head is written,
// word 32 the waits that gave up. Both kernels run as one workitem. Built without headers by
// scripts/build_d4r_nvngx_shim.sh into d4r_hip_net.dll.
#define KERNEL extern "C" __attribute__((global))

// Waits until the D3D12 front of frame `seq` has finished. Bounded (400 ms on the 100 MHz steady counter), so that a
// front that never runs cannot trip Windows' GPU timeout; a give-up is counted and ends the flag hand-off.
KERNEL void d4r_handoff_wait(volatile unsigned* p, unsigned seq) {
    const unsigned long long end = __builtin_readsteadycounter() + 40000000ull;
    while (static_cast<int>(p[0] - seq) < 0) {
        if (__builtin_readsteadycounter() > end) {
            p[32] = p[32] + 1;
            break;
        }
    }
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "agent");
}

// The network's last kernel has finished (stream order): releases the D3D12 back.
KERNEL void d4r_handoff_signal(volatile unsigned* p, unsigned seq) {
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "agent");
    p[16] = seq;
}
