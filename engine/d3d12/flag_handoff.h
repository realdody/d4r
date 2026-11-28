// The D3D12 side of the flag hand-off between the game's queue and a network that runs on another one
// (hip_net_d3d12.cpp). A small buffer shared by both APIs holds, as 32-bit words: 0 the frame whose front has written
// the tokens, 16 the frame whose head is written, 32 the network side's waits that gave up, 48 D3D12's. Header only.
#pragma once
#include <d3d12.h>
#include <d3dcompiler.h>
#include <wrl/client.h>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace d4r::dx {

constexpr uint32_t FlagBytes = 65536, NetworkGaveUp = 32, D3d12GaveUp = 48, GaveUpWords = D3d12GaveUp - NetworkGaveUp + 1;

class FlagHandoffDx {
public:
    // `flags`: a shared UAV buffer of FlagBytes whose first 256 bytes are zero before the first frame runs (the
    // network side clears them). Throws when the shaders cannot be built.
    void create(ID3D12Device* device, ID3D12Resource* flags) {
        D3D12_ROOT_PARAMETER parameters[2]{};
        parameters[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        parameters[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        parameters[1].Constants = {0, 0, 1};
        D3D12_ROOT_SIGNATURE_DESC desc{2, parameters};
        Microsoft::WRL::ComPtr<ID3DBlob> blob, errors;
        if (FAILED(D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &errors)) ||
            FAILED(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root))))
            throw std::runtime_error("the hand-off root signature could not be created");
        // loaded here, not imported: nothing else of d4r needs the compiler
        const HMODULE module = LoadLibraryW(L"d3dcompiler_47.dll");
        const auto compile = module ? reinterpret_cast<pD3DCompile>(reinterpret_cast<void*>(GetProcAddress(module, "D3DCompile")))
                                    : nullptr;
        if (!compile) throw std::runtime_error("d3dcompiler_47.dll is not available");
        // `wait` gives up after 3e6 iterations (about 0.3 s on an RX 7800 XT, well under Windows' GPU timeout)
        static const char source[] = R"(
globallycoherent RWByteAddressBuffer flags : register(u0);
cbuffer c : register(b0) { uint frame; };
[numthreads(1, 1, 1)] void signal() { flags.Store(0, frame); }
[numthreads(1, 1, 1)] void wait() {
    uint i = 0;
    [allow_uav_condition] while (i < 3000000 && int(flags.Load(64) - frame) < 0) ++i;
    if (i == 3000000) flags.InterlockedAdd(192, 1);
}
)";
        auto pipeline = [&](const char* entry) {
            Microsoft::WRL::ComPtr<ID3DBlob> code, log;
            if (FAILED(compile(source, std::strlen(source), nullptr, nullptr, nullptr, entry, "cs_5_1",
                               D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code, &log)))
                throw std::runtime_error(std::string("a hand-off shader did not compile: ") + entry);
            D3D12_COMPUTE_PIPELINE_STATE_DESC state{};
            state.pRootSignature = root.Get();
            state.CS = {code->GetBufferPointer(), code->GetBufferSize()};
            Microsoft::WRL::ComPtr<ID3D12PipelineState> result;
            if (FAILED(device->CreateComputePipelineState(&state, IID_PPV_ARGS(&result))))
                throw std::runtime_error(std::string("a hand-off pipeline could not be created: ") + entry);
            return result;
        };
        signalPipeline = pipeline("signal");
        waitPipeline = pipeline("wait");
        buffer = flags;
    }
    bool ready() const { return buffer != nullptr; }
    // Records, after the front's work, the flag that releases the network. Returns this frame's number (never 0).
    // Both record functions change the list's compute root signature and pipeline.
    uint32_t recordSignal(ID3D12GraphicsCommandList* list) {
        if (++frame == 0) ++frame;
        barrier(list);   // the tokens are complete before the flag says so
        bind(list, signalPipeline.Get(), frame);
        return frame;
    }
    // Records, before the back's work, the wait for frame `value`'s head.
    void recordWait(ID3D12GraphicsCommandList* list, uint32_t value) {
        bind(list, waitPipeline.Get(), value);
        barrier(list);   // nothing of the back starts, or reads a stale head, before the wait is over
    }

private:
    static void barrier(ID3D12GraphicsCommandList* list) {
        D3D12_RESOURCE_BARRIER uav{};
        uav.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        list->ResourceBarrier(1, &uav);
    }
    void bind(ID3D12GraphicsCommandList* list, ID3D12PipelineState* pipeline, uint32_t value) {
        list->SetComputeRootSignature(root.Get());
        list->SetPipelineState(pipeline);
        list->SetComputeRootUnorderedAccessView(0, buffer->GetGPUVirtualAddress());
        list->SetComputeRoot32BitConstant(1, value, 0);
        list->Dispatch(1, 1, 1);
    }
    Microsoft::WRL::ComPtr<ID3D12Resource> buffer;
    Microsoft::WRL::ComPtr<ID3D12RootSignature> root;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> signalPipeline, waitPipeline;
    uint32_t frame = 0;
};

} // namespace d4r::dx
