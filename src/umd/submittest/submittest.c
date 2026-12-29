/*
 * submittest - ID3D12CommandQueue::ExecuteCommandLists submits work, it does not wait for it.
 *
 * A renderer hands a frame's command lists to the queue and goes on; it learns that the GPU has finished them
 * from a fence it signals behind them.  Renderers rely on the call being short: one that submits from one thread
 * and checks the fence from another assumes that a submission is either not started or already signalled, and
 * a call that lasts as long as the work keeps it in between for the whole frame.
 *
 * Each round executes one command list that takes the GPU a while (it copies a large texture many times),
 * signals a fence behind it and waits for the fence.  The round measures how long ExecuteCommandLists took and
 * how long it was from the call to the fence being reached.  The call must take a small part of that.  The
 * last copy of every round goes into a readback buffer, whose contents must be the source texture's once the
 * fence is reached: a fence that is reached before the work is done is no better than a call that waits.
 *
 * Usage: submittest
 * Headless; run it in the interactive session.  Uses only documented Windows APIs, nothing driver specific.
 *
 * SPDX-License-Identifier: MIT
 */
#define COBJMACROS
#define INITGUID
#define WIDL_C_INLINE_WRAPPERS /* ID3D12Resource_GetDesc returns a struct */
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_2.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ROUNDS 12
#define COPIES_PER_ROUND 60
#define WORK_TEXTURE_SIZE 4096
#define GPU_TIMEOUT_MS 20000
/* the call may take this share of the time the work takes, and rounds whose work is over sooner than
 * MEASURABLE_WORK_MS say nothing either way */
#define CALL_SHARE_ALLOWED_PERCENT 25
#define MEASURABLE_WORK_MS 8.0
#define SOURCE_TEXEL 0xff54992bu /* R=2b G=99 B=54 A=ff in DXGI_FORMAT_R8G8B8A8_UNORM memory order */

/* ---- reporting ---- */

static int
report_step(const char *step, HRESULT hr)
{
    printf("[%s] %s 0x%08lx\n", SUCCEEDED(hr) ? "PASS" : "FAIL", step, (unsigned long)hr);
    return SUCCEEDED(hr);
}

static double
now_ms(void)
{
    LARGE_INTEGER frequency, counter;
    QueryPerformanceFrequency(&frequency);
    QueryPerformanceCounter(&counter);
    return 1000.0 * (double)counter.QuadPart / (double)frequency.QuadPart;
}

/* ---- the queue and its work ---- */

typedef struct {
    ID3D12Device *device;
    ID3D12CommandQueue *queue;
    ID3D12CommandAllocator *allocator;
    ID3D12GraphicsCommandList *list;
    ID3D12Fence *fence;
    HANDLE fence_reached;
    UINT64 last_signalled;
    ID3D12Resource *upload, *source, *scratch, *readback;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint;
    UINT64 footprint_bytes;
} work_queue;

static HRESULT
first_hardware_adapter(IDXGIAdapter1 **adapter)
{
    IDXGIFactory1 *factory = NULL;
    HRESULT hr = CreateDXGIFactory1(&IID_IDXGIFactory1, (void **)&factory);
    if (FAILED(hr))
        return hr;
    hr = DXGI_ERROR_NOT_FOUND;
    IDXGIAdapter1 *candidate = NULL;
    for (UINT i = 0; IDXGIFactory1_EnumAdapters1(factory, i, &candidate) == S_OK; i++) {
        DXGI_ADAPTER_DESC1 desc;
        if (SUCCEEDED(IDXGIAdapter1_GetDesc1(candidate, &desc)) && !(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
            *adapter = candidate;
            hr = S_OK;
            break;
        }
        IDXGIAdapter1_Release(candidate);
    }
    IDXGIFactory1_Release(factory);
    return hr;
}

static HRESULT
create_texture(ID3D12Device *device, D3D12_RESOURCE_STATES state, ID3D12Resource **texture)
{
    D3D12_HEAP_PROPERTIES heap = { 0 };
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    heap.CreationNodeMask = 1;
    heap.VisibleNodeMask = 1;
    D3D12_RESOURCE_DESC desc = { 0 };
    desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    desc.Width = WORK_TEXTURE_SIZE;
    desc.Height = WORK_TEXTURE_SIZE;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.SampleDesc.Count = 1;
    return ID3D12Device_CreateCommittedResource(device, &heap, D3D12_HEAP_FLAG_NONE, &desc, state, NULL,
                                                &IID_ID3D12Resource, (void **)texture);
}

static HRESULT
create_buffer(ID3D12Device *device, D3D12_HEAP_TYPE type, D3D12_RESOURCE_STATES state, UINT64 bytes,
              ID3D12Resource **buffer)
{
    D3D12_HEAP_PROPERTIES heap = { 0 };
    heap.Type = type;
    heap.CreationNodeMask = 1;
    heap.VisibleNodeMask = 1;
    D3D12_RESOURCE_DESC desc = { 0 };
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    return ID3D12Device_CreateCommittedResource(device, &heap, D3D12_HEAP_FLAG_NONE, &desc, state, NULL,
                                                &IID_ID3D12Resource, (void **)buffer);
}

/* execute the open list, signal the fence behind it and wait for the fence; *call_ms is the time
 * ExecuteCommandLists took and *work_ms the time from the call until the fence was reached */
static HRESULT
execute_and_wait(work_queue *q, double *call_ms, double *work_ms)
{
    HRESULT hr = ID3D12GraphicsCommandList_Close(q->list);
    if (FAILED(hr))
        return hr;
    ID3D12CommandList *const lists[1] = { (ID3D12CommandList *)q->list };
    const double called = now_ms();
    ID3D12CommandQueue_ExecuteCommandLists(q->queue, 1, lists);
    const double returned = now_ms();
    hr = ID3D12CommandQueue_Signal(q->queue, q->fence, ++q->last_signalled);
    if (SUCCEEDED(hr))
        hr = ID3D12Fence_SetEventOnCompletion(q->fence, q->last_signalled, q->fence_reached);
    if (SUCCEEDED(hr) && WaitForSingleObject(q->fence_reached, GPU_TIMEOUT_MS) != WAIT_OBJECT_0)
        hr = HRESULT_FROM_WIN32(ERROR_TIMEOUT);
    if (call_ms)
        *call_ms = returned - called;
    if (work_ms)
        *work_ms = now_ms() - called;
    if (SUCCEEDED(hr))
        hr = ID3D12CommandAllocator_Reset(q->allocator);
    if (SUCCEEDED(hr))
        hr = ID3D12GraphicsCommandList_Reset(q->list, q->allocator, NULL);
    return hr;
}

static void
transition(work_queue *q, ID3D12Resource *resource, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after)
{
    D3D12_RESOURCE_BARRIER barrier = { 0 };
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition.pResource = resource;
    barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    barrier.Transition.StateBefore = before;
    barrier.Transition.StateAfter = after;
    ID3D12GraphicsCommandList_ResourceBarrier(q->list, 1, &barrier);
}

static int
work_queue_start(work_queue *q)
{
    memset(q, 0, sizeof(*q));
    IDXGIAdapter1 *adapter = NULL;
    if (!report_step("find a hardware adapter", first_hardware_adapter(&adapter)))
        return 0;
    HRESULT hr = D3D12CreateDevice((IUnknown *)adapter, D3D_FEATURE_LEVEL_11_0, &IID_ID3D12Device, (void **)&q->device);
    IDXGIAdapter1_Release(adapter);
    if (!report_step("D3D12CreateDevice", hr))
        return 0;
    D3D12_COMMAND_QUEUE_DESC queue = { 0 };
    queue.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    q->fence_reached = CreateEventA(NULL, FALSE, FALSE, NULL);
    int ok = q->fence_reached != NULL &&
             report_step("CreateCommandQueue", ID3D12Device_CreateCommandQueue(q->device, &queue, &IID_ID3D12CommandQueue,
                                                                               (void **)&q->queue)) &&
             report_step("CreateCommandAllocator",
                         ID3D12Device_CreateCommandAllocator(q->device, D3D12_COMMAND_LIST_TYPE_DIRECT,
                                                             &IID_ID3D12CommandAllocator, (void **)&q->allocator)) &&
             report_step("CreateCommandList",
                         ID3D12Device_CreateCommandList(q->device, 0, D3D12_COMMAND_LIST_TYPE_DIRECT, q->allocator, NULL,
                                                        &IID_ID3D12GraphicsCommandList, (void **)&q->list)) &&
             report_step("CreateFence", ID3D12Device_CreateFence(q->device, 0, D3D12_FENCE_FLAG_NONE, &IID_ID3D12Fence,
                                                                 (void **)&q->fence)) &&
             report_step("create the source texture",
                         create_texture(q->device, D3D12_RESOURCE_STATE_COPY_DEST, &q->source)) &&
             report_step("create the scratch texture",
                         create_texture(q->device, D3D12_RESOURCE_STATE_COPY_DEST, &q->scratch));
    if (!ok)
        return 0;
    D3D12_RESOURCE_DESC desc = ID3D12Resource_GetDesc(q->source);
    ID3D12Device_GetCopyableFootprints(q->device, &desc, 0, 1, 0, &q->footprint, NULL, NULL, &q->footprint_bytes);
    ok = report_step("create the upload buffer", create_buffer(q->device, D3D12_HEAP_TYPE_UPLOAD,
                                                               D3D12_RESOURCE_STATE_GENERIC_READ, q->footprint_bytes,
                                                               &q->upload)) &&
         report_step("create the readback buffer", create_buffer(q->device, D3D12_HEAP_TYPE_READBACK,
                                                                 D3D12_RESOURCE_STATE_COPY_DEST, q->footprint_bytes,
                                                                 &q->readback));
    void *bytes = NULL;
    ok = ok && report_step("Map(upload)", ID3D12Resource_Map(q->upload, 0, NULL, &bytes)) && bytes;
    if (!ok)
        return 0;
    for (unsigned y = 0; y < WORK_TEXTURE_SIZE; y++) {
        uint32_t *row = (uint32_t *)((uint8_t *)bytes + q->footprint.Offset + (size_t)y * q->footprint.Footprint.RowPitch);
        for (unsigned x = 0; x < WORK_TEXTURE_SIZE; x++)
            row[x] = SOURCE_TEXEL;
    }
    ID3D12Resource_Unmap(q->upload, 0, NULL);
    D3D12_TEXTURE_COPY_LOCATION from = { 0 }, to = { 0 };
    from.pResource = q->upload;
    from.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    from.PlacedFootprint = q->footprint;
    to.pResource = q->source;
    to.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    ID3D12GraphicsCommandList_CopyTextureRegion(q->list, &to, 0, 0, 0, &from, NULL);
    transition(q, q->source, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
    return report_step("fill the source texture", execute_and_wait(q, NULL, NULL));
}

static void
work_queue_stop(work_queue *q)
{
    ID3D12Resource *const resources[] = { q->readback, q->upload, q->scratch, q->source };
    for (unsigned i = 0; i < sizeof(resources) / sizeof(resources[0]); i++)
        if (resources[i])
            ID3D12Resource_Release(resources[i]);
    if (q->fence_reached)
        CloseHandle(q->fence_reached);
    if (q->fence)
        ID3D12Fence_Release(q->fence);
    if (q->list)
        ID3D12GraphicsCommandList_Release(q->list);
    if (q->allocator)
        ID3D12CommandAllocator_Release(q->allocator);
    if (q->queue)
        ID3D12CommandQueue_Release(q->queue);
    if (q->device)
        ID3D12Device_Release(q->device);
    memset(q, 0, sizeof(*q));
}

/* ---- a round ---- */

typedef struct {
    double call_ms, work_ms;
    unsigned texels_wrong;
} round_result;

static int
compare_ms(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

/* record the round's list: wipe the readback buffer's previous contents, keep the GPU busy, then copy the
 * source into the readback buffer */
static HRESULT
run_round(work_queue *q, round_result *result)
{
    for (unsigned copy = 0; copy < COPIES_PER_ROUND; copy++)
        ID3D12GraphicsCommandList_CopyResource(q->list, q->scratch, q->source);
    D3D12_TEXTURE_COPY_LOCATION from = { 0 }, to = { 0 };
    from.pResource = q->source;
    from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    to.pResource = q->readback;
    to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    to.PlacedFootprint = q->footprint;
    ID3D12GraphicsCommandList_CopyTextureRegion(q->list, &to, 0, 0, 0, &from, NULL);
    HRESULT hr = execute_and_wait(q, &result->call_ms, &result->work_ms);
    if (FAILED(hr))
        return hr;
    void *bytes = NULL;
    D3D12_RANGE read = { 0, (SIZE_T)q->footprint_bytes };
    hr = ID3D12Resource_Map(q->readback, 0, &read, &bytes);
    if (FAILED(hr))
        return hr;
    result->texels_wrong = 0;
    for (unsigned y = 0; y < WORK_TEXTURE_SIZE; y++) {
        uint32_t *row = (uint32_t *)((uint8_t *)bytes + q->footprint.Offset + (size_t)y * q->footprint.Footprint.RowPitch);
        for (unsigned x = 0; x < WORK_TEXTURE_SIZE; x++) {
            result->texels_wrong += row[x] != SOURCE_TEXEL;
            row[x] = 0; /* the next round has to produce it again */
        }
    }
    D3D12_RANGE written = { 0, (SIZE_T)q->footprint_bytes };
    ID3D12Resource_Unmap(q->readback, 0, &written);
    return S_OK;
}

int
main(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    work_queue q;
    int ok = work_queue_start(&q);
    if (ok) {
        double call_ms[ROUNDS], work_ms[ROUNDS];
        unsigned rounds_done = 0, rounds_wrong = 0, texels_wrong = 0;
        HRESULT hr = S_OK;
        for (; rounds_done < ROUNDS && SUCCEEDED(hr); rounds_done++) {
            round_result result = { 0 };
            hr = run_round(&q, &result);
            if (FAILED(hr))
                break;
            call_ms[rounds_done] = result.call_ms;
            work_ms[rounds_done] = result.work_ms;
            rounds_wrong += result.texels_wrong != 0;
            texels_wrong += result.texels_wrong;
        }
        char step[112];
        snprintf(step, sizeof(step), "%u of %u rounds of %u copies executed, signalled and waited for", rounds_done,
                 ROUNDS, COPIES_PER_ROUND);
        ok = report_step(step, hr);
        if (ok) {
            if (rounds_wrong)
                printf("[FAIL] the fence was reached before the work was done: after %u rounds the readback buffer had "
                       "%u texels that were not the source's\n",
                       rounds_wrong, texels_wrong);
            else
                printf("[PASS] after every round the readback buffer held the source texture: the fence was reached "
                       "after the work\n");
            qsort(call_ms, rounds_done, sizeof(double), compare_ms);
            qsort(work_ms, rounds_done, sizeof(double), compare_ms);
            const double call = call_ms[rounds_done / 2], work = work_ms[rounds_done / 2];
            const int measurable = work >= MEASURABLE_WORK_MS;
            const int call_is_short = call * 100.0 <= work * CALL_SHARE_ALLOWED_PERCENT;
            if (!measurable)
                printf("[INFO] the work of a round takes %.2f ms (median), too little to tell a call that waits\n", work);
            printf("[%s] ExecuteCommandLists took %.2f ms of the %.2f ms a round's work took (medians, %d%% allowed)\n",
                   !measurable ? "INFO" : call_is_short ? "PASS" : "FAIL", call, work, CALL_SHARE_ALLOWED_PERCENT);
            ok = !rounds_wrong && (!measurable || call_is_short);
        }
        ok &= report_step("GetDeviceRemovedReason", ID3D12Device_GetDeviceRemovedReason(q.device));
    }
    work_queue_stop(&q);
    printf("RESULT: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
