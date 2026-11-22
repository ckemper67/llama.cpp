#include <mach/mach_time.h>
#import "ggml-metal-context.h"

#import "ggml-impl.h"
#import "ggml-backend-impl.h"

#import "ggml-metal-impl.h"
#import "ggml-metal-common.h"
#import "ggml-metal-ops.h"
#import "ggml-metal-fusion.h"

#import <Foundation/Foundation.h>

#import <Metal/Metal.h>

#undef MIN
#undef MAX
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))

// max number of MTLCommandBuffer used to submit a graph for processing
#define GGML_METAL_MAX_COMMAND_BUFFERS 8

struct ggml_metal_command_buffer {
    id<MTLCommandBuffer> obj;
};

struct ggml_metal {
    char name[128];

    ggml_metal_device_t  dev;
    ggml_metal_library_t lib;

    ggml_metal_event_t ev_cpy;  // for async copies
    ggml_metal_event_t ev_sync; // destination completion signal

    dispatch_queue_t d_queue;

    // additional, inference-time compiled pipelines
    ggml_metal_pipelines_t pipelines_ext;

    bool use_concurrency;
    bool use_graph_optimize;

    int debug_graph;

    struct ggml_metal_fusion_info * finfo;

    // capture state
    int capture_compute;
    bool capture_started;

    id<MTLCaptureScope> capture_scope;

    // command buffer state
    int n_cb;           // number of extra threads used to submit the command buffers

    // first node of each extra command buffer, then the end of the graph
    int cb_start[GGML_METAL_MAX_COMMAND_BUFFERS + 1];

    struct ggml_cgraph * gf;

    // the callback given to the thread pool
    void (^encode_async)(size_t ith);

    // n_cb command buffers + 1 used by the main thread
    struct ggml_metal_command_buffer cmd_bufs[GGML_METAL_MAX_COMMAND_BUFFERS + 1];

    // extra command buffers for things like getting, setting and copying tensors
    NSMutableArray * cmd_bufs_ext;

    // buffers to release after async Metal operations complete
    // if Metal released them, it would do so on a Metal-internal thread without an autorelease pool, which could cause leaks
    NSMutableArray * buf_refs;

    // the last command buffer queued into the Metal queue with operations relevant to the current Metal backend
    id<MTLCommandBuffer> cmd_buf_last;

    // abort ggml_metal_graph_compute if callback returns true
    ggml_abort_callback abort_callback;
    void *              abort_callback_data;

    // error state - set when a command buffer fails during synchronize
    // once set, graph_compute will return GGML_STATUS_FAILED until the backend is recreated
    bool has_error;
};

ggml_metal_t ggml_metal_init(ggml_metal_device_t dev) {
    GGML_LOG_INFO("%s: allocating\n", __func__);

    @autoreleasepool {
#if TARGET_OS_OSX && !GGML_METAL_NDEBUG
        // Show all the Metal device instances in the system
        NSArray * devices = MTLCopyAllDevices();
        for (id<MTLDevice> device in devices) {
            GGML_LOG_INFO("%s: found device: %s\n", __func__, [[device name] UTF8String]);
        }
        [devices release]; // since it was created by a *Copy* C method
#endif

        // init context
        ggml_metal_t res = calloc(1, sizeof(struct ggml_metal));

        id<MTLDevice> device = ggml_metal_device_get_obj(dev);

        GGML_LOG_INFO("%s: picking default device: %s\n", __func__, [[device name] UTF8String]);

        // TODO: would it be better to have one queue for the backend and one queue for the device?
        //       the graph encoders and async ops would use the backend queue while the sync ops would use the device queue?
        //res->queue = [device newCommandQueue]; [TAG_QUEUE_PER_BACKEND]
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(dev);
        if (queue == nil) {
            GGML_LOG_ERROR("%s: error: failed to create command queue\n", __func__);
            free(res);
            return NULL;
        }

        res->dev = dev;
        res->lib = ggml_metal_device_get_library(dev);
        if (res->lib == NULL) {
            GGML_LOG_WARN("%s: the device does not have a precompiled Metal library - this is unexpected\n", __func__);
            GGML_LOG_WARN("%s: will try to compile it on the fly\n", __func__);

            res->lib = ggml_metal_library_init(dev);
            if (res->lib == NULL) {
                GGML_LOG_ERROR("%s: error: failed to initialize the Metal library\n", __func__);

                free(res);

                return NULL;
            }
        }

        res->ev_cpy  = ggml_metal_device_event_init(dev);
        res->ev_sync = ggml_metal_device_event_init(dev);

        const struct ggml_metal_device_props * props_dev = ggml_metal_device_get_props(dev);

        snprintf(res->name, sizeof(res->name), "%s", props_dev->name);

        res->d_queue = dispatch_queue_create("ggml-metal", DISPATCH_QUEUE_CONCURRENT);

        res->use_concurrency = getenv("GGML_METAL_CONCURRENCY_DISABLE") == nil;

        {
            const char * val = getenv("GGML_METAL_GRAPH_DEBUG");
            res->debug_graph = val ? atoi(val) : 0;
        }

        res->use_graph_optimize = true;

        if (getenv("GGML_METAL_GRAPH_OPTIMIZE_DISABLE") != NULL) {
            res->use_graph_optimize = false;
        }

        res->finfo = ggml_metal_device_get_fusion_info(dev);
        if (ggml_metal_fusion_info_stats(res->finfo)) {
            ggml_metal_fusion_info_labels_init(res->finfo);
            res->n_cb = 0;
        }

        GGML_LOG_INFO("%s: use fusion         = %s\n", __func__, ggml_metal_fusion_info_enabled(res->finfo) ? "true" : "false");
        GGML_LOG_INFO("%s: use concurrency    = %s\n", __func__, res->use_concurrency    ? "true" : "false");
        GGML_LOG_INFO("%s: use graph optimize = %s\n", __func__, res->use_graph_optimize ? "true" : "false");

        res->capture_compute = 0;
        res->capture_started = false;
        res->capture_scope = nil;

        {
            const char * val = getenv("GGML_METAL_CAPTURE_COMPUTE");
            if (val) {
                res->capture_compute = atoi(val);
            }
        }

        res->has_error = false;

        res->gf = nil;
        res->encode_async = nil;
        for (int i = 0; i < GGML_METAL_MAX_COMMAND_BUFFERS; ++i) {
            res->cmd_bufs[i].obj = nil;
        }

        res->cmd_bufs_ext = [[NSMutableArray alloc] init];
        res->buf_refs     = [[NSMutableArray alloc] init];

        res->cmd_buf_last = nil;

        res->pipelines_ext = ggml_metal_pipelines_init();

        return res;
    }
}

void ggml_metal_free(ggml_metal_t ctx) {
    GGML_LOG_INFO("%s: deallocating\n", __func__);

    for (int i = 0; i < GGML_METAL_MAX_COMMAND_BUFFERS; ++i) {
        if (ctx->cmd_bufs[i].obj) {
            [ctx->cmd_bufs[i].obj release];
        }
    }

    for (int i = 0; i < (int) ctx->cmd_bufs_ext.count; ++i) {
        if (ctx->cmd_bufs_ext[i]) {
            [ctx->cmd_bufs_ext[i] release];
        }
    }

    [ctx->cmd_bufs_ext removeAllObjects];
    [ctx->cmd_bufs_ext release];

    @autoreleasepool {
        [ctx->buf_refs removeAllObjects];
        [ctx->buf_refs release];
    }

    if (ctx->pipelines_ext) {
        ggml_metal_pipelines_free(ctx->pipelines_ext);
        ctx->pipelines_ext = nil;
    }

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 0) {
        GGML_LOG_DEBUG("%s: fusion stats:\n", __func__);

        const int n_fusions = ggml_metal_fusion_info_n_fusions(ctx->finfo);
        for (int i = 0; i < n_fusions; i++) {
            const uint64_t count = ggml_metal_fusion_info_count(ctx->finfo, i);
            if (count == 0) {
                continue;
            }

            // note: cannot use ggml_log here
            GGML_LOG_DEBUG("%s: - %s: %" PRIu64 "\n", __func__, ggml_metal_fusion_info_label(ctx->finfo, i), count);
        }
    }

    Block_release(ctx->encode_async);

    //[ctx->queue release]; // [TAG_QUEUE_PER_BACKEND]

    dispatch_release(ctx->d_queue);

    ggml_metal_device_event_free(ctx->dev, ctx->ev_cpy);
    ggml_metal_device_event_free(ctx->dev, ctx->ev_sync);

    free(ctx);
}

const char * ggml_metal_get_name(ggml_metal_t ctx) {
    return ctx->name;
}

void ggml_metal_synchronize(ggml_metal_t ctx) {
    // wait for any backend operations to finish
    if (ctx->cmd_buf_last) {
        [ctx->cmd_buf_last waitUntilCompleted];
        ctx->cmd_buf_last = nil;
    }

    // check status of all command buffers
    {
        const int n_cb = ctx->n_cb;

        for (int cb_idx = 0; cb_idx <= n_cb; ++cb_idx) {
            id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[cb_idx].obj;
            if (!cmd_buf) {
                continue;
            }

            MTLCommandBufferStatus status = [cmd_buf status];
            if (status != MTLCommandBufferStatusCompleted) {
                GGML_LOG_ERROR("%s: error: command buffer %d failed with status %d\n", __func__, cb_idx, (int) status);
                if (status == MTLCommandBufferStatusError) {
                    GGML_LOG_ERROR("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                }
                ctx->has_error = true;
                return;
            }
        }
    }

    // release any completed extra command buffers
    if (ctx->cmd_bufs_ext.count > 0) {
        for (size_t i = 0; i < ctx->cmd_bufs_ext.count; ++i) {
            id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs_ext[i];

            MTLCommandBufferStatus status = [cmd_buf status];
            if (status != MTLCommandBufferStatusCompleted) {
                GGML_LOG_ERROR("%s: error: command buffer %d failed with status %d\n", __func__, (int) i, (int) status);
                if (status == MTLCommandBufferStatusError) {
                    GGML_LOG_ERROR("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                }

                // release this and all remaining command buffers before returning
                for (size_t j = i; j < ctx->cmd_bufs_ext.count; ++j) {
                    [ctx->cmd_bufs_ext[j] release];
                }
                [ctx->cmd_bufs_ext removeAllObjects];

                ctx->has_error = true;
                return;
            }

            [cmd_buf release];
        }

        [ctx->cmd_bufs_ext removeAllObjects];
    }

    @autoreleasepool {
        [ctx->buf_refs removeAllObjects];
    }
}

static struct ggml_metal_buffer_id ggml_metal_get_buffer_id(const struct ggml_tensor * t) {
    if (!t) {
        return (struct ggml_metal_buffer_id) { nil, 0 };
    }

    ggml_backend_buffer_t buffer = t->view_src ? t->view_src->buffer : t->buffer;

    return ggml_metal_buffer_get_id(buffer->context, t);
}

void ggml_metal_set_tensor_async(ggml_metal_t ctx, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    @autoreleasepool {
        // wrap the source data into a Metal buffer
        id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
        id<MTLBuffer> buf_src = [device newBufferWithBytes:data
                                                    length:size
                                                   options:MTLResourceStorageModeShared];

        GGML_ASSERT(buf_src);

        struct ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(tensor);
        if (bid_dst.metal == nil) {
            GGML_ABORT("%s: failed to find buffer for tensor '%s'\n", __func__, tensor->name);
        }

        bid_dst.offs += offset;

        // queue the copy operation into the queue of the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:buf_src
                   sourceOffset:0
                       toBuffer:bid_dst.metal
              destinationOffset:bid_dst.offs
                           size:size];

        [encoder endEncoding];
        [cmd_buf commit];

        [ctx->buf_refs addObject:buf_src];
        [buf_src release];

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

void ggml_metal_get_tensor_async(ggml_metal_t ctx, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    @autoreleasepool {
        id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
        id<MTLBuffer> buf_dst = [device newBufferWithBytesNoCopy:data
                                                          length:size
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:nil];

        GGML_ASSERT(buf_dst);

        struct ggml_metal_buffer_id bid_src = ggml_metal_get_buffer_id(tensor);
        if (bid_src.metal == nil) {
            GGML_ABORT("%s: failed to find buffer for tensor '%s'\n", __func__, tensor->name);
        }

        bid_src.offs += offset;

        // queue the copy operation into the queue of the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:bid_src.metal
                   sourceOffset:bid_src.offs
                       toBuffer:buf_dst
              destinationOffset:0
                           size:size];

        [encoder endEncoding];
        [cmd_buf commit];

        [ctx->buf_refs addObject:buf_dst];
        [buf_dst release];

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

bool ggml_metal_cpy_tensor_async(ggml_metal_t ctx_src, ggml_metal_t ctx_dst, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    @autoreleasepool {
        struct ggml_metal_buffer_id bid_src = ggml_metal_get_buffer_id(src);
        struct ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(dst);

        if (bid_src.metal == nil || bid_dst.metal == nil) {
            return false;
        }

        id<MTLCommandQueue> dst_queue = ggml_metal_device_get_queue(ctx_dst->dev);
        id<MTLCommandBuffer> sync_cmd_buf = [dst_queue commandBuffer];

        ggml_metal_event_encode_signal(ctx_dst->ev_sync, sync_cmd_buf);

        [sync_cmd_buf commit];

        [ctx_dst->cmd_bufs_ext addObject:sync_cmd_buf];
        ctx_dst->cmd_buf_last = sync_cmd_buf;

        [sync_cmd_buf retain];

        // queue the copy operation into the Metal context
        // this will be queued at the end, after any currently ongoing GPU operations
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx_src->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
        ggml_metal_event_encode_wait(ctx_dst->ev_sync, cmd_buf);
        id<MTLBlitCommandEncoder> encoder = [cmd_buf blitCommandEncoder];

        [encoder copyFromBuffer:bid_src.metal
                   sourceOffset:bid_src.offs
                       toBuffer:bid_dst.metal
              destinationOffset:bid_dst.offs
                           size:ggml_nbytes(src)];

        [encoder endEncoding];

        ggml_metal_event_t ev_cpy = ggml_metal_get_ev_cpy(ctx_src);
        ggml_metal_event_encode_signal(ev_cpy, cmd_buf);

        [cmd_buf commit];

        // do not wait here for completion
        //[cmd_buf waitUntilCompleted];

        // instead, remember a reference to the command buffer and wait for it later if needed
        [ctx_src->cmd_bufs_ext addObject:cmd_buf];
        ctx_src->cmd_buf_last = cmd_buf;

        [cmd_buf retain];

        ggml_metal_event_wait(ctx_dst, ev_cpy);

        return true;
    }
}

// measurement (mirage-metal-assessment): how many kernel dispatches a graph actually costs,
// versus how many nodes it contains. fusion collapses several nodes into one dispatch.
static int64_t g_mm_dispatch_count = 0;
static int64_t g_mm_node_count     = 0;

static inline void ggml_metal_dispatch_stats_add(int n_nodes) {
    g_mm_dispatch_count += 1;
    g_mm_node_count     += n_nodes;
}


// GGML_METAL_OP_PROFILE=1: time every encoded op group on the GPU (one encoder each, timestamps at
// the encoder boundaries) and aggregate per graph size by "op(+fused) tensor-name-without-layer".
// encoder boundaries add a fixed cost per op, so small ops read high; use it to rank, not to sum.
// the report is printed at exit, one table per graph size, times averaged per graph.
#define GGML_METAL_PROF_MAX 16384
#define GGML_METAL_PROF_PER_BUF 2048 // a sample buffer holds at most 32 KB of timestamps
static id<MTLCounterSampleBuffer> g_prof_sbuf[GGML_METAL_PROF_MAX/GGML_METAL_PROF_PER_BUF];
static bool g_prof_ready = false;
static char  g_prof_label[GGML_METAL_PROF_MAX][512];
static int   g_prof_n = 0;
static int   g_prof_max = 0; // op groups per graph the sample buffer holds
static NSMutableDictionary * g_prof_acc = nil;    // "n_nodes|label" -> [total_ns, calls]
static NSMutableDictionary * g_prof_graphs = nil; // n_nodes -> graphs
static double g_prof_tick_ns = 1.0;

static bool ggml_metal_prof_enabled(void) {
    static int en = -1;
    if (en < 0) {
        en = getenv("GGML_METAL_OP_PROFILE") != NULL;
    }
    return en;
}

static void ggml_metal_prof_dump(void) {
    if (!g_prof_acc) {
        return;
    }
    for (NSNumber * nn in g_prof_graphs) {
        const double ng = [g_prof_graphs[nn] doubleValue];
        if (ng < 2) {
            continue;
        }
        NSMutableArray * rows = [NSMutableArray array];
        double tot = 0.0;
        NSString * pfx = [NSString stringWithFormat:@"%@|", nn];
        for (NSString * k in g_prof_acc) {
            if (![k hasPrefix:pfx]) {
                continue;
            }
            NSArray * v = g_prof_acc[k];
            [rows addObject:@[k, v[0], v[1]]];
            tot += [v[0] doubleValue];
        }
        [rows sortUsingComparator:^NSComparisonResult(NSArray * a, NSArray * b) { return [b[1] compare:a[1]]; }];
        fprintf(stderr, "\n=== op profile: graphs with %d nodes, tokens %d, %.0f graphs, %.3f ms/graph in encoders (ns/tick %.4f) ===\n", [nn intValue]/100000, [nn intValue]%100000, ng, tot/ng*1e-6, g_prof_tick_ns);
        fprintf(stderr, "%10s %8s %9s %6s  %s\n", "ms/graph", "calls", "us/call", "share", "op group");
        for (NSArray * r in rows) {
            const double t = [r[1] doubleValue], c = [r[2] doubleValue];
            NSString * lab = [r[0] substringFromIndex:pfx.length];
            fprintf(stderr, "%10.3f %8.0f %9.2f %5.1f%%  %s\n", t/ng*1e-6, c/ng, t/c*1e-3, 100.0*t/tot, lab.UTF8String);
        }
    }
}

static void ggml_metal_prof_init(id<MTLDevice> device) {
    if (g_prof_ready) {
        return;
    }
    id<MTLCounterSet> ts = nil;
    for (id<MTLCounterSet> cs in device.counterSets) {
        if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) {
            ts = cs;
        }
    }
    GGML_ASSERT(ts && [device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]);
    MTLCounterSampleBufferDescriptor * d = [MTLCounterSampleBufferDescriptor new];
    d.counterSet  = ts;
    d.storageMode = MTLStorageModeShared;
    d.sampleCount = 2*GGML_METAL_PROF_MAX;
    d.sampleCount = 2*GGML_METAL_PROF_PER_BUF;
    for (int i = 0; i < GGML_METAL_PROF_MAX/GGML_METAL_PROF_PER_BUF; ++i) {
        NSError * err = nil;
        g_prof_sbuf[i] = [device newCounterSampleBufferWithDescriptor:d error:&err];
        if (!g_prof_sbuf[i]) {
            GGML_ABORT("counter sample buffer: %s", err.localizedDescription.UTF8String);
        }
    }
    g_prof_max   = GGML_METAL_PROF_MAX;
    g_prof_ready = true;
    g_prof_acc    = [NSMutableDictionary new];
    g_prof_graphs = [NSMutableDictionary new];

    // GPU timestamp ticks -> ns, from two CPU/GPU timestamp pairs 50 ms apart
    MTLTimestamp c0, g0, c1, g1;
    [device sampleTimestamps:&c0 gpuTimestamp:&g0];
    usleep(50000);
    [device sampleTimestamps:&c1 gpuTimestamp:&g1];
    mach_timebase_info_data_t tb;
    mach_timebase_info(&tb);
    g_prof_tick_ns = (double)(c1 - c0)*tb.numer/tb.denom / (double)(g1 - g0);
    GGML_LOG_INFO("%s: op profile enabled, %.4f ns per GPU tick\n", __func__, g_prof_tick_ns);
    atexit(ggml_metal_prof_dump);
}

static void ggml_metal_prof_label(int i, struct ggml_tensor * t, int n_fused) {
    char name[GGML_MAX_NAME];
    // drop the layer suffix ("attn_norm-12" -> "attn_norm")
    snprintf(name, sizeof(name), "%s", t->name);
    char * dash = strrchr(name, '-');
    if (dash && dash[1] >= '0' && dash[1] <= '9') {
        *dash = 0;
    }
    char shape[64];
    snprintf(shape, sizeof(shape), "[%lld,%lld,%lld]", (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2]);
    if (t->op == GGML_OP_FLASH_ATTN_EXT) {
        // attention: label by K rows and the sparse hint, so the layer types separate
        int32_t n_kv_max = 0;
        memcpy(&n_kv_max, (const int32_t *) t->op_params + 4, sizeof(n_kv_max));
        snprintf(shape, sizeof(shape), "kv=%lld n_kv_max=%d", (long long) t->src[1]->ne[1], n_kv_max);
        snprintf(name, sizeof(name), "attn");
    }
    if (n_fused > 1) {
        snprintf(g_prof_label[i], 128, "%s+%d %s %s", ggml_op_desc(t), n_fused - 1, name, shape);
    } else {
        snprintf(g_prof_label[i], 128, "%s %s %s", ggml_op_desc(t), name, shape);
    }
}

// GGML_METAL_OP_PROFILE=seg: time concurrent segments instead of ops - a new encoder only where the
// concurrent encoding puts a barrier, so ops between barriers still overlap and the segment times add
// up to the graph's critical path. the label lists the segment's op groups.
static bool ggml_metal_prof_seg(void) {
    static int en = -1;
    if (en < 0) {
        const char * v = getenv("GGML_METAL_OP_PROFILE");
        en = v && strcmp(v, "seg") == 0;
    }
    return en;
}

static void ggml_metal_prof_label_append(int i, struct ggml_tensor * t, int n_fused) {
    char lab[128];
    memcpy(lab, g_prof_label[i], sizeof(lab));
    const size_t n = strlen(g_prof_label[i]);
    ggml_metal_prof_label(i, t, n_fused);
    char op[128];
    memcpy(op, g_prof_label[i], sizeof(op));
    memcpy(g_prof_label[i], lab, sizeof(lab));
    g_prof_label[i][n] = 0;
    if (n + 3 < sizeof(g_prof_label[i])) {
        snprintf(g_prof_label[i] + n, sizeof(g_prof_label[i]) - n, "%s%s", n ? " | " : "", op);
    }
}

static void ggml_metal_prof_collect(int n_nodes, id<MTLCommandBuffer> cmd_buf) {
    if (g_prof_n == 0) {
        return;
    }
    // calibrate ticks against the command buffer's GPU span (first sample start .. last sample end)
    {
        NSData * d0 = [g_prof_sbuf[0] resolveCounterRange:NSMakeRange(0, 1)];
        const int il = g_prof_n - 1;
        NSData * d1 = [g_prof_sbuf[il/GGML_METAL_PROF_PER_BUF] resolveCounterRange:NSMakeRange(2*(il%GGML_METAL_PROF_PER_BUF) + 1, 1)];
        const uint64_t a = ((const MTLCounterResultTimestamp *) d0.bytes)[0].timestamp;
        const uint64_t b = ((const MTLCounterResultTimestamp *) d1.bytes)[0].timestamp;
        const double span_ns = (cmd_buf.GPUEndTime - cmd_buf.GPUStartTime)*1e9;
        if (b > a && span_ns > 0.0) {
            g_prof_tick_ns = span_ns/(double)(b - a);
        }
    }
    for (int i0 = 0; i0 < g_prof_n; i0 += GGML_METAL_PROF_PER_BUF) {
        const int n = MIN(GGML_METAL_PROF_PER_BUF, g_prof_n - i0);
        NSData * data = [g_prof_sbuf[i0/GGML_METAL_PROF_PER_BUF] resolveCounterRange:NSMakeRange(0, 2*n)];
        const MTLCounterResultTimestamp * r = (const MTLCounterResultTimestamp *) data.bytes;
        for (int j = 0; j < n; ++j) {
            const uint64_t a = r[2*j].timestamp, b = r[2*j + 1].timestamp;
            if (a == MTLCounterErrorValue || b == MTLCounterErrorValue || b < a) {
                continue;
            }
            NSString * k = [NSString stringWithFormat:@"%d|%s", n_nodes, g_prof_label[i0 + j]];
            NSArray * v = g_prof_acc[k];
            const double t = (double)(b - a)*g_prof_tick_ns;
            g_prof_acc[k] = @[ @((v ? [v[0] doubleValue] : 0.0) + t), @((v ? [v[1] doubleValue] : 0.0) + 1) ];
        }
    }
    NSNumber * nn = @(n_nodes);
    g_prof_graphs[nn] = @([g_prof_graphs[nn] doubleValue] + 1);

    // GGML_METAL_OP_SEQ=<path>: write the encoded op groups of the 3rd single-token graph in order, with times
    if (getenv("GGML_METAL_OP_SEQ") && n_nodes % 100000 == 1 && [g_prof_graphs[nn] intValue] == 3) {
        FILE * f = fopen(getenv("GGML_METAL_OP_SEQ"), "w");
        if (f) {
            for (int i0 = 0; i0 < g_prof_n; i0 += GGML_METAL_PROF_PER_BUF) {
                const int n = MIN(GGML_METAL_PROF_PER_BUF, g_prof_n - i0);
                NSData * data = [g_prof_sbuf[i0/GGML_METAL_PROF_PER_BUF] resolveCounterRange:NSMakeRange(0, 2*n)];
                const MTLCounterResultTimestamp * r = (const MTLCounterResultTimestamp *) data.bytes;
                for (int j = 0; j < n; ++j) {
                    fprintf(f, "%5d %8.2f  %s\n", i0 + j, (double)(r[2*j + 1].timestamp - r[2*j].timestamp)*g_prof_tick_ns*1e-3, g_prof_label[i0 + j]);
                }
            }
            fclose(f);
        }
    }
    g_prof_n = 0;
}

enum ggml_status ggml_metal_graph_compute(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    if (ctx->has_error) {
        GGML_LOG_ERROR("%s: backend is in error state from a previous command buffer failure - recreate the backend to recover\n", __func__);
        return GGML_STATUS_FAILED;
    }

    if (gf->n_nodes == 0) {
        return GGML_STATUS_SUCCESS;
    }

    g_mm_dispatch_count = 0;
    g_mm_node_count     = 0;

    // GGML_METAL_GPU_TIME: report the previous graph's GPU span (first GPU start to last GPU end over its
    // command buffers) against the host time between consecutive graph_compute calls
    if (getenv("GGML_METAL_GPU_TIME")) {
        static double t_prev_host = 0.0;
        static int    n_prev_nodes = 0;
        const double t_host = ggml_time_us()*1e-6;
        double t0 = 1e30, t1 = 0.0, busy = 0.0;
        int n_done = 0;
        for (int i = 0; i <= ctx->n_cb; ++i) {
            id<MTLCommandBuffer> cb = ctx->cmd_bufs[i].obj;
            if (!cb || [cb status] == MTLCommandBufferStatusNotEnqueued) {
                continue;
            }
            [cb waitUntilCompleted];
            if (cb.GPUEndTime > 0.0) {
                t0 = MIN(t0, cb.GPUStartTime);
                t1 = MAX(t1, cb.GPUEndTime);
                busy += cb.GPUEndTime - cb.GPUStartTime;
                n_done++;
            }
        }
        if (n_done > 0 && t_prev_host > 0.0) {
            GGML_LOG_INFO("%s: prev graph %d nodes: gpu span %.3f ms, cb busy sum %.3f ms, host interval %.3f ms\n",
                    __func__, n_prev_nodes, (t1 - t0)*1e3, busy*1e3, (t_host - t_prev_host)*1e3);
        }
        t_prev_host  = ggml_time_us()*1e-6;
        n_prev_nodes = gf->n_nodes;
    }

    // number of nodes encoded by the main thread (empirically determined)
    const int n_main = MAX(64, 0.1*gf->n_nodes);

    // number of threads in addition to the main thread
    const int n_cb = ctx->n_cb;

    // keep the memory wired
    ggml_metal_device_rsets_keep_alive(ctx->dev);

    // submit the ggml compute graph to the GPU by creating command buffers and encoding the ops in them
    // the first n_main nodes are encoded and submitted for processing directly by the calling thread
    // while these nodes are processing, we start n_cb threads to enqueue the rest of the nodes
    // each thread creates it's own command buffer and enqueues the ops in parallel
    //
    // tests on M1 Pro and M2 Ultra using LLaMA models, show that optimal values for n_cb are 1 or 2

    @autoreleasepool {
        ctx->gf = gf;

        // the main thread encodes [0, cb_start[0]) and the extra command buffer i encodes [cb_start[i], cb_start[i + 1])
        // a fusion cannot span two command buffers, so each boundary moves to the end of the fusable group it falls
        // into and the encoders fuse the same nodes as with a single command buffer
        {
            const int n_rest   = gf->n_nodes - MIN(n_main, gf->n_nodes);
            const int n_per_cb = n_cb > 0 ? (n_rest + n_cb - 1) / n_cb : 0;

            int i = 0;
            for (int cb_idx = 0; cb_idx < n_cb; ++cb_idx) {
                const int target = MIN(n_main + cb_idx*n_per_cb, gf->n_nodes);
                while (i < target) {
                    i += ggml_metal_fusion_max(gf, i);
                }
                ctx->cb_start[cb_idx] = MIN(i, gf->n_nodes);
            }
            ctx->cb_start[n_cb] = gf->n_nodes;
        }

        if (ctx->capture_compute >= 0) {
            ctx->capture_compute--;
        }

        const bool use_capture = ctx->capture_compute == 0;
        if (use_capture) {
            // make sure all previous computations have finished before starting the capture
            if (ctx->cmd_buf_last) {
                [ctx->cmd_buf_last waitUntilCompleted];
                ctx->cmd_buf_last = nil;
            }

            if (!ctx->capture_started) {
                NSString * path = [NSString stringWithFormat:@"/tmp/perf-metal-%d.gputrace", getpid()];

                GGML_LOG_WARN("%s: capturing graph in %s\n", __func__, [path UTF8String]);

                // create capture scope
                id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);
                ctx->capture_scope = [[MTLCaptureManager sharedCaptureManager] newCaptureScopeWithDevice:device];

                MTLCaptureDescriptor * descriptor = [MTLCaptureDescriptor new];
                descriptor.captureObject = ctx->capture_scope;
                descriptor.destination = MTLCaptureDestinationGPUTraceDocument;
                descriptor.outputURL = [NSURL fileURLWithPath:path];

                NSError * error = nil;
                const bool ok = [[MTLCaptureManager sharedCaptureManager] startCaptureWithDescriptor:descriptor error:&error];

                [descriptor release];

                if (!ok) {
                    GGML_LOG_ERROR("%s: error: unable to start capture '%s' (did you set METAL_CAPTURE_ENABLED=1 ?)\n", __func__, [[error localizedDescription] UTF8String]);
                    [ctx->capture_scope release];
                    ctx->capture_scope = nil;
                } else {
                    [ctx->capture_scope beginScope];
                    ctx->capture_started = true;
                }
            }
        }

        // short-hand
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);

        // the main thread commits the first few commands immediately
        // cmd_buf[n_cb]
        {
            id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
            [cmd_buf retain];

            if (ctx->cmd_bufs[n_cb].obj) {
                [ctx->cmd_bufs[n_cb].obj release];
            }
            ctx->cmd_bufs[n_cb].obj = cmd_buf;

            [cmd_buf enqueue];

            ctx->encode_async(n_cb);
        }

        // remember the command buffer for the next iteration
        ctx->cmd_buf_last = ctx->cmd_bufs[n_cb].obj;

        // prepare the rest of the command buffers asynchronously (optional)
        // cmd_buf[0.. n_cb)
        for (int cb_idx = 0; cb_idx < n_cb; ++cb_idx) {
            id<MTLCommandBuffer> cmd_buf = [queue commandBufferWithUnretainedReferences];
            [cmd_buf retain];

            if (ctx->cmd_bufs[cb_idx].obj) {
                [ctx->cmd_bufs[cb_idx].obj release];
            }
            ctx->cmd_bufs[cb_idx].obj = cmd_buf;

            // always enqueue the first two command buffers
            // enqueue all of the command buffers if we don't need to abort
            if (cb_idx < 2 || ctx->abort_callback == NULL) {
                [cmd_buf enqueue];

                // update the pointer to the last queued command buffer
                // this is needed to implement synchronize()
                ctx->cmd_buf_last = cmd_buf;
            }
        }

        dispatch_apply(n_cb, ctx->d_queue, ctx->encode_async);

        // for debugging: block until graph is computed
        //[ctx->cmd_buf_last waitUntilCompleted];

        // enter here only when capturing in order to wait for all computation to finish
        // otherwise, we leave the graph to compute asynchronously
        if (use_capture && ctx->capture_started) {
            enum ggml_status res = GGML_STATUS_SUCCESS;

            // wait for completion and check status of each command buffer
            // needed to detect if the device ran out-of-memory for example (#1881)
            {
                id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[n_cb].obj;
                [cmd_buf waitUntilCompleted];

                MTLCommandBufferStatus status = [cmd_buf status];
                if (status != MTLCommandBufferStatusCompleted) {
                    GGML_LOG_INFO("%s: command buffer %d failed with status %lu\n", __func__, n_cb, status);
                    if (status == MTLCommandBufferStatusError) {
                        GGML_LOG_INFO("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                    }

                    res = GGML_STATUS_FAILED;
                }
            }

            for (int i = 0; i < n_cb && res == GGML_STATUS_SUCCESS; ++i) {
                id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[i].obj;
                [cmd_buf waitUntilCompleted];

                MTLCommandBufferStatus status = [cmd_buf status];
                if (status != MTLCommandBufferStatusCompleted) {
                    GGML_LOG_INFO("%s: command buffer %d failed with status %lu\n", __func__, i, status);
                    if (status == MTLCommandBufferStatusError) {
                        GGML_LOG_INFO("error: %s\n", [[cmd_buf error].localizedDescription UTF8String]);
                    }
                    res = GGML_STATUS_FAILED;
                    break;
                }

                id<MTLCommandBuffer> next_buffer = (i + 1 < n_cb ? ctx->cmd_bufs[i + 1].obj : nil);
                if (!next_buffer) {
                    continue;
                }

                const bool next_queued = ([next_buffer status] != MTLCommandBufferStatusNotEnqueued);
                if (next_queued) {
                    continue;
                }

                if (ctx->abort_callback && ctx->abort_callback(ctx->abort_callback_data)) {
                    GGML_LOG_INFO("%s: command buffer %d aborted", __func__, i);
                    res = GGML_STATUS_ABORTED;
                    break;
                }

                [next_buffer commit];
            }

            [ctx->capture_scope endScope];
            [[MTLCaptureManager sharedCaptureManager] stopCapture];

            [ctx->capture_scope release];
            ctx->capture_scope = nil;

            ctx->capture_started = false;

            if (res != GGML_STATUS_SUCCESS) {
                return res;
            }
        }
    }

    return GGML_STATUS_SUCCESS;
}

void ggml_metal_graph_optimize(ggml_metal_t ctx, struct ggml_cgraph * gf) {
    //const int64_t t_start = ggml_time_us();

    if (ctx->use_graph_optimize) {
        ggml_graph_optimize(gf);
    }

    //printf("%s: graph optimize took %.3f ms\n", __func__, (ggml_time_us() - t_start) / 1000.0);
}

void ggml_metal_event_record(ggml_metal_t ctx, ggml_metal_event_t ev) {
    @autoreleasepool {
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];

        ggml_metal_event_encode_signal(ev, cmd_buf);

        [cmd_buf commit];

        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

void ggml_metal_event_wait(ggml_metal_t ctx, ggml_metal_event_t ev) {
    @autoreleasepool {
        id<MTLCommandQueue> queue = ggml_metal_device_get_queue(ctx->dev);
        id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];

        ggml_metal_event_encode_wait(ev, cmd_buf);

        [cmd_buf commit];

        [ctx->cmd_bufs_ext addObject:cmd_buf];
        ctx->cmd_buf_last = cmd_buf;

        [cmd_buf retain];
    }
}

ggml_metal_event_t ggml_metal_get_ev_cpy(ggml_metal_t ctx) {
    return ctx->ev_cpy;
}

void ggml_metal_set_n_cb(ggml_metal_t ctx, int n_cb) {
    // when fusion stats are collected the graph must be encoded by a single thread so the
    // counters are race-free; override whatever the caller requested
    if (ggml_metal_fusion_info_stats(ctx->finfo) || getenv("GGML_METAL_OP_PROFILE")) {
        n_cb = 0;
    }

    // GGML_METAL_N_CB: override the number of encoder threads (diagnostic)
    if (getenv("GGML_METAL_N_CB")) {
        n_cb = atoi(getenv("GGML_METAL_N_CB"));
    }

    if (ctx->n_cb != n_cb) {
        ctx->n_cb = MIN(n_cb, GGML_METAL_MAX_COMMAND_BUFFERS);

        if (ctx->n_cb > 2) {
            GGML_LOG_WARN("%s: n_cb = %d, using n_cb > 2 is not recommended and can degrade the performance in some cases\n", __func__, n_cb);
        }
    }

    if (ctx->encode_async) {
        Block_release(ctx->encode_async);
    }

    ctx->encode_async = Block_copy(^(size_t iter) {
        const int cb_idx = iter;
        const int n_cb_l = ctx->n_cb;

        int idx_start = 0;
        int idx_end   = ctx->cb_start[0];

        if (cb_idx < n_cb_l) {
            idx_start = ctx->cb_start[cb_idx];
            idx_end   = ctx->cb_start[cb_idx + 1];
        }

        id<MTLCommandBuffer> cmd_buf = ctx->cmd_bufs[cb_idx].obj;

        ggml_metal_op_t ctx_op = ggml_metal_op_init(
            ctx->dev,
            cmd_buf,
            ctx->gf,
            ctx->finfo,
            idx_start,
            idx_end,
            ctx->use_concurrency,
            ctx->capture_compute == 0,
            ctx->debug_graph);

        const bool prof = ggml_metal_prof_enabled();
        if (prof) {
            ggml_metal_prof_init(cmd_buf.device);
        }

        const bool seg = prof && ggml_metal_prof_seg();
        int seg_cur = -1; // seg: the sample slot of the open segment

        int n_dispatch_local = 0;
        for (int idx = 0; idx < ggml_metal_op_n_nodes(ctx_op); ++idx) {
            if (seg) {
                if (g_prof_n < g_prof_max && (seg_cur < 0 || ggml_metal_op_needs_barrier(ctx_op, idx))) {
                    ggml_metal_op_profile_encoder(ctx_op, cmd_buf, g_prof_sbuf[g_prof_n/GGML_METAL_PROF_PER_BUF], g_prof_n%GGML_METAL_PROF_PER_BUF);
                    seg_cur = g_prof_n++;
                    g_prof_label[seg_cur][0] = 0;
                }
            } else if (prof && g_prof_n < g_prof_max) {
                ggml_metal_op_profile_encoder(ctx_op, cmd_buf, g_prof_sbuf[g_prof_n/GGML_METAL_PROF_PER_BUF], g_prof_n%GGML_METAL_PROF_PER_BUF);
            }
            const int res = ggml_metal_op_encode(ctx_op, idx);
            if (res == 0) {
                break;
            }
            struct ggml_tensor * last = ggml_metal_op_node_at(ctx_op, idx + res - 1);
            const bool real = !ggml_is_empty(last) && last->op != GGML_OP_NONE && last->op != GGML_OP_VIEW &&
                last->op != GGML_OP_RESHAPE && last->op != GGML_OP_TRANSPOSE && last->op != GGML_OP_PERMUTE &&
                (last->flags & GGML_TENSOR_FLAG_COMPUTE);
            if (seg) {
                if (seg_cur >= 0 && real) {
                    ggml_metal_prof_label_append(seg_cur, last, res);
                }
            } else if (prof && g_prof_n < g_prof_max) {
                ggml_metal_prof_label(g_prof_n++, last, res);
            }

            idx += res - 1;
            // measurement (mirage-metal-assessment): count real dispatches against raw graph nodes
            n_dispatch_local += 1;
        }

        ggml_metal_op_free(ctx_op);

        if (cb_idx < 2 || ctx->abort_callback == NULL) {
            [cmd_buf commit];
        }

        if (prof) {
            [cmd_buf waitUntilCompleted];
            int64_t n_tok = 0; // ne1 of the first GET_ROWS (the token embedding lookup)
            for (int i = 0; i < ctx->gf->n_nodes && !n_tok; ++i) {
                if (ctx->gf->nodes[i]->op == GGML_OP_GET_ROWS) {
                    n_tok = ctx->gf->nodes[i]->ne[1];
                }
            }
            ggml_metal_prof_collect((int) (ctx->gf->n_nodes*100000 + n_tok), cmd_buf);
        }

        if (getenv("GGML_METAL_DISPATCH_COUNT")) {
            // n_enc = compute encoders issued = real dispatches; raw = graph nodes in this split
            GGML_LOG_INFO("%s: chunk %zu -> %d dispatches, %d raw graph nodes (x%.2f)\n", __func__, iter,
                    n_dispatch_local, (int) (idx_end - idx_start),
                    (double) (idx_end - idx_start) / (double) MAX(n_dispatch_local, 1));
        }
    });

}

void ggml_metal_set_abort_callback(ggml_metal_t ctx, ggml_abort_callback abort_callback, void * user_data) {
    ctx->abort_callback = abort_callback;
    ctx->abort_callback_data = user_data;
}

bool ggml_metal_supports_family(ggml_metal_t ctx, int family) {
    GGML_ASSERT(ctx->dev != nil);

    id<MTLDevice> device = ggml_metal_device_get_obj(ctx->dev);

    return [device supportsFamily:(MTLGPUFamilyApple1 + family - 1)];
}

void ggml_metal_capture_next_compute(ggml_metal_t ctx) {
    ctx->capture_compute = 1;
}
