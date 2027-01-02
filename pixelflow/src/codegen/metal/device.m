#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

@interface PFProgram : NSObject
// Each entry is a GPU buffer or NSNull while awaiting its first binding.
@property(nonatomic, strong) NSMutableArray *tables;
@property(nonatomic, strong) id<MTLBuffer> output;
@property(nonatomic, strong) id<MTLBuffer> inputs;
@property(nonatomic, strong) id<MTLComputePipelineState> pipeline;
@property(nonatomic, strong) id<MTLCommandQueue> queue;
@end
@implementation PFProgram
@end

static void failure(char *message, size_t capacity, NSString *stage, NSError *error) {
    snprintf(message, capacity, "%s: %s", stage.UTF8String,
             error ? error.localizedDescription.UTF8String : "resource unavailable");
}

void *pf_compile(const char *source, char *message, size_t capacity) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        PFProgram *program = [PFProgram new];
        program.tables = [NSMutableArray new];
        program.queue = [device newCommandQueue];
        if (!program.queue) {
            failure(message, capacity, @"Metal device or queue", nil);
            return NULL;
        }
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:@(source) options:nil error:&error];
        if (!library) {
            failure(message, capacity, @"Metal source", error);
            return NULL;
        }
        id<MTLFunction> entry = [library newFunctionWithName:@"collapse"];
        if (!entry) {
            failure(message, capacity, @"Metal collapse entry", nil);
            return NULL;
        }
        program.pipeline = [device newComputePipelineStateWithFunction:entry error:&error];
        if (!program.pipeline) {
            failure(message, capacity, @"Metal pipeline", error);
            return NULL;
        }
        return (__bridge_retained void *)program;
    }
}

// Only the initializer may write this buffer. Once published it is an input.
void *pf_shared_plane(size_t bytes, float **samples) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device.hasUnifiedMemory || bytes > device.maxBufferLength) return NULL;
        id<MTLBuffer> buffer = [device newBufferWithLength:bytes
                                                 options:MTLResourceStorageModeShared];
        *samples = buffer.contents;
        if (!*samples) return NULL;
        // Rust exposes a safe mutable slice, including to partial writers.
        memset(*samples, 0, bytes);
        return (__bridge_retained void *)buffer;
    }
}

bool pf_add_table(void *handle, const float *data, size_t bytes) {
    @autoreleasepool {
        PFProgram *program = (__bridge PFProgram *)handle;
        id<MTLDevice> device = program.queue.device;
        if (!program.tables || bytes > device.maxBufferLength) return false;
        id<MTLBuffer> table = [device newBufferWithBytes:data length:bytes
                                               options:MTLResourceStorageModeShared];
        if (!table) return false;
        [program.tables addObject:table];
        return true;
    }
}

bool pf_add_parameter(void *handle) {
    PFProgram *program = (__bridge PFProgram *)handle;
    if (!program.tables) return false;
    [program.tables addObject:NSNull.null];
    return true;
}

const float *pf_bind_plane(void *handle, size_t slot, void *storage) {
    PFProgram *program = (__bridge PFProgram *)handle;
    id<MTLBuffer> table = (__bridge id<MTLBuffer>)storage;
    if (slot >= program.tables.count || !table || table.device != program.queue.device ||
        table.storageMode != MTLStorageModeShared)
        return NULL;
    program.tables[slot] = table;
    return table.contents;
}

// Transfer the completed buffer. Future dispatches of this program allocate
// a distinct output, even if another program still holds a reader.
void *pf_take_plane(void *handle) {
    PFProgram *program = (__bridge PFProgram *)handle;
    id<MTLBuffer> completed = program.output;
    program.output = nil;
    return (__bridge_retained void *)completed;
}

void pf_release(void *handle) {
    CFRelease(handle);
}

bool pf_dispatch(void *handle, uint32_t width, uint32_t height, uint32_t tile_w, uint32_t tile_h,
                 uint32_t lanes, const float *args, size_t bytes, const void **output,
                 double *seconds, char *message, size_t capacity) {
    @autoreleasepool {
        PFProgram *program = (__bridge PFProgram *)handle;
        id<MTLDevice> device = program.queue.device;
        size_t elements = (size_t)width * height;
        size_t padded = ((elements + lanes - 1) / lanes) * lanes;
        size_t size = padded * sizeof(float);
        if (size > device.maxBufferLength || bytes > device.maxBufferLength) {
            failure(message, capacity, @"Metal buffer exceeds device limit", nil);
            return false;
        }
        if (!program.output)
            program.output = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
        if (!program.inputs)
            program.inputs = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> inputs = program.inputs;
        if (!inputs.contents || inputs.length != bytes ||
            !program.output.contents || program.output.length != size) {
            failure(message, capacity, @"Metal shared storage", nil);
            return false;
        }
        memcpy(inputs.contents, args, bytes);
        id<MTLCommandBuffer> command = [program.queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!encoder) {
            failure(message, capacity, @"Metal command encoder", nil);
            return false;
        }
        [encoder setComputePipelineState:program.pipeline];
        [encoder setBuffer:program.output offset:0 atIndex:0];
        [encoder setBuffer:inputs offset:0 atIndex:1];
        NSUInteger slot = 2;
        for (id table in program.tables) {
            if (table == NSNull.null) {
                [encoder endEncoding];
                failure(message, capacity, @"unbound Metal plane", nil);
                return false;
            }
            [encoder setBuffer:table offset:0 atIndex:slot++];
        }
        if (!tile_w || !tile_h || !lanes || lanes > program.pipeline.maxTotalThreadsPerThreadgroup) {
            [encoder endEncoding];
            snprintf(message, capacity, "invalid Metal ISA tile %ux%u (%u lanes)", tile_w, tile_h, lanes);
            return false;
        }
        MTLSize groups = MTLSizeMake(((NSUInteger)width + tile_w - 1) / tile_w,
                                     ((NSUInteger)height + tile_h - 1) / tile_h, 1);
        [encoder dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(lanes, 1, 1)];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted) {
            failure(message, capacity, @"Metal execution", command.error);
            return false;
        }
        *output = program.output.contents;
        if (seconds) {
            seconds[0] = command.GPUEndTime - command.GPUStartTime;
            if (!(seconds[0] > 0)) {
                failure(message, capacity, @"Metal GPU timestamps", nil);
                return false;
            }
        }
        return true;
    }
}
