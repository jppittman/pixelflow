#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOSurface/IOSurface.h>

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

// Metal reads the archive via a URL during pipeline creation.
static id<MTLComputePipelineState> install(id<MTLDevice> device,
        MTLComputePipelineDescriptor *pipeline, const void *bytes,
        size_t length, NSError **error) {
    NSURL *url = [[[NSURL fileURLWithPath:NSTemporaryDirectory() isDirectory:YES]
                  URLByAppendingPathComponent:NSUUID.UUID.UUIDString]
                  URLByAppendingPathExtension:@"metallib"];
    NSData *data = [NSData dataWithBytesNoCopy:(void *)bytes length:length freeWhenDone:NO];
    if (![data writeToURL:url options:NSDataWritingWithoutOverwriting error:error]) return nil;
    MTLBinaryArchiveDescriptor *descriptor = [MTLBinaryArchiveDescriptor new];
    descriptor.url = url;
    id<MTLBinaryArchive> archive = [device newBinaryArchiveWithDescriptor:descriptor error:error];
    id<MTLComputePipelineState> state = nil;
    if (archive) {
        pipeline.binaryArchives = @[archive];
        state = [device newComputePipelineStateWithDescriptor:pipeline
                    options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:error];
    }
    NSError *cleanup = nil;
    if (![NSFileManager.defaultManager removeItemAtURL:url error:&cleanup]) {
        *error = cleanup;
        return nil;
    }
    return state;
}

void *pf_compile(uintptr_t definition, const char *source,
                 const uint8_t *libraryBytes, size_t libraryLength,
                 const uint8_t *archiveBytes, size_t archiveLength,
                 char *message, size_t capacity) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        PFProgram *program = [PFProgram new];
        program.tables = [NSMutableArray new];
        program.queue = [device newCommandQueue];
        if (!program.queue) {
            failure(message, capacity, @"Metal device or queue", nil);
            return NULL;
        }
        // Only the immutable driver pipeline belongs to a linked definition.
        // Queues, argument buffers and output storage belong to this instance.
        @synchronized (PFProgram.class) {
            static NSMutableDictionary<NSNumber *, id<MTLComputePipelineState>> *installed;
            if (definition) {
                if (!installed) installed = [NSMutableDictionary new];
                program.pipeline = installed[@(definition)];
                if (program.pipeline && program.pipeline.device == device)
                    return (__bridge_retained void *)program;
            }
            NSError *error = nil;
            id<MTLLibrary> library;
            MTLComputePipelineDescriptor *pipeline = [MTLComputePipelineDescriptor new];
            if (source) {
                library = [device newLibraryWithSource:@(source) options:nil error:&error];
            } else {
                if (!libraryLength || !archiveLength) {
                    failure(message, capacity, @"missing Metal library or archive", nil);
                    return NULL;
                }
                dispatch_data_t data = dispatch_data_create(libraryBytes, libraryLength,
                    dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^{});
                library = [device newLibraryWithData:data error:&error];
            }
            if (!library) {
                failure(message, capacity, @"Metal library", error);
                return NULL;
            }
            id<MTLFunction> entry = [library newFunctionWithName:@"collapse"];
            if (!entry) {
                failure(message, capacity, @"Metal collapse entry", nil);
                return NULL;
            }
            pipeline.computeFunction = entry;
            program.pipeline = source
                ? [device newComputePipelineStateWithDescriptor:pipeline
                    options:MTLPipelineOptionNone reflection:nil error:&error]
                : install(device, pipeline, archiveBytes, archiveLength, &error);
            if (!program.pipeline) {
                failure(message, capacity, @"Metal pipeline", error);
                return NULL;
            }
            if (definition) installed[@(definition)] = program.pipeline;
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

void *pf_texture(IOSurfaceRef surface, char *message, size_t capacity) {
    @autoreleasepool {
        if (IOSurfaceGetPixelFormat(surface) != 'BGRA') {
            failure(message, capacity, @"Metal requires BGRA IOSurface", nil);
            return NULL;
        }
        MTLTextureDescriptor *desc = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
            width:IOSurfaceGetWidth(surface) height:IOSurfaceGetHeight(surface) mipmapped:NO];
        desc.storageMode = MTLStorageModeShared;
        desc.usage = MTLTextureUsageShaderWrite;
        id<MTLTexture> texture = [MTLCreateSystemDefaultDevice()
            newTextureWithDescriptor:desc iosurface:surface plane:0];
        if (!texture) {
            failure(message, capacity, @"Metal IOSurface texture", nil);
            return NULL;
        }
        return (__bridge_retained void *)texture;
    }
}

bool pf_dispatch(void *handle, uint32_t width, uint32_t height, uint32_t tile_w, uint32_t tile_h,
                 uint32_t lanes, const float *args, size_t bytes, void *target, const void **output,
                 double *seconds, char *message, size_t capacity) {
    @autoreleasepool {
        PFProgram *program = (__bridge PFProgram *)handle;
        id<MTLDevice> device = program.queue.device;
        size_t elements = (size_t)width * height;
        size_t padded = ((elements + lanes - 1) / lanes) * lanes;
        size_t size = padded * sizeof(float);
        const uint32_t extent[] = {width, height};
        if (size > device.maxBufferLength || bytes > device.maxBufferLength - sizeof(extent)) {
            failure(message, capacity, @"Metal buffer exceeds device limit", nil);
            return false;
        }
        id<MTLTexture> texture = (__bridge id<MTLTexture>)target;
        if (texture && (texture.device != device || texture.width != width || texture.height != height)) {
            snprintf(message, capacity, "Metal grid %ux%u, texture %lux%lu, same device: %s",
                     width, height, (unsigned long)texture.width, (unsigned long)texture.height,
                     texture.device == device ? "yes" : "no");
            return false;
        }
        if (!texture && program.output.length != size)
            program.output = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
        if (!program.inputs)
            program.inputs = [device newBufferWithLength:bytes + sizeof(extent) options:MTLResourceStorageModeShared];
        id<MTLBuffer> inputs = program.inputs;
        if (!inputs.contents || inputs.length != bytes + sizeof(extent) ||
            (!texture && (!program.output.contents || program.output.length != size))) {
            failure(message, capacity, @"Metal shared storage", nil);
            return false;
        }
        memcpy(inputs.contents, extent, sizeof(extent));
        memcpy((uint8_t *)inputs.contents + sizeof(extent), args, bytes);
        id<MTLCommandBuffer> command = [program.queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!encoder) {
            failure(message, capacity, @"Metal command encoder", nil);
            return false;
        }
        [encoder setComputePipelineState:program.pipeline];
        if (texture)
            [encoder setTexture:texture atIndex:0];
        else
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
        if (!texture) *output = program.output.contents;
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

// Borrowed identity for checking installation lifetime while a program is live.
const void *pf_pipeline_identity(void *handle) {
    PFProgram *program = (__bridge PFProgram *)handle;
    return (__bridge const void *)program.pipeline;
}
