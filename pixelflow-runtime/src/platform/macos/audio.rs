//! Native macOS audio sink backed directly by AudioToolbox `AudioQueue`.
//!
//! No `cpal` dependency: mirrors the manual Objective-C/CoreGraphics bindings in
//! `sys.rs`. Pulls interleaved `f32` PCM straight from an [`AudioTarget`] or a
//! queue of [`Sink`] blocks without allocating inside the OS audio callback.

#![expect(
    clippy::must_use_candidate,
    reason = "minimal FFI bindings directly mirroring AudioToolbox/AudioQueue.h"
)]

use crate::display::messages::{Sink, Surface};
use crate::error::RuntimeError;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::num::NonZeroU32;
use std::ptr;
use std::sync::{Arc, Mutex};

const K_AUDIO_FORMAT_LINEAR_PCM: u32 = u32::from_be_bytes(*b"lpcm");
const K_AUDIO_FORMAT_FLAG_IS_FLOAT: u32 = 1 << 0;
const K_AUDIO_FORMAT_FLAG_IS_PACKED: u32 = 1 << 3;
const BUFFER_COUNT: usize = 3;

type OSStatus = i32;
type AudioQueueRef = *mut c_void;
type AudioQueueBufferRef = *mut AudioQueueBuffer;

#[repr(C)]
#[derive(Clone, Copy)]
struct AudioStreamBasicDescription {
    sample_rate: f64,
    format_id: u32,
    format_flags: u32,
    bytes_per_packet: u32,
    frames_per_packet: u32,
    bytes_per_frame: u32,
    channels_per_frame: u32,
    bits_per_channel: u32,
    reserved: u32,
}

#[repr(C)]
struct AudioQueueBuffer {
    audio_data_bytes_capacity: u32,
    audio_data: *mut c_void,
    audio_data_byte_size: u32,
    user_data: *mut c_void,
    packet_description_capacity: u32,
    packet_descriptions: *mut c_void,
    packet_description_count: u32,
}

type AudioQueueOutputCallback =
    extern "C" fn(user_data: *mut c_void, aq: AudioQueueRef, buf: AudioQueueBufferRef);

#[link(name = "AudioToolbox", kind = "framework")]
unsafe extern "C" {
    fn AudioQueueNewOutput(
        format: *const AudioStreamBasicDescription,
        callback: AudioQueueOutputCallback,
        user_data: *mut c_void,
        run_loop: *mut c_void,
        run_loop_mode: *mut c_void,
        flags: u32,
        out_aq: *mut AudioQueueRef,
    ) -> OSStatus;
    fn AudioQueueAllocateBuffer(
        aq: AudioQueueRef,
        buffer_byte_size: u32,
        out_buffer: *mut AudioQueueBufferRef,
    ) -> OSStatus;
    fn AudioQueueEnqueueBuffer(
        aq: AudioQueueRef,
        buffer: AudioQueueBufferRef,
        num_packet_descs: u32,
        packet_descs: *const c_void,
    ) -> OSStatus;
    fn AudioQueueStart(aq: AudioQueueRef, start_time: *const c_void) -> OSStatus;
    fn AudioQueueStop(aq: AudioQueueRef, immediate: u8) -> OSStatus;
    fn AudioQueueDispose(aq: AudioQueueRef, immediate: u8) -> OSStatus;
}

enum Source {
    #[cfg(feature = "audio")]
    Target(crate::audio::AudioTarget),
    Blocks(Arc<Mutex<VecDeque<Vec<f32>>>>),
}

struct CallbackState {
    source: Source,
    channels: usize,
    frames_per_buffer: usize,
}

extern "C" fn output_callback(user_data: *mut c_void, aq: AudioQueueRef, buf: AudioQueueBufferRef) {
    // SAFETY: `user_data` points to the heap-pinned `CallbackState` kept alive
    // until `AudioQueueStop`/`AudioQueueDispose` finishes in `Drop`.
    unsafe {
        let state = &mut *(user_data as *mut CallbackState);
        let sample_count = state.frames_per_buffer * state.channels;
        let out = std::slice::from_raw_parts_mut((*buf).audio_data as *mut f32, sample_count);
        match &mut state.source {
            #[cfg(feature = "audio")]
            Source::Target(target) => {
                target.render_frames(out, state.channels, |s| s);
            }
            Source::Blocks(queue) => {
                if let Ok(mut q) = queue.lock() {
                    if let Some(block) = q.pop_front() {
                        let copy = block.len().min(out.len());
                        out[..copy].copy_from_slice(&block[..copy]);
                        out[copy..].fill(0.0);
                    } else {
                        out.fill(0.0);
                    }
                } else {
                    out.fill(0.0);
                }
            }
        }
        (*buf).audio_data_byte_size = (sample_count * std::mem::size_of::<f32>()) as u32;
        let _ = AudioQueueEnqueueBuffer(aq, buf, 0, ptr::null());
    }
}

/// Active macOS AudioQueue output stream. Stops and disposes cleanly on drop.
pub struct MacAudioSink {
    queue: AudioQueueRef,
    state: *mut CallbackState,
    blocks: Option<Arc<Mutex<VecDeque<Vec<f32>>>>>,
    surface: Surface,
}

// SAFETY: `AudioQueueRef` is thread-safe for `AudioQueueStop`/`AudioQueueDispose`
// and `blocks` is guarded by a `Mutex`.
unsafe impl Send for MacAudioSink {}

impl MacAudioSink {
    pub fn default_sample_rate() -> NonZeroU32 {
        NonZeroU32::new(48_000).expect("non-zero sample rate")
    }

    /// Open a sink accepting [`Sink`] blocks submitted via `DisplayData::PresentAudio`.
    pub fn open_blocks(surface: Surface) -> Result<Self, RuntimeError> {
        let blocks = Arc::new(Mutex::new(VecDeque::new()));
        let sink = Self::start_with(surface, Source::Blocks(Arc::clone(&blocks)), Some(blocks))?;
        Ok(sink)
    }

    /// Open a sink pulling directly from an [`AudioTarget`] (for `EngineTroupe::play_with_audio`).
    #[cfg(feature = "audio")]
    pub fn open_target(
        target: crate::audio::AudioTarget,
        sample_rate: NonZeroU32,
        channels: u16,
        frames_per_buffer: u32,
    ) -> Result<Self, RuntimeError> {
        let surface = Surface {
            id: crate::api::private::WindowId::PRIMARY,
            logical: crate::geometry::LogicalSize::new(frames_per_buffer, u32::from(channels)),
            physical: crate::geometry::PhysicalSize::new(frames_per_buffer, u32::from(channels)),
            scale: f64::from(sample_rate.get()),
        };
        Self::start_with(surface, Source::Target(target), None)
    }

    fn start_with(
        surface: Surface,
        source: Source,
        blocks: Option<Arc<Mutex<VecDeque<Vec<f32>>>>>,
    ) -> Result<Self, RuntimeError> {
        let frames_per_buffer = surface.physical.width.max(64) as usize;
        let channels = surface.physical.height.max(1) as usize;
        let sample_rate = if surface.scale > 0.0 {
            surface.scale
        } else {
            48_000.0
        };
        let bytes_per_frame = (channels * std::mem::size_of::<f32>()) as u32;
        let desc = AudioStreamBasicDescription {
            sample_rate,
            format_id: K_AUDIO_FORMAT_LINEAR_PCM,
            format_flags: K_AUDIO_FORMAT_FLAG_IS_FLOAT | K_AUDIO_FORMAT_FLAG_IS_PACKED,
            bytes_per_packet: bytes_per_frame,
            frames_per_packet: 1,
            bytes_per_frame,
            channels_per_frame: channels as u32,
            bits_per_channel: 32,
            reserved: 0,
        };

        let state = Box::into_raw(Box::new(CallbackState {
            source,
            channels,
            frames_per_buffer,
        }));
        let mut queue: AudioQueueRef = ptr::null_mut();
        let status = unsafe {
            AudioQueueNewOutput(
                &desc,
                output_callback,
                state as *mut c_void,
                ptr::null_mut(),
                ptr::null_mut(),
                0,
                &mut queue,
            )
        };
        if status != 0 || queue.is_null() {
            unsafe {
                drop(Box::from_raw(state));
            }
            return Err(RuntimeError::InitError(format!(
                "AudioQueueNewOutput failed: OSStatus {status}"
            )));
        }

        let buf_bytes = (frames_per_buffer * channels * std::mem::size_of::<f32>()) as u32;
        for _ in 0..BUFFER_COUNT {
            let mut buf: AudioQueueBufferRef = ptr::null_mut();
            let alloc = unsafe { AudioQueueAllocateBuffer(queue, buf_bytes, &mut buf) };
            if alloc != 0 || buf.is_null() {
                unsafe {
                    let _ = AudioQueueDispose(queue, 1);
                    drop(Box::from_raw(state));
                }
                return Err(RuntimeError::InitError(format!(
                    "AudioQueueAllocateBuffer failed: OSStatus {alloc}"
                )));
            }
            output_callback(state as *mut c_void, queue, buf);
        }

        let start = unsafe { AudioQueueStart(queue, ptr::null()) };
        if start != 0 {
            unsafe {
                let _ = AudioQueueDispose(queue, 1);
                drop(Box::from_raw(state));
            }
            return Err(RuntimeError::InitError(format!(
                "AudioQueueStart failed: OSStatus {start}"
            )));
        }

        Ok(Self {
            queue,
            state,
            blocks,
            surface,
        })
    }

    pub fn surface(&self) -> Surface {
        self.surface
    }

    /// Submit one interleaved `f32` audio block for playback.
    pub fn submit(&mut self, sink: Sink) {
        if let Some(queue) = &self.blocks
            && let Ok(mut q) = queue.lock()
        {
            q.push_back(sink.block);
        }
    }
}

impl Drop for MacAudioSink {
    fn drop(&mut self) {
        unsafe {
            let _ = AudioQueueStop(self.queue, 1);
            let _ = AudioQueueDispose(self.queue, 1);
            drop(Box::from_raw(self.state));
        }
    }
}
