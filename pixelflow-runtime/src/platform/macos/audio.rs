//! Native macOS audio sink backed directly by AudioToolbox `AudioQueue`.
//!
//! No `cpal` dependency: mirrors the manual Objective-C/CoreGraphics bindings in
//! `sys.rs`. The queue's callback pulls interleaved `f32` PCM straight from an
//! [`AudioTarget`] without allocating.

#![expect(
    clippy::must_use_candidate,
    reason = "minimal FFI bindings directly mirroring AudioToolbox/AudioQueue.h"
)]

use super::cocoa::{make_nsstring, nsstring_to_string};
use crate::api::public::{AudioDevice, SinkDescriptor};
use crate::audio::timeline::Moment;
use crate::audio::{AudioTarget, NotANumber};
use crate::display::messages::Surface;
use crate::error::RuntimeError;
use std::ffi::c_void;
use std::num::NonZeroU32;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::thread::{self, JoinHandle, Thread};
use std::time::{Duration, Instant};

const RATE: NonZeroU32 = NonZeroU32::new(48_000).expect("non-zero sample rate");
const CHANNELS: usize = 2;
const FRAMES: usize = 512;
const SAMPLES: usize = FRAMES * CHANNELS;
const BLOCK_BYTES: u32 = (SAMPLES * size_of::<f32>()) as u32;
const BUFFER_COUNT: usize = 3;

type OSStatus = i32;
type AudioQueueRef = *mut c_void;
type AudioQueueBufferRef = *mut AudioQueueBuffer;
type AudioObjectId = u32;

const fn four_cc(code: &[u8; 4]) -> u32 {
    u32::from_be_bytes(*code)
}

const K_AUDIO_FORMAT_LINEAR_PCM: u32 = four_cc(b"lpcm");
const K_AUDIO_FORMAT_FLAG_IS_FLOAT: u32 = 1 << 0;
const K_AUDIO_FORMAT_FLAG_IS_PACKED: u32 = 1 << 3;
const K_AUDIO_TIME_STAMP_SAMPLE_TIME_VALID: u32 = 1 << 0;
const K_AUDIO_QUEUE_PROPERTY_CURRENT_DEVICE: u32 = four_cc(b"aqcd");
const K_AUDIO_OBJECT_SYSTEM_OBJECT: AudioObjectId = 1;

/// Which of an audio object's properties to read.
#[repr(C)]
#[derive(Clone, Copy)]
struct AudioObjectPropertyAddress {
    selector: u32,
    scope: u32,
    element: u32,
}

impl AudioObjectPropertyAddress {
    const fn global(selector: &[u8; 4]) -> Self {
        Self {
            selector: four_cc(selector),
            scope: four_cc(b"glob"),
            element: 0,
        }
    }
    const fn output(selector: &[u8; 4]) -> Self {
        Self {
            scope: four_cc(b"outp"),
            ..Self::global(selector)
        }
    }
}

const DEFAULT_OUTPUT_DEVICE: AudioObjectPropertyAddress =
    AudioObjectPropertyAddress::global(b"dOut");
const DEVICES: AudioObjectPropertyAddress = AudioObjectPropertyAddress::global(b"dev#");
const OUTPUT_STREAMS: AudioObjectPropertyAddress = AudioObjectPropertyAddress::output(b"stm#");
const DEVICE_UID: AudioObjectPropertyAddress = AudioObjectPropertyAddress::global(b"uid ");
const DEVICE_NAME: AudioObjectPropertyAddress = AudioObjectPropertyAddress::global(b"lnam");
const DEVICE_FROM_UID: AudioObjectPropertyAddress = AudioObjectPropertyAddress::global(b"uidd");
const NOMINAL_SAMPLE_RATE: AudioObjectPropertyAddress = AudioObjectPropertyAddress::global(b"nsrt");
const DEVICE_LATENCY: AudioObjectPropertyAddress = AudioObjectPropertyAddress::output(b"ltnc");
const SAFETY_OFFSET: AudioObjectPropertyAddress = AudioObjectPropertyAddress::output(b"saft");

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

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct AudioTimeStamp {
    sample_time: f64,
    host_time: u64,
    rate_scalar: f64,
    word_clock_time: u64,
    smpte_time: [u32; 6],
    flags: u32,
    reserved: u32,
}

const _: () = assert!(size_of::<AudioTimeStamp>() == 64);

impl AudioTimeStamp {
    fn sample(&self) -> Option<f64> {
        (self.flags & K_AUDIO_TIME_STAMP_SAMPLE_TIME_VALID != 0).then_some(self.sample_time)
    }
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
    fn AudioQueueSetProperty(
        aq: AudioQueueRef,
        property: u32,
        data: *const c_void,
        data_size: u32,
    ) -> OSStatus;
    fn AudioQueueAllocateBuffer(
        aq: AudioQueueRef,
        buffer_byte_size: u32,
        out_buffer: *mut AudioQueueBufferRef,
    ) -> OSStatus;
    fn AudioQueueEnqueueBufferWithParameters(
        aq: AudioQueueRef,
        buffer: AudioQueueBufferRef,
        num_packet_descs: u32,
        packet_descs: *const c_void,
        trim_frames_at_start: u32,
        trim_frames_at_end: u32,
        num_param_values: u32,
        param_values: *const c_void,
        start_time: *const AudioTimeStamp,
        out_actual_start_time: *mut AudioTimeStamp,
    ) -> OSStatus;
    fn AudioQueueGetCurrentTime(
        aq: AudioQueueRef,
        timeline: *mut c_void,
        out_time_stamp: *mut AudioTimeStamp,
        out_timeline_discontinuity: *mut u8,
    ) -> OSStatus;
    fn AudioQueueStart(aq: AudioQueueRef, start_time: *const c_void) -> OSStatus;
    fn AudioQueueStop(aq: AudioQueueRef, immediate: u8) -> OSStatus;
    fn AudioQueueDispose(aq: AudioQueueRef, immediate: u8) -> OSStatus;
}

#[link(name = "CoreAudio", kind = "framework")]
unsafe extern "C" {
    fn AudioObjectGetPropertyDataSize(
        object: AudioObjectId,
        address: *const AudioObjectPropertyAddress,
        qualifier_size: u32,
        qualifier: *const c_void,
        data_size: *mut u32,
    ) -> OSStatus;
    fn AudioObjectGetPropertyData(
        object: AudioObjectId,
        address: *const AudioObjectPropertyAddress,
        qualifier_size: u32,
        qualifier: *const c_void,
        data_size: *mut u32,
        data: *mut c_void,
    ) -> OSStatus;
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFRelease(cf: *const c_void);
}

fn check(call: &str, status: OSStatus) -> Result<(), RuntimeError> {
    if status == 0 {
        return Ok(());
    }
    Err(RuntimeError::InitError(format!(
        "{call} failed: OSStatus {status}"
    )))
}

/// An owned `CFString`, which is how CoreAudio passes text.
struct CfString(*const c_void);

impl CfString {
    fn new(text: &str) -> Self {
        // `NSString` and `CFString` are the same object, owned here.
        Self(make_nsstring(text).cast_const().cast())
    }

    /// Read a text property.
    fn property(
        object: AudioObjectId,
        address: AudioObjectPropertyAddress,
    ) -> Result<Self, RuntimeError> {
        // SAFETY: a text property holds one `CFStringRef`, which the caller
        // then owns.
        let text = unsafe { property(object, address, ptr::null::<c_void>())? };
        if text.is_null() {
            return Err(RuntimeError::InitError("CoreAudio gave no text".into()));
        }
        Ok(Self(text))
    }

    fn text(&self) -> String {
        nsstring_to_string(self.0.cast_mut().cast())
    }

    /// The device whose UID this is.
    fn device(&self) -> Result<AudioObjectId, RuntimeError> {
        let mut device: AudioObjectId = 0;
        let mut size = size_of::<AudioObjectId>() as u32;
        // SAFETY: the qualifier is one `CFStringRef` and the output one id.
        let status = unsafe {
            AudioObjectGetPropertyData(
                K_AUDIO_OBJECT_SYSTEM_OBJECT,
                &DEVICE_FROM_UID,
                size_of::<*const c_void>() as u32,
                (&raw const self.0).cast(),
                &mut size,
                (&raw mut device).cast(),
            )
        };
        check("AudioObjectGetPropertyData(device UID)", status)?;
        if device == 0 {
            return Err(RuntimeError::InitError("no such audio device".into()));
        }
        Ok(device)
    }
}

impl Drop for CfString {
    fn drop(&mut self) {
        // SAFETY: this holds an owned reference that is not null.
        unsafe { CFRelease(self.0) };
    }
}

/// Read a property over `value`.
///
/// # Safety
/// `T` must be the number or pointer the property is documented to hold.
unsafe fn property<T: Copy>(
    object: AudioObjectId,
    address: AudioObjectPropertyAddress,
    mut value: T,
) -> Result<T, RuntimeError> {
    let mut size = size_of::<T>() as u32;
    // SAFETY: the output is as large as `size` says.
    let status = unsafe {
        AudioObjectGetPropertyData(
            object,
            &address,
            0,
            ptr::null(),
            &mut size,
            (&raw mut value).cast(),
        )
    };
    check("AudioObjectGetPropertyData", status)?;
    Ok(value)
}

/// How many ids a property lists.
fn count(
    object: AudioObjectId,
    address: AudioObjectPropertyAddress,
) -> Result<usize, RuntimeError> {
    let mut size = 0;
    // SAFETY: `size` is a valid out pointer.
    let status =
        unsafe { AudioObjectGetPropertyDataSize(object, &address, 0, ptr::null(), &mut size) };
    check("AudioObjectGetPropertyDataSize", status)?;
    Ok(size as usize / size_of::<AudioObjectId>())
}

/// The output devices CoreAudio has now.
pub fn devices() -> Result<Vec<AudioDevice>, RuntimeError> {
    let mut ids: Vec<AudioObjectId> = vec![0; count(K_AUDIO_OBJECT_SYSTEM_OBJECT, DEVICES)?];
    let mut size = size_of_val(ids.as_slice()) as u32;
    // SAFETY: the output is as large as `size` says.
    let status = unsafe {
        AudioObjectGetPropertyData(
            K_AUDIO_OBJECT_SYSTEM_OBJECT,
            &DEVICES,
            0,
            ptr::null(),
            &mut size,
            ids.as_mut_ptr().cast(),
        )
    };
    check("AudioObjectGetPropertyData(devices)", status)?;
    // One may have gone since they were counted.
    ids.truncate(size as usize / size_of::<AudioObjectId>());
    let mut devices = Vec::new();
    for id in ids {
        match offered(id) {
            Ok(device) => devices.extend(device),
            // Or since they were listed, which is no reason to hide the rest.
            Err(e) => log::warn!("skipping audio device {id}: {e}"),
        }
    }
    Ok(devices)
}

/// The device `id`, unless it only records.
fn offered(id: AudioObjectId) -> Result<Option<AudioDevice>, RuntimeError> {
    if count(id, OUTPUT_STREAMS)? == 0 {
        return Ok(None);
    }
    let [uid, name] = [DEVICE_UID, DEVICE_NAME].map(|text| CfString::property(id, text));
    Ok(Some(AudioDevice {
        name: uid?.text(),
        label: name?.text(),
    }))
}

/// How long `device` holds a sample after the queue hands it over.
fn device_latency(device: AudioObjectId) -> Result<Duration, RuntimeError> {
    // SAFETY: these properties are two frame counts and a rate.
    let (frames, rate) = unsafe {
        let latency: u32 = property(device, DEVICE_LATENCY, 0)?;
        let safety: u32 = property(device, SAFETY_OFFSET, 0)?;
        let rate: f64 = property(device, NOMINAL_SAMPLE_RATE, 0.)?;
        (f64::from(latency) + f64::from(safety), rate)
    };
    Ok(Duration::from_secs_f64(frames / rate))
}

/// What a sink's own thread sleeps on, and wakes to handle.
#[derive(Default)]
struct Events {
    closed: AtomicBool,
    not_a_number: AtomicBool,
    /// Why the queue refused a buffer, or zero. It is not offered again.
    refused: AtomicI32,
}

/// What the callback owns while the queue runs.
struct Playing {
    target: AudioTarget,
    events: Arc<Events>,
    /// The sink's own thread, which may wait and log where the callback may not.
    owner: Thread,
    latency: Duration,
    /// Where the next buffer starts on the queue's own timeline.
    next: f64,
}

impl Playing {
    /// When the next buffer enqueued will be heard.
    fn heard(&self, aq: AudioQueueRef) -> Moment {
        let mut now = AudioTimeStamp::default();
        // SAFETY: the queue is alive and `now` is a valid out pointer.
        let status =
            unsafe { AudioQueueGetCurrentTime(aq, ptr::null_mut(), &mut now, ptr::null_mut()) };
        // The queue has no time until it starts, which it does at zero.
        let current = now.sample().filter(|_| status == 0).unwrap_or(0.);
        let queued = (self.next - current).max(0.) / f64::from(RATE.get());
        Moment::from(Instant::now()) + self.latency + Duration::from_secs_f64(queued)
    }

    /// Queue `buf` to play next.
    ///
    /// # Safety
    /// `buf` must belong to `aq`, hold `BLOCK_BYTES`, and not be queued now.
    unsafe fn enqueue(&mut self, aq: AudioQueueRef, buf: AudioQueueBufferRef) -> OSStatus {
        let mut start = AudioTimeStamp::default();
        // SAFETY: the caller vouches for the buffer.
        let status = unsafe {
            (*buf).audio_data_byte_size = BLOCK_BYTES;
            AudioQueueEnqueueBufferWithParameters(
                aq,
                buf,
                0,
                ptr::null(),
                0,
                0,
                0,
                ptr::null(),
                ptr::null(),
                &mut start,
            )
        };
        self.next = start.sample().unwrap_or(self.next) + FRAMES as f64;
        status
    }
}

extern "C" fn output_callback(user_data: *mut c_void, aq: AudioQueueRef, buf: AudioQueueBufferRef) {
    // SAFETY: `user_data` is the `Playing` that `Queue` keeps alive until the
    // queue is disposed of. The queue makes one call at a time, and the calls
    // that prime it are finished before it starts.
    let playing = unsafe { &mut *user_data.cast::<Option<Playing>>() };
    let playing = playing.as_mut().expect("audio queue ran before its scene");
    // SAFETY: every buffer was allocated with room for `BLOCK_BYTES`.
    let block = unsafe { std::slice::from_raw_parts_mut((*buf).audio_data.cast(), SAMPLES) };
    let heard = playing.heard(aq);
    if playing
        .target
        .render_frames(heard, block, CHANNELS)
        .is_err()
        && !playing.events.not_a_number.swap(true, Ordering::Relaxed)
    {
        playing.owner.unpark();
    }
    // SAFETY: the queue just gave this buffer back.
    let status = unsafe { playing.enqueue(aq, buf) };
    if status != 0 {
        playing.events.refused.store(status, Ordering::Relaxed);
        playing.owner.unpark();
    }
}

/// An AudioQueue and the state its callback uses.
struct Queue {
    queue: AudioQueueRef,
    playing: *mut Option<Playing>,
}

// SAFETY: AudioQueue calls may come from any thread, and `playing` is touched
// only by the callback once the queue has started.
unsafe impl Send for Queue {}

impl Queue {
    fn open(device: Option<&CfString>) -> Result<Self, RuntimeError> {
        let bytes_per_frame = (CHANNELS * size_of::<f32>()) as u32;
        let format = AudioStreamBasicDescription {
            sample_rate: f64::from(RATE.get()),
            format_id: K_AUDIO_FORMAT_LINEAR_PCM,
            format_flags: K_AUDIO_FORMAT_FLAG_IS_FLOAT | K_AUDIO_FORMAT_FLAG_IS_PACKED,
            bytes_per_packet: bytes_per_frame,
            frames_per_packet: 1,
            bytes_per_frame,
            channels_per_frame: CHANNELS as u32,
            bits_per_channel: u32::BITS,
            reserved: 0,
        };
        let mut this = Self {
            queue: ptr::null_mut(),
            playing: Box::into_raw(Box::new(None)),
        };
        // SAFETY: the format is complete and `playing` outlives the queue.
        let status = unsafe {
            AudioQueueNewOutput(
                &format,
                output_callback,
                this.playing.cast(),
                ptr::null_mut(),
                ptr::null_mut(),
                0,
                &mut this.queue,
            )
        };
        check("AudioQueueNewOutput", status)?;
        if let Some(uid) = device {
            // SAFETY: the property is one `CFStringRef`, which the queue retains.
            let status = unsafe {
                AudioQueueSetProperty(
                    this.queue,
                    K_AUDIO_QUEUE_PROPERTY_CURRENT_DEVICE,
                    (&raw const uid.0).cast(),
                    size_of::<*const c_void>() as u32,
                )
            };
            check("AudioQueueSetProperty(device)", status)?;
        }
        Ok(this)
    }

    fn start(&self, playing: Playing) -> Result<(), RuntimeError> {
        // SAFETY: the queue has not started, so nothing else uses `playing`.
        let playing = unsafe { (*self.playing).insert(playing) };
        // A device takes a while to start, and until then nothing says when a
        // sample will be heard. So it starts on silence, and the scene's first
        // sample is drawn once the queue has a clock.
        for _ in 0..BUFFER_COUNT {
            let mut buf: AudioQueueBufferRef = ptr::null_mut();
            // SAFETY: the queue is alive and `buf` is a valid out pointer.
            let status = unsafe { AudioQueueAllocateBuffer(self.queue, BLOCK_BYTES, &mut buf) };
            check("AudioQueueAllocateBuffer", status)?;
            // SAFETY: the new buffer has room for `BLOCK_BYTES`.
            let status = unsafe {
                (*buf)
                    .audio_data
                    .cast::<u8>()
                    .write_bytes(0, BLOCK_BYTES as usize);
                playing.enqueue(self.queue, buf)
            };
            check("AudioQueueEnqueueBuffer", status)?;
        }
        // SAFETY: the queue is alive.
        check("AudioQueueStart", unsafe {
            AudioQueueStart(self.queue, ptr::null())
        })
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        // SAFETY: an immediate stop and disposal return after the last callback,
        // so `playing` has no other user.
        unsafe {
            if !self.queue.is_null() {
                for status in [
                    AudioQueueStop(self.queue, 1),
                    AudioQueueDispose(self.queue, 1),
                ] {
                    if status != 0 {
                        log::warn!("closing an AudioQueue failed: OSStatus {status}");
                    }
                }
            }
            drop(Box::from_raw(self.playing));
        }
    }
}

/// An open device and the scene playing on it. Dropping it closes the device.
pub struct MacAudioSink {
    events: Arc<Events>,
    thread: Option<JoinHandle<()>>,
    surface: Surface,
}

impl MacAudioSink {
    /// Open the device, then compile and start the scene on another thread.
    pub fn open(settings: SinkDescriptor) -> Result<Self, RuntimeError> {
        let SinkDescriptor { id, device, scene } = settings;
        let uid = device.map(|device| CfString::new(&device.name));
        let queue = Queue::open(uid.as_ref())?;
        let device = match &uid {
            Some(uid) => uid.device()?,
            // SAFETY: the property is one object id.
            None => unsafe { property(K_AUDIO_OBJECT_SYSTEM_OBJECT, DEFAULT_OUTPUT_DEVICE, 0)? },
        };
        let latency = device_latency(device)?;
        let events = Arc::<Events>::default();
        let watched = events.clone();
        let thread = thread::spawn(move || {
            let playing = Playing {
                target: scene.prepare(RATE),
                events: watched.clone(),
                owner: thread::current(),
                latency,
                next: 0.,
            };
            if let Err(e) = queue.start(playing) {
                log::error!("audio sink {} ended: {e}", id.0);
                return;
            }
            let mut reported = false;
            while !watched.closed.load(Ordering::Relaxed) {
                let refused = watched.refused.load(Ordering::Relaxed);
                if refused != 0 {
                    log::error!(
                        "audio sink {} ended: AudioQueue refused a buffer: OSStatus {refused}",
                        id.0
                    );
                    return;
                }
                if !reported && watched.not_a_number.load(Ordering::Relaxed) {
                    reported = true;
                    log::error!("audio sink {} is silent where {NotANumber}", id.0);
                }
                thread::park();
            }
            drop(queue);
        });
        Ok(Self {
            events,
            thread: Some(thread),
            surface: Surface {
                id,
                width_px: FRAMES as u32,
                height_px: CHANNELS as u32,
                frame_width: FRAMES as u32,
                frame_height: CHANNELS as u32,
                scale: f64::from(RATE.get()),
            },
        })
    }

    pub fn surface(&self) -> Surface {
        self.surface
    }
}

impl Drop for MacAudioSink {
    fn drop(&mut self) {
        let thread = self.thread.take().expect("sink closed twice");
        self.events.closed.store(true, Ordering::Relaxed);
        thread.thread().unpark();
        if thread.join().is_err() {
            log::error!("CoreAudio playback thread panicked");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn listed_devices_have_labels_and_are_found_again() {
        for device in devices().expect("list the output devices") {
            assert!(!device.label().is_empty());
            CfString::new(&device.name)
                .device()
                .expect("find a listed device");
        }
    }
}
