//! Generic font loading abstraction.
//!
//! This module provides a trait-based approach to loading font data via
//! [`FontSource`], with built-in implementations for standard in-memory byte
//! containers (`&[u8]`, `&[u8; N]`, `Vec<u8>`, `Box<[u8]>`) as well as
//! [`MmapSource`] for zero-copy memory-mapped files. [`LoadedFont`] owns the
//! source and lends parsed `Font` views.
//!
//! # Example
//!
//! ```
//! use pixelflow_graphics::fonts::loader::{LoadedFont, MmapSource};
//! # const PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/DejaVuSansMono-Fallback.ttf");
//!
//! # fn main() -> std::io::Result<()> {
//! // Compiled into the binary: static byte arrays/slices implement `FontSource`.
//! let embedded = LoadedFont::new(include_bytes!(concat!(
//!     env!("CARGO_MANIFEST_DIR"),
//!     "/assets/DejaVuSansMono-Fallback.ttf"
//! )))
//! .expect("a valid font");
//!
//! // Owned bytes: `Vec<u8>` (and `Box<[u8]>`) implement `FontSource`.
//! let owned = LoadedFont::new(std::fs::read(PATH)?).expect("a valid font");
//!
//! // Mapped from disk: a large font doesn't bloat the binary.
//! let mapped = LoadedFont::new(MmapSource::open(PATH)?).expect("a valid font");
//!
//! assert!(embedded.font().glyph_kernel_scaled('A', 16.0).is_some());
//! assert!(owned.font().glyph_kernel_scaled('A', 16.0).is_some());
//! assert!(mapped.font().glyph_kernel_scaled('A', 16.0).is_some());
//! # Ok(())
//! # }
//! ```

use super::ttf::Font;
use std::fs::File;
use std::io;
use std::path::Path;

#[cfg(unix)]
use std::os::unix::io::AsRawFd;

// ═══════════════════════════════════════════════════════════════════════════
// FontSource Trait
// ═══════════════════════════════════════════════════════════════════════════

/// A source of font data.
///
/// This trait abstracts over backing storage for font bytes:
/// - Borrowed or static byte slices/arrays (`&[u8]`, `&[u8; N]`, e.g. from `include_bytes!()`)
/// - Owned byte buffers (`Vec<u8>`, `Box<[u8]>`)
/// - Memory-mapped files ([`MmapSource`])
///
/// All implementations must provide a contiguous byte slice that remains
/// valid for the lifetime of the source.
pub trait FontSource {
    /// Returns the font data as a byte slice.
    fn as_bytes(&self) -> &[u8];
}

impl FontSource for &[u8] {
    fn as_bytes(&self) -> &[u8] {
        self
    }
}

impl<const N: usize> FontSource for &[u8; N] {
    fn as_bytes(&self) -> &[u8] {
        *self
    }
}

impl FontSource for Vec<u8> {
    fn as_bytes(&self) -> &[u8] {
        self
    }
}

impl FontSource for Box<[u8]> {
    fn as_bytes(&self) -> &[u8] {
        self
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// MmapSource - Memory-mapped file
// ═══════════════════════════════════════════════════════════════════════════

/// Font source backed by a memory-mapped file.
///
/// Memory mapping allows loading large fonts without copying data into
/// the process's heap. The OS lazily pages in font data as needed,
/// making this ideal for large fonts (CJK, emoji, etc.) that would
/// otherwise bloat the binary or consume excessive memory.
///
/// # Platform Support
///
/// - **Unix** (Linux, macOS): Uses `mmap(2)`
/// - **Windows**: Uses `CreateFileMapping`/`MapViewOfFile`
///
/// # Safety
///
/// The mapped file must not be modified or truncated while in use.
/// This is enforced by opening the file in read-only mode.
pub struct MmapSource {
    #[cfg(unix)]
    mmap: MmapInner,
    #[cfg(windows)]
    mmap: MmapInner,
}

#[cfg(unix)]
struct MmapInner {
    ptr: *mut u8,
    len: usize,
}

#[cfg(unix)]
impl MmapInner {
    fn new(file: &File) -> io::Result<Self> {
        use std::ptr;

        let len = file.metadata()?.len() as usize;
        if len == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "cannot mmap empty file",
            ));
        }

        let ptr = unsafe {
            libc::mmap(
                ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };

        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }

        Ok(Self {
            ptr: ptr as *mut u8,
            len,
        })
    }

    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

#[cfg(unix)]
impl Drop for MmapInner {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.len);
        }
    }
}

// SAFETY: The mmap is read-only and the underlying file descriptor is not
// accessible, so the memory region is effectively immutable.
#[cfg(unix)]
unsafe impl Send for MmapInner {}
#[cfg(unix)]
unsafe impl Sync for MmapInner {}

#[cfg(windows)]
struct MmapInner {
    ptr: *mut u8,
    len: usize,
    mapping: std::os::windows::io::RawHandle,
}

#[cfg(windows)]
impl MmapInner {
    fn new(file: &File) -> io::Result<Self> {
        use std::os::windows::io::AsRawHandle;
        use std::ptr;

        let len = file.metadata()?.len() as usize;
        if len == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "cannot mmap empty file",
            ));
        }

        // Create file mapping
        let mapping = unsafe {
            windows_sys::Win32::System::Memory::CreateFileMappingW(
                file.as_raw_handle() as isize,
                ptr::null(),
                windows_sys::Win32::System::Memory::PAGE_READONLY,
                0,
                0,
                ptr::null(),
            )
        };

        if mapping == 0 {
            return Err(io::Error::last_os_error());
        }

        // Map view of file
        let ptr = unsafe {
            windows_sys::Win32::System::Memory::MapViewOfFile(
                mapping,
                windows_sys::Win32::System::Memory::FILE_MAP_READ,
                0,
                0,
                0,
            )
        };

        if ptr.is_null() {
            unsafe {
                windows_sys::Win32::Foundation::CloseHandle(mapping);
            }
            return Err(io::Error::last_os_error());
        }

        Ok(Self {
            ptr: ptr as *mut u8,
            len,
            mapping: mapping as std::os::windows::io::RawHandle,
        })
    }

    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

#[cfg(windows)]
impl Drop for MmapInner {
    fn drop(&mut self) {
        unsafe {
            windows_sys::Win32::System::Memory::UnmapViewOfFile(self.ptr as *const _);
            windows_sys::Win32::Foundation::CloseHandle(self.mapping as isize);
        }
    }
}

#[cfg(windows)]
unsafe impl Send for MmapInner {}
#[cfg(windows)]
unsafe impl Sync for MmapInner {}

impl MmapSource {
    /// Memory-map a font file.
    ///
    /// The file is opened in read-only mode and memory-mapped.
    /// Font data is paged in lazily by the OS.
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let file = File::open(path)?;
        let mmap = MmapInner::new(&file)?;
        Ok(Self { mmap })
    }
}

impl FontSource for MmapSource {
    fn as_bytes(&self) -> &[u8] {
        self.mmap.as_slice()
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// LoadedFont - Owns source and provides Font reference
// ═══════════════════════════════════════════════════════════════════════════

/// A font loaded from a source.
///
/// This struct owns the font source and provides access to a parsed `Font`.
/// The font reference is valid as long as this struct lives.
pub struct LoadedFont<S: FontSource> {
    // We store the source to keep the bytes alive.
    // The Font<'a> will borrow from these bytes.
    source: S,
}

impl<S: FontSource> LoadedFont<S> {
    /// Load and parse a font from the given source.
    ///
    /// Returns `None` if the font data is invalid or cannot be parsed.
    pub fn new(source: S) -> Option<Self> {
        // Validate that we can parse the font
        Font::parse(source.as_bytes())?;
        Some(Self { source })
    }

    /// Get a reference to the parsed font.
    ///
    /// The returned font borrows from this `LoadedFont` and is valid
    /// as long as `self` is not dropped.
    pub fn font(&self) -> Font<'_> {
        // SAFETY: We validated the font data in new(), so this should succeed.
        Font::parse(self.source.as_bytes()).expect("font was validated in new()")
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Tests
// ═══════════════════════════════════════════════════════════════════════════

#[cfg(test)]
mod tests {
    use super::*;

    // Use fallback font checked into git (LFS Noto Sans may not be available)
    const FONT_DATA: &[u8] = include_bytes!("../../assets/DejaVuSansMono-Fallback.ttf");

    #[test]
    fn byte_slice_source() {
        assert_eq!(FONT_DATA.as_bytes().len(), FONT_DATA.len());

        let loaded = LoadedFont::new(FONT_DATA).expect("should parse font");
        assert!(loaded.font().units_per_em > 0);
    }

    #[test]
    fn include_bytes_array_source() {
        let embedded = LoadedFont::new(include_bytes!("../../assets/DejaVuSansMono-Fallback.ttf"))
            .expect("should parse font");
        assert!(embedded.font().glyph_kernel_scaled('A', 16.0).is_some());
    }

    #[test]
    fn vec_and_boxed_slice_sources() {
        let vec_source = FONT_DATA.to_vec();
        assert_eq!(vec_source.as_bytes().len(), FONT_DATA.len());
        let from_vec = LoadedFont::new(vec_source).expect("should parse font");
        assert!(from_vec.font().glyph_kernel_scaled('A', 16.0).is_some());

        let boxed_source: Box<[u8]> = FONT_DATA.into();
        assert_eq!(boxed_source.as_bytes().len(), FONT_DATA.len());
        let from_box = LoadedFont::new(boxed_source).expect("should parse font");
        assert!(from_box.font().glyph_kernel_scaled('A', 16.0).is_some());
    }

    #[test]
    fn invalid_font_returns_none() {
        assert!(LoadedFont::new(vec![0, 1, 2, 3]).is_none());
        assert!(LoadedFont::new(&[0u8, 1, 2, 3]).is_none());
    }

    #[test]
    fn empty_data_returns_none() {
        assert!(LoadedFont::new(Vec::new()).is_none());
        assert!(LoadedFont::new(&[][..]).is_none());
    }

    #[test]
    fn glyph_access_through_loaded_font() {
        let loaded = LoadedFont::new(FONT_DATA).expect("should parse font");

        let font = loaded.font();
        let glyph = font.glyph_kernel_scaled('A', 16.0);
        assert!(glyph.is_some());

        let advance = font.advance_scaled('A', 16.0);
        assert!(advance.is_some());
    }

    #[cfg(unix)]
    #[test]
    fn mmap_source() {
        use std::io::Write;
        use tempfile::NamedTempFile;

        let empty = NamedTempFile::new().expect("create empty temp file");
        let err = MmapSource::open(empty.path())
            .err()
            .expect("empty file should fail to mmap");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);

        // Create a temp file with font data
        let mut temp = NamedTempFile::new().expect("create temp file");
        temp.write_all(FONT_DATA).expect("write font data");
        temp.flush().expect("flush");

        let source = MmapSource::open(temp.path()).expect("mmap font file");
        assert_eq!(source.as_bytes().len(), FONT_DATA.len());

        let loaded = LoadedFont::new(source).expect("should parse font");
        let font = loaded.font();
        assert!(font.glyph_kernel_scaled('A', 16.0).is_some());
    }
}
