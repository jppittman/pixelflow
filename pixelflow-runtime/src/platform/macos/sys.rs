//! Raw System Bindings (The Engine Room)
//!
//! This module contains the raw `extern "C"` definitions and unsafe
//! typed helper functions for the Objective-C runtime.
//!
//! # Safety
//!
//! Everything here is unsafe. This is lowest-level FFI.

#![expect(
    clippy::missing_safety_doc,
    clippy::must_use_candidate,
    clippy::too_many_arguments,
    reason = "these internal helpers directly mirror variadic Objective-C runtime calls"
)]

use std::ffi::c_void;

// --- Types ---

pub type Id = *mut c_void;
pub type Sel = *mut c_void;
pub type Class = *mut c_void;
pub type BOOL = i8;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CGSize {
    pub width: f64,
    pub height: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CGPoint {
    pub x: f64,
    pub y: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CGRect {
    pub origin: CGPoint,
    pub size: CGSize,
}

pub const YES: BOOL = 1;
pub const NO: BOOL = 0;

pub const NS_APP_DEFINED: u64 = 15;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MTLOrigin {
    pub x: usize, // NSUInteger
    pub y: usize,
    pub z: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MTLSize {
    pub width: usize,
    pub height: usize,
    pub depth: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MTLRegion {
    pub origin: MTLOrigin,
    pub size: MTLSize,
}

impl MTLRegion {
    pub fn new_2d(x: usize, y: usize, width: usize, height: usize) -> Self {
        Self {
            origin: MTLOrigin { x, y, z: 0 },
            size: MTLSize {
                width,
                height,
                depth: 1,
            },
        }
    }
}

// --- Raw FFI ---

#[link(name = "Cocoa", kind = "framework")]
unsafe extern "C" {
    pub fn objc_getClass(name: *const u8) -> Class;
    pub fn sel_registerName(name: *const u8) -> Sel;
    pub fn objc_msgSend(self_: Id, op: Sel, ...) -> Id;
    pub fn objc_allocateClassPair(superclass: Class, name: *const u8, extra_bytes: usize) -> Class;
    pub fn objc_registerClassPair(cls: Class);
    pub fn class_addMethod(cls: Class, name: Sel, imp: *const c_void, types: *const u8) -> BOOL;
    /// AppKit's alert sound.
    #[link_name = "NSBeep"]
    pub fn ns_beep();
}

pub type DispatchQueue = *mut c_void;
pub type DispatchFunction = extern "C" fn(Id);

// libdispatch is part of libSystem, which every macOS binary links
// implicitly; no explicit #[link] is needed the way it is for libobjc above.
//
// `dispatch_get_main_queue()` is a header-only `dispatch/queue.h` inline that
// just takes the address of this global — it is not itself an exported
// function symbol, so we bind the global directly instead.
unsafe extern "C" {
    static _dispatch_main_q: c_void;
    pub fn dispatch_async_f(queue: DispatchQueue, context: Id, work: DispatchFunction);
}

#[inline(always)]
pub unsafe fn dispatch_get_main_queue() -> DispatchQueue {
    std::ptr::addr_of!(_dispatch_main_q) as DispatchQueue
}

// --- Inline Helpers ---

/// Get a class by name.
/// Use `b"ClassName\0"` for zero allocation.
#[inline(always)]
pub unsafe fn class(name: &[u8]) -> Class {
    // SAFETY: Caller guarantees `name` is a NUL-terminated C string.
    unsafe { objc_getClass(name.as_ptr()) }
}

/// Get a selector by name.
/// Use `b"selectorName\0"` for zero allocation.
#[inline(always)]
pub unsafe fn sel(name: &[u8]) -> Sel {
    // SAFETY: Caller guarantees `name` is a NUL-terminated C string.
    unsafe { sel_registerName(name.as_ptr()) }
}

/// Message Send (0 args, return R)
#[inline(always)]
pub unsafe fn send<R>(obj: Id, sel: Sel) -> R {
    // SAFETY: Caller guarantees `obj` and `sel` are valid and `R` matches the method's ABI.
    unsafe {
        let fn_ptr: unsafe extern "C" fn(Id, Sel) -> R =
            std::mem::transmute(objc_msgSend as *const c_void);
        fn_ptr(obj, sel)
    }
}

/// Message Send (1 arg)
#[inline(always)]
pub unsafe fn send_1<R, A>(obj: Id, sel: Sel, a: A) -> R {
    // SAFETY: Caller guarantees `obj` and `sel` are valid and `(A) -> R` matches the method's ABI.
    unsafe {
        let fn_ptr: unsafe extern "C" fn(Id, Sel, A) -> R =
            std::mem::transmute(objc_msgSend as *const c_void);
        fn_ptr(obj, sel, a)
    }
}

/// Message Send (2 args)
#[inline(always)]
pub unsafe fn send_2<R, A, B>(obj: Id, sel: Sel, a: A, b: B) -> R {
    // SAFETY: Caller guarantees `obj` and `sel` are valid and `(A, B) -> R` matches the method's ABI.
    unsafe {
        let fn_ptr: unsafe extern "C" fn(Id, Sel, A, B) -> R =
            std::mem::transmute(objc_msgSend as *const c_void);
        fn_ptr(obj, sel, a, b)
    }
}

/// Message Send (3 args)
#[inline(always)]
pub unsafe fn send_3<R, A, B, C>(obj: Id, sel: Sel, a: A, b: B, c: C) -> R {
    // SAFETY: Caller guarantees `obj` and `sel` are valid and `(A, B, C) -> R` matches the method's ABI.
    unsafe {
        let fn_ptr: unsafe extern "C" fn(Id, Sel, A, B, C) -> R =
            std::mem::transmute(objc_msgSend as *const c_void);
        fn_ptr(obj, sel, a, b, c)
    }
}

/// Message Send (4 args)
#[inline(always)]
pub unsafe fn send_4<R, A, B, C, D>(obj: Id, sel: Sel, a: A, b: B, c: C, d: D) -> R {
    // SAFETY: Caller guarantees `obj` and `sel` are valid and `(A, B, C, D) -> R` matches the method's ABI.
    unsafe {
        let fn_ptr: unsafe extern "C" fn(Id, Sel, A, B, C, D) -> R =
            std::mem::transmute(objc_msgSend as *const c_void);
        fn_ptr(obj, sel, a, b, c, d)
    }
}
