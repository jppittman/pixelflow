use std::fmt;

#[derive(Debug)]
pub enum RuntimeError {
    XInitThreadsFailed,
    XOpenDisplayFailed,
    XCreateImageFailed,
    XShmPutImageFailed,
    XUnsupportedVisual(String),
    InitError(String),
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::XInitThreadsFailed => write!(f, "XInitThreads failed"),
            Self::XOpenDisplayFailed => write!(f, "Failed to open X display"),
            Self::XCreateImageFailed => write!(f, "XCreateImage failed"),
            Self::XShmPutImageFailed => write!(f, "XShmPutImage failed"),
            Self::XUnsupportedVisual(why) => write!(f, "{why}"),
            Self::InitError(s) => write!(f, "Failed to init: {}", s),
        }
    }
}

impl std::error::Error for RuntimeError {}
