//! The terminal refuses to start on a configuration it cannot parse, and says
//! why in both places a user may look: stderr and the log file.

use std::path::PathBuf;
use std::process::Command;

#[test]
fn a_config_that_does_not_parse_stops_startup_with_the_reason_on_stderr_and_in_the_log() {
    let home = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("unparseable-config-{}", std::process::id()));
    std::fs::create_dir_all(home.join("core-term")).expect("create the config directory");
    std::fs::write(home.join("core-term/config.json"), "{ not json").expect("write the config");

    let output = Command::new(env!("CARGO_BIN_EXE_core-term"))
        // Were startup to go on, this would end it at once.
        .args(["-c", "exit 0"])
        .env("XDG_CONFIG_HOME", &home)
        .env("XDG_RUNTIME_DIR", &home)
        .env_remove("RUST_LOG")
        .output()
        .expect("run core-term");
    let stderr = String::from_utf8_lossy(&output.stderr);
    let log = std::fs::read_to_string(home.join("core-term.log")).expect("read the log");
    std::fs::remove_dir_all(&home).expect("clean up");

    assert_eq!(output.status.code(), Some(1), "stderr: {stderr}");
    for (place, text) in [("stderr", &*stderr), ("the log", &*log)] {
        assert!(
            text.contains("Configuration error: Failed to parse"),
            "the reason is missing from {place}: {text}"
        );
    }
}
