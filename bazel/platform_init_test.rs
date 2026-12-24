use pixelflow_runtime::PlatformInit;

#[test]
fn browser_startup_message_matches_rust() {
    let message = PlatformInit::SetMemoryLimit {
        bytes: 2147483648_u64.try_into().unwrap(),
    };
    let wire = r#"{"setMemoryLimit":{"bytes":2147483648}}"#;
    assert_eq!(serde_json::to_string(&message).unwrap(), wire);
    assert_eq!(serde_json::from_str::<PlatformInit>(wire).unwrap(), message);
    for invalid in [
        r#"{"setMemoryLimit":{"bytes":0}}"#,
        r#"{"setMemoryLimit":{"bytes":65536,"extra":true}}"#,
        r#"{"unknown":{}}"#,
    ] {
        assert!(serde_json::from_str::<PlatformInit>(invalid).is_err());
    }
}
