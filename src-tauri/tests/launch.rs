use std::path::Path;

// @verifies REQ-RUN-001
#[test]
fn launch_from_this_checkout_without_path_lookup() {
    let command = recapstudio::python();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    assert_eq!(command.get_current_dir(), Some(root));
    let executable = Path::new(command.get_program());
    assert!(executable.is_absolute());
    assert!(executable.starts_with(root.join(".venv")));
    assert_eq!(command.get_args().collect::<Vec<_>>(), ["-X", "utf8", "-u"]);
}
