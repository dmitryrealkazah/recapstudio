#[path = "../src/build_folder.rs"]
pub mod build_folder;

use std::{fs, path::Path};

const ID: &str = "0123456789ab4def8123456789abcdef";

fn rejected(path: &Path) {
    let result = build_folder::open(path.to_str().unwrap(), |_| panic!("Недопустимый запуск"));
    assert!(result.is_err(), "{}", path.display());
}

// @verifies REQ-HIST-001
#[test]
fn opens_only_selected_published_folder() {
    let root = std::env::temp_dir().join(format!("Сборки T25 {}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let exports = root.join("exports");
    let version = exports.join(ID);
    let report = version.join("report.json");
    fs::create_dir_all(&version).unwrap();
    rejected(&version);
    fs::create_dir(&report).unwrap();
    rejected(&version);
    fs::remove_dir(&report).unwrap();
    fs::write(&report, "{}").unwrap();

    let mut opened = None;
    build_folder::open(version.to_str().unwrap(), |path| {
        opened = Some(path.to_owned());
        Ok(())
    })
    .unwrap();
    assert_eq!(opened.as_ref(), Some(&version));
    assert_eq!(
        build_folder::open(version.to_str().unwrap(), |_| Err("Ошибка запуска".into())),
        Err("Ошибка запуска".into())
    );
    rejected(&report);
    rejected(&exports.join("..").join("exports").join(ID));
    for bad in [
        exports.join("pending"),
        exports.join("A".repeat(32)),
        root.join("cache").join(ID),
    ] {
        fs::create_dir_all(&bad).unwrap();
        fs::write(bad.join("report.json"), "{}").unwrap();
        rejected(&bad);
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        symlink(&root, root.join("alias")).unwrap();
        rejected(&root.join("alias/exports").join(ID));
        fs::rename(&report, version.join("real.json")).unwrap();
        symlink("real.json", &report).unwrap();
        rejected(&version);
    }
    fs::remove_dir_all(root).unwrap();
}

// @verifies REQ-HIST-001
#[test]
fn rejects_nonlocal_and_command_inputs() {
    for prefix in [
        "",
        "https://host/",
        "/select,",
        r"\\server\share\",
        r"\\?\C:\",
    ] {
        rejected(&Path::new(prefix).join("exports").join(ID));
    }
}
