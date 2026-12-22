use std::{fs, path::Path};

const INVALID: &str = "Нужна локальная папка версии exports с отчётом report.json";

// @requirement REQ-HIST-001
pub fn open(path: &str, launch: impl FnOnce(&Path) -> Result<(), String>) -> Result<(), String> {
    let folder = Path::new(path);
    let id = folder.file_name().and_then(|s| s.to_str()).unwrap_or("");
    if !folder.is_absolute()
        || id.len() != 32
        || !id.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        || folder.parent().and_then(Path::file_name) != Some("exports".as_ref())
        || path
            .split(std::path::is_separator)
            .any(|s| s == "." || s == "..")
    {
        return Err(INVALID.into());
    }
    #[cfg(windows)]
    check_drive(path)?;

    // Проверяем от корня, чтобы не пройти через ссылку или junction к отчёту.
    let mut ancestors: Vec<_> = folder.ancestors().collect();
    ancestors.reverse();
    for dir in ancestors {
        if !metadata(dir)?.is_dir() {
            return Err(INVALID.into());
        }
    }
    if !metadata(&folder.join("report.json"))?.is_file() {
        return Err(INVALID.into());
    }
    launch(folder)
}

fn metadata(path: &Path) -> Result<fs::Metadata, String> {
    let info = fs::symlink_metadata(path)
        .map_err(|e| format!("Не удалось проверить {}: {e}", path.display()))?;
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x400;
        if info.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
            return Err(INVALID.into());
        }
    }
    Ok(info)
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetDriveTypeW(root: *const u16) -> u32;
    fn GetSystemWindowsDirectoryW(buffer: *mut u16, size: u32) -> u32;
}

#[cfg(windows)]
fn check_drive(path: &str) -> Result<(), String> {
    // Только обычная буква диска; исключаем UNC, устройства, ADS и сетевые диски.
    let [drive, b':', b'\\', ..] = path.as_bytes() else {
        return Err(INVALID.into());
    };
    if !drive.is_ascii_alphabetic()
        || path[3..].contains([':', '/', '"', '\0'])
        || path[3..]
            .split('\\')
            .any(|s| s.is_empty() || s.ends_with(['.', ' ']))
    {
        return Err(INVALID.into());
    }
    let root = [*drive as u16, b':' as u16, b'\\' as u16, 0];
    // Буфер содержит корень диска с завершающим нулём (removable, fixed, RAM).
    if !matches!(unsafe { GetDriveTypeW(root.as_ptr()) }, 2 | 3 | 6) {
        return Err(INVALID.into());
    }
    Ok(())
}

#[cfg(windows)]
pub fn launch(folder: &Path) -> Result<(), String> {
    use std::{ffi::OsString, os::windows::ffi::OsStringExt, path::PathBuf, process::Command};

    // Не ищем explorer.exe в текущей папке или PATH.
    let mut buffer = [0u16; 32768];
    let len =
        unsafe { GetSystemWindowsDirectoryW(buffer.as_mut_ptr(), buffer.len() as u32) } as usize;
    if len == 0 || len >= buffer.len() {
        return Err("Не удалось определить системную папку Windows".into());
    }
    let windows = PathBuf::from(OsString::from_wide(&buffer[..len]));
    Command::new(windows.join("explorer.exe"))
        .arg(folder)
        .spawn()
        .map(|_| ())
        .map_err(|e| format!("Не удалось запустить Проводник: {e}"))
}

#[cfg(not(windows))]
pub fn launch(_: &Path) -> Result<(), String> {
    Err("Открытие папки сборки доступно только в Windows".into())
}
