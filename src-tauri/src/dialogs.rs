#[cfg(not(windows))]
#[tauri::command]
pub fn pick_path(kind: String) -> Result<Option<String>, String> {
    let _ = kind;
    Err("Введите путь вручную".into())
}

#[cfg(windows)]
#[tauri::command]
pub async fn pick_path(
    window: tauri::WebviewWindow,
    kind: String,
) -> Result<Option<String>, String> {
    let owner = window.hwnd().map_err(|e| e.to_string())?.0 as usize;
    tauri::async_runtime::spawn_blocking(move || select(owner, &kind))
        .await
        .map_err(|e| e.to_string())?
}

#[cfg(windows)]
fn select(owner: usize, kind: &str) -> Result<Option<String>, String> {
    use windows::Win32::Foundation::{ERROR_CANCELLED, HWND};
    use windows::Win32::System::Com::{
        CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, CoCreateInstance, CoInitializeEx,
        CoTaskMemFree, CoUninitialize,
    };
    use windows::Win32::UI::Shell::{
        Common::COMDLG_FILTERSPEC, FOS_FILEMUSTEXIST, FOS_FORCEFILESYSTEM, FOS_PICKFOLDERS,
        FileOpenDialog, IFileOpenDialog, SIGDN_FILESYSPATH,
    };
    use windows::core::w;

    let filter = match kind {
        "directory" | "voiceDir" => None,
        "film" => Some((w!("Фильм MKV"), w!("*.mkv"))),
        "csv" => Some((w!("Пересказ CSV"), w!("*.csv"))),
        _ => return Err("Неизвестный тип материала".into()),
    };
    // COM и все интерфейсы диалога живут в одном STA, вне обработчика WebView2.
    unsafe {
        CoInitializeEx(None, COINIT_APARTMENTTHREADED)
            .ok()
            .map_err(|e| e.to_string())?;
        let result = (|| -> windows::core::Result<Option<String>> {
            let dialog: IFileOpenDialog =
                CoCreateInstance(&FileOpenDialog, None, CLSCTX_INPROC_SERVER)?;
            let options = dialog.GetOptions()? | FOS_FORCEFILESYSTEM;
            if let Some((name, pattern)) = filter {
                dialog.SetFileTypes(&[COMDLG_FILTERSPEC {
                    pszName: name,
                    pszSpec: pattern,
                }])?;
                dialog.SetOptions(options | FOS_FILEMUSTEXIST)?;
            } else {
                dialog.SetOptions(options | FOS_PICKFOLDERS)?;
            }
            if let Err(error) = dialog.Show(Some(HWND(owner as _))) {
                if error.code() == ERROR_CANCELLED.to_hresult() {
                    return Ok(None);
                }
                return Err(error);
            }
            let raw = dialog.GetResult()?.GetDisplayName(SIGDN_FILESYSPATH)?;
            let path = raw.to_string();
            CoTaskMemFree(Some(raw.0.cast()));
            Ok(Some(path?))
        })();
        CoUninitialize();
        result.map_err(|e| format!("Не удалось выбрать путь: {e}"))
    }
}
