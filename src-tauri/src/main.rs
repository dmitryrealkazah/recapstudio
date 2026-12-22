#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod build_folder;
mod dialogs;

use recapstudio::{Backend, python};
use serde_json::Value;
use std::sync::Mutex;
use tauri::{Manager, State, ipc::Channel};

type Process = Mutex<Option<Backend>>;

#[tauri::command]
fn connect(state: State<Process>, channel: Channel<Value>) -> Result<(), String> {
    state
        .lock()
        .unwrap()
        .as_ref()
        .ok_or("Python остановлен")?
        .connect(Box::new(move |message| {
            let _ = channel.send(message);
        }))
}

#[tauri::command]
async fn request(state: State<'_, Process>, command: Value) -> Result<(), String> {
    state
        .lock()
        .unwrap()
        .as_mut()
        .ok_or("Python остановлен")?
        .send(command)
}

#[tauri::command]
async fn open_build_folder(path: String) -> Result<(), String> {
    build_folder::open(&path, build_folder::launch)
}

fn main() {
    tauri::Builder::default()
        .setup(|app| {
            let backend = Backend::start(python().args(["-m", "backend"]))?;
            app.manage(Mutex::new(Some(backend)));
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            connect,
            request,
            dialogs::pick_path,
            open_build_folder
        ])
        .build(tauri::generate_context!())
        .expect("Не удалось запустить RecapStudio")
        .run(|app, event| {
            if matches!(event, tauri::RunEvent::Exit) {
                app.state::<Process>().lock().unwrap().take();
            }
        });
}
