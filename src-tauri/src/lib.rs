use serde_json::{Value, json};
use std::{
    io::{BufRead, BufReader, Read, Write},
    path::Path,
    process::{Child, ChildStdin, Command, Stdio},
    sync::{Arc, Mutex, mpsc},
    thread,
    time::{Duration, Instant},
};

#[cfg(windows)]
mod job;

const LOST: &str = "Связь с Python прервана";
type Listener = Box<dyn Fn(Value) + Send>;

#[derive(Default)]
struct Delivery {
    listener: Option<Listener>,
    closed: bool,
}

pub struct Backend {
    child: Child,
    #[cfg(windows)]
    job: Option<std::os::windows::io::OwnedHandle>,
    input: Option<ChildStdin>,
    delivery: Arc<Mutex<Delivery>>,
}

// @requirement REQ-RUN-001
pub fn python() -> Command {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let executable = if cfg!(windows) {
        ".venv/Scripts/python.exe"
    } else {
        ".venv/bin/python"
    };
    let mut command = Command::new(root.join(executable));
    command.current_dir(root).args(["-X", "utf8", "-u"]);
    command
}

impl Backend {
    pub fn start(command: &mut Command) -> Result<Self, String> {
        command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        let (mut child, job) = job::spawn(command)
            .map_err(|e| format!("Не удалось запустить Python в Job Object: {e}"))?;
        #[cfg(not(windows))]
        let mut child = command
            .spawn()
            .map_err(|e| format!("Не удалось запустить Python: {e}"))?;
        let output = child.stdout.take().unwrap();
        let mut diagnostics = child.stderr.take().unwrap();
        thread::spawn(move || {
            let mut buffer = [0; 8192];
            loop {
                match diagnostics.read(&mut buffer) {
                    Ok(0) => break,
                    Ok(n) => {
                        let _ = std::io::stderr().write_all(&buffer[..n]);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
        });
        let delivery = Arc::new(Mutex::new(Delivery::default()));
        let mut backend = Self {
            input: child.stdin.take(),
            child,
            #[cfg(windows)]
            job: Some(job),
            delivery: delivery.clone(),
        };
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let mut lines = BufReader::new(output).lines();
            let hello = lines.next().and_then(Result::ok);
            if tx.send(hello).is_err() {
                return;
            }
            for line in lines.map_while(Result::ok) {
                let Ok(message) = serde_json::from_str::<Value>(&line) else {
                    break;
                };
                match message["type"].as_str() {
                    Some("response")
                        if message["requestId"].is_string()
                            && (message["result"].is_object() ^ message["error"].is_object()) => {}
                    Some("event")
                        if message["runId"].is_string() && message["stage"].is_string() => {}
                    _ => break,
                }
                if let Some(send) = &delivery.lock().unwrap().listener {
                    send(message);
                }
            }
            let mut state = delivery.lock().unwrap();
            state.closed = true;
            if let Some(send) = state.listener.take() {
                send(json!({"type":"disconnected","message":LOST}));
            }
        });
        backend.send(json!({"type":"command","requestId":"hello","method":"hello","params":{"protocolVersion":1}}))?;
        let hello = rx
            .recv_timeout(Duration::from_secs(10))
            .ok()
            .flatten()
            .and_then(|line| serde_json::from_str::<Value>(&line).ok());
        if hello
            != Some(json!({"type":"response","requestId":"hello","result":{"protocolVersion":1}}))
        {
            return Err(format!(
                "Python не подтвердил версию протокола 1: {hello:?}"
            ));
        }
        Ok(backend)
    }

    pub fn connect(&self, listener: Listener) -> Result<(), String> {
        let mut state = self.delivery.lock().unwrap();
        if state.closed {
            return Err(LOST.into());
        }
        state.listener = Some(listener);
        Ok(())
    }

    pub fn send(&mut self, command: Value) -> Result<(), String> {
        if command["type"] != "command"
            || !command["requestId"].is_string()
            || !command["method"].is_string()
            || !command["params"].is_object()
        {
            return Err("Некорректная команда".into());
        }
        if self.delivery.lock().unwrap().closed {
            return Err(LOST.into());
        }
        writeln!(self.input.as_mut().unwrap(), "{command}").map_err(|_| LOST.into())
    }
}

impl Drop for Backend {
    fn drop(&mut self) {
        self.input.take();
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if matches!(self.child.try_wait(), Ok(Some(_))) {
                return;
            }
            thread::sleep(Duration::from_millis(20));
        }
        #[cfg(windows)]
        drop(self.job.take());
        #[cfg(not(windows))]
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
