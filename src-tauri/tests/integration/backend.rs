use recapstudio::{Backend, python};
use serde_json::{Value, json};
use std::{process::Command, sync::mpsc, time::Duration};

fn fixture() -> Vec<Value> {
    include_str!("../../../tests/fixtures/ipc.jsonl")
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn connect(command: &mut Command) -> (Backend, impl Fn() -> Value + use<>) {
    let backend = Backend::start(command).unwrap();
    let (tx, rx) = mpsc::channel();
    backend
        .connect(Box::new(move |message| {
            let _ = tx.send(message);
        }))
        .unwrap();
    (backend, move || {
        rx.recv_timeout(Duration::from_secs(5)).unwrap()
    })
}

fn peer(mode: &str) -> Command {
    let mut command = python();
    command.args(["-m", "tests.integration.test_ipc_peer", mode]);
    command
}

// @verifies REQ-RUN-001
#[test]
fn local_backend() {
    let (mut backend, next) = connect(python().args(["-m", "backend"]));
    let data = fixture();
    backend.send(data[0].clone()).unwrap();
    assert_eq!(next(), data[1]);
    backend.send(data[8].clone()).unwrap();
    assert_eq!(next()["error"]["code"], "notImplemented");
    drop(backend);
    assert_eq!(next()["type"], "disconnected");
}

#[test]
fn incompatible_startup() {
    assert!(
        matches!(Backend::start(&mut peer("incompatible")), Err(reason) if reason.contains("incompatibleProtocol"))
    );
}

// @verifies REQ-RUN-002
// @verifies REQ-RUN-003
#[test]
fn split_unicode_and_multiple_messages() {
    let (mut backend, next) = connect(&mut peer("replay"));
    let data = fixture();
    for (index, item) in data.iter().enumerate().skip(2) {
        if index == 7 {
            backend.send(data[8].clone()).unwrap();
        }
        if item["type"] != "command" {
            assert_eq!(next(), *item);
        } else if index < 7 {
            backend.send(item.clone()).unwrap();
        }
    }
}

#[test]
fn stop_while_running() {
    let (mut backend, next) = connect(&mut peer("stop"));
    let data = fixture();
    backend.send(data[14].clone()).unwrap();
    let run = next()["result"]["runId"].clone();
    assert!(run.is_string());
    let mut progress = data[16].clone();
    progress["runId"] = run.clone();
    assert_eq!(next(), progress);
    let mut stop = data[17].clone();
    stop["params"]["runId"] = run.clone();
    backend.send(stop).unwrap();
    assert_eq!(next()["result"], json!({"accepted":true,"runId":run}));
    assert_eq!(
        next(),
        json!({"type":"event","runId":run,"event":"stopped","stage":"selection"})
    );
}

#[test]
fn closing_input_cancels_running_work() {
    let (mut backend, next) = connect(&mut peer("stop"));
    backend.send(fixture()[14].clone()).unwrap();
    let run = next()["result"]["runId"].clone();
    assert_eq!(next()["event"], "progress");
    drop(backend);
    let terminal = next();
    assert_eq!(terminal["event"], "stopped");
    assert_eq!(terminal["runId"], run);
    assert_eq!(next()["type"], "disconnected");
}

#[test]
fn forced_shutdown_closes_interpreter_stdout() {
    let (mut backend, next) = connect(&mut peer("stubborn"));
    backend.send(fixture()[14].clone()).unwrap();
    assert!(next()["result"]["runId"].is_string());
    assert_eq!(next()["event"], "progress");
    let start = std::time::Instant::now();
    drop(backend);
    assert!(start.elapsed() >= Duration::from_secs(3));
    // EOF не наступит, пока stdout остаётся у интерпретатора или его потомка.
    assert_eq!(next()["type"], "disconnected");
    assert!(start.elapsed() < Duration::from_secs(10));
}

#[test]
fn stderr_remains_open_after_non_utf8() {
    let (mut backend, next) = connect(&mut peer("diagnostics"));
    for command in [fixture()[2].clone(), fixture()[4].clone()] {
        backend.send(command.clone()).unwrap();
        assert_eq!(next()["requestId"], command["requestId"]);
    }
}

#[test]
fn broken_pipe() {
    let (mut backend, next) = connect(&mut peer("crash"));
    backend.send(fixture()[8].clone()).unwrap();
    assert_eq!(next()["type"], "disconnected");
    assert!(backend.send(fixture()[8].clone()).is_err());
}
