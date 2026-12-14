//! AI menu (FilmCraft AI Portable): AI Extend Clip, AI Smooth Cut, AI Reframe and
//! AI Models & Setup, plus File ▸ Open Premiere Pro Project….
//!
//! The models run in the portable app's local AI engine (Python), reached over HTTP on
//! 127.0.0.1 through the launcher: `FILMCRAFT_AI_URL` and `FILMCRAFT_AI_TOKEN` are set by
//! FilmCraft.exe in the portable folder. Work is handed over as files: a background thread
//! decodes the frames (and audio) a tool needs with FilmCraft's own decoders, writes them to a
//! job folder, starts the engine job and follows its progress in a regular job record
//! (`jobs.list`, the Progress panel, `jobs.cancel`). When the engine is done, [`poll`] applies
//! the result on the editor's thread as one undo step: the generated PNG sequence / WAV is
//! imported into the "AI Generated" bin and placed, or the tracked subject path is written as
//! Auto Reframe keyframes.
//!
//! - `ai.extendClip {clip?, edge:"end|start"=end, seconds=2, video=true, audio=true,
//!   prompt?, seed?, steps=30, allowDownload=true}`: new frames (Wan 2.1 VACE 1.3B) and/or
//!   ambience continuing the clip, placed right after (or before) it on its track, or on the
//!   first free track above when that space is taken.
//! - `ai.smoothCut {clip?, frames=12}`: a RIFE morph across the cut after (or before) the
//!   selected clip, placed on the track above, centred on the cut.
//! - `ai.reframe {clips?, aspect, preset, people=true, rate=8}`: subject tracking (faces,
//!   people, saliency) written as Reframe Offset keyframes of an Auto Reframe effect whose
//!   Subject Tracking is set to "AI Track (keyframed)".
//! - `file.openPremiere {path, force?}`: a Premiere Pro project opened as a new, unsaved
//!   FilmCraft project (File ▸ Open also accepts `.prproj`).

use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use filmcraft_geom::Vec2;
use filmcraft_project::{BinEntry, ClipId, ItemId, ParamValue, TrackId, TrackItem, TrackKind};
use filmcraft_time::Tick;
use serde_json::{Value, json};

use crate::commands::{CommandSpec, NamedKeys, bad, bool_p, clip_p, clips_p, f64_p, has_seq, str_p, u64_p};
use crate::{EngineError, Result, Session};

const BIN_NAME: &str = "AI Generated";
const MENU: &[&str] = &["AI"];

pub(crate) fn commands() -> Vec<CommandSpec> {
    fn spec(
        id: &'static str,
        label: &'static str,
        menu: &'static [&'static str],
        params: &'static str,
        enabled: fn(&Session) -> std::result::Result<(), String>,
        run: fn(&mut Session, &Value) -> Result<Value>,
    ) -> CommandSpec {
        CommandSpec { id, label, menu, shortcut: None, params, enabled, run, journal: true, named: NamedKeys::NONE }
    }
    vec![
        spec(
            "ai.extendClip",
            "AI Extend Clip…",
            MENU,
            r#"{"clip":id?,"edge":"end|start"=end,"seconds":f64=2,"video":bool=true,"audio":bool=true,"prompt":str?,"seed":n?,"steps":n=30,"allowDownload":bool=true}"#,
            has_clip_selection,
            generative_extend,
        ),
        spec("ai.smoothCut", "AI Smooth Cut…", MENU, r#"{"clip":id?,"frames":n=12,"allowDownload":bool=true}"#, has_video_selection, morph_cut),
        spec(
            "ai.reframe",
            "AI Reframe…",
            MENU,
            r#"{"clips":[id]?,"aspect":"sequence|9:16|1:1|4:5|16:9"=sequence,"preset":"slower|default|faster"=default,"people":bool=true,"rate":f64=8,"allowDownload":bool=true}"#,
            has_video_selection,
            auto_reframe,
        ),
        spec("ai.setup", "AI Models & Setup…", MENU, r#"{}"#, always_ok, setup),
        spec("file.openPremiere", "Open Premiere Pro Project…", &["File"], r#"{"path":str,"force":bool?}"#, always_ok, |s, p| {
            let path = str_p(p, "path").ok_or_else(|| bad("file.openPremiere", "need `path`"))?.to_string();
            open_premiere(s, &path, bool_p(p, "force").unwrap_or(false))
        }),
    ]
}

fn always_ok(_: &Session) -> std::result::Result<(), String> {
    Ok(())
}

fn selected_of_kind(s: &Session, kind: Option<TrackKind>) -> bool {
    let Some(q) = s.active_sequence() else { return false };
    s.state.selection.iter().any(|c| q.find_item(*c).is_some_and(|(t, _)| q.track(t).is_some_and(|t| kind.is_none_or(|k| t.kind == k))))
}

fn has_clip_selection(s: &Session) -> std::result::Result<(), String> {
    has_seq(s)?;
    if selected_of_kind(s, None) { Ok(()) } else { Err("select a clip in the timeline".into()) }
}

fn has_video_selection(s: &Session) -> std::result::Result<(), String> {
    has_seq(s)?;
    if selected_of_kind(s, Some(TrackKind::Video)) { Ok(()) } else { Err("select a video clip in the timeline".into()) }
}

// ============================================================================ File ▸ Open Premiere

/// Open a Premiere Pro project as a new, unsaved FilmCraft project: a new project named after
/// the file, then File ▸ Import of the `.prproj` (bins, sequences, media, effects and markers as
/// the importer reads them). Saving asks where to keep the `.fcproj`; the `.prproj` is untouched.
pub(crate) fn open_premiere(s: &mut Session, path: &str, discard: bool) -> Result<Value> {
    if !path.to_ascii_lowercase().ends_with(".prproj") {
        return Err(bad("file.openPremiere", "choose a Premiere Pro project (.prproj)"));
    }
    if s.services.file_size(path).is_err() {
        return Err(EngineError::Other(format!("cannot read {path}")));
    }
    let name = Path::new(path).file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "Premiere Pro Project".into());
    let replaced = s.execute("file.newProject", json!({ "name": name, "force": discard }))?;
    let imported = s.execute("file.import", json!({ "paths": [path] }))?;
    let sequences = imported["sequences"].as_array().map(|a| a.len()).unwrap_or(0);
    // show the first sequence in the Timeline, as File ▸ Open does with a project's active one
    if let Some(first) = imported["sequences"].as_array().and_then(|a| a.first()).and_then(Value::as_u64) {
        let _ = s.execute("sequence.open", json!({ "item": first }));
    }
    let items = imported["items"].as_array().map(|a| a.len()).unwrap_or(0);
    s.toast(format!("Opened Premiere Pro project “{name}”: {items} item(s), {sequences} sequence(s). Save to keep it as a FilmCraft project."));
    Ok(json!({ "premiere": path, "name": name, "import": imported, "snapshot": replaced["snapshot"] }))
}

// ============================================================================ engine connection

/// The local AI engine (through the portable launcher).
#[derive(Clone)]
struct Client {
    host: String,
    port: u16,
    token: String,
}

impl Client {
    fn from_env() -> std::result::Result<Self, String> {
        #[cfg(test)]
        if let Some((url, token)) = lock(&TEST_ENGINE).clone() {
            return Self::parse(&url, token);
        }
        let url = std::env::var("FILMCRAFT_AI_URL")
            .ok()
            .filter(|u| !u.trim().is_empty())
            .ok_or_else(|| "the AI tools run in FilmCraft AI Portable: start FilmCraft with FilmCraft.exe in the portable folder".to_string())?;
        Self::parse(&url, std::env::var("FILMCRAFT_AI_TOKEN").unwrap_or_default())
    }

    fn parse(url: &str, token: String) -> std::result::Result<Self, String> {
        let rest = url.trim().trim_end_matches('/').strip_prefix("http://").ok_or("FILMCRAFT_AI_URL must be an http:// address on this computer")?;
        let (host, port) = rest.rsplit_once(':').ok_or("FILMCRAFT_AI_URL needs a port")?;
        let port: u16 = port.parse().map_err(|_| "FILMCRAFT_AI_URL has a bad port".to_string())?;
        if !matches!(host, "127.0.0.1" | "localhost" | "[::1]") {
            return Err("the AI engine must run on this computer (127.0.0.1)".into());
        }
        Ok(Self { host: host.into(), port, token })
    }

    fn call(&self, method: &str, path: &str, body: Option<&Value>, timeout: Duration) -> std::result::Result<(u16, Value), String> {
        let addr =
            (self.host.trim_matches(&['[', ']'][..]), self.port).to_socket_addrs().map_err(|e| e.to_string())?.next().ok_or("no address for the AI engine")?;
        let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(3))
            .map_err(|e| format!("the AI engine is not reachable ({e}); is FilmCraft AI Portable still running?"))?;
        stream.set_read_timeout(Some(timeout)).ok();
        stream.set_write_timeout(Some(timeout)).ok();
        let data = body.map(|b| b.to_string()).unwrap_or_default();
        let head = format!(
            "{method} {path} HTTP/1.1\r\nHost: {}:{}\r\nX-FCAI-Token: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.host,
            self.port,
            self.token,
            data.len()
        );
        stream.write_all(head.as_bytes()).and_then(|_| stream.write_all(data.as_bytes())).map_err(|e| e.to_string())?;
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).map_err(|e| format!("the AI engine did not answer: {e}"))?;
        parse_response(&raw)
    }
}

/// Status and JSON body of an HTTP/1.1 response (plain or chunked).
fn parse_response(raw: &[u8]) -> std::result::Result<(u16, Value), String> {
    let split = raw.windows(4).position(|w| w == b"\r\n\r\n").ok_or("malformed answer from the AI engine")?;
    let head = String::from_utf8_lossy(&raw[..split]);
    let status: u16 = head.split_whitespace().nth(1).and_then(|c| c.parse().ok()).ok_or("malformed status from the AI engine")?;
    let mut body = raw[split + 4..].to_vec();
    if head.lines().any(|l| l.to_ascii_lowercase().starts_with("transfer-encoding:") && l.to_ascii_lowercase().contains("chunked")) {
        let mut out = Vec::new();
        let mut rest: &[u8] = &body;
        loop {
            let Some(eol) = rest.windows(2).position(|w| w == b"\r\n") else { break };
            let size = usize::from_str_radix(String::from_utf8_lossy(&rest[..eol]).split(';').next().unwrap_or("0").trim(), 16).unwrap_or(0);
            if size == 0 || rest.len() < eol + 2 + size {
                break;
            }
            out.extend_from_slice(&rest[eol + 2..eol + 2 + size]);
            rest = &rest[(eol + 4 + size).min(rest.len())..];
        }
        body = out;
    }
    let v = if body.iter().all(u8::is_ascii_whitespace) {
        Value::Null
    } else {
        serde_json::from_slice(&body).map_err(|e| format!("unreadable answer from the AI engine: {e}"))?
    };
    Ok((status, v))
}

fn engine_error(v: &Value, status: u16) -> String {
    v["error"].as_str().or(v["message"].as_str()).map(str::to_string).unwrap_or_else(|| format!("the AI engine answered {status}"))
}

/// Tests point the AI menu at a stand-in engine here (the environment is process-wide and
/// setting it needs `unsafe` in edition 2024).
#[cfg(test)]
static TEST_ENGINE: Mutex<Option<(String, String)>> = Mutex::new(None);

#[cfg(test)]
pub(crate) fn set_test_engine(url: &str, token: &str) {
    *lock(&TEST_ENGINE) = Some((url.to_string(), token.to_string()));
}

// ============================================================================ jobs

/// What to do with a finished engine result.
#[derive(Clone, Debug)]
enum Apply {
    Extend { seq: ItemId, video: Option<Place>, audio: Option<Place>, label: String },
    Morph { seq: ItemId, place: Place },
    Reframe { seq: ItemId, clip: ClipId, effect: usize, times: Vec<Tick>, size: (u32, u32) },
}

/// Where a generated clip goes: its timeline range and the track it should go on (or a new
/// one above when that range is taken).
#[derive(Clone, Debug)]
struct Place {
    at: Tick,
    duration: Tick,
    track: TrackId,
    kind: TrackKind,
    fps: f64,
}

/// A running AI job; applied by [`poll`].
pub struct Pending {
    job: u64,
    apply: Apply,
    /// The job's input folder, removed once the engine is done with it.
    work: PathBuf,
    result: Arc<Mutex<Option<std::result::Result<Value, String>>>>,
    epoch: u64,
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Where generated media is kept: beside a saved project ("<name> AI Media"), else in the data folder.
fn media_dir(s: &Session) -> PathBuf {
    if let Some(p) = s.path.as_deref().map(Path::new)
        && let Some(dir) = p.parent()
    {
        let stem = p.file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "Project".into());
        return dir.join(format!("{stem} AI Media"));
    }
    crate::autosave::default_data_dir().unwrap_or_else(std::env::temp_dir).join("ai-media")
}

fn work_dir(task: &str, job: u64) -> PathBuf {
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0);
    crate::autosave::default_data_dir().unwrap_or_else(std::env::temp_dir).join("ai-jobs").join(format!("{task}-{stamp}-{job}"))
}

fn safe_stem(name: &str) -> String {
    let s: String = name.chars().map(|c| if c.is_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).collect();
    let s = s.trim_matches('_');
    if s.is_empty() { "clip".into() } else { s.chars().take(40).collect() }
}

/// Start a background job: `prepare` writes the inputs and returns the engine request; the
/// thread then runs the engine job and stores its result for [`poll`].
fn start(
    s: &mut Session,
    label: String,
    apply: Apply,
    work: PathBuf,
    prepare: impl FnOnce(&dyn Fn(&str)) -> std::result::Result<Value, String> + Send + 'static,
) -> Result<Value> {
    let client = Client::from_env().map_err(EngineError::Other)?;
    let id = s.next_job_id();
    let job = crate::Job::new(id, label.clone(), crate::JobKind::Other);
    job.progress.total.store(1000, Ordering::Relaxed);
    *lock(&job.progress.status) = "Preparing…".into();
    let (prog, res) = (job.progress.clone(), job.result.clone());
    let result: Arc<Mutex<Option<std::result::Result<Value, String>>>> = Arc::default();
    let out = result.clone();
    let run = move || {
        let say = |m: &str| *lock(&prog.status) = m.to_string();
        let t0 = web_time::Instant::now();
        let r = (|| -> std::result::Result<Value, String> {
            let req = prepare(&say)?;
            if prog.cancel.load(Ordering::Relaxed) {
                return Err("stopped".into());
            }
            say("Starting the AI engine…");
            let (code, v) = client.call("POST", "/api/jobs", Some(&req), Duration::from_secs(180))?;
            if code != 200 {
                return Err(engine_error(&v, code));
            }
            let jid = v["id"].as_str().ok_or("the AI engine gave no job id")?.to_string();
            loop {
                std::thread::sleep(Duration::from_millis(500));
                if prog.cancel.load(Ordering::Relaxed) {
                    let _ = client.call("POST", &format!("/api/jobs/{jid}/cancel"), Some(&json!({})), Duration::from_secs(10));
                    return Err("stopped".into());
                }
                let (code, v) = client.call("GET", &format!("/api/jobs/{jid}"), None, Duration::from_secs(30))?;
                if code != 200 {
                    return Err(engine_error(&v, code));
                }
                let frac = v["progress"].as_f64().unwrap_or(0.0).clamp(0.0, 1.0);
                prog.done.store((frac * 1000.0) as u64, Ordering::Relaxed);
                if let Some(m) = v["message"].as_str() {
                    say(m);
                }
                match v["state"].as_str().unwrap_or("") {
                    "done" => return Ok(v["result"].clone()),
                    "error" => return Err(v["error"].as_str().unwrap_or("the AI job failed").to_string()),
                    "cancelled" => return Err("stopped".into()),
                    _ => {}
                }
            }
        })();
        let secs = t0.elapsed().as_secs_f64();
        *lock(&prog.status) = match &r {
            Ok(v) => v["message"].as_str().map(|m| format!("{m} in {secs:.0}s")).unwrap_or_else(|| format!("Done in {secs:.0}s")),
            Err(e) => e.clone(),
        };
        let report = match &r {
            Ok(_) => Ok(filmcraft_export::Report { path: String::new(), frames: 0, seconds: secs, bytes: 0, render_fps: 0.0, ..Default::default() }),
            Err(e) if e == "stopped" => Ok(filmcraft_export::Report { seconds: secs, ..Default::default() }),
            Err(e) => Err(e.clone()),
        };
        *lock(&out) = Some(r);
        prog.done.store(1000, Ordering::Relaxed);
        prog.finished.store(true, Ordering::Release);
        *lock(&res) = Some(report);
    };
    let run = crate::export_tools::guard_job(job.progress.clone(), job.result.clone(), run);
    s.jobs.push(job);
    s.ai_jobs.push(Pending { job: id, apply, work, result, epoch: s.document_epoch });
    std::thread::Builder::new().name("filmcraft-ai".into()).spawn(run).map_err(|e| EngineError::Other(e.to_string()))?;
    let st = s.jobs.iter().find(|j| j.id == id).map(crate::Job::to_json).unwrap_or(Value::Null);
    Ok(json!({"job": id, "status": st}))
}

/// Cancel and drop every pending AI job (the project was replaced).
pub fn discard_jobs(s: &mut Session) {
    for pj in std::mem::take(&mut s.ai_jobs) {
        if let Some(j) = s.jobs.iter().find(|j| j.id == pj.job) {
            j.progress.cancel.store(true, Ordering::Relaxed);
        }
    }
}

/// Apply finished AI jobs (once per UI frame, and before each headless command).
pub fn poll(s: &mut Session) {
    let mut i = 0;
    while i < s.ai_jobs.len() {
        let done = lock(&s.ai_jobs[i].result).is_some();
        if !done {
            i += 1;
            continue;
        }
        let pj = s.ai_jobs.remove(i);
        let Some(r) = lock(&pj.result).take() else { continue };
        // the frames and audio handed to the engine are not needed any more
        let _ = std::fs::remove_dir_all(&pj.work);
        let cancelled = s.jobs.iter().find(|j| j.id == pj.job).is_some_and(|j| j.progress.cancel.load(Ordering::Relaxed));
        if cancelled {
            continue;
        }
        if pj.epoch != s.document_epoch {
            s.error_toast("ai", "The project was replaced while the AI tool ran; nothing was changed");
            continue;
        }
        match r {
            Err(e) if e == "stopped" => {}
            Err(e) => s.error_toast("ai", e),
            Ok(v) => {
                if let Err(e) = apply(s, &pj.apply, &v) {
                    s.error_toast("ai", e.to_string());
                }
            }
        }
    }
}

// ============================================================================ placing results

fn ai_bin(s: &mut Session) -> Result<u64> {
    let found = s.project.root.children.iter().find_map(|e| match e {
        BinEntry::Bin(b) if b.name == BIN_NAME => Some(b.id.0),
        _ => None,
    });
    match found {
        Some(b) => Ok(b),
        None => {
            let r = s.execute("file.newBin", json!({ "name": BIN_NAME }))?;
            r["bin"].as_u64().ok_or_else(|| EngineError::Other("could not make the AI Generated bin".into()))
        }
    }
}

fn first_item(r: &Value) -> Option<u64> {
    r["imageSequences"]
        .as_array()
        .and_then(|a| a.first())
        .and_then(|x| x["item"].as_u64())
        .or_else(|| r["items"].as_array().and_then(|a| a.first()).and_then(Value::as_u64))
}

/// Whether `track` has nothing in [at, at + duration) (a quarter-frame of tolerance at the ends).
fn track_free(s: &Session, seq: ItemId, track: TrackId, at: Tick, duration: Tick) -> bool {
    let Some(t) = s.project.sequence(seq).and_then(|q| q.track(track)) else { return false };
    let slack = Tick(s.sequence_rate().frame_duration().0 / 4);
    let (a, b) = (Tick(at.0 + slack.0), Tick(at.0 + duration.0 - slack.0));
    !t.locked && t.items.iter().all(|it| it.end() <= a || it.start >= b)
}

/// The track for a generated clip: the asked one when free, else the next ones outward
/// (above for video, below for audio), else a new track (`None`).
fn free_track(s: &Session, seq: ItemId, place: &Place) -> Option<TrackId> {
    let q = s.project.sequence(seq)?;
    let tracks = if place.kind == TrackKind::Video { &q.video_tracks } else { &q.audio_tracks };
    let from = tracks.iter().position(|t| t.id == place.track)?;
    tracks[from..].iter().map(|t| t.id).find(|t| track_free(s, seq, *t, place.at, place.duration))
}

fn place_item(s: &mut Session, seq: ItemId, item: u64, place: &Place) -> Result<Vec<u64>> {
    if s.state.active_sequence != Some(seq) {
        return Err(EngineError::Other("open the sequence the AI tool ran on, then run it again".into()));
    }
    let key = if place.kind == TrackKind::Video { "track" } else { "audioTrack" };
    let track = free_track(s, seq, place).map(|t| json!(t.0)).unwrap_or_else(|| json!("new"));
    let mut p = json!({ "item": item, "time": place.at.0, "duration": place.duration.0 });
    p[key] = track;
    if place.kind == TrackKind::Video {
        p["audio"] = json!(false);
    } else {
        p["video"] = json!(false);
    }
    let r = s.execute("timeline.place", p)?;
    Ok(r["clips"].as_array().map(|a| a.iter().filter_map(Value::as_u64).collect()).unwrap_or_default())
}

fn apply(s: &mut Session, what: &Apply, v: &Value) -> Result<Value> {
    match what {
        Apply::Extend { seq, video, audio, label } => {
            let (seq, video, audio) = (*seq, video.clone(), audio.clone());
            s.edit_group(label, |s| {
                let bin = ai_bin(s)?;
                let mut placed = Vec::new();
                if let (Some(place), Some(first)) = (&video, v["video"]["first"].as_str()) {
                    let r = s.execute("file.import", json!({ "paths": [first], "bin": bin, "imageSequence": true, "fps": place.fps }))?;
                    let item = first_item(&r).ok_or_else(|| EngineError::Other(format!("could not import {first}")))?;
                    placed.extend(place_item(s, seq, item, place)?);
                }
                if let (Some(place), Some(wav)) = (&audio, v["audio"]["path"].as_str()) {
                    let r = s.execute("file.import", json!({ "paths": [wav], "bin": bin }))?;
                    let item = first_item(&r).ok_or_else(|| EngineError::Other(format!("could not import {wav}")))?;
                    placed.extend(place_item(s, seq, item, place)?);
                }
                if placed.len() == 2 {
                    let _ = s.execute("clip.link", json!({ "clips": placed }));
                }
                s.toast(format!("{label}: placed {} clip(s) from the AI Generated bin", placed.len()));
                Ok(json!({ "clips": placed }))
            })
        }
        Apply::Morph { seq, place } => {
            let (seq, place) = (*seq, place.clone());
            s.edit_group("AI Smooth Cut", |s| {
                let bin = ai_bin(s)?;
                let first = v["video"]["first"].as_str().ok_or_else(|| EngineError::Other("the AI engine returned no frames".into()))?;
                let r = s.execute("file.import", json!({ "paths": [first], "bin": bin, "imageSequence": true, "fps": place.fps }))?;
                let item = first_item(&r).ok_or_else(|| EngineError::Other(format!("could not import {first}")))?;
                let clips = place_item(s, seq, item, &place)?;
                s.toast("AI Smooth Cut placed above the cut");
                Ok(json!({ "clips": clips }))
            })
        }
        Apply::Reframe { seq, clip, effect, times, size } => {
            let points = v["points"].as_array().cloned().unwrap_or_default();
            let keys: Vec<(Tick, Vec2)> = points
                .iter()
                .filter_map(|p| {
                    let i = p["i"].as_u64()? as usize;
                    let t = *times.get(i)?;
                    let (u, vv) = (p["u"].as_f64()?, p["v"].as_f64()?);
                    Some((t, Vec2::new((u - 0.5) * size.0 as f64, (vv - 0.5) * size.1 as f64)))
                })
                .collect();
            if keys.is_empty() {
                return Err(EngineError::Other("AI Reframe found nothing to track".into()));
            }
            let (seq, clip, effect) = (*seq, *clip, *effect);
            s.edit("AI Reframe", move |pr, _| {
                let q = pr.sequence_mut(seq).ok_or(EngineError::NoSequence)?;
                let (_, it) = q.find_item_mut(clip).ok_or(filmcraft_edit::EditError::NoItem(clip))?;
                let e =
                    it.effects.get_mut(effect).filter(|e| e.effect == "auto_reframe").ok_or_else(|| bad("ai.reframe", "the Auto Reframe effect is gone"))?;
                if let Some(t) = e.param_mut("tracking") {
                    t.value = ParamValue::Choice(1);
                }
                let off = e.param_mut("offset").ok_or_else(|| bad("ai.reframe", "Auto Reframe has no Reframe Offset"))?;
                off.keyframes.clear();
                for (t, p) in keys {
                    off.put_keyframe(t, ParamValue::Vec2(p));
                }
                Ok(json!({ "keyframes": off.keyframes.len() }))
            })
        }
    }
}

// ============================================================================ frame extraction

/// Decode the frame at media time `mt` (at most `max_side` pixels on its longer side, 0 = full
/// size) and write it as a PNG.
fn write_frame(src: &filmcraft_media::SharedSource, size: (u32, u32), mt: Tick, max_side: u32, path: &Path) -> std::result::Result<(), String> {
    let scale = if max_side == 0 { 1.0 } else { (max_side as f32 / size.0.max(size.1).max(1) as f32).min(1.0) };
    let f = src.video_frame(filmcraft_media::FrameRequest { time: mt, scale }).map_err(|e| format!("cannot decode a frame: {e}"))?;
    let png = filmcraft_export::encode_png(f.to_rgba8(), f.width, f.height).map_err(|e| e.to_string())?;
    std::fs::write(path, png).map_err(|e| format!("{}: {e}", path.display()))
}

/// Interleaved audio of `src` over media samples [first, first + frames) at `rate`, as a 32-bit
/// float WAV. Returns the channel count.
fn write_audio(src: &filmcraft_media::SharedSource, first: i64, frames: usize, rate: u32, reverse: bool, path: &Path) -> std::result::Result<usize, String> {
    let buf = src.audio(first.max(0), frames, rate).map_err(|e| format!("cannot read the clip's audio: {e}"))?;
    let ch = buf.channels.len().max(1);
    let n = buf.channels.first().map(Vec::len).unwrap_or(0);
    let mut inter = Vec::with_capacity(n * ch);
    for i in 0..n {
        let k = if reverse { n - 1 - i } else { i };
        for c in 0..ch {
            inter.push(buf.channels.get(c).and_then(|x| x.get(k)).copied().unwrap_or(0.0));
        }
    }
    let wav = filmcraft_export::write_wav(&inter, ch as u16, rate, filmcraft_export::SampleFormat::Float32)?;
    std::fs::write(path, wav).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(ch)
}

/// The selected clip of the active sequence a single-clip tool works on: `clip`, else a selected
/// video clip, else any selected clip.
fn pick_clip(s: &Session, p: &Value, cmd: &str, video_only: bool) -> Result<(TrackId, TrackItem, TrackKind)> {
    let q = s.active_sequence().ok_or(EngineError::NoSequence)?;
    let kind_of = |c: ClipId| q.find_item(c).and_then(|(t, it)| q.track(t).map(|tr| (t, it.clone(), tr.kind)));
    if let Some(c) = clip_p(p, "clip") {
        let found = kind_of(c).ok_or_else(|| bad(cmd, "no such clip in the active sequence"))?;
        if video_only && found.2 != TrackKind::Video {
            return Err(bad(cmd, "choose a video clip"));
        }
        return Ok(found);
    }
    let picks: Vec<_> = s.state.selection.iter().filter_map(|c| kind_of(*c)).collect();
    picks
        .iter()
        .find(|x| x.2 == TrackKind::Video)
        .or_else(|| if video_only { None } else { picks.first() })
        .cloned()
        .ok_or_else(|| bad(cmd, if video_only { "select a video clip in the timeline" } else { "select a clip in the timeline" }))
}

/// The clip linked to `it` on a track of the other kind.
fn partner(s: &Session, it: &TrackItem, want: TrackKind) -> Option<(TrackId, TrackItem)> {
    let link = it.link?;
    let q = s.active_sequence()?;
    let tracks = if want == TrackKind::Video { &q.video_tracks } else { &q.audio_tracks };
    tracks.iter().find_map(|t| t.items.iter().find(|x| x.link == Some(link) && x.id != it.id).map(|x| (t.id, x.clone())))
}

// ============================================================================ AI Extend Clip

fn generative_extend(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "ai.extendClip";
    let seq = s.state.active_sequence.ok_or(EngineError::NoSequence)?;
    let (tid, it, kind) = pick_clip(s, p, CMD, false)?;
    let end = match str_p(p, "edge").unwrap_or("end") {
        "end" => true,
        "start" => false,
        e => return Err(bad(CMD, format!("edge `{e}`: end or start"))),
    };
    let seconds = f64_p(p, "seconds").unwrap_or(2.0);
    if !(0.1..=10.0).contains(&seconds) {
        return Err(bad(CMD, "seconds must be between 0.1 and 10"));
    }
    let (video, audio) = match kind {
        TrackKind::Video => (Some((tid, it.clone())), partner(s, &it, TrackKind::Audio)),
        _ => (partner(s, &it, TrackKind::Video), Some((tid, it.clone()))),
    };
    let video = video.filter(|_| bool_p(p, "video").unwrap_or(true));
    let audio = audio.filter(|_| bool_p(p, "audio").unwrap_or(true));
    if video.is_none() && audio.is_none() {
        return Err(bad(CMD, "nothing to extend: turn on video or audio for a clip that has it"));
    }
    let rate = s.sequence_rate();
    let fd = rate.frame_duration();
    let n = ((seconds * rate.as_f64()).round() as i64).max(1);
    let duration = Tick(fd.0 * n);
    let range_of = |x: &TrackItem| if end { x.end() } else { Tick(x.start.0 - duration.0) };
    for (_, x) in video.iter().chain(audio.iter()) {
        if range_of(x) < Tick::ZERO {
            return Err(bad(CMD, "there is no room before the clip: move it later in the sequence first"));
        }
    }
    let job_dir = work_dir("extend", s.next_job_id());
    let out_dir = media_dir(s);
    let name = s.project.item(it.item).map(|i| i.name.clone()).unwrap_or_else(|| it.name.clone());
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let stem = format!("{}_GE_{}_{stamp}", safe_stem(&name), if end { "end" } else { "start" });

    // video inputs: about 1.2 s of the clip at sequence frame times, edge frame last (chronological)
    let vin = match &video {
        Some((vt, v)) => {
            let src = s.source(v.item).ok_or_else(|| EngineError::Other("the clip has no media to extend".into()))?;
            let size = filmcraft_render::source_size(&s.project, v.item).ok_or_else(|| bad(CMD, "the clip has no picture"))?;
            let k = ((1.2 * rate.as_f64()).ceil() as i64 + 1).max(2);
            let times: Vec<Tick> = (0..k)
                .map(|j| if end { Tick(v.end().0 - fd.0 * (k - j)) } else { Tick(v.start.0 + fd.0 * j) })
                .map(|t| t.clamp(v.start, Tick(v.end().0 - 1)))
                .map(|t| v.source_time_at(t))
                .collect();
            let place = Place { at: range_of(v), duration, track: *vt, kind: TrackKind::Video, fps: rate.as_f64() };
            Some((src, size, times, place))
        }
        None => None,
    };
    // audio inputs: up to 6 s at 48 kHz from the clip's edge
    let ain = match &audio {
        Some((at, a)) => {
            let src = s.source(a.item).ok_or_else(|| EngineError::Other("the clip has no audio to extend".into()))?;
            let take = Tick::from_seconds_f64(6.0).min(a.duration);
            let (t0, t1) = if end { (Tick(a.end().0 - take.0), a.end()) } else { (a.start, Tick(a.start.0 + take.0)) };
            let (m0, m1) = (a.source_time_at(t0), a.source_time_at(Tick(t1.0 - 1)));
            let reverse = m1 < m0;
            let (lo, hi) = if reverse { (m1, m0) } else { (m0, m1) };
            let place = Place { at: range_of(a), duration, track: *at, kind: TrackKind::Audio, fps: rate.as_f64() };
            Some((src, lo.to_units_floor(48_000), (hi.to_units_floor(48_000) - lo.to_units_floor(48_000)).max(1) as usize, reverse, place))
        }
        None => None,
    };
    let apply = Apply::Extend { seq, video: vin.as_ref().map(|v| v.3.clone()), audio: ain.as_ref().map(|a| a.4.clone()), label: "AI Extend Clip".into() };
    let mut req = json!({
        "task": "extend",
        "edge": if end { "end" } else { "start" },
        "seconds": seconds,
        "fps": rate.as_f64(),
        "count": n,
        "outDir": out_dir.to_string_lossy(),
        "stem": stem,
        "prompt": str_p(p, "prompt").unwrap_or(""),
        "seed": u64_p(p, "seed").unwrap_or(stamp % 100_000),
        "steps": u64_p(p, "steps").unwrap_or(30).clamp(4, 80),
        "allowDownload": bool_p(p, "allowDownload").unwrap_or(true),
    });
    let label = format!("AI Extend Clip ({} s, {})", seconds, if end { "end" } else { "start" });
    start(s, label, apply, job_dir.clone(), move |say| {
        let inputs = job_dir.join("in");
        std::fs::create_dir_all(&inputs).map_err(|e| format!("{}: {e}", inputs.display()))?;
        if let Some((src, size, times, _)) = vin {
            say("Reading the clip's frames…");
            let mut frames = Vec::new();
            for (j, t) in times.iter().enumerate() {
                let path = inputs.join(format!("ctx_{j:05}.png"));
                write_frame(&src, size, *t, 1280, &path)?;
                frames.push(path.to_string_lossy().into_owned());
            }
            req["frames"] = json!(frames);
            req["sourceSize"] = json!([size.0, size.1]);
        }
        if let Some((src, first, frames, reverse, _)) = ain {
            say("Reading the clip's audio…");
            let path = inputs.join("ctx.wav");
            write_audio(&src, first, frames, 48_000, reverse, &path)?;
            req["audio"] = json!({ "path": path.to_string_lossy(), "seconds": seconds });
        }
        Ok(req)
    })
}

// ============================================================================ AI Smooth Cut

fn morph_cut(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "ai.smoothCut";
    let seq = s.state.active_sequence.ok_or(EngineError::NoSequence)?;
    let (tid, it, _) = pick_clip(s, p, CMD, true)?;
    let q = s.active_sequence().ok_or(EngineError::NoSequence)?;
    let track = q.track(tid).ok_or(EngineError::NoSequence)?;
    let rate = s.sequence_rate();
    let fd = rate.frame_duration();
    let near = |a: Tick, b: Tick| (a.0 - b.0).abs() <= fd.0 / 2;
    // the cut after the selected clip, else the one before it
    let (out, inc) = if let Some(next) = track.items.iter().find(|x| near(x.start, it.end()) && x.id != it.id) {
        (it.clone(), next.clone())
    } else if let Some(prev) = track.items.iter().find(|x| near(x.end(), it.start) && x.id != it.id) {
        (prev.clone(), it.clone())
    } else {
        return Err(bad(CMD, "AI Smooth Cut needs a cut: the selected clip must touch another clip on its track"));
    };
    let n = u64_p(p, "frames").unwrap_or(12).clamp(2, 120) as i64;
    let cut = out.end();
    let at = Tick(cut.0 - fd.0 * (n / 2));
    if at < out.start || Tick(at.0 + fd.0 * n) > inc.end() {
        return Err(bad(CMD, "the clips on either side of the cut are too short for that many frames"));
    }
    let size = filmcraft_render::source_size(&s.project, out.item).ok_or_else(|| bad(CMD, "the clip has no picture"))?;
    if filmcraft_render::source_size(&s.project, inc.item) != Some(size) {
        return Err(bad(CMD, "AI Smooth Cut needs two clips with the same frame size"));
    }
    let (sa, sb) = (
        s.source(out.item).ok_or_else(|| EngineError::Other("the outgoing clip has no media".into()))?,
        s.source(inc.item).ok_or_else(|| EngineError::Other("the incoming clip has no media".into()))?,
    );
    // jump cuts: each side holds its edge frame instead of revealing the frames the cut removed
    let times: Vec<(Tick, Tick)> = (0..n)
        .map(|i| {
            let t = Tick(at.0 + fd.0 * i);
            (out.source_time_at(t.clamp(out.start, Tick(out.end().0 - fd.0))), inc.source_time_at(t.clamp(inc.start, Tick(inc.end().0 - fd.0))))
        })
        .collect();
    // the track above the cut; with none there (or that range taken), the first free one above, else a new track
    let above = q.video_tracks.iter().position(|t| t.id == tid).and_then(|i| q.video_tracks.get(i + 1)).map(|t| t.id);
    let place = Place { at, duration: Tick(fd.0 * n), track: above.unwrap_or(TrackId(u64::MAX)), kind: TrackKind::Video, fps: rate.as_f64() };
    let job_dir = work_dir("morph", s.next_job_id());
    let out_dir = media_dir(s);
    let name = s.project.item(out.item).map(|i| i.name.clone()).unwrap_or_else(|| out.name.clone());
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let mut req = json!({
        "task": "morph", "fps": rate.as_f64(), "sourceSize": [size.0, size.1], "outDir": out_dir.to_string_lossy(),
        "stem": format!("{}_morph_{stamp}", safe_stem(&name)), "allowDownload": bool_p(p, "allowDownload").unwrap_or(true),
    });
    let apply = Apply::Morph { seq, place };
    start(s, format!("AI Smooth Cut ({n} frames)"), apply, job_dir.clone(), move |say| {
        let inputs = job_dir.join("in");
        std::fs::create_dir_all(&inputs).map_err(|e| format!("{}: {e}", inputs.display()))?;
        say("Reading frames on both sides of the cut…");
        let mut pairs = Vec::new();
        let mut written: Vec<(bool, Tick, String)> = Vec::new();
        let mut frame = |outgoing: bool, t: Tick| -> std::result::Result<String, String> {
            if let Some((_, _, p)) = written.iter().find(|(o, w, _)| *o == outgoing && *w == t) {
                return Ok(p.clone());
            }
            let path = inputs.join(format!("{}_{:05}.png", if outgoing { "a" } else { "b" }, written.len()));
            write_frame(if outgoing { &sa } else { &sb }, size, t, 0, &path)?;
            let p = path.to_string_lossy().into_owned();
            written.push((outgoing, t, p.clone()));
            Ok(p)
        };
        for (ta, tb) in times {
            pairs.push(json!({ "a": frame(true, ta)?, "b": frame(false, tb)? }));
        }
        req["pairs"] = json!(pairs);
        Ok(req)
    })
}

// ============================================================================ AI Reframe

fn auto_reframe(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "ai.reframe";
    let seq = s.state.active_sequence.ok_or(EngineError::NoSequence)?;
    let aspect = match str_p(p, "aspect").unwrap_or("sequence") {
        "sequence" => 0u32,
        "9:16" => 1,
        "1:1" => 2,
        "4:5" => 3,
        "16:9" => 4,
        a => return Err(bad(CMD, format!("aspect `{a}`: sequence, 9:16, 1:1, 4:5 or 16:9"))),
    };
    let preset = match str_p(p, "preset").unwrap_or("default") {
        "slower" => 0u32,
        "default" => 1,
        "faster" => 2,
        x => return Err(bad(CMD, format!("preset `{x}`: slower, default or faster"))),
    };
    let rate_hz = f64_p(p, "rate").unwrap_or(8.0).clamp(1.0, 30.0);
    let clips: Vec<ClipId> = {
        let q = s.active_sequence().ok_or(EngineError::NoSequence)?;
        clips_p(s, p).into_iter().filter(|c| q.find_item(*c).is_some_and(|(t, _)| q.track(t).is_some_and(|t| t.kind == TrackKind::Video))).collect()
    };
    if clips.is_empty() {
        return Err(bad(CMD, "select one or more video clips in the timeline"));
    }
    let mut jobs = Vec::new();
    for clip in clips {
        // the clip's Auto Reframe: add one when it has none, then switch it to AI tracking
        let has = |s: &Session| -> Option<usize> {
            let q = s.active_sequence()?;
            q.find_item(clip).and_then(|(_, it)| it.effects.iter().position(|e| e.effect == "auto_reframe"))
        };
        if has(s).is_none() {
            s.execute("effects.apply", json!({ "clips": [clip.0], "effect": "auto_reframe" }))?;
        }
        let effect = has(s).ok_or_else(|| bad(CMD, "could not add Auto Reframe to the clip"))?;
        s.edit("Auto Reframe Settings", move |pr, st| {
            let seq = st.active_sequence.ok_or(EngineError::NoSequence)?;
            let q = pr.sequence_mut(seq).ok_or(EngineError::NoSequence)?;
            let (_, it) = q.find_item_mut(clip).ok_or(filmcraft_edit::EditError::NoItem(clip))?;
            if let Some(e) = it.effects.get_mut(effect) {
                for (id, v) in [("tracking", 1u32), ("aspect", aspect), ("preset", preset)] {
                    if let Some(prm) = e.param_mut(id) {
                        prm.value = ParamValue::Choice(v);
                    }
                }
            }
            Ok(())
        })?;
        let q = s.active_sequence().ok_or(EngineError::NoSequence)?;
        let (_, it) = q.find_item(clip).ok_or_else(|| bad(CMD, "the clip is gone"))?;
        let it = it.clone();
        let src = s.source(it.item).ok_or_else(|| EngineError::Other("the clip has no media".into()))?;
        let size = filmcraft_render::source_size(&s.project, it.item).ok_or_else(|| bad(CMD, "the clip has no picture"))?;
        let step = Tick::from_seconds_f64(1.0 / rate_hz);
        let count = ((it.duration.0 / step.0.max(1)) + 1).clamp(1, 20_000);
        let times: Vec<Tick> = (0..count).map(|k| it.source_time_at(Tick(it.start.0 + step.0 * k).min(Tick(it.end().0 - 1)))).collect();
        let job_dir = work_dir("reframe", s.next_job_id());
        let mut req = json!({ "task": "reframe", "rate": rate_hz, "preset": preset, "people": bool_p(p, "people").unwrap_or(true), "allowDownload": bool_p(p, "allowDownload").unwrap_or(true) });
        let apply = Apply::Reframe { seq, clip, effect, times: times.clone(), size };
        let name = s.project.item(it.item).map(|i| i.name.clone()).unwrap_or_else(|| it.name.clone());
        let r = start(s, format!("AI Reframe: {name}"), apply, job_dir.clone(), move |say| {
            let inputs = job_dir.join("in");
            std::fs::create_dir_all(&inputs).map_err(|e| format!("{}: {e}", inputs.display()))?;
            let mut frames = Vec::new();
            for (k, t) in times.iter().enumerate() {
                if k % 25 == 0 {
                    say(&format!("Reading frame {} of {}…", k + 1, times.len()));
                }
                let path = inputs.join(format!("f_{k:05}.png"));
                write_frame(&src, size, *t, 640, &path)?;
                frames.push(path.to_string_lossy().into_owned());
            }
            req["frames"] = json!(frames);
            Ok(req)
        })?;
        jobs.push(r["job"].clone());
    }
    Ok(json!({ "jobs": jobs }))
}

// ============================================================================ AI Models & Setup

fn setup(_s: &mut Session, _p: &Value) -> Result<Value> {
    let client = Client::from_env().map_err(EngineError::Other)?;
    let (code, v) = client.call("POST", "/launcher/open-setup", Some(&json!({})), Duration::from_secs(10)).map_err(EngineError::Other)?;
    if code != 200 {
        return Err(EngineError::Other(engine_error(&v, code)));
    }
    Ok(json!({ "opened": true }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_plain_and_chunked_answers() {
        let (c, v) = parse_response(b"HTTP/1.1 200 OK\r\nContent-Length: 11\r\n\r\n{\"a\": true}").unwrap();
        assert_eq!((c, v["a"].as_bool()), (200, Some(true)));
        let (c, v) = parse_response(b"HTTP/1.1 400 Bad\r\nTransfer-Encoding: chunked\r\n\r\n5\r\n{\"e\":\r\n3\r\n 1}\r\n0\r\n\r\n").unwrap();
        assert_eq!((c, v["e"].as_i64()), (400, Some(1)));
    }

    #[test]
    fn stems_are_file_safe() {
        assert_eq!(safe_stem("Take 3: wide/close.mov"), "Take_3__wide_close_mov");
        assert_eq!(safe_stem("***"), "clip");
    }
}
