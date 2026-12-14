//! The AI menu end to end against a stand-in AI engine: the editor decodes and hands over the
//! right frames and audio, follows the job, and places what comes back (FilmCraft AI Portable).

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use filmcraft_media::DemoScene;
use filmcraft_project::{ClipId, ParamValue, TrackItem};
use filmcraft_time::Tick;
use serde_json::{Value, json};

use crate::Session;
use crate::media_test_util::{make_movie, session_with, tmp_dir};

/// What the stand-in engine was asked, for the test to check.
#[derive(Default)]
struct Seen {
    requests: Vec<Value>,
    /// Every input file named in a request existed when the request arrived.
    inputs_present: bool,
}

/// A one-thread HTTP server that answers like `fcai`: a job is done as soon as it is posted,
/// with PNG frames / a WAV written where the request asks.
fn fake_engine(token: &'static str) -> (String, Arc<Mutex<Seen>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let seen = Arc::new(Mutex::new(Seen { inputs_present: true, ..Default::default() }));
    let out = seen.clone();
    std::thread::spawn(move || {
        let mut results: Vec<Value> = Vec::new();
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let mut buf = Vec::new();
            let mut chunk = [0u8; 65536];
            let (head, body) = loop {
                let n = stream.read(&mut chunk).unwrap_or(0);
                if n == 0 {
                    break (String::new(), Vec::new());
                }
                buf.extend_from_slice(&chunk[..n]);
                if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    let head = String::from_utf8_lossy(&buf[..i]).to_string();
                    let len: usize =
                        head.lines().find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length:").map(|v| v.trim().parse().unwrap_or(0))).unwrap_or(0);
                    while buf.len() < i + 4 + len {
                        let n = stream.read(&mut chunk).unwrap_or(0);
                        if n == 0 {
                            break;
                        }
                        buf.extend_from_slice(&chunk[..n]);
                    }
                    break (head, buf[i + 4..].to_vec());
                }
            };
            let line = head.lines().next().unwrap_or("").to_string();
            let authorised = head.lines().any(|l| l.eq_ignore_ascii_case(&format!("x-fcai-token: {token}")));
            let (code, answer) = if !authorised {
                (401, json!({"error": "wrong key"}))
            } else if line.starts_with("POST /api/jobs ") {
                let req: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                let mut s = out.lock().unwrap();
                let named: Vec<String> = req["frames"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .chain(req["pairs"].as_array().into_iter().flatten().flat_map(|p| [&p["a"], &p["b"]]))
                    .chain(std::iter::once(&req["audio"]["path"]))
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect();
                if !named.iter().all(|p| Path::new(p).is_file()) {
                    s.inputs_present = false;
                }
                s.requests.push(req.clone());
                results.push(answer_for(&req));
                (200, json!({"id": format!("{}", results.len()), "state": "queued", "progress": 0.0}))
            } else if let Some(id) = line.strip_prefix("GET /api/jobs/").and_then(|r| r.split(' ').next()) {
                let r = id.parse::<usize>().ok().and_then(|i| results.get(i - 1)).cloned().unwrap_or(Value::Null);
                (200, json!({"state": "done", "progress": 1.0, "message": "done", "result": r}))
            } else {
                (404, json!({"error": "not found"}))
            };
            let b = answer.to_string();
            let _ = write!(stream, "HTTP/1.1 {code} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len());
        }
    });
    (url, seen)
}

/// The result `fcai` would give, with the media written to `outDir`.
fn answer_for(req: &Value) -> Value {
    let out = Path::new(req["outDir"].as_str().unwrap_or(".")).to_path_buf();
    std::fs::create_dir_all(&out).unwrap();
    let stem = req["stem"].as_str().unwrap_or("x");
    let size = (req["sourceSize"][0].as_u64().unwrap_or(64) as u32, req["sourceSize"][1].as_u64().unwrap_or(36) as u32);
    let frames = |n: usize| {
        for i in 0..n {
            image::RgbaImage::from_pixel(size.0, size.1, image::Rgba([200, 40, 40, 255])).save(out.join(format!("{stem}_{i:05}.png"))).unwrap();
        }
        json!({"first": out.join(format!("{stem}_00000.png")).to_string_lossy(), "count": n, "fps": req["fps"]})
    };
    match req["task"].as_str().unwrap_or("") {
        "extend" => {
            let mut r = json!({"message": "Extended"});
            if req.get("frames").is_some() {
                r["video"] = frames(req["count"].as_u64().unwrap() as usize);
            }
            if req.get("audio").is_some() {
                let n = (req["seconds"].as_f64().unwrap() * 48_000.0) as usize;
                let wav = out.join(format!("{stem}.wav"));
                std::fs::write(&wav, filmcraft_media::wav::write_wav16(&vec![0.05; n * 2], 2, 48_000)).unwrap();
                r["audio"] = json!({"path": wav.to_string_lossy()});
            }
            r
        }
        "morph" => json!({"video": frames(req["pairs"].as_array().unwrap().len()), "message": "Rendered"}),
        "reframe" => {
            let n = req["frames"].as_array().unwrap().len();
            let points: Vec<Value> = (0..n).map(|i| json!({"i": i, "u": 0.25 + 0.5 * i as f64 / n.max(1) as f64, "v": 0.5, "source": "face"})).collect();
            json!({"points": points, "message": "Tracked"})
        }
        _ => json!({}),
    }
}

fn wait_for_ai(s: &mut Session) {
    let t0 = Instant::now();
    while !s.ai_jobs.is_empty() {
        assert!(t0.elapsed() < Duration::from_secs(60), "AI job did not finish");
        std::thread::sleep(Duration::from_millis(20));
        crate::ai_tools::poll(s);
    }
}

fn clips_at(s: &Session, video: bool, at: Tick) -> Vec<TrackItem> {
    let q = s.active_sequence().unwrap();
    let tracks = if video { &q.video_tracks } else { &q.audio_tracks };
    tracks.iter().flat_map(|t| t.items.iter()).filter(|c| c.start == at).cloned().collect()
}

/// Two 2-second clips (V1/A1, picture and sound linked), back to back, and a stand-in engine.
fn setup(name: &str) -> (Session, Arc<Mutex<Seen>>, Vec<ClipId>) {
    let dir = tmp_dir(name);
    let (a, b) = (dir.join("a.mov"), dir.join("b.mov"));
    make_movie(&a, DemoScene::Forest, 64, 36, 48);
    make_movie(&b, DemoScene::Dunes, 64, 36, 48);
    let (mut s, _, seq) = session_with(&[&a, &b]);
    let mut p = (*s.project).clone();
    let q = p.sequence_mut(seq).unwrap();
    for (i, link) in [(0usize, 1u64), (1, 2)] {
        q.video_tracks[0].items[i].link = Some(link);
        q.audio_tracks[0].items[i].link = Some(link);
    }
    let ids = q.video_tracks[0].items.iter().map(|c| c.id).collect();
    s.project = Arc::new(p);
    let (url, seen) = fake_engine("k3y");
    crate::ai_tools::set_test_engine(&url, "k3y");
    (s, seen, ids)
}

// The engine address is process-wide: the AI tests run one after another in this one test.
#[test]
fn ai_menu_round_trips_through_the_engine() {
    let (mut s, seen, clips) = setup("ai-menu");
    let rate = s.sequence_rate();
    let (first, second) = (clips[0], clips[1]);
    let end_of = |s: &Session, c: ClipId| s.active_sequence().unwrap().find_item(c).unwrap().1.end();

    // Extend the last clip: room after it on V1/A1, so the new picture and sound go there
    let tail = end_of(&s, second);
    s.state.selection = vec![second];
    s.execute("ai.extendClip", json!({"seconds": 1.0})).unwrap();
    wait_for_ai(&mut s);
    let v = clips_at(&s, true, tail);
    let a = clips_at(&s, false, tail);
    assert_eq!((v.len(), a.len()), (1, 1), "a picture and a sound clip right after the clip");
    assert_eq!(v[0].duration, rate.tick_of(24));
    assert!(v[0].link.is_some() && v[0].link == a[0].link, "the new picture and sound are linked");
    let q = s.active_sequence().unwrap();
    assert!(q.video_tracks[0].items.iter().any(|c| c.id == v[0].id), "placed on the clip's own track");
    {
        let seen = seen.lock().unwrap();
        assert!(seen.inputs_present);
        let req = &seen.requests[0];
        assert_eq!(req["count"], 24);
        assert!(req["frames"].as_array().unwrap().len() >= 24, "about a second of context frames");
        assert_eq!(req["sourceSize"], json!([64, 36]));
    }
    let bin = s.project.root.children.iter().find_map(|e| match e {
        filmcraft_project::BinEntry::Bin(b) if b.name == "AI Generated" => Some(b.children.len()),
        _ => None,
    });
    assert_eq!(bin, Some(2), "the generated media is in the AI Generated bin");

    // Extend the first clip: the second clip takes that space, so a track above is used
    let cut = end_of(&s, first);
    s.state.selection = vec![first];
    s.execute("ai.extendClip", json!({"seconds": 0.5, "audio": false})).unwrap();
    wait_for_ai(&mut s);
    let v = clips_at(&s, true, cut);
    assert_eq!(v.len(), 2, "the second clip and the extension above it");
    let q = s.active_sequence().unwrap();
    assert!(q.video_tracks.len() >= 2 && q.video_tracks[0].items.iter().all(|c| c.start != cut || c.id == second));

    // Smooth the cut between the clips: 6 frames centred on it, on the track above
    s.state.selection = vec![first];
    s.execute("ai.smoothCut", json!({"frames": 6})).unwrap();
    wait_for_ai(&mut s);
    let at = Tick(cut.0 - rate.frame_duration().0 * 3);
    let m = clips_at(&s, true, at);
    assert_eq!(m.len(), 1, "one morph clip starting three frames before the cut");
    assert_eq!(m[0].duration, rate.tick_of(6));
    {
        let seen = seen.lock().unwrap();
        let pairs = seen.requests.last().unwrap()["pairs"].as_array().unwrap().len();
        assert_eq!(pairs, 6);
        assert!(seen.inputs_present);
    }

    // Reframe the first clip: an Auto Reframe effect in AI Track mode, keyframed from the path
    s.state.selection = vec![first];
    s.execute("ai.reframe", json!({"aspect": "9:16", "rate": 6.0})).unwrap();
    wait_for_ai(&mut s);
    let q = s.active_sequence().unwrap();
    let it = q.find_item(first).unwrap().1;
    let e = it.effects.iter().find(|e| e.effect == "auto_reframe").expect("Auto Reframe was added");
    assert_eq!(e.param("tracking").map(|p| p.value.clone()), Some(ParamValue::Choice(1)));
    assert_eq!(e.param("aspect").map(|p| p.value.clone()), Some(ParamValue::Choice(1)));
    let keys = &e.param("offset").unwrap().keyframes;
    let asked = seen.lock().unwrap().requests.last().unwrap()["frames"].as_array().unwrap().len();
    assert!(asked >= 12 && keys.len() == asked, "a keyframe per analysed frame ({} of {asked})", keys.len());
    let xs: Vec<f64> = keys.iter().filter_map(|k| k.value.as_vec2()).map(|p| p.x).collect();
    assert!(xs.first() < xs.last(), "the offset follows the subject from left to right");
}
