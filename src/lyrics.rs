//! Lyrics for the playing track, from Spotify, a local file or LRCLIB.
//!
//! [LRCLIB](https://lrclib.net) provides plain and LRC-synced lyrics without an
//! account or key. Spotifast tries Spotify's transcription first when the
//! playback session is signed in, then LRCLIB.
//!
//! Matching starts with an exact lookup, then ranks search results. Track
//! length is the strongest signal for distinguishing versions with the same
//! title.
//!
//! The lyrics panel's Synced button is separate: it asks Netease, then
//! lrc.red, for a synced version and swaps it in only when asked. Those two
//! are never tried on their own.

use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use sha1::{Digest, Sha1};

const API: &str = "https://lrclib.net/api";
const NETEASE_API: &str = "https://music.163.com/api";
const NETEASE_USER_AGENT: &str =
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:93.0) Gecko/20100101 Firefox/93.0";
const LRCRED_API: &str = "https://lrc.red";
/// Two services in turn, each a search and a fetch, need more than the
/// single-service budget.
const SYNCED_LOOKUP_TIMEOUT: Duration = Duration::from_secs(45);
/// Lyrics do not change; a cached answer is good for this long.
const CACHE_LIFETIME: Duration = Duration::from_secs(30 * 24 * 60 * 60);
/// A cached "Spotify has none" is good for this long: it may be wrong, and
/// costs a look at LRCLIB every time.
const NONE_LIFETIME: Duration = Duration::from_secs(7 * 24 * 60 * 60);
/// A candidate this far from the playing track's length is another
/// recording, however well the names match.
const MAX_DRIFT_SECS: f64 = 30.0;
/// LRCLIB answers about one request a second and says how long to wait.
/// A search right after a missed exact lookup often lands in that second.
const RATE_LIMIT_RETRIES: u32 = 3;
const SERVICE_RETRIES: u32 = 1;
const LOOKUP_TIMEOUT: Duration = Duration::from_secs(20);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(5);
/// Any longer and the song may have moved on; the error shows instead,
/// and a click on it asks again.
const MAX_RETRY_AFTER: Duration = Duration::from_secs(5);

/// Track metadata used for lyrics lookup.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Query {
    pub artist: String,
    pub title: String,
    pub album: String,
    pub duration_ms: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Line {
    /// When the line starts; `None` in lyrics that carry no timing.
    pub at_ms: Option<u32>,
    pub text: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Lyrics {
    pub lines: Vec<Line>,
    /// Every line has a time, so the panel can follow the song.
    pub synced: bool,
    /// The database knows there are no words.
    pub instrumental: bool,
}

impl Lyrics {
    /// The line being sung at `position_ms`, or `None` before the first one
    /// starts and for lyrics without timing.
    pub fn active_line(&self, position_ms: u32) -> Option<usize> {
        if !self.synced {
            return None;
        }
        let started = self
            .lines
            .partition_point(|line| line.at_ms.is_some_and(|at| at <= position_ms));
        started.checked_sub(1)
    }
}

/// Parses Spotify's `color-lyrics` response.
pub fn from_spotify(json: &serde_json::Value) -> Option<Lyrics> {
    let lyrics = json.get("lyrics")?;
    let synced = lyrics.get("syncType").and_then(|value| value.as_str()) == Some("LINE_SYNCED");
    let lines: Vec<Line> = lyrics
        .get("lines")?
        .as_array()?
        .iter()
        .filter_map(|line| {
            let text = line.get("words")?.as_str()?.trim();
            if text.is_empty() || text == "\u{266a}" {
                return None;
            }
            let at_ms = line
                .get("startTimeMs")
                .and_then(|value| {
                    value
                        .as_str()
                        .and_then(|text| text.parse().ok())
                        .or_else(|| value.as_u64().and_then(|n| u32::try_from(n).ok()))
                })
                .filter(|_| synced);
            Some(Line {
                at_ms,
                text: text.to_string(),
            })
        })
        .collect();
    if lines.is_empty() {
        return None;
    }
    let synced = synced && lines.iter().all(|line| line.at_ms.is_some());
    Some(Lyrics {
        lines,
        synced,
        instrumental: false,
    })
}

/// The cached answer at `path`, while it is fresh.
pub fn cached(path: &Path) -> Option<Option<Lyrics>> {
    let answer = read_cache(&path.to_path_buf())?;
    if answer.is_none() && older_than(path, NONE_LIFETIME) {
        return None;
    }
    Some(answer)
}

/// Whether the file at `path` was written over `age` ago.
fn older_than(path: &Path, age: Duration) -> bool {
    std::fs::metadata(path)
        .and_then(|metadata| metadata.modified())
        .ok()
        .and_then(|modified| modified.elapsed().ok())
        .is_none_or(|elapsed| elapsed > age)
}

/// Remember an answer at `path`, `None` included.
pub fn store(path: &Path, found: &Option<Lyrics>) {
    write_cache(path, found);
}

/// A previously found transcription still helps during an outage. An old
/// negative answer must never turn a failed request into "no lyrics".
pub fn previously_found(path: &Path) -> Option<Lyrics> {
    read_cache_contents(path).flatten()
}

/// Fetches lyrics for `query`, using the disk cache when available.
pub async fn fetch(
    http: &reqwest::Client,
    cache_dir: &Path,
    query: &Query,
) -> Result<Option<Lyrics>> {
    fetch_from(http, API, cache_dir, query).await
}

async fn fetch_from(
    http: &reqwest::Client,
    api: &str,
    cache_dir: &Path,
    query: &Query,
) -> Result<Option<Lyrics>> {
    let cache_path = cache_dir.join(format!("{}.json", cache_key(query)));
    if let Some(cached) = read_cache(&cache_path) {
        return Ok(cached);
    }
    let result = tokio::time::timeout(LOOKUP_TIMEOUT, lookup(http, api, query))
        .await
        .context("lyrics service did not respond in time")
        .and_then(|result| result);
    let found = match result {
        Ok(found) => found,
        Err(error) => return previously_found(&cache_path).map(Some).ok_or(error),
    };
    write_cache(&cache_path, &found);
    Ok(found)
}

async fn lookup(http: &reqwest::Client, api: &str, query: &Query) -> Result<Option<Lyrics>> {
    let title = clean_title(&query.title);
    let artist = clean_artist(&query.artist);
    if title.is_empty() || artist.is_empty() {
        return Ok(None);
    }
    let duration = (query.duration_ms / 1000).to_string();
    let mut exact = vec![
        ("artist_name", artist.as_str()),
        ("track_name", title.as_str()),
    ];
    if !query.album.trim().is_empty() {
        exact.push(("album_name", query.album.trim()));
    }
    if query.duration_ms > 0 {
        exact.push(("duration", duration.as_str()));
    }
    let exact_error = match get_json::<Record>(http, "LRCLIB", api, "/get", &exact, &[]).await {
        Ok(Some(record)) => {
            if let Some(lyrics) = record.lyrics() {
                return Ok(Some(lyrics));
            }
            None
        }
        Ok(None) => None,
        Err(error) => {
            // LRCLIB's exact lookup and search can fail independently. A
            // transient exact failure is not proof that search has no lyrics.
            let Some(wait) = search_after(&error) else {
                return Err(error);
            };
            tokio::time::sleep(wait).await;
            Some(error)
        }
    };
    let candidates = get_json::<Vec<Record>>(
        http,
        "LRCLIB",
        api,
        "/search",
        &[
            ("artist_name", artist.as_str()),
            ("track_name", title.as_str()),
        ],
        &[],
    )
    .await?
    .unwrap_or_default();
    let found = pick(candidates, query).and_then(|record| record.lyrics());
    match (found, exact_error) {
        (None, Some(error)) => Err(error),
        (found, _) => Ok(found),
    }
}

#[derive(Debug)]
struct RequestFailure {
    service: &'static str,
    status: reqwest::StatusCode,
    wait: Duration,
}

impl std::fmt::Display for RequestFailure {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(out, "{} answered {}", self.service, self.status)
    }
}

impl std::error::Error for RequestFailure {}

fn service_busy(status: reqwest::StatusCode) -> bool {
    matches!(status.as_u16(), 502..=504)
}

fn search_after(error: &anyhow::Error) -> Option<Duration> {
    if let Some(failure) = error.downcast_ref::<RequestFailure>() {
        return (service_busy(failure.status) && failure.wait <= MAX_RETRY_AFTER)
            .then_some(failure.wait);
    }
    error
        .downcast_ref::<reqwest::Error>()
        .filter(|error| error.is_connect() || error.is_timeout())
        .map(|_| Duration::from_secs(1))
}

fn retry_after(headers: &reqwest::header::HeaderMap) -> Duration {
    headers
        .get(reqwest::header::RETRY_AFTER)
        .map_or(Duration::from_secs(1), |value| {
            value
                .to_str()
                .ok()
                .and_then(|value| value.parse::<u64>().ok())
                .map_or(Duration::MAX, Duration::from_secs)
        })
}

/// One request to a lyrics service. A 404 is "nobody has transcribed this"
/// and a 400 is "that is not a question I can answer"; neither is a fault
/// worth showing. Retry short overloads, but stop when the requested wait
/// exceeds our budget. Never shorten Retry-After, including an unparsed
/// HTTP date.
async fn request(
    http: &reqwest::Client,
    service: &'static str,
    url: String,
    params: &[(&str, &str)],
    headers: &[(&str, &str)],
) -> Result<Option<reqwest::Response>> {
    let mut attempt = 0;
    let response = loop {
        let mut outgoing = http
            .get(&url)
            .query(params)
            .header("Accept", "application/json")
            .timeout(REQUEST_TIMEOUT);
        for (name, value) in headers {
            outgoing = outgoing.header(*name, *value);
        }
        let response = outgoing
            .send()
            .await
            .map_err(reqwest::Error::without_url)
            .with_context(|| format!("cannot reach {service}"))?;
        let retries = if response.status() == reqwest::StatusCode::TOO_MANY_REQUESTS {
            RATE_LIMIT_RETRIES
        } else if service_busy(response.status()) {
            SERVICE_RETRIES
        } else {
            0
        };
        let wait = retry_after(response.headers());
        if attempt >= retries || wait > MAX_RETRY_AFTER {
            break response;
        }
        attempt += 1;
        tokio::time::sleep(wait).await;
    };
    let status = response.status();
    if status == reqwest::StatusCode::NOT_FOUND || status == reqwest::StatusCode::BAD_REQUEST {
        return Ok(None);
    }
    if !status.is_success() {
        return Err(RequestFailure {
            service,
            status,
            wait: retry_after(response.headers()),
        }
        .into());
    }
    Ok(Some(response))
}

async fn get_json<T: DeserializeOwned>(
    http: &reqwest::Client,
    service: &'static str,
    api: &str,
    path: &str,
    params: &[(&str, &str)],
    headers: &[(&str, &str)],
) -> Result<Option<T>> {
    let Some(response) = request(http, service, format!("{api}{path}"), params, headers).await?
    else {
        return Ok(None);
    };
    Ok(Some(response.json().await.with_context(|| {
        format!("unexpected answer from {service}")
    })?))
}

async fn get_text(
    http: &reqwest::Client,
    service: &'static str,
    api: &str,
    path: &str,
    params: &[(&str, &str)],
    headers: &[(&str, &str)],
) -> Result<Option<String>> {
    let Some(response) = request(http, service, format!("{api}{path}"), params, headers).await?
    else {
        return Ok(None);
    };
    Ok(Some(response.text().await.with_context(|| {
        format!("unexpected answer from {service}")
    })?))
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct Record {
    track_name: String,
    artist_name: String,
    duration: Option<f64>,
    instrumental: bool,
    synced_lyrics: Option<String>,
    plain_lyrics: Option<String>,
}

impl Record {
    fn synced(&self) -> Option<&str> {
        self.synced_lyrics
            .as_deref()
            .filter(|text| !text.trim().is_empty())
    }

    fn plain(&self) -> Option<&str> {
        self.plain_lyrics
            .as_deref()
            .filter(|text| !text.trim().is_empty())
    }

    fn lyrics(&self) -> Option<Lyrics> {
        if self.instrumental {
            return Some(Lyrics {
                instrumental: true,
                ..Lyrics::default()
            });
        }
        if let Some(synced) = self.synced() {
            let lines = parse_lrc(synced);
            if !lines.is_empty() {
                return Some(Lyrics {
                    lines,
                    synced: true,
                    instrumental: false,
                });
            }
        }
        let plain = self.plain()?;
        Some(Lyrics {
            lines: plain
                .lines()
                .map(|line| Line {
                    at_ms: None,
                    text: line.trim_end().to_string(),
                })
                .collect(),
            synced: false,
            instrumental: false,
        })
    }
}

/// How well a candidate fits what is playing; `None` rules it out. The
/// title must match loosely, a candidate this far from the playing
/// track's length is another recording, and `bonus` marks what the
/// caller values beyond the match itself.
fn match_score(
    query: &Query,
    title: &str,
    artist_match: bool,
    album_match: bool,
    duration_secs: Option<f64>,
    bonus: i64,
) -> Option<i64> {
    if !loose_match(title, &clean_title(&query.title)) {
        return None;
    }
    let mut score = bonus;
    if artist_match {
        score += 1000;
    }
    if album_match {
        score += 300;
    }
    if query.duration_ms > 0
        && let Some(duration) = duration_secs.filter(|duration| *duration > 0.0)
    {
        let drift = (duration - f64::from(query.duration_ms) / 1000.0).abs();
        if drift > MAX_DRIFT_SECS {
            return None;
        }
        score += ((MAX_DRIFT_SECS - drift) * 10.0) as i64;
    }
    Some(score)
}

/// How well an LRCLIB search result fits what is playing.
fn score(record: &Record, query: &Query) -> Option<i64> {
    // Timing is the point, so a synced upload wins a tie.
    let bonus = if record.synced().is_some() {
        200
    } else if record.plain().is_some() {
        50
    } else {
        0
    };
    match_score(
        query,
        &record.track_name,
        loose_match(&record.artist_name, &clean_artist(&query.artist)),
        false,
        record.duration,
        bonus,
    )
}

fn pick(records: Vec<Record>, query: &Query) -> Option<Record> {
    let mut best: Option<(i64, Record)> = None;
    for record in records {
        let Some(score) = score(&record, query) else {
            continue;
        };
        if best.as_ref().is_none_or(|(held, _)| score > *held) {
            best = Some((score, record));
        }
    }
    best.map(|(_, record)| record)
}

// ---- synced services -------------------------------------------------------
//
// Asked for only by the panel's Synced button. Netease first, then lrc.red;
// either may answer with timed lines the normal services do not have.

/// Fetches synced lyrics for `query` from Netease, then lrc.red, using a
/// cache of its own so an answer here never stands in for the normal words.
pub async fn fetch_synced(
    http: &reqwest::Client,
    cache_dir: &Path,
    query: &Query,
) -> Result<Option<Lyrics>> {
    fetch_synced_from(http, NETEASE_API, LRCRED_API, cache_dir, query).await
}

async fn fetch_synced_from(
    http: &reqwest::Client,
    netease_api: &str,
    lrcred_api: &str,
    cache_dir: &Path,
    query: &Query,
) -> Result<Option<Lyrics>> {
    let cache_path = cache_dir.join(format!("synced-{}.json", cache_key(query)));
    if let Some(cached) = read_cache(&cache_path) {
        return Ok(cached);
    }
    let result = tokio::time::timeout(
        SYNCED_LOOKUP_TIMEOUT,
        lookup_synced(http, netease_api, lrcred_api, query),
    )
    .await
    .context("lyrics service did not respond in time")
    .and_then(|result| result);
    let found = match result {
        Ok(found) => found,
        Err(error) => return previously_found(&cache_path).map(Some).ok_or(error),
    };
    write_cache(&cache_path, &found);
    Ok(found)
}

/// A transient failure at the first service still leaves the second worth
/// asking; only when every service misses cleanly is there no answer.
async fn lookup_synced(
    http: &reqwest::Client,
    netease_api: &str,
    lrcred_api: &str,
    query: &Query,
) -> Result<Option<Lyrics>> {
    let mut failure = None;
    match netease_lookup(http, netease_api, query).await {
        Ok(Some(found)) => return Ok(Some(found)),
        Ok(None) => {}
        Err(error) => failure = Some(error),
    }
    match lrcred_lookup(http, lrcred_api, query).await {
        Ok(Some(found)) => Ok(Some(found)),
        Ok(None) => match failure {
            Some(error) => Err(error),
            None => Ok(None),
        },
        Err(error) => Err(failure.unwrap_or(error)),
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct NeteaseAlbum {
    name: String,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct NeteaseArtist {
    name: String,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct NeteaseSong {
    id: u64,
    name: String,
    /// Length in milliseconds.
    duration: u64,
    album: NeteaseAlbum,
    artists: Vec<NeteaseArtist>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct NeteaseSearch {
    result: Option<NeteaseSongs>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct NeteaseSongs {
    songs: Vec<NeteaseSong>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct NeteaseLyric {
    lrc: Option<NeteaseText>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct NeteaseText {
    lyric: Option<String>,
}

fn pick_netease(songs: Vec<NeteaseSong>, query: &Query) -> Option<NeteaseSong> {
    let cleaned_artist = clean_artist(&query.artist);
    let mut best: Option<(i64, NeteaseSong)> = None;
    for song in songs {
        let artist_match = song
            .artists
            .iter()
            .any(|artist| loose_match(&artist.name, &cleaned_artist));
        let album_match =
            !query.album.trim().is_empty() && loose_match(&song.album.name, &query.album);
        let duration = (song.duration > 0).then_some(f64::from(song.duration) / 1000.0);
        let Some(score) = match_score(query, &song.name, artist_match, album_match, duration, 0)
        else {
            continue;
        };
        if best.as_ref().is_none_or(|(held, _)| score > *held) {
            best = Some((score, song));
        }
    }
    best.map(|(_, song)| song)
}

/// Netease's timed words, without the credit lines its files open with.
/// The marker for a track with no words is an instrumental answer.
fn netease_lyrics(text: &str) -> Option<Lyrics> {
    let mut lines = Vec::new();
    let mut instrumental = false;
    for line in parse_lrc(text) {
        if line.text.starts_with("纯音乐") {
            instrumental = true;
        } else if !is_credit_line(&line.text) {
            lines.push(line);
        }
    }
    if instrumental {
        return Some(Lyrics {
            instrumental: true,
            ..Lyrics::default()
        });
    }
    if lines.is_empty() {
        return None;
    }
    Some(Lyrics {
        lines,
        synced: true,
        instrumental: false,
    })
}

const CREDIT_LABELS: &[&str] = &[
    "作词",
    "作曲",
    "编曲",
    "制作人",
    "监制",
    "混音",
    "后期",
    "录音",
    "发行",
    "出品",
    "制作",
    "原唱",
    "翻唱",
    "题字",
    "文案",
    "海报",
    "编写",
    "和音",
    "和声",
    "合声",
    "提琴",
    "工程",
    "工作室",
    "设计",
    "剪辑",
    "古筝",
    "二胡",
    "钢琴",
    "吉他",
    "贝斯",
    "笛子",
    "鼓",
    "弦乐",
    "混缩",
    "缩混",
];

/// A credit line names its job before a colon, as Netease files open:
/// "作词 : Someone". A lyric that merely starts with the same word is kept.
fn is_credit_line(text: &str) -> bool {
    let text = text.trim();
    CREDIT_LABELS.iter().any(|label| {
        text.strip_prefix(label).is_some_and(|rest| {
            let rest = rest.trim_start();
            rest.starts_with(':') || rest.starts_with('：')
        })
    })
}

async fn netease_lookup(
    http: &reqwest::Client,
    api: &str,
    query: &Query,
) -> Result<Option<Lyrics>> {
    let title = clean_title(&query.title);
    let artist = clean_artist(&query.artist);
    if title.is_empty() || artist.is_empty() {
        return Ok(None);
    }
    let headers = [
        ("User-Agent", NETEASE_USER_AGENT),
        ("Referer", "https://music.163.com/"),
    ];
    let keywords = format!("{title} {artist}");
    let search = get_json::<NeteaseSearch>(
        http,
        "Netease",
        api,
        "/search/get",
        &[("s", keywords.as_str()), ("type", "1"), ("limit", "20")],
        &headers,
    )
    .await?;
    let songs = search
        .and_then(|found| found.result)
        .map_or_else(Vec::new, |result| result.songs);
    let Some(song) = pick_netease(songs, query) else {
        return Ok(None);
    };
    let id = song.id.to_string();
    let lyric = get_json::<NeteaseLyric>(
        http,
        "Netease",
        api,
        "/song/lyric",
        &[("id", id.as_str()), ("lv", "1"), ("tv", "1"), ("kv", "1")],
        &headers,
    )
    .await?;
    let text = lyric
        .and_then(|found| found.lrc)
        .and_then(|lrc| lrc.lyric)
        .unwrap_or_default();
    Ok(netease_lyrics(&text))
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct LrcredHit {
    isrc: String,
    title: String,
    artist: String,
    album: String,
    /// Length in seconds.
    duration: Option<f64>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct LrcredSearch {
    hits: Vec<LrcredHit>,
}

fn pick_lrcred(hits: Vec<LrcredHit>, query: &Query) -> Option<LrcredHit> {
    let cleaned_artist = clean_artist(&query.artist);
    let mut best: Option<(i64, LrcredHit)> = None;
    for hit in hits {
        let album_match = !query.album.trim().is_empty() && loose_match(&hit.album, &query.album);
        let Some(score) = match_score(
            query,
            &hit.title,
            loose_match(&hit.artist, &cleaned_artist),
            album_match,
            hit.duration,
            0,
        ) else {
            continue;
        };
        if best.as_ref().is_none_or(|(held, _)| score > *held) {
            best = Some((score, hit));
        }
    }
    best.map(|(_, hit)| hit)
}

fn lrcred_client_id() -> String {
    format!(
        "Spotifast/{} ({})",
        env!("CARGO_PKG_VERSION"),
        env!("CARGO_PKG_REPOSITORY")
    )
}

async fn lrcred_lookup(http: &reqwest::Client, api: &str, query: &Query) -> Result<Option<Lyrics>> {
    let title = clean_title(&query.title);
    let artist = clean_artist(&query.artist);
    if title.is_empty() || artist.is_empty() {
        return Ok(None);
    }
    let client = lrcred_client_id();
    let headers = [("X-Client-ID", client.as_str())];
    let keywords = format!("{title} {artist}");
    let search = get_json::<LrcredSearch>(
        http,
        "lrc.red",
        api,
        "/search.json",
        &[("q", keywords.as_str())],
        &headers,
    )
    .await?;
    let Some(hit) = search.and_then(|found| pick_lrcred(found.hits, query)) else {
        return Ok(None);
    };
    if hit.isrc.trim().is_empty() {
        return Ok(None);
    }
    let yaml = get_text(
        http,
        "lrc.red",
        api,
        &format!("/s/{}.lyricsfile.yaml", hit.isrc.trim()),
        &[],
        &headers,
    )
    .await?;
    Ok(yaml.as_deref().and_then(parse_lyricsfile))
}

/// Reads a lyricsfile 1.0 document as lrc.red serves it: timed lines with
/// their word timings nested below (only the lines are kept), or the plain
/// block when there are no timed lines.
///
/// shortcut: a targeted reader for the block style lrc.red emits, not a
/// YAML parser. A format change fails closed to no lyrics; revisit with a
/// YAML dependency only if lrc.red starts drifting.
fn parse_lyricsfile(text: &str) -> Option<Lyrics> {
    if text.len() > 1_048_576 {
        return None;
    }
    let mut version_ok = false;
    let mut instrumental = false;
    let mut in_metadata = false;
    let mut in_lines = false;
    let mut in_plain = false;
    let mut timed: Vec<Line> = Vec::new();
    let mut plain_lines: Vec<String> = Vec::new();
    let mut current: Option<(String, Option<u32>)> = None;
    for raw in text.lines() {
        let indent = raw.len() - raw.trim_start().len();
        let line = raw.trim();
        if in_plain && (line.is_empty() || indent > 0) {
            plain_lines.push(if indent >= 2 {
                raw[2..].to_string()
            } else {
                raw.to_string()
            });
            continue;
        }
        in_plain = false;
        if indent == 0 {
            if in_lines && let Some(value) = line.strip_prefix("- text:") {
                finish_line(&mut current, &mut timed);
                current = Some((yaml_scalar(value.trim()), None));
            } else if let Some(value) = line.strip_prefix("version:") {
                version_ok = yaml_scalar(value.trim()) == "1.0";
                in_metadata = false;
                in_lines = false;
            } else if line == "metadata:" {
                in_metadata = true;
                in_lines = false;
            } else if line == "lines:" {
                in_lines = true;
                in_metadata = false;
            } else if let Some(value) = line.strip_prefix("plain:") {
                finish_line(&mut current, &mut timed);
                in_lines = false;
                let value = value.trim();
                if value == "|" || value == "|-" || value == "|+" {
                    in_plain = true;
                } else if !value.is_empty() {
                    plain_lines.push(yaml_scalar(value));
                }
            }
            continue;
        }
        if in_metadata
            && indent == 2
            && let Some(value) = line.strip_prefix("instrumental:")
        {
            instrumental = value.trim() == "true";
            continue;
        }
        if in_lines
            && indent == 4
            && let Some(value) = line.strip_prefix("start_ms:")
        {
            if let Some((_, start)) = current.as_mut() {
                *start = value.trim().parse().ok();
            }
        }
    }
    finish_line(&mut current, &mut timed);
    if !version_ok {
        return None;
    }
    timed.sort_by_key(|line| line.at_ms);
    if !timed.is_empty() {
        return Some(Lyrics {
            lines: timed,
            synced: true,
            instrumental: false,
        });
    }
    while plain_lines
        .last()
        .is_some_and(|line| line.trim().is_empty())
    {
        plain_lines.pop();
    }
    if plain_lines.iter().all(|line| line.trim().is_empty()) {
        return instrumental.then_some(Lyrics {
            instrumental: true,
            ..Lyrics::default()
        });
    }
    Some(Lyrics {
        lines: plain_lines
            .into_iter()
            .map(|text| Line { at_ms: None, text })
            .collect(),
        synced: false,
        instrumental: false,
    })
}

fn finish_line(current: &mut Option<(String, Option<u32>)>, lines: &mut Vec<Line>) {
    if let Some((text, Some(start_ms))) = current.take() {
        lines.push(Line {
            at_ms: Some(start_ms),
            text,
        });
    }
}

/// One YAML scalar as lrc.red writes it: double-quoted with escapes,
/// single-quoted with doubled quotes, or plain.
fn yaml_scalar(value: &str) -> String {
    let value = value.trim();
    if let Some(rest) = value.strip_prefix('"') {
        let mut out = String::new();
        let mut chars = rest.chars();
        while let Some(c) = chars.next() {
            match c {
                '"' => break,
                '\\' => match chars.next() {
                    Some('n') => out.push('\n'),
                    Some('t') => out.push('\t'),
                    Some('r') => out.push('\r'),
                    Some('0') => out.push('\0'),
                    Some('u') => {
                        let hex: String = chars.by_ref().take(4).collect();
                        if let Some(ch) =
                            u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32)
                        {
                            out.push(ch);
                        }
                    }
                    Some('x') => {
                        let hex: String = chars.by_ref().take(2).collect();
                        if let Some(ch) =
                            u32::from_str_radix(&hex, 16).ok().and_then(char::from_u32)
                        {
                            out.push(ch);
                        }
                    }
                    Some(other) => out.push(other),
                    None => out.push('\\'),
                },
                other => out.push(other),
            }
        }
        out
    } else if let Some(rest) = value.strip_prefix('\'') {
        let mut out = String::new();
        let mut chars = rest.chars().peekable();
        while let Some(c) = chars.next() {
            if c == '\'' {
                if chars.peek() == Some(&'\'') {
                    chars.next();
                    out.push('\'');
                } else {
                    break;
                }
            } else {
                out.push(c);
            }
        }
        out
    } else {
        value.to_string()
    }
}

// ---- names ----------------------------------------------------------------

/// Words a title carries in brackets that a lyrics database does not.
const BRACKET_NOISE: &[&str] = &[
    "remaster",
    "remastered",
    "remix",
    "live",
    "acoustic",
    "version",
    "edit",
    "mix",
    "mono",
    "stereo",
    "deluxe",
    "bonus",
    "expanded",
    "explicit",
    "anniversary",
    "feat",
    "featuring",
    "with",
];

/// What a " - " suffix says when it is not part of the title.
const SUFFIX_NOISE: &[&str] = &[
    "remaster",
    "remastered",
    "radio edit",
    "single version",
    "album version",
    "live",
    "mono",
    "stereo",
    "rerecorded",
    "re-recorded",
];

/// Invisible characters that carry no meaning: a zero-width space, the word
/// joiner and the invisible operators, and a byte order mark. Not the
/// zero-width joiner or non-joiner, which hold emoji sequences and Indic
/// and Persian words together.
fn is_disposable(c: char) -> bool {
    matches!(c, '\u{200b}' | '\u{2060}'..='\u{2064}' | '\u{feff}')
}

/// Whether `text` contains `phrase` as whole words, case-insensitively.
fn has_phrase(text: &str, phrase: &str) -> bool {
    let words: Vec<String> = text
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric() && c != '-')
        .filter(|word| !word.is_empty())
        .map(|word| word.trim_matches('-').to_string())
        .collect();
    let wanted: Vec<&str> = phrase.split(' ').collect();
    words
        .windows(wanted.len())
        .any(|window| window.iter().zip(&wanted).all(|(a, b)| a == b))
}

/// Strips what a player adds to a title and a database leaves out:
/// "(Remastered 2011)", " - Live at Wembley", "feat. Someone".
pub fn clean_title(title: &str) -> String {
    let original: String = title.chars().filter(|c| !is_disposable(*c)).collect();
    let mut cleaned = String::with_capacity(original.len());
    let mut rest = original.as_str();
    while let Some(open) = rest.find(['(', '[']) {
        let closer = if rest[open..].starts_with('(') {
            ')'
        } else {
            ']'
        };
        let Some(close) = rest[open..].find(closer) else {
            break;
        };
        let inner = &rest[open + 1..open + close];
        let noisy = BRACKET_NOISE.iter().any(|word| has_phrase(inner, word));
        if noisy {
            cleaned.push_str(rest[..open].trim_end());
        } else {
            cleaned.push_str(&rest[..open + close + 1]);
        }
        rest = &rest[open + close + 1..];
    }
    cleaned.push_str(rest);
    let mut cleaned = cleaned.trim().to_string();
    // " - Remastered 2009" and friends, from the first dash whose tail is
    // noise; a dash inside a real title stays.
    let mut cut = None;
    for (index, _) in cleaned.match_indices(" - ") {
        let tail = &cleaned[index + 3..];
        if SUFFIX_NOISE.iter().any(|phrase| has_phrase(tail, phrase))
            || tail
                .split_whitespace()
                .next()
                .is_some_and(|word| word.len() == 4 && word.chars().all(|c| c.is_ascii_digit()))
                && has_phrase(tail, "version")
        {
            cut = Some(index);
            break;
        }
    }
    if let Some(index) = cut {
        cleaned.truncate(index);
    }
    let cleaned = strip_featuring(cleaned.trim());
    if cleaned.is_empty() {
        original.trim().to_string()
    } else {
        cleaned
    }
}

/// Everything from a standalone "feat", "ft", or "featuring" on.
fn strip_featuring(text: &str) -> String {
    // The marker is looked for in a lower-cased copy and the cut is made in
    // `text`, and lower casing does not preserve length: Turkish 'İ' becomes
    // two characters and one byte longer, capital sharp s one byte shorter.
    // An offset measured in the copy therefore means somewhere else in the
    // title -- letters kept that should have gone, or, when it lands inside a
    // character, a panic. `starts` carries every offset in the copy back to
    // the same place in `text`, so no offset is ever used in the string it
    // was not measured in.
    let mut lower = String::with_capacity(text.len());
    let mut starts: Vec<usize> = Vec::with_capacity(text.len() + 1);
    for (at, character) in text.char_indices() {
        for lowered in character.to_lowercase() {
            for _ in 0..lowered.len_utf8() {
                starts.push(at);
            }
            lower.push(lowered);
        }
    }
    starts.push(text.len());
    let mut cut = None;
    for marker in ["featuring", "feat", "ft"] {
        let mut from = 0;
        while let Some(found) = lower[from..].find(marker) {
            let start = from + found;
            let end = start + marker.len();
            let before = lower[..start].trim_end_matches(['-', '(']).trim_end();
            let preceded = before.len() < start && !before.is_empty();
            let followed = lower[end..]
                .strip_prefix('.')
                .unwrap_or(&lower[end..])
                .starts_with(' ');
            if preceded && followed {
                let at = before.len();
                cut = Some(cut.map_or(at, |held: usize| held.min(at)));
                break;
            }
            from = end;
        }
    }
    match cut {
        Some(at) => text[..starts[at]].trim().to_string(),
        None => text.trim().to_string(),
    }
}

/// Players report collaborations in ways a database does not file them, and
/// LRCLIB itself sometimes stores "TOOL;Tool" for one artist.
pub fn clean_artist(artist: &str) -> String {
    let original: String = artist.chars().filter(|c| !is_disposable(*c)).collect();
    let cleaned = strip_featuring(&original);
    let cleaned = cleaned.split(';').next().unwrap_or_default().trim();
    if cleaned.is_empty() {
        original.trim().to_string()
    } else {
        cleaned.to_string()
    }
}

/// Lowercase, accents folded, punctuation gone, one space between words.
fn normalize(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut space = false;
    for c in text.chars() {
        let folded = fold(c);
        if folded == '\'' || folded == '’' || folded == '`' {
            continue;
        }
        if folded == '&' {
            for word in [' ', 'a', 'n', 'd', ' '] {
                push_normalized(&mut out, &mut space, word);
            }
            continue;
        }
        push_normalized(&mut out, &mut space, folded);
    }
    out.trim().to_string()
}

fn push_normalized(out: &mut String, space: &mut bool, c: char) {
    if c.is_alphanumeric() {
        out.extend(c.to_lowercase());
        *space = false;
    } else if !*space {
        out.push(' ');
        *space = true;
    }
}

/// The plain letter behind the Latin accents titles most often carry.
fn fold(c: char) -> char {
    match c {
        'À'..='Å' | 'à'..='å' => 'a',
        'Ç' | 'ç' => 'c',
        'È'..='Ë' | 'è'..='ë' => 'e',
        'Ì'..='Ï' | 'ì'..='ï' => 'i',
        'Ñ' | 'ñ' => 'n',
        'Ò'..='Ö' | 'Ø' | 'ò'..='ö' | 'ø' => 'o',
        'Ù'..='Ü' | 'ù'..='ü' => 'u',
        'Ý' | 'ý' | 'ÿ' => 'y',
        'ß' => 's',
        _ => c,
    }
}

fn loose_match(left: &str, right: &str) -> bool {
    let a = normalize(left);
    let b = normalize(right);
    if a.is_empty() || b.is_empty() {
        return false;
    }
    a == b || a.contains(&b) || b.contains(&a)
}

/// Lyrics from text a file holds: timed when its lines carry LRC stamps,
/// plain lines otherwise. `None` for text without words.
pub fn from_text(text: &str) -> Option<Lyrics> {
    if text.trim().is_empty() {
        return None;
    }
    let timed = parse_lrc(text);
    if !timed.is_empty() {
        return Some(Lyrics {
            lines: timed,
            synced: true,
            instrumental: false,
        });
    }
    Some(Lyrics {
        lines: text
            .trim()
            .lines()
            .map(|line| Line {
                at_ms: None,
                text: line.trim_end().to_string(),
            })
            .collect(),
        synced: false,
        instrumental: false,
    })
}

// ---- LRC ------------------------------------------------------------------

/// Parses `[mm:ss.xx]` lines. A line may open with several stamps when the
/// same words repeat; tags such as `[ar:...]` carry no digits and are
/// skipped. The result is sorted by time.
pub fn parse_lrc(text: &str) -> Vec<Line> {
    let mut lines = Vec::new();
    for raw in text.lines() {
        let mut rest = raw.trim_start();
        let mut times = Vec::new();
        while let Some(stamp) = leading_stamp(rest) {
            times.push(stamp.0);
            rest = &rest[stamp.1..];
        }
        if times.is_empty() {
            continue;
        }
        let body = rest.trim();
        for at_ms in times {
            lines.push(Line {
                at_ms: Some(at_ms),
                text: body.to_string(),
            });
        }
    }
    lines.sort_by_key(|line| line.at_ms);
    lines
}

/// A timestamp at the head of `text`: its milliseconds and its length.
fn leading_stamp(text: &str) -> Option<(u32, usize)> {
    let inner = text.strip_prefix('[')?;
    let close = inner.find(']')?;
    let stamp = &inner[..close];
    let (minutes, seconds) = stamp.split_once(':')?;
    let (seconds, fraction) = match seconds.find(['.', ':']) {
        Some(dot) => (&seconds[..dot], Some(&seconds[dot + 1..])),
        None => (seconds, None),
    };
    let minutes: u32 = minutes.parse().ok()?;
    let seconds: u32 = seconds.parse().ok()?;
    let fraction_ms = match fraction {
        Some(digits) if !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit()) => {
            let value: u32 = digits.chars().take(3).collect::<String>().parse().ok()?;
            value * 10u32.pow(3u32.saturating_sub(digits.len().min(3) as u32))
        }
        Some(_) => return None,
        None => 0,
    };
    Some((minutes * 60_000 + seconds * 1_000 + fraction_ms, close + 2))
}

// ---- cache ------------------------------------------------------------------

#[derive(Serialize, Deserialize)]
struct Cached {
    found: Option<Lyrics>,
}

fn cache_key(query: &Query) -> String {
    let digest = Sha1::digest(
        format!(
            "{}|{}|{}|{}",
            query.artist, query.title, query.album, query.duration_ms
        )
        .as_bytes(),
    );
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn read_cache(path: &PathBuf) -> Option<Option<Lyrics>> {
    let modified = std::fs::metadata(path).ok()?.modified().ok()?;
    if modified.elapsed().unwrap_or(CACHE_LIFETIME) >= CACHE_LIFETIME {
        return None;
    }
    read_cache_contents(path)
}

fn read_cache_contents(path: &Path) -> Option<Option<Lyrics>> {
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str::<Cached>(&text)
        .ok()
        .map(|cached| cached.found)
}

fn write_cache(path: &Path, found: &Option<Lyrics>) {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(text) = serde_json::to_string(&Cached {
        found: found.clone(),
    }) {
        let _ = std::fs::write(path, text);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A local LRCLIB that gives each request, in turn, one of `answers`.
    async fn lrclib(
        answers: Vec<impl Into<String>>,
    ) -> (String, tokio::task::JoinHandle<Vec<String>>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let answers: Vec<String> = answers.into_iter().map(Into::into).collect();
        let server = tokio::spawn(async move {
            let mut paths = Vec::new();
            for answer in answers {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut bytes = [0u8; 4096];
                let len = socket.read(&mut bytes).await.unwrap();
                assert!(len > 0);
                paths.push(
                    String::from_utf8_lossy(&bytes[..len])
                        .split_whitespace()
                        .nth(1)
                        .unwrap()
                        .split('?')
                        .next()
                        .unwrap()
                        .to_owned(),
                );
                socket.write_all(answer.as_bytes()).await.unwrap();
            }
            paths
        });
        (format!("http://{address}"), server)
    }

    const LIMITED: &str = "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 0\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
    const UNAVAILABLE: &str = "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 0\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";

    fn answer(body: &str) -> String {
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
    }

    fn outage_query() -> Query {
        Query {
            artist: "Artist".into(),
            title: "Song".into(),
            album: "Album".into(),
            duration_ms: 120_000,
        }
    }

    #[tokio::test]
    async fn search_recovers_when_the_exact_lookup_stays_unavailable() {
        let found = answer(
            r#"[{"trackName":"Song","artistName":"Artist","duration":120,"syncedLyrics":"[00:01.00] A test line"}]"#,
        );
        let (api, server) =
            lrclib(vec![UNAVAILABLE.to_owned(), UNAVAILABLE.to_owned(), found]).await;
        let http = crate::http::plain_builder().no_proxy().build().unwrap();
        let lyrics = lookup(&http, &api, &outage_query()).await.unwrap().unwrap();
        assert!(lyrics.synced);
        assert_eq!(lyrics.lines[0].text, "A test line");
        assert_eq!(server.await.unwrap(), ["/get", "/get", "/search"]);
    }

    #[tokio::test]
    async fn a_short_503_is_retried_before_search() {
        let found = answer(r#"{"plainLyrics":"A test line"}"#);
        let (api, server) = lrclib(vec![UNAVAILABLE.to_owned(), found]).await;
        let http = crate::http::plain_builder().no_proxy().build().unwrap();
        assert!(
            lookup(&http, &api, &outage_query())
                .await
                .unwrap()
                .is_some()
        );
        assert_eq!(server.await.unwrap(), ["/get", "/get"]);
    }

    #[tokio::test]
    async fn an_empty_search_after_a_failed_exact_lookup_is_not_a_cached_miss() {
        let (api, server) = lrclib(vec![
            UNAVAILABLE.to_owned(),
            UNAVAILABLE.to_owned(),
            answer("[]"),
        ])
        .await;
        let root =
            std::env::temp_dir().join(format!("spotifast-lyrics-miss-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let http = crate::http::plain_builder().no_proxy().build().unwrap();
        assert!(
            fetch_from(&http, &api, &root, &outage_query())
                .await
                .is_err()
        );
        assert!(
            !root
                .join(format!("{}.json", cache_key(&outage_query())))
                .exists()
        );
        assert_eq!(server.await.unwrap(), ["/get", "/get", "/search"]);
    }

    #[tokio::test]
    async fn outages_keep_old_lyrics_without_renewing_their_cache_or_reusing_old_misses() {
        let http = crate::http::plain_builder().no_proxy().build().unwrap();
        let root =
            std::env::temp_dir().join(format!("spotifast-lyrics-stale-{}", std::process::id()));
        let path = root.join(format!("{}.json", cache_key(&outage_query())));
        for found in [from_text("[00:01.00] A test line"), None] {
            write_cache(&path, &found);
            let stale = std::time::SystemTime::now() - CACHE_LIFETIME - Duration::from_secs(60);
            std::fs::File::options()
                .write(true)
                .open(&path)
                .unwrap()
                .set_times(std::fs::FileTimes::new().set_modified(stale))
                .unwrap();
            assert!(read_cache(&path).is_none());
            let (api, server) = lrclib(vec![UNAVAILABLE; 4]).await;
            let result = fetch_from(&http, &api, &root, &outage_query()).await;
            if found.is_some() {
                assert_eq!(result.unwrap().unwrap().lines[0].text, "A test line");
            } else {
                assert!(result.is_err());
            }
            assert!(
                std::fs::metadata(&path)
                    .unwrap()
                    .modified()
                    .unwrap()
                    .elapsed()
                    .unwrap()
                    > CACHE_LIFETIME
            );
            assert_eq!(
                server.await.unwrap(),
                ["/get", "/get", "/search", "/search"]
            );
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test]
    async fn a_long_retry_after_is_not_shortened_or_bypassed_by_search() {
        let http = crate::http::plain_builder().no_proxy().build().unwrap();
        for wait in ["60", "Thu, 29 Oct 2099 12:00:00 GMT"] {
            let response = format!(
                "HTTP/1.1 503 Service Unavailable\r\nRetry-After: {wait}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            );
            let (api, server) = lrclib(vec![response]).await;
            let result =
                tokio::time::timeout(Duration::from_secs(1), lookup(&http, &api, &outage_query()))
                    .await
                    .unwrap();
            assert!(result.unwrap_err().to_string().contains("503"));
            assert_eq!(server.await.unwrap(), ["/get"]);
        }
    }

    #[tokio::test]
    async fn a_busy_lrclib_is_asked_again_when_it_says() {
        let found = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n[]";
        let (api, server) = lrclib(vec![LIMITED, LIMITED, found]).await;
        let http = crate::http::plain_builder().no_proxy().build().unwrap();
        let answer = get_json::<Vec<Record>>(&http, "LRCLIB", &api, "/search", &[], &[]).await;
        assert!(matches!(answer, Ok(Some(records)) if records.is_empty()));
        server.await.unwrap();
    }

    #[tokio::test]
    async fn a_lrclib_that_stays_busy_is_an_error() {
        let answers = vec![LIMITED; RATE_LIMIT_RETRIES as usize + 1];
        let (api, server) = lrclib(answers).await;
        let http = crate::http::plain_builder().no_proxy().build().unwrap();
        let answer = get_json::<Vec<Record>>(&http, "LRCLIB", &api, "/search", &[], &[]).await;
        let error = answer.expect_err("still limited");
        assert!(error.to_string().contains("429"), "{error}");
        server.await.unwrap();
    }

    #[test]
    fn a_featuring_is_cut_where_it_starts_whatever_the_case_costs() {
        // The cut is found in a lower-cased copy and applied to the original,
        // and lower casing is not always the same number of bytes. Turkish
        // 'İ' grows by one byte, so every offset past it points one byte too
        // far into the title, and the letters between are kept.
        assert_eq!(
            clean_title("\u{130}\u{130} feat. Someone"),
            "\u{130}\u{130}"
        );
        assert_eq!(clean_artist("\u{130}zel feat. Someone"), "\u{130}zel");

        // Capital sharp s shrinks by one, so the offset points one byte SHORT
        // -- and one byte short of the end of a character is a panic.
        assert_eq!(
            clean_title("\u{1e9e} caf\u{e9} feat. Someone"),
            "\u{1e9e} caf\u{e9}"
        );

        // The ASCII case, which already worked, still does.
        assert_eq!(clean_title("Song feat. Someone"), "Song");
        assert_eq!(clean_title("Song ft. Someone"), "Song");
        assert_eq!(clean_artist("Artist featuring Other"), "Artist");
    }

    #[test]
    fn titles_lose_what_a_database_leaves_out() {
        assert_eq!(clean_title("Song (Remastered 2011)"), "Song");
        assert_eq!(clean_title("Song - Live at Wembley"), "Song");
        assert_eq!(clean_title("Song - 2009 Remaster"), "Song");
        assert_eq!(clean_title("Song (feat. Someone)"), "Song");
        assert_eq!(clean_title("Song feat. Someone"), "Song");
        assert_eq!(clean_title("Song ft. Someone"), "Song");
        assert_eq!(clean_title("Song (Part One)"), "Song (Part One)");
        assert_eq!(clean_title("Hyphen - Ated"), "Hyphen - Ated");
        assert_eq!(clean_title("(Remastered)"), "(Remastered)", "never empty");
        assert_eq!(clean_title("Feat\u{200b}ure"), "Feature");
    }

    #[test]
    fn artists_keep_their_first_name() {
        assert_eq!(clean_artist("TOOL;Tool"), "TOOL");
        assert_eq!(clean_artist("Artist feat. Guest"), "Artist");
        assert_eq!(clean_artist("Artist (feat. Guest)"), "Artist");
        assert_eq!(clean_artist("Beyoncé"), "Beyoncé");
    }

    #[test]
    fn matching_is_loose_about_case_accents_and_punctuation() {
        assert!(loose_match("Beyoncé", "beyonce"));
        assert!(loose_match("Rock & Roll", "rock and roll"));
        assert!(loose_match("Don't Stop", "dont stop"));
        assert!(loose_match("Song (Live)", "Song"));
        assert!(!loose_match("Something", "Else"));
        assert!(!loose_match("", "Else"));
    }

    fn record(track: &str, artist: &str, duration: f64, synced: bool) -> Record {
        Record {
            track_name: track.into(),
            artist_name: artist.into(),
            duration: Some(duration),
            instrumental: false,
            synced_lyrics: synced.then(|| "[00:01.00] a".to_string()),
            plain_lyrics: Some("a".to_string()),
        }
    }

    #[test]
    fn the_closest_length_wins_and_synced_breaks_ties() {
        let query = Query {
            artist: "Artist".into(),
            title: "Song".into(),
            album: String::new(),
            duration_ms: 200_000,
        };
        let picked = pick(
            vec![
                record("Song", "Artist", 260.0, true),
                record("Song", "Artist", 201.0, false),
                record("Song", "Artist", 202.0, true),
                record("Other", "Artist", 200.0, true),
            ],
            &query,
        )
        .unwrap();
        assert_eq!(picked.duration, Some(202.0));
        assert!(pick(vec![record("Song", "Artist", 400.0, true)], &query).is_none());
    }

    #[test]
    fn lrc_lines_parse_and_sort() {
        let lines = parse_lrc(
            "[ar:Someone]\n[00:12.50]First\n[00:05]Early\n[01:00.1][02:00.123]Twice\n\nNo stamp\n",
        );
        let times: Vec<u32> = lines.iter().filter_map(|line| line.at_ms).collect();
        assert_eq!(times, vec![5_000, 12_500, 60_100, 120_123]);
        assert_eq!(lines[0].text, "Early");
        assert_eq!(lines[2].text, "Twice");
        assert_eq!(lines[3].text, "Twice");
    }

    #[test]
    fn the_active_line_is_the_last_one_started() {
        let lyrics = Lyrics {
            lines: parse_lrc("[00:05]a\n[00:10]b\n[00:15]c"),
            synced: true,
            instrumental: false,
        };
        assert_eq!(lyrics.active_line(0), None);
        assert_eq!(lyrics.active_line(5_000), Some(0));
        assert_eq!(lyrics.active_line(12_000), Some(1));
        assert_eq!(lyrics.active_line(99_000), Some(2));
        let plain = Lyrics {
            lines: vec![Line::default()],
            synced: false,
            instrumental: false,
        };
        assert_eq!(plain.active_line(5_000), None);
    }

    #[test]
    fn records_turn_into_lyrics() {
        let mut instrumental = record("Song", "Artist", 100.0, false);
        instrumental.instrumental = true;
        assert!(instrumental.lyrics().unwrap().instrumental);
        let synced = record("Song", "Artist", 100.0, true).lyrics().unwrap();
        assert!(synced.synced);
        let plain = record("Song", "Artist", 100.0, false).lyrics().unwrap();
        assert!(!plain.synced);
        assert_eq!(plain.lines.len(), 1);
        let nothing = Record::default();
        assert!(nothing.lyrics().is_none());
    }

    fn netease_song(name: &str, artist: &str, album: &str, duration_ms: u64) -> NeteaseSong {
        NeteaseSong {
            id: duration_ms,
            name: name.into(),
            duration: duration_ms,
            album: NeteaseAlbum { name: album.into() },
            artists: vec![NeteaseArtist {
                name: artist.into(),
            }],
        }
    }

    #[test]
    fn netease_picks_by_artist_album_and_closest_length() {
        let query = Query {
            artist: "Artist".into(),
            title: "Song".into(),
            album: "Album".into(),
            duration_ms: 200_000,
        };
        let picked = pick_netease(
            vec![
                netease_song("Song", "Artist", "Album", 260_000),
                netease_song("Song", "Other", "Album", 200_000),
                netease_song("Song", "Artist", "Other Album", 201_000),
                netease_song("Other", "Artist", "Album", 200_000),
            ],
            &query,
        )
        .unwrap();
        assert_eq!(picked.duration, 201_000);
        assert!(
            pick_netease(
                vec![netease_song("Song", "Artist", "Album", 400_000)],
                &query
            )
            .is_none()
        );
    }

    #[test]
    fn netease_lyrics_drop_credits_and_know_instrumental() {
        let lyrics = netease_lyrics(
            "[00:00.000] 作词 : Someone\n[00:01.500] First line\n[00:03.000]Second line\n",
        )
        .unwrap();
        assert!(lyrics.synced);
        let texts: Vec<&str> = lyrics.lines.iter().map(|line| line.text.as_str()).collect();
        assert_eq!(texts, ["First line", "Second line"]);
        let times: Vec<u32> = lyrics.lines.iter().filter_map(|line| line.at_ms).collect();
        assert_eq!(times, [1_500, 3_000]);

        let instrumental = netease_lyrics("[00:00.000] 纯音乐, 请欣赏\n").unwrap();
        assert!(instrumental.instrumental);
        assert!(netease_lyrics("").is_none());
    }

    #[test]
    fn lyricsfile_parses_lines_words_and_plain() {
        let yaml = r#"version: '1.0'

metadata:
  title: "Song"
  artist: "Artist"
  duration_ms: 200000

lines:
  - text: "Second \"quoted\" line"
    start_ms: 5000
    end_ms: 7000
    words:
      - text: "Second "
        start_ms: 5000
        end_ms: 5600
  - text: "First line"
    start_ms: 1000

plain: |
  Second "quoted" line
  First line
"#;
        let lyrics = parse_lyricsfile(yaml).unwrap();
        assert!(lyrics.synced);
        assert_eq!(lyrics.lines.len(), 2);
        assert_eq!(lyrics.lines[0].text, "First line");
        assert_eq!(lyrics.lines[0].at_ms, Some(1_000));
        assert_eq!(lyrics.lines[1].text, "Second \"quoted\" line");
        assert_eq!(lyrics.lines[1].at_ms, Some(5_000));

        let plain = parse_lyricsfile(
            "version: '1.0'\nmetadata:\n  title: \"Song\"\n  artist: \"Artist\"\nplain: |\n  Only line\n  Next line\n",
        )
        .unwrap();
        assert!(!plain.synced);
        let texts: Vec<&str> = plain.lines.iter().map(|line| line.text.as_str()).collect();
        assert_eq!(texts, ["Only line", "Next line"]);

        let instrumental = parse_lyricsfile(
            "version: '1.0'\nmetadata:\n  title: \"Song\"\n  artist: \"Artist\"\n  instrumental: true\n",
        )
        .unwrap();
        assert!(instrumental.instrumental);
        assert!(parse_lyricsfile("version: '2.0'\nplain: |\n  Nope\n").is_none());
    }

    #[test]
    fn lrcred_picks_by_title_artist_and_length() {
        let query = Query {
            artist: "Artist".into(),
            title: "Song".into(),
            album: "Album".into(),
            duration_ms: 120_000,
        };
        let hit = |isrc: &str, title: &str, artist: &str, duration: f64| LrcredHit {
            isrc: isrc.into(),
            title: title.into(),
            artist: artist.into(),
            album: "Album".into(),
            duration: Some(duration),
        };
        let picked = pick_lrcred(
            vec![
                hit("FAR", "Song", "Artist", 400.0),
                hit("WRONG", "Other", "Artist", 120.0),
                hit("BEST", "Song", "Artist", 120.5),
            ],
            &query,
        )
        .unwrap();
        assert_eq!(picked.isrc, "BEST");
    }

    #[tokio::test]
    async fn synced_lookup_falls_from_netease_to_lrcred() {
        let yaml = "version: '1.0'\nmetadata:\n  title: \"Song\"\n  artist: \"Artist\"\nlines:\n  - text: \"A test line\"\n    start_ms: 1000\n";
        let (api, server) = lrclib(vec![
            answer(r#"{"result":{"songs":[]}}"#),
            answer(
                r#"{"hits":[{"isrc":"XX1","title":"Song","artist":"Artist","album":"Album","duration":120.0}]}"#,
            ),
            answer(yaml),
        ])
        .await;
        let http = crate::http::plain_builder().no_proxy().build().unwrap();
        let lyrics = lookup_synced(&http, &api, &api, &outage_query())
            .await
            .unwrap()
            .unwrap();
        assert!(lyrics.synced);
        assert_eq!(lyrics.lines[0].text, "A test line");
        assert_eq!(
            server.await.unwrap(),
            ["/search/get", "/search.json", "/s/XX1.lyricsfile.yaml"]
        );
    }

    #[tokio::test]
    async fn synced_fetch_caches_the_answer() {
        let search = r#"{"result":{"songs":[{"id":42,"name":"Song","duration":120000,"album":{"name":"Album"},"artists":[{"name":"Artist"}]}]}}"#;
        let lyric = r#"{"lrc":{"lyric":"[00:01.00] A test line"}}"#;
        let (api, server) = lrclib(vec![answer(search), answer(lyric)]).await;
        let root =
            std::env::temp_dir().join(format!("spotifast-lyrics-synced-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let http = crate::http::plain_builder().no_proxy().build().unwrap();
        for _ in 0..2 {
            let lyrics = fetch_synced_from(&http, &api, &api, &root, &outage_query())
                .await
                .unwrap()
                .unwrap();
            assert!(lyrics.synced);
            assert_eq!(lyrics.lines[0].text, "A test line");
        }
        assert_eq!(server.await.unwrap(), ["/search/get", "/song/lyric"]);
        std::fs::remove_dir_all(root).unwrap();
    }
}
