// Copyright 2026 spule-dev
// SPDX-License-Identifier: Apache-2.0

use std::ffi::{c_char, c_void, CStr, CString};
use std::fmt;
use std::ptr::{self, NonNull};
use std::sync::atomic::AtomicU8;
use std::sync::{Arc, Mutex};

pub const SPULE_API_VERSION_MAJOR: u32 = 0;
pub const SPULE_API_VERSION_MINOR: u32 = 6;
pub const SPULE_API_VERSION_PATCH: u32 = 0;
pub const SPULE_API_VERSION: u32 =
    (SPULE_API_VERSION_MAJOR << 16) | (SPULE_API_VERSION_MINOR << 8) | SPULE_API_VERSION_PATCH;

pub const SPULE_HIP_SELFTEST_MAGIC: u32 = 0x5350_554C;

/// `SpuleSamplingParams::flags`: seed the session's random state from `seed` (if non-zero) at
/// the start of this decode step, even if the session sampled before (also in a fork).
pub const SPULE_SAMPLING_FLAG_RESEED: u32 = 0x1;

/// Capacity of `SpuleSamplingParams::stop_tokens`.
pub const SPULE_MAX_STOP_TOKENS: usize = 6;

/// Length of a session snapshot key.
pub const SPULE_SNAPSHOT_KEY_BYTES: usize = 32;

/// A session snapshot key (the caller's hash of the history).
pub type SnapshotKey = [u8; SPULE_SNAPSHOT_KEY_BYTES];

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Ok = 0,
    InvalidArg = -1,
    Io = -2,
    UnsupportedModel = -3,
    OutOfMemory = -4,
    Hip = -5,
    Rdma = -6,
    Cancelled = -7,
    ContextFull = -8,
    NotImplemented = -9,
    Internal = -10,
    NotFound = -11,
}

impl Status {
    pub fn from_raw(code: i32) -> Self {
        match code {
            0 => Status::Ok,
            -1 => Status::InvalidArg,
            -2 => Status::Io,
            -3 => Status::UnsupportedModel,
            -4 => Status::OutOfMemory,
            -5 => Status::Hip,
            -6 => Status::Rdma,
            -7 => Status::Cancelled,
            -8 => Status::ContextFull,
            -9 => Status::NotImplemented,
            -10 => Status::Internal,
            -11 => Status::NotFound,
            _ => Status::Internal,
        }
    }

    pub fn as_str(self) -> &'static str {
        unsafe {
            let ptr = spule_status_str(self as i32);
            if ptr.is_null() {
                "unknown status"
            } else {
                CStr::from_ptr(ptr).to_str().unwrap_or("unknown status")
            }
        }
    }

    pub fn into_result(self) -> Result<(), Status> {
        if self == Status::Ok {
            Ok(())
        } else {
            Err(self)
        }
    }
}

impl fmt::Display for Status {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::error::Error for Status {}

#[repr(C)]
pub struct SpuleEngine {
    _private: [u8; 0],
}

#[repr(C)]
pub struct SpuleSession {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SpuleDeviceInfo {
    pub device_count: u32,
    pub active_device: i32,
    pub device_name: [c_char; 128],
    pub gcn_arch_name: [c_char; 64],
    pub total_memory_bytes: u64,
    pub free_memory_bytes: u64,
    pub compute_units: u32,
    pub warp_size: u32,
    pub has_hip: u8,
    pub has_rdma: u8,
    pub reserved: [u8; 6],
}

impl Default for SpuleDeviceInfo {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SpuleEngineConfig {
    pub struct_size: u32,
    pub api_version: u32,
    pub model_path: *const c_char,
    pub max_context: u32,
    pub rank: u32,
    pub world_size: u32,
    pub rdma_peer: *const c_char,
    pub rdma_rails: u32,
    pub kv_fp8: u8,
    pub enable_mtp: u8,
    pub enable_vision: u8,
    pub reserved_flags: u8,
    pub mtp_drafts: u32,
    pub disk_cache_dir: *const c_char,
    pub reserved: [u32; 4],
}

impl Default for SpuleEngineConfig {
    fn default() -> Self {
        let mut cfg = unsafe { std::mem::zeroed::<Self>() };
        unsafe { spule_engine_config_init(&mut cfg) };
        cfg
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SpuleEngineInfo {
    pub struct_size: u32,
    pub api_version: u32,
    pub model_name: [c_char; 128],
    pub model_type: [c_char; 64],
    pub vocab_size: u32,
    pub max_context: u32,
    pub rank: u32,
    pub world_size: u32,
    pub weight_bytes: u64,
    pub pool_bytes: u64,
    pub has_mtp: u8,
    pub has_vision: u8,
    pub kv_fp8: u8,
    pub has_rdma: u8,
    pub reserved: [u32; 4],
}

impl Default for SpuleEngineInfo {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SpuleSamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: u32,
    pub seed: u64,
    /// `SPULE_SAMPLING_FLAG_*`.
    pub flags: u32,
    /// Entries used in `stop_tokens`.
    pub n_stop_tokens: u32,
    /// Tokens that end a generation: a decode step returns nothing after one and leaves it
    /// pending, so a saved state ends exactly at the stop token.
    pub stop_tokens: [u32; SPULE_MAX_STOP_TOKENS],
}

impl Default for SpuleSamplingParams {
    fn default() -> Self {
        let mut params = unsafe { std::mem::zeroed::<Self>() };
        unsafe { spule_sampling_params_init(&mut params) };
        params
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SpuleDecodeStats {
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub cached_tokens: u32,
    pub mtp_drafts_proposed: u32,
    pub mtp_drafts_accepted: u32,
    pub reserved: [u32; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SpuleImageInput {
    pub rgb_bytes: *const u8,
    pub width: u32,
    pub height: u32,
    pub token_offset: u32,
}

extern "C" {
    pub fn spule_api_version() -> u32;
    pub fn spule_status_str(status: i32) -> *const c_char;
    pub fn spule_probe_device(out: *mut SpuleDeviceInfo) -> i32;
    pub fn spule_hip_selftest(out_magic: *mut u32) -> i32;

    pub fn spule_engine_config_init(cfg: *mut SpuleEngineConfig);
    pub fn spule_sampling_params_init(params: *mut SpuleSamplingParams);

    pub fn spule_open(cfg: *const SpuleEngineConfig, out: *mut *mut SpuleEngine) -> i32;
    pub fn spule_info(engine: *const SpuleEngine, out: *mut SpuleEngineInfo) -> i32;
    pub fn spule_close(engine: *mut SpuleEngine);
    pub fn spule_run_worker(cfg: *const SpuleEngineConfig) -> i32;

    pub fn spule_session_create(
        engine: *mut SpuleEngine,
        out: *mut *mut SpuleSession,
    ) -> i32;
    pub fn spule_session_fork(
        engine: *mut SpuleEngine,
        src: *const SpuleSession,
        out: *mut *mut SpuleSession,
    ) -> i32;
    pub fn spule_session_reset(session: *mut SpuleSession) -> i32;
    pub fn spule_session_reserve(session: *mut SpuleSession, n_tokens: usize) -> i32;
    pub fn spule_session_destroy(session: *mut SpuleSession);
    pub fn spule_session_arm_prefix_forks(
        engine: *mut SpuleEngine,
        session: *mut SpuleSession,
        at: *const u32,
        n_at: usize,
        out: *mut *mut SpuleSession,
    ) -> i32;
    pub fn spule_session_ready(session: *const SpuleSession) -> i32;
    pub fn spule_session_bytes(session: *const SpuleSession) -> u64;
    pub fn spule_state_bytes(engine: *const SpuleEngine, n_tokens: usize) -> u64;
    pub fn spule_release_unused(engine: *mut SpuleEngine);
    pub fn spule_snapshot_pending_bytes(engine: *const SpuleEngine) -> u64;
    pub fn spule_snapshot_room_bytes(engine: *const SpuleEngine) -> u64;

    pub fn spule_session_save(
        session: *const SpuleSession,
        key: *const u8,
        meta: *const c_void,
        meta_len: usize,
        file_bytes: *mut u64,
    ) -> i32;
    pub fn spule_session_load_into(
        session: *mut SpuleSession,
        key: *const u8,
        meta: *const c_void,
        meta_len: usize,
    ) -> i32;
    pub fn spule_snapshot_meta(
        engine: *mut SpuleEngine,
        key: *const u8,
        meta: *mut c_void,
        meta_cap: usize,
        meta_len: *mut usize,
        file_bytes: *mut u64,
    ) -> i32;
    pub fn spule_snapshot_prune(engine: *mut SpuleEngine, keep_keys: *const u8, n_keep: usize) -> i32;

    pub fn spule_prefill(
        session: *mut SpuleSession,
        tokens: *const u32,
        n_tokens: usize,
        cancel: *mut u8,
        stats: *mut SpuleDecodeStats,
    ) -> i32;
    pub fn spule_prefill_multimodal(
        session: *mut SpuleSession,
        tokens: *const u32,
        n_tokens: usize,
        images: *const SpuleImageInput,
        n_images: usize,
        cancel: *mut u8,
        stats: *mut SpuleDecodeStats,
    ) -> i32;
    pub fn spule_decode_step(
        session: *mut SpuleSession,
        params: *const SpuleSamplingParams,
        out_tokens: *mut u32,
        max_out: u32,
        n_out: *mut u32,
        cancel: *mut u8,
        stats: *mut SpuleDecodeStats,
    ) -> i32;
}

fn c_buf_to_string(buf: &[c_char]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub device_count: u32,
    pub active_device: i32,
    pub device_name: String,
    pub gcn_arch_name: String,
    pub total_memory_bytes: u64,
    pub free_memory_bytes: u64,
    pub compute_units: u32,
    pub warp_size: u32,
    pub has_hip: bool,
    pub has_rdma: bool,
}

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub model_path: String,
    pub max_context: u32,
    pub rank: u32,
    pub world_size: u32,
    pub rdma_peer: Option<String>,
    pub rdma_rails: u32,
    pub kv_fp8: bool,
    pub enable_mtp: bool,
    pub enable_vision: bool,
    pub mtp_drafts: u32,
    /// Directory for session snapshots on this rank; None turns them off.
    pub disk_cache_dir: Option<String>,
}

impl EngineConfig {
    pub fn new(model_path: impl Into<String>) -> Self {
        Self {
            model_path: model_path.into(),
            max_context: 4096,
            rank: 0,
            world_size: 1,
            rdma_peer: None,
            rdma_rails: 0,
            kv_fp8: true,
            enable_mtp: false,
            enable_vision: false,
            mtp_drafts: 0,
            disk_cache_dir: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct EngineInfo {
    pub model_name: String,
    pub model_type: String,
    pub vocab_size: u32,
    pub max_context: u32,
    pub rank: u32,
    pub world_size: u32,
    pub weight_bytes: u64,
    pub pool_bytes: u64,
    pub has_mtp: bool,
    pub has_vision: bool,
    pub kv_fp8: bool,
    pub has_rdma: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct ImageInput<'a> {
    pub rgb_bytes: &'a [u8],
    pub width: u32,
    pub height: u32,
    pub token_offset: u32,
}

pub fn api_version() -> u32 {
    unsafe { spule_api_version() }
}

fn version_string(v: u32) -> String {
    format!("{}.{}.{}", (v >> 16) & 0xFFFF, (v >> 8) & 0xFF, v & 0xFF)
}

/// Whether a core library of ABI version `core` serves these bindings: in 0.x the versions
/// must be equal (as `spule_open` demands), from 1.0 on the major must match and the core's
/// minor may not be older. The error names both versions.
pub fn check_abi_version(core: u32) -> Result<(), String> {
    let compatible = if SPULE_API_VERSION_MAJOR == 0 {
        core == SPULE_API_VERSION
    } else {
        (core >> 16) == SPULE_API_VERSION_MAJOR && ((core >> 8) & 0xFF) >= SPULE_API_VERSION_MINOR
    };
    if compatible {
        Ok(())
    } else {
        Err(format!(
            "the linked spule core library has ABI version {}, but this build needs {}: rebuild the core and relink",
            version_string(core),
            version_string(SPULE_API_VERSION)
        ))
    }
}

/// `check_abi_version` for the core library this binary is linked against. The core cannot
/// catch every mismatch itself: a struct that grew is still read with its old size.
pub fn check_core_abi() -> Result<(), String> {
    check_abi_version(api_version())
}

pub fn probe_device() -> Result<DeviceInfo, Status> {
    let mut raw = SpuleDeviceInfo::default();
    Status::from_raw(unsafe { spule_probe_device(&mut raw) }).into_result()?;
    Ok(DeviceInfo {
        device_count: raw.device_count,
        active_device: raw.active_device,
        device_name: c_buf_to_string(&raw.device_name),
        gcn_arch_name: c_buf_to_string(&raw.gcn_arch_name),
        total_memory_bytes: raw.total_memory_bytes,
        free_memory_bytes: raw.free_memory_bytes,
        compute_units: raw.compute_units,
        warp_size: raw.warp_size,
        has_hip: raw.has_hip != 0,
        has_rdma: raw.has_rdma != 0,
    })
}

pub fn hip_selftest() -> Result<u32, Status> {
    let mut magic = 0u32;
    Status::from_raw(unsafe { spule_hip_selftest(&mut magic) }).into_result()?;
    Ok(magic)
}

struct EngineInner {
    ptr: NonNull<SpuleEngine>,
}

unsafe impl Send for EngineInner {}

impl Drop for EngineInner {
    fn drop(&mut self) {
        unsafe { spule_close(self.ptr.as_ptr()) };
    }
}

pub struct Engine {
    inner: Arc<Mutex<EngineInner>>,
}

impl Engine {
    fn build_raw_config(
        cfg: &EngineConfig,
        model_c: &CString,
        peer_c: Option<&CString>,
        cache_c: Option<&CString>,
    ) -> SpuleEngineConfig {
        // Size and version come from these bindings, not from the library's own initializer,
        // so that spule_open can tell when the two do not match.
        SpuleEngineConfig {
            struct_size: std::mem::size_of::<SpuleEngineConfig>() as u32,
            api_version: SPULE_API_VERSION,
            model_path: model_c.as_ptr(),
            max_context: cfg.max_context,
            rank: cfg.rank,
            world_size: cfg.world_size,
            rdma_peer: peer_c.map_or(ptr::null(), |s| s.as_ptr()),
            rdma_rails: cfg.rdma_rails,
            kv_fp8: u8::from(cfg.kv_fp8),
            enable_mtp: u8::from(cfg.enable_mtp),
            enable_vision: u8::from(cfg.enable_vision),
            reserved_flags: 0,
            mtp_drafts: cfg.mtp_drafts,
            disk_cache_dir: cache_c.map_or(ptr::null(), |s| s.as_ptr()),
            reserved: [0; 4],
        }
    }

    fn optional_c_string(value: &Option<String>) -> Result<Option<CString>, Status> {
        match value {
            Some(v) => Ok(Some(CString::new(v.as_str()).map_err(|_| Status::InvalidArg)?)),
            None => Ok(None),
        }
    }

    pub fn open(cfg: &EngineConfig) -> Result<Self, Status> {
        let model_c = CString::new(cfg.model_path.as_str()).map_err(|_| Status::InvalidArg)?;
        let peer_c = Self::optional_c_string(&cfg.rdma_peer)?;
        let cache_c = Self::optional_c_string(&cfg.disk_cache_dir)?;

        let raw = Self::build_raw_config(cfg, &model_c, peer_c.as_ref(), cache_c.as_ref());

        let mut out: *mut SpuleEngine = ptr::null_mut();
        Status::from_raw(unsafe { spule_open(&raw, &mut out) }).into_result()?;
        let ptr = NonNull::new(out).ok_or(Status::Internal)?;
        Ok(Self {
            inner: Arc::new(Mutex::new(EngineInner { ptr })),
        })
    }

    pub fn run_worker(cfg: &EngineConfig) -> Result<(), Status> {
        let model_c = CString::new(cfg.model_path.as_str()).map_err(|_| Status::InvalidArg)?;
        let peer_c = Self::optional_c_string(&cfg.rdma_peer)?;
        let cache_c = Self::optional_c_string(&cfg.disk_cache_dir)?;

        let raw = Self::build_raw_config(cfg, &model_c, peer_c.as_ref(), cache_c.as_ref());

        Status::from_raw(unsafe { spule_run_worker(&raw) }).into_result()
    }

    pub fn info(&self) -> Result<EngineInfo, Status> {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut raw = SpuleEngineInfo::default();
        Status::from_raw(unsafe { spule_info(guard.ptr.as_ptr(), &mut raw) }).into_result()?;
        Ok(EngineInfo {
            model_name: c_buf_to_string(&raw.model_name),
            model_type: c_buf_to_string(&raw.model_type),
            vocab_size: raw.vocab_size,
            max_context: raw.max_context,
            rank: raw.rank,
            world_size: raw.world_size,
            weight_bytes: raw.weight_bytes,
            pool_bytes: raw.pool_bytes,
            has_mtp: raw.has_mtp != 0,
            has_vision: raw.has_vision != 0,
            kv_fp8: raw.kv_fp8 != 0,
            has_rdma: raw.has_rdma != 0,
        })
    }

    /// Device memory a session at `n_tokens` tokens occupies on this rank.
    pub fn state_bytes(&self, n_tokens: usize) -> u64 {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        unsafe { spule_state_bytes(guard.ptr.as_ptr(), n_tokens) }
    }

    /// Frees buffers parked for the next session (see `spule_release_unused`).
    pub fn release_unused(&self) {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        unsafe { spule_release_unused(guard.ptr.as_ptr()) }
    }

    /// Host memory held by snapshots still being written on this rank.
    pub fn snapshot_pending_bytes(&self) -> u64 {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        unsafe { spule_snapshot_pending_bytes(guard.ptr.as_ptr()) }
    }

    /// How many more bytes of snapshots may wait to be written on this rank now.
    pub fn snapshot_room_bytes(&self) -> u64 {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        unsafe { spule_snapshot_room_bytes(guard.ptr.as_ptr()) }
    }

    pub fn create_session(&self) -> Result<Session, Status> {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut out: *mut SpuleSession = ptr::null_mut();
        Status::from_raw(unsafe { spule_session_create(guard.ptr.as_ptr(), &mut out) })
            .into_result()?;
        let ptr = NonNull::new(out).ok_or(Status::Internal)?;
        Ok(Session {
            engine: Arc::clone(&self.inner),
            ptr,
        })
    }

    /// Meta bytes and file size of the snapshot `key` in rank 0's directory.
    pub fn snapshot_meta(&self, key: &SnapshotKey) -> Result<(Vec<u8>, u64), Status> {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut meta = vec![0u8; 4096];
        loop {
            let mut len = 0usize;
            let mut file_bytes = 0u64;
            let st = Status::from_raw(unsafe {
                spule_snapshot_meta(
                    guard.ptr.as_ptr(),
                    key.as_ptr(),
                    meta.as_mut_ptr().cast(),
                    meta.len(),
                    &mut len,
                    &mut file_bytes,
                )
            });
            if st == Status::InvalidArg && len > meta.len() {
                meta.resize(len, 0);
                continue;
            }
            st.into_result()?;
            meta.truncate(len);
            return Ok((meta, file_bytes));
        }
    }

    /// Deletes on every rank the snapshot files whose key is not in `keep`.
    pub fn prune_snapshots(&self, keep: &[SnapshotKey]) -> Result<(), Status> {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<u8> = keep.iter().flatten().copied().collect();
        let keys_ptr = if keys.is_empty() { ptr::null() } else { keys.as_ptr() };
        Status::from_raw(unsafe { spule_snapshot_prune(guard.ptr.as_ptr(), keys_ptr, keep.len()) })
            .into_result()
    }

    pub fn fork_session(&self, src: &Session) -> Result<Session, Status> {
        if !Arc::ptr_eq(&self.inner, &src.engine) {
            return Err(Status::InvalidArg);
        }
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut out: *mut SpuleSession = ptr::null_mut();
        Status::from_raw(unsafe {
            spule_session_fork(guard.ptr.as_ptr(), src.ptr.as_ptr(), &mut out)
        })
        .into_result()?;
        let ptr = NonNull::new(out).ok_or(Status::Internal)?;
        Ok(Session {
            engine: Arc::clone(&self.inner),
            ptr,
        })
    }

    /// Most prefix forks one call arms.
    pub const MAX_PREFIX_FORKS: usize = 4;

    /// New sessions that the next prefill of `src` fills with its state after `at[i]` of that
    /// call's tokens (ascending, each below its token count); see
    /// `spule_session_arm_prefix_forks`. Check [`Session::ready`] after that prefill.
    pub fn arm_prefix_forks(&self, src: &mut Session, at: &[u32]) -> Result<Vec<Session>, Status> {
        if !Arc::ptr_eq(&self.inner, &src.engine) || at.is_empty() || at.len() > Self::MAX_PREFIX_FORKS {
            return Err(Status::InvalidArg);
        }
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = [ptr::null_mut::<SpuleSession>(); Self::MAX_PREFIX_FORKS];
        Status::from_raw(unsafe {
            spule_session_arm_prefix_forks(
                guard.ptr.as_ptr(),
                src.ptr.as_ptr(),
                at.as_ptr(),
                at.len(),
                out.as_mut_ptr(),
            )
        })
        .into_result()?;
        let mut sessions = Vec::with_capacity(at.len());
        for p in out.iter().take(at.len()) {
            let ptr = NonNull::new(*p).ok_or(Status::Internal)?;
            sessions.push(Session {
                engine: Arc::clone(&self.inner),
                ptr,
            });
        }
        Ok(sessions)
    }
}

pub struct Session {
    engine: Arc<Mutex<EngineInner>>,
    ptr: NonNull<SpuleSession>,
}

unsafe impl Send for Session {}

impl Session {
    /// False for an armed prefix fork whose prefill has not completed (or failed).
    pub fn ready(&self) -> bool {
        let _guard = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        unsafe { spule_session_ready(self.ptr.as_ptr()) != 0 }
    }

    /// Device memory this session's buffers occupy on this rank.
    pub fn bytes(&self) -> u64 {
        let _guard = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        unsafe { spule_session_bytes(self.ptr.as_ptr()) }
    }

    /// Writes this session's state as snapshot `key` (in the background); returns the size of
    /// rank 0's file.
    pub fn save(&self, key: &SnapshotKey, meta: &[u8]) -> Result<u64, Status> {
        let _guard = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        let mut file_bytes = 0u64;
        let meta_ptr = if meta.is_empty() { ptr::null() } else { meta.as_ptr().cast() };
        Status::from_raw(unsafe {
            spule_session_save(self.ptr.as_ptr(), key.as_ptr(), meta_ptr, meta.len(), &mut file_bytes)
        })
        .into_result()?;
        Ok(file_bytes)
    }

    /// Replaces this session's state with snapshot `key`, whose stored meta must equal `meta`.
    /// On a failure other than Hip, Rdma or Internal the session is empty afterwards.
    pub fn load_into(&mut self, key: &SnapshotKey, meta: &[u8]) -> Result<(), Status> {
        let _guard = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        let meta_ptr = if meta.is_empty() { ptr::null() } else { meta.as_ptr().cast() };
        Status::from_raw(unsafe {
            spule_session_load_into(self.ptr.as_ptr(), key.as_ptr(), meta_ptr, meta.len())
        })
        .into_result()
    }

    /// Makes room for `n_tokens` more prompt tokens in one step (see
    /// `spule_session_reserve`).
    pub fn reserve(&mut self, n_tokens: usize) -> Result<(), Status> {
        let _guard = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        Status::from_raw(unsafe { spule_session_reserve(self.ptr.as_ptr(), n_tokens) }).into_result()
    }

    pub fn reset(&mut self) -> Result<(), Status> {
        let _guard = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        Status::from_raw(unsafe { spule_session_reset(self.ptr.as_ptr()) }).into_result()
    }

    pub fn prefill(
        &mut self,
        tokens: &[u32],
        cancel: Option<&AtomicU8>,
    ) -> Result<SpuleDecodeStats, Status> {
        let _guard = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        let mut stats = SpuleDecodeStats::default();
        let cancel_ptr = cancel.map_or(ptr::null_mut(), |c| c.as_ptr());
        let tok_ptr = if tokens.is_empty() {
            ptr::null()
        } else {
            tokens.as_ptr()
        };
        let st = Status::from_raw(unsafe {
            spule_prefill(
                self.ptr.as_ptr(),
                tok_ptr,
                tokens.len(),
                cancel_ptr,
                &mut stats,
            )
        });
        st.into_result()?;
        Ok(stats)
    }

    pub fn prefill_multimodal(
        &mut self,
        tokens: &[u32],
        images: &[ImageInput<'_>],
        cancel: Option<&AtomicU8>,
    ) -> Result<SpuleDecodeStats, Status> {
        if images.is_empty() {
            return self.prefill(tokens, cancel);
        }
        if tokens.is_empty() {
            return Err(Status::InvalidArg);
        }
        let mut raw_images = Vec::with_capacity(images.len());
        for img in images {
            if img.width == 0 || img.height == 0 || (img.token_offset as usize) >= tokens.len() {
                return Err(Status::InvalidArg);
            }
            let expected = (img.width as u64)
                .checked_mul(img.height as u64)
                .and_then(|px| px.checked_mul(3))
                .and_then(|b| usize::try_from(b).ok())
                .ok_or(Status::InvalidArg)?;
            if img.rgb_bytes.len() != expected {
                return Err(Status::InvalidArg);
            }
            raw_images.push(SpuleImageInput {
                rgb_bytes: img.rgb_bytes.as_ptr(),
                width: img.width,
                height: img.height,
                token_offset: img.token_offset,
            });
        }
        let _guard = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        let mut stats = SpuleDecodeStats::default();
        let cancel_ptr = cancel.map_or(ptr::null_mut(), |c| c.as_ptr());
        let st = Status::from_raw(unsafe {
            spule_prefill_multimodal(
                self.ptr.as_ptr(),
                tokens.as_ptr(),
                tokens.len(),
                raw_images.as_ptr(),
                raw_images.len(),
                cancel_ptr,
                &mut stats,
            )
        });
        st.into_result()?;
        Ok(stats)
    }

    pub fn decode_step(
        &mut self,
        params: &SpuleSamplingParams,
        out_tokens: &mut [u32],
        cancel: Option<&AtomicU8>,
    ) -> Result<(u32, SpuleDecodeStats), Status> {
        let _guard = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        let mut n_out = 0u32;
        let mut stats = SpuleDecodeStats::default();
        let cancel_ptr = cancel.map_or(ptr::null_mut(), |c| c.as_ptr());
        let max_out = u32::try_from(out_tokens.len()).unwrap_or(u32::MAX);
        let st = Status::from_raw(unsafe {
            spule_decode_step(
                self.ptr.as_ptr(),
                params,
                out_tokens.as_mut_ptr(),
                max_out,
                &mut n_out,
                cancel_ptr,
                &mut stats,
            )
        });
        st.into_result()?;
        Ok((n_out, stats))
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let _guard = self.engine.lock().unwrap_or_else(|e| e.into_inner());
        unsafe { spule_session_destroy(self.ptr.as_ptr()) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering;

    #[test]
    fn abi_version_and_struct_sizes_match() {
        assert_eq!(api_version(), SPULE_API_VERSION);
        let cfg = SpuleEngineConfig::default();
        assert_eq!(cfg.struct_size as usize, std::mem::size_of::<SpuleEngineConfig>());
        assert_eq!(cfg.api_version, SPULE_API_VERSION);
        assert_eq!(std::mem::size_of::<SpuleDeviceInfo>(), 232);
        assert_eq!(std::mem::size_of::<SpuleEngineConfig>(), 80);
        assert_eq!(std::mem::offset_of!(SpuleEngineConfig, disk_cache_dir), 56);
        assert_eq!(std::mem::offset_of!(SpuleEngineConfig, reserved), 64);
        assert_eq!(std::mem::size_of::<SpuleEngineInfo>(), 256);
        assert_eq!(std::mem::size_of::<SpuleSamplingParams>(), 64);
        assert_eq!(std::mem::size_of::<SpuleDecodeStats>(), 40);
        assert_eq!(std::mem::size_of::<SpuleImageInput>(), 24);
    }

    #[test]
    fn abi_check_rejects_a_core_of_another_version() {
        assert_eq!(check_abi_version(SPULE_API_VERSION), Ok(()));
        // 0.x: another patch or minor, older or newer, is another ABI.
        let older = (SPULE_API_VERSION_MAJOR << 16) | ((SPULE_API_VERSION_MINOR - 1) << 8);
        for core in [SPULE_API_VERSION ^ 1, SPULE_API_VERSION + (1 << 8), older, 1 << 16] {
            assert!(check_abi_version(core).is_err(), "{core:#x} was accepted");
        }
        let msg = check_abi_version(older).unwrap_err();
        assert!(msg.contains(&version_string(older)), "{msg}");
        assert!(msg.contains(&version_string(SPULE_API_VERSION)), "{msg}");
        assert_eq!(check_core_abi(), Ok(()));
    }

    #[test]
    fn raw_config_carries_the_bindings_abi() {
        let cfg = EngineConfig::new("/models/nemo");
        let model_c = CString::new(cfg.model_path.as_str()).unwrap();
        let raw = Engine::build_raw_config(&cfg, &model_c, None, None);
        assert_eq!(raw.api_version, SPULE_API_VERSION);
        assert_eq!(raw.struct_size as usize, std::mem::size_of::<SpuleEngineConfig>());
        assert_eq!(raw.reserved_flags, 0);
        assert_eq!(raw.reserved, [0; 4]);
        assert!(raw.rdma_peer.is_null());
        assert!(raw.disk_cache_dir.is_null());
        assert!(SpuleEngineConfig::default().disk_cache_dir.is_null());

        let cache_c = CString::new("/var/cache/spule").unwrap();
        let raw = Engine::build_raw_config(&cfg, &model_c, None, Some(&cache_c));
        assert_eq!(raw.disk_cache_dir, cache_c.as_ptr());
        assert_eq!(Status::from_raw(-11), Status::NotFound);
        assert_eq!(Status::NotFound.as_str(), "not found");
    }

    #[test]
    fn stub_has_no_snapshots() {
        let engine = Engine::open(&EngineConfig::new("stub://m0")).expect("open stub://m0");
        let mut s = engine.create_session().expect("create session");
        let key = [7u8; SPULE_SNAPSHOT_KEY_BYTES];
        assert_eq!(s.save(&key, b"meta"), Err(Status::NotImplemented));
        assert_eq!(s.load_into(&key, b""), Err(Status::NotImplemented));
        assert_eq!(engine.snapshot_meta(&key).err(), Some(Status::NotImplemented));
        assert_eq!(engine.prune_snapshots(&[key]), Err(Status::NotImplemented));
        assert_eq!(engine.prune_snapshots(&[]), Err(Status::NotImplemented));

        let mut cfg = EngineConfig::new("stub://m0");
        cfg.disk_cache_dir = Some("bad\0dir".into());
        assert_eq!(Engine::open(&cfg).err(), Some(Status::InvalidArg));
    }

    #[test]
    fn device_probe_and_stub_lifecycle() {
        let dev = probe_device().expect("spule_probe_device");
        assert!(dev.has_hip);

        let mut cfg = EngineConfig::new("stub://m0");
        cfg.max_context = 8192;
        let engine = Engine::open(&cfg).expect("open stub://m0");
        let info = engine.info().expect("engine info");
        assert_eq!(info.model_name, "spule-m0-stub");
        assert_eq!(info.model_type, "stub");
        assert_eq!(info.vocab_size, 262_144);
        assert_eq!(info.max_context, 8192);
        assert_eq!(info.world_size, 1);

        let mut s1 = engine.create_session().expect("create session");
        let mut s2 = engine.fork_session(&s1).expect("fork session");
        s2.reset().expect("reset session");

        let cancel = AtomicU8::new(1);
        assert_eq!(s1.prefill(&[1, 2], Some(&cancel)), Err(Status::Cancelled));
        cancel.store(0, Ordering::Relaxed);
        assert_eq!(s1.prefill(&[1, 2], Some(&cancel)), Err(Status::NotImplemented));

        let rgb = vec![0u8; 28 * 28 * 3];
        let good_img = ImageInput {
            rgb_bytes: &rgb,
            width: 28,
            height: 28,
            token_offset: 0,
        };
        let bad_img = ImageInput {
            rgb_bytes: &rgb[..10],
            width: 28,
            height: 28,
            token_offset: 0,
        };
        assert_eq!(
            s1.prefill_multimodal(&[1, 2], &[bad_img], None),
            Err(Status::InvalidArg)
        );
        assert_eq!(
            s1.prefill_multimodal(&[], &[good_img], None),
            Err(Status::InvalidArg)
        );
        let oob_img = ImageInput {
            token_offset: 2,
            ..good_img
        };
        assert_eq!(
            s1.prefill_multimodal(&[1, 2], &[oob_img], None),
            Err(Status::InvalidArg)
        );
        cancel.store(1, Ordering::Relaxed);
        assert_eq!(
            s1.prefill_multimodal(&[1, 2], &[good_img], Some(&cancel)),
            Err(Status::Cancelled)
        );
        cancel.store(0, Ordering::Relaxed);
        assert_eq!(
            s1.prefill_multimodal(&[1, 2], &[good_img], Some(&cancel)),
            Err(Status::NotImplemented)
        );
        assert_eq!(
            s1.prefill_multimodal(&[1, 2], &[], None),
            Err(Status::NotImplemented)
        );

        let params = SpuleSamplingParams::default();
        let mut out = [0u32; 4];
        cancel.store(1, Ordering::Relaxed);
        assert_eq!(
            s1.decode_step(&params, &mut out, Some(&cancel)),
            Err(Status::Cancelled)
        );
        cancel.store(0, Ordering::Relaxed);
        assert_eq!(
            s1.decode_step(&params, &mut out, Some(&cancel)),
            Err(Status::NotImplemented)
        );
    }

    #[test]
    fn drop_engine_before_session_is_safe() {
        let cfg = EngineConfig::new("stub://m0");
        let engine = Engine::open(&cfg).expect("open stub://m0");
        let mut session = engine.create_session().expect("create session");
        drop(engine);
        session.reset().expect("reset after engine drop");
        assert_eq!(session.prefill(&[1, 2], None), Err(Status::NotImplemented));
    }

    #[test]
    fn multi_thread_sessions_are_serialized() {
        let cfg = EngineConfig::new("stub://m0");
        let engine = Engine::open(&cfg).expect("open stub://m0");
        let mut s1 = engine.create_session().expect("s1");
        let mut s2 = engine.create_session().expect("s2");
        let h1 = std::thread::spawn(move || {
            for _ in 0..32 {
                s1.reset().expect("s1 reset");
                assert_eq!(s1.prefill(&[1], None), Err(Status::NotImplemented));
            }
        });
        let h2 = std::thread::spawn(move || {
            for _ in 0..32 {
                s2.reset().expect("s2 reset");
                assert_eq!(s2.prefill(&[2], None), Err(Status::NotImplemented));
            }
        });
        h1.join().expect("h1");
        h2.join().expect("h2");
    }

    #[test]
    fn invalid_sampling_params_rejected() {
        let cfg = EngineConfig::new("stub://m0");
        let engine = Engine::open(&cfg).expect("open stub://m0");
        let mut s = engine.create_session().expect("session");
        let mut out = [0u32; 4];

        let p = SpuleSamplingParams {
            repeat_penalty: 0.0,
            ..SpuleSamplingParams::default()
        };
        assert_eq!(s.decode_step(&p, &mut out, None), Err(Status::InvalidArg));

        let p = SpuleSamplingParams {
            temperature: f32::NAN,
            ..SpuleSamplingParams::default()
        };
        assert_eq!(s.decode_step(&p, &mut out, None), Err(Status::InvalidArg));

        let p = SpuleSamplingParams {
            top_p: 1.5,
            ..SpuleSamplingParams::default()
        };
        assert_eq!(s.decode_step(&p, &mut out, None), Err(Status::InvalidArg));

        // Unknown flag bits are rejected, so they stay free for later use.
        let p = SpuleSamplingParams {
            flags: 0x2,
            ..SpuleSamplingParams::default()
        };
        assert_eq!(s.decode_step(&p, &mut out, None), Err(Status::InvalidArg));

        let p = SpuleSamplingParams {
            n_stop_tokens: SPULE_MAX_STOP_TOKENS as u32 + 1,
            ..SpuleSamplingParams::default()
        };
        assert_eq!(s.decode_step(&p, &mut out, None), Err(Status::InvalidArg));
    }

    #[test]
    fn sampling_params_layout_matches_the_c_header() {
        // seed at 24, flags at 32, then the stop-token count and six stop tokens up to 64.
        assert_eq!(std::mem::size_of::<SpuleSamplingParams>(), 64);
        assert_eq!(std::mem::offset_of!(SpuleSamplingParams, seed), 24);
        assert_eq!(std::mem::offset_of!(SpuleSamplingParams, flags), 32);
        assert_eq!(std::mem::offset_of!(SpuleSamplingParams, n_stop_tokens), 36);
        assert_eq!(std::mem::offset_of!(SpuleSamplingParams, stop_tokens), 40);
        let d = SpuleSamplingParams::default();
        assert_eq!((d.flags, d.n_stop_tokens), (0, 0));
    }

    #[test]
    fn run_worker_validation_contract() {
        let mut cfg = EngineConfig::new("stub://m0");
        cfg.world_size = 1;
        cfg.rank = 1;
        cfg.rdma_peer = Some(":29500".into());
        assert_eq!(Engine::run_worker(&cfg), Err(Status::InvalidArg));

        cfg.world_size = 2;
        cfg.rank = 0;
        assert_eq!(Engine::run_worker(&cfg), Err(Status::InvalidArg));

        cfg.rank = 1;
        cfg.rdma_peer = None;
        assert_eq!(Engine::run_worker(&cfg), Err(Status::InvalidArg));

        cfg.rdma_peer = Some(":29500".into());
        assert_eq!(Engine::run_worker(&cfg), Err(Status::NotImplemented));

        cfg.model_path = "/nonexistent/model".into();
        assert_eq!(Engine::run_worker(&cfg), Err(Status::Io));

        cfg.model_path = "bad\0path".into();
        assert_eq!(Engine::run_worker(&cfg), Err(Status::InvalidArg));

        cfg.model_path = "/nonexistent/model".into();
        cfg.rdma_peer = Some("bad\0peer".into());
        assert_eq!(Engine::run_worker(&cfg), Err(Status::InvalidArg));

        cfg.rdma_peer = Some(":29500".into());
        cfg.rdma_rails = 3;
        assert_eq!(Engine::run_worker(&cfg), Err(Status::InvalidArg));
    }

    #[test]
    fn open_tp_validation_contract() {
        let mut cfg = EngineConfig::new("stub://m0");
        cfg.world_size = 0;
        assert_eq!(Engine::open(&cfg).err(), Some(Status::InvalidArg));

        cfg.world_size = 3;
        assert_eq!(Engine::open(&cfg).err(), Some(Status::InvalidArg));

        cfg.world_size = 1;
        cfg.rdma_rails = 1;
        assert_eq!(Engine::open(&cfg).err(), Some(Status::InvalidArg));

        cfg.world_size = 2;
        cfg.rank = 1;
        cfg.rdma_rails = 0;
        cfg.rdma_peer = Some("node2:29500".into());
        assert_eq!(Engine::open(&cfg).err(), Some(Status::NotImplemented));

        cfg.rank = 0;
        assert_eq!(Engine::open(&cfg).err(), Some(Status::NotImplemented));

        cfg.model_path = "/nonexistent/model".into();
        cfg.rank = 1;
        assert_eq!(Engine::open(&cfg).err(), Some(Status::InvalidArg));

        cfg.rank = 0;
        cfg.rdma_peer = None;
        assert_eq!(Engine::open(&cfg).err(), Some(Status::InvalidArg));

        cfg.rdma_peer = Some(String::new());
        assert_eq!(Engine::open(&cfg).err(), Some(Status::InvalidArg));

        cfg.rdma_peer = Some("bad\0peer".into());
        assert_eq!(Engine::open(&cfg).err(), Some(Status::InvalidArg));

        cfg.rdma_peer = Some("node2:29500".into());
        cfg.rdma_rails = 3;
        assert_eq!(Engine::open(&cfg).err(), Some(Status::InvalidArg));
    }
}
