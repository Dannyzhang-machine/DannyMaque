//! Transparent process-scoped TCP redirector backed by WinDivert 2.2 (Windows).
//!
//! Instead of asking the user to edit VPN rules or creating a second TUN
//! adapter, this module intercepts outbound IPv4 TCP connections belonging
//! exclusively to the Majsoul desktop client (`Jantama_MahjongSoul.exe` /
//! `MahjongSoul.exe`) in the WFP network layer and reflects them into an
//! in-process local bridge listener. The bridge inspects the initial TLS
//! ClientHello SNI (when present) and tunnels the connection through ChiShu's
//! existing local MITM proxy (`127.0.0.1:<proxy_port>`). ChiShu's own upstream
//! sockets are never intercepted, so they continue out through whatever VPN /
//! TUN adapter the user already runs.

use anyhow::{anyhow, Context, Result};
use std::collections::HashMap;
use std::net::{Ipv4Addr, SocketAddr};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::Notify;
use tracing::{debug, info, warn};

const TARGET_PROCESS_NAMES: [&str; 2] = ["jantama_mahjongsoul.exe", "mahjongsoul.exe"];
const ENTRY_IDLE_TTL: Duration = Duration::from_secs(600);
const FIRST_READ_TIMEOUT: Duration = Duration::from_secs(3);

#[derive(Debug, Clone, Copy)]
struct RedirectEntry {
    orig_dst_ip: Ipv4Addr,
    orig_dst_port: u16,
    last_seen: Instant,
}

type RedirectTable = Arc<StdMutex<HashMap<u16, RedirectEntry>>>;

pub(crate) fn is_majsoul_process_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    TARGET_PROCESS_NAMES.contains(&lower.as_str())
}

pub(crate) fn should_intercept_ipv4(dst_ip: Ipv4Addr) -> bool {
    !dst_ip.is_loopback()
        && !dst_ip.is_unspecified()
        && !dst_ip.is_broadcast()
        && !dst_ip.is_multicast()
        && !dst_ip.is_link_local()
}

/// Extract the SNI hostname from a TLS ClientHello record, if present.
pub(crate) fn extract_tls_sni(buf: &[u8]) -> Option<String> {
    // TLS record header: type(1)=0x16, version(2), length(2)
    if buf.len() < 5 || buf[0] != 0x16 {
        return None;
    }
    let record_len = u16::from_be_bytes([buf[3], buf[4]]) as usize;
    let payload = buf.get(5..buf.len().min(5 + record_len))?;
    // Handshake header: type(1)=0x01 (ClientHello), length(3)
    if payload.len() < 4 || payload[0] != 0x01 {
        return None;
    }
    let hs_len = ((payload[1] as usize) << 16) | ((payload[2] as usize) << 8) | (payload[3] as usize);
    let hello = payload.get(4..payload.len().min(4 + hs_len))?;
    // ClientHello: legacy_version(2) + random(32)
    let mut pos = 34;
    if hello.len() < pos + 1 {
        return None;
    }
    let session_id_len = hello[pos] as usize;
    pos += 1 + session_id_len;
    if hello.len() < pos + 2 {
        return None;
    }
    let cipher_suites_len = u16::from_be_bytes([hello[pos], hello[pos + 1]]) as usize;
    pos += 2 + cipher_suites_len;
    if hello.len() < pos + 1 {
        return None;
    }
    let compression_len = hello[pos] as usize;
    pos += 1 + compression_len;
    if hello.len() < pos + 2 {
        return None;
    }
    let extensions_len = u16::from_be_bytes([hello[pos], hello[pos + 1]]) as usize;
    pos += 2;
    let ext_end = hello.len().min(pos + extensions_len);
    while pos + 4 <= ext_end {
        let ext_type = u16::from_be_bytes([hello[pos], hello[pos + 1]]);
        let ext_len = u16::from_be_bytes([hello[pos + 2], hello[pos + 3]]) as usize;
        pos += 4;
        if pos + ext_len > ext_end {
            break;
        }
        if ext_type == 0x0000 {
            // server_name extension: list_len(2), name_type(1)=0x00, name_len(2), host_name
            let ext = &hello[pos..pos + ext_len];
            if ext.len() < 5 {
                return None;
            }
            let list_len = u16::from_be_bytes([ext[0], ext[1]]) as usize;
            let list = ext.get(2..ext.len().min(2 + list_len))?;
            let mut lpos = 0;
            while lpos + 3 <= list.len() {
                let name_type = list[lpos];
                let name_len = u16::from_be_bytes([list[lpos + 1], list[lpos + 2]]) as usize;
                lpos += 3;
                if lpos + name_len > list.len() {
                    break;
                }
                if name_type == 0x00 {
                    let host = std::str::from_utf8(&list[lpos..lpos + name_len]).ok()?;
                    let host = host.trim();
                    if !host.is_empty() {
                        return Some(host.to_string());
                    }
                }
                lpos += name_len;
            }
        }
        pos += ext_len;
    }
    None
}

/// Inspect IPv4/TCP header offsets and fields from a raw IPv4 packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Ipv4TcpMeta {
    pub ihl: usize,
    pub src_ip: Ipv4Addr,
    pub dst_ip: Ipv4Addr,
    pub src_port: u16,
    pub dst_port: u16,
    pub tcp_flags: u8,
}

impl Ipv4TcpMeta {
    pub fn is_syn_only(&self) -> bool {
        (self.tcp_flags & 0x02) != 0 && (self.tcp_flags & 0x10) == 0
    }
}

pub(crate) fn parse_ipv4_tcp(packet: &[u8]) -> Option<Ipv4TcpMeta> {
    if packet.len() < 20 || (packet[0] >> 4) != 4 {
        return None;
    }
    let ihl = ((packet[0] & 0x0f) as usize) * 4;
    if ihl < 20 || packet.len() < ihl + 20 || packet[9] != 6 {
        return None;
    }
    let src_ip = Ipv4Addr::new(packet[12], packet[13], packet[14], packet[15]);
    let dst_ip = Ipv4Addr::new(packet[16], packet[17], packet[18], packet[19]);
    let src_port = u16::from_be_bytes([packet[ihl], packet[ihl + 1]]);
    let dst_port = u16::from_be_bytes([packet[ihl + 2], packet[ihl + 3]]);
    let tcp_flags = packet[ihl + 13];
    Some(Ipv4TcpMeta {
        ihl,
        src_ip,
        dst_ip,
        src_port,
        dst_port,
        tcp_flags,
    })
}

/// Symmetric swap used by WinDivert's canonical `streamdump` redirection:
/// swap IPv4 Src/Dst and rewrite TcpDstPort -> `bridge_port` (for client -> proxy).
pub(crate) fn rewrite_client_to_bridge(packet: &mut [u8], ihl: usize, bridge_port: u16) {
    let src = [packet[12], packet[13], packet[14], packet[15]];
    let dst = [packet[16], packet[17], packet[18], packet[19]];
    packet[12..16].copy_from_slice(&dst);
    packet[16..20].copy_from_slice(&src);
    packet[ihl + 2..ihl + 4].copy_from_slice(&bridge_port.to_be_bytes());
}

/// Reverse symmetric swap for bridge -> client return packets:
/// swap IPv4 Src/Dst back and rewrite TcpSrcPort -> `orig_dst_port`.
pub(crate) fn rewrite_bridge_to_client(packet: &mut [u8], ihl: usize, orig_dst_port: u16) {
    let src = [packet[12], packet[13], packet[14], packet[15]];
    let dst = [packet[16], packet[17], packet[18], packet[19]];
    packet[12..16].copy_from_slice(&dst);
    packet[16..20].copy_from_slice(&src);
    packet[ihl..ihl + 2].copy_from_slice(&orig_dst_port.to_be_bytes());
}

fn format_connect_host(host: &str, port: u16) -> String {
    if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

/// Rewrite a plain HTTP WebSocket upgrade (`GET /path HTTP/1.1` + `Upgrade: websocket`)
/// into absolute-form proxy syntax (`GET http://<authority>/path HTTP/1.1`) so
/// hudsucker's HTTP proxy intercepts the WebSocket stream identically to `wss://`.
pub(crate) fn rewrite_plain_ws_for_proxy(
    initial: &[u8],
    orig_dst_ip: Ipv4Addr,
    orig_dst_port: u16,
) -> Option<(String, Vec<u8>)> {
    if !initial.starts_with(b"GET ") {
        return None;
    }
    let header_end = initial.windows(4).position(|w| w == b"\r\n\r\n")?;
    let header_str = std::str::from_utf8(&initial[..header_end]).ok()?;
    let mut lines = header_str.split("\r\n");
    let req_line = lines.next()?;
    let mut parts = req_line.split_whitespace();
    let method = parts.next()?;
    let target = parts.next()?;
    let version = parts.next()?;
    if method != "GET" || !version.starts_with("HTTP/") {
        return None;
    }
    let mut is_ws = false;
    let mut host_hdr: Option<&str> = None;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let k = k.trim();
            let v = v.trim();
            if k.eq_ignore_ascii_case("upgrade") && v.eq_ignore_ascii_case("websocket") {
                is_ws = true;
            } else if k.eq_ignore_ascii_case("host") && !v.is_empty() {
                host_hdr = Some(v);
            }
        }
    }
    if !is_ws {
        return None;
    }
    let authority = match host_hdr {
        Some(h) if h.contains(':') => h.to_string(),
        Some(h) if orig_dst_port == 80 => h.to_string(),
        Some(h) => format!("{h}:{orig_dst_port}"),
        None if orig_dst_port == 80 => orig_dst_ip.to_string(),
        None => format!("{orig_dst_ip}:{orig_dst_port}"),
    };
    let rewritten_target = if target.starts_with("http://") || target.starts_with("https://") {
        target.to_string()
    } else if target.starts_with('/') {
        format!("http://{authority}{target}")
    } else {
        format!("http://{authority}/{target}")
    };
    let rest_headers_start = req_line.len();
    let mut out = Vec::with_capacity(initial.len() + authority.len() + 16);
    out.extend_from_slice(format!("{method} {rewritten_target} {version}").as_bytes());
    out.extend_from_slice(&initial[rest_headers_start..]);
    Some((authority, out))
}

/// Handle one redirected TCP connection by tunneling TLS through the local
/// HTTP MITM proxy (using extracted SNI or original IP) and passing non-TLS
/// streams straight through to their original destination.
async fn handle_bridge_client(
    mut client: TcpStream,
    peer_addr: SocketAddr,
    table: RedirectTable,
    proxy_addr: SocketAddr,
) {
    let client_port = peer_addr.port();
    let entry = {
        let map = table.lock().unwrap();
        map.get(&client_port).copied()
    };
    let Some(entry) = entry else {
        debug!("windivert bridge: no mapping for client port {client_port} (peer {peer_addr})");
        return;
    };

    let mut initial = Vec::with_capacity(2048);
    let mut chunk = [0u8; 4096];
    let first_len = match tokio::time::timeout(FIRST_READ_TIMEOUT, client.read(&mut chunk)).await {
        Ok(Ok(0)) => return,
        Ok(Ok(n)) => n,
        Ok(Err(e)) => {
            debug!("windivert bridge: initial read failed on port {client_port}: {e}");
            return;
        }
        Err(_) => {
            debug!("windivert bridge: initial read timed out on port {client_port}");
            return;
        }
    };
    initial.extend_from_slice(&chunk[..first_len]);

    // If the TLS ClientHello spans multiple TCP segments, read up to the
    // complete record (capped at 8 KiB) so SNI extraction never misses.
    if initial.len() >= 5 && initial[0] == 0x16 {
        let record_len = u16::from_be_bytes([initial[3], initial[4]]) as usize;
        let needed = (5 + record_len).min(8192);
        while initial.len() < needed {
            match tokio::time::timeout(Duration::from_millis(300), client.read(&mut chunk)).await {
                Ok(Ok(0)) | Ok(Err(_)) | Err(_) => break,
                Ok(Ok(n)) => initial.extend_from_slice(&chunk[..n]),
            }
        }
    }

    // If a plain HTTP WebSocket upgrade header spans multiple TCP segments,
    // read until `\r\n\r\n` (capped at 8 KiB) before rewriting the request line.
    if initial.starts_with(b"GET ") && initial.windows(4).position(|w| w == b"\r\n\r\n").is_none() {
        while initial.len() < 8192 {
            match tokio::time::timeout(Duration::from_millis(300), client.read(&mut chunk)).await {
                Ok(Ok(0)) | Ok(Err(_)) | Err(_) => break,
                Ok(Ok(n)) => {
                    initial.extend_from_slice(&chunk[..n]);
                    if initial.windows(4).position(|w| w == b"\r\n\r\n").is_some() {
                        break;
                    }
                }
            }
        }
    }

    // TLS traffic (including Majsoul HTTPS/WSS gateways) is tunneled through
    // ChiShu's MITM proxy using `CONNECT <sni_or_ip>:<port>`.
    if initial[0] == 0x16 {
        let sni = extract_tls_sni(&initial);
        let target_host = sni.clone().unwrap_or_else(|| entry.orig_dst_ip.to_string());
        let authority = format_connect_host(&target_host, entry.orig_dst_port);
        info!(
            "windivert bridge: TLS {}:{} -> CONNECT {authority} (sni={:?})",
            entry.orig_dst_ip, entry.orig_dst_port, sni
        );
        let mut upstream = match TcpStream::connect(proxy_addr).await {
            Ok(s) => s,
            Err(e) => {
                warn!("windivert bridge: failed to connect to local proxy {proxy_addr} for {authority}: {e}");
                return;
            }
        };
        let _ = upstream.set_nodelay(true);
        let _ = client.set_nodelay(true);

        let connect_req = format!("CONNECT {authority} HTTP/1.1\r\nHost: {authority}\r\n\r\n");
        if let Err(e) = upstream.write_all(connect_req.as_bytes()).await {
            debug!("windivert bridge: failed to write CONNECT for {authority}: {e}");
            return;
        }

        // Read proxy response headers until `\r\n\r\n`.
        let mut resp_buf = Vec::with_capacity(256);
        let mut byte_chunk = [0u8; 256];
        let header_end = loop {
            match tokio::time::timeout(Duration::from_secs(5), upstream.read(&mut byte_chunk)).await {
                Ok(Ok(0)) => {
                    debug!("windivert bridge: proxy closed before CONNECT response for {authority}");
                    return;
                }
                Ok(Ok(n)) => {
                    resp_buf.extend_from_slice(&byte_chunk[..n]);
                    if let Some(pos) = resp_buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        break pos + 4;
                    }
                    if resp_buf.len() > 8192 {
                        warn!("windivert bridge: oversized CONNECT response header for {authority}");
                        return;
                    }
                }
                Ok(Err(e)) => {
                    debug!("windivert bridge: CONNECT read error for {authority}: {e}");
                    return;
                }
                Err(_) => {
                    debug!("windivert bridge: CONNECT response timed out for {authority}");
                    return;
                }
            }
        };

        let status_line = String::from_utf8_lossy(&resp_buf[..header_end])
            .lines()
            .next()
            .unwrap_or("")
            .to_string();
        if !status_line.contains(" 200") {
            warn!("windivert bridge: proxy rejected CONNECT {authority}: {status_line}");
            return;
        }
        if let Err(e) = upstream.write_all(&initial).await {
            debug!("windivert bridge: failed forwarding ClientHello for {authority}: {e}");
            return;
        }
        if header_end < resp_buf.len() {
            if let Err(e) = client.write_all(&resp_buf[header_end..]).await {
                debug!("windivert bridge: failed forwarding trailing proxy bytes for {authority}: {e}");
                return;
            }
        }
        let _ = tokio::io::copy_bidirectional(&mut client, &mut upstream).await;
    } else if let Some((authority, rewritten)) =
        rewrite_plain_ws_for_proxy(&initial, entry.orig_dst_ip, entry.orig_dst_port)
    {
        info!(
            "windivert bridge: plain WS {}:{} -> proxy {proxy_addr} (authority={authority})",
            entry.orig_dst_ip, entry.orig_dst_port
        );
        let mut upstream = match TcpStream::connect(proxy_addr).await {
            Ok(s) => s,
            Err(e) => {
                warn!("windivert bridge: failed to connect to local proxy {proxy_addr} for ws://{authority}: {e}");
                return;
            }
        };
        let _ = upstream.set_nodelay(true);
        let _ = client.set_nodelay(true);
        if upstream.write_all(&rewritten).await.is_err() {
            return;
        }
        let _ = tokio::io::copy_bidirectional(&mut client, &mut upstream).await;
    } else {
        // Non-TLS, non-WebSocket TCP: forward transparently to the original
        // destination so auxiliary game traffic keeps working untouched.
        let dest = SocketAddr::from((entry.orig_dst_ip, entry.orig_dst_port));
        let preview = String::from_utf8_lossy(&initial[..initial.len().min(32)]);
        info!(
            "windivert bridge: direct passthrough {dest} (first_byte=0x{:02x}, len={}, preview={preview:?})",
            initial[0],
            initial.len()
        );
        let mut upstream = match TcpStream::connect(dest).await {
            Ok(s) => s,
            Err(e) => {
                debug!("windivert bridge: direct connect to {dest} failed: {e}");
                return;
            }
        };
        let _ = upstream.set_nodelay(true);
        let _ = client.set_nodelay(true);
        if upstream.write_all(&initial).await.is_err() {
            return;
        }
        let _ = tokio::io::copy_bidirectional(&mut client, &mut upstream).await;
    }
}

/// Active WinDivert redirector guard. Call [`shutdown`] (or drop) to stop the
/// packet loop and close the driver handle promptly.
pub struct WinDivertRedirector {
    stop: Arc<Notify>,
    #[cfg(windows)]
    wd_stop: Option<win::StopHandle>,
    #[cfg(windows)]
    packet_thread: Option<std::thread::JoinHandle<()>>,
    bridge_task: Option<tokio::task::JoinHandle<()>>,
}

impl WinDivertRedirector {
    /// Start the local bridge listener and the WinDivert packet loop.
    pub async fn start(proxy_addr: SocketAddr) -> Result<Self> {
        #[cfg(not(windows))]
        {
            let _ = proxy_addr;
            Err(anyhow!("WinDivert 透明接管仅支持 Windows"))
        }

        #[cfg(windows)]
        {
            let listener = TcpListener::bind(("0.0.0.0", 0))
                .await
                .context("无法绑定 WinDivert 透明桥接端口")?;
            let bridge_port = listener.local_addr()?.port();
            let table: RedirectTable = Arc::new(StdMutex::new(HashMap::new()));
            let stop = Arc::new(Notify::new());

            let (wd_stop, packet_thread) = win::spawn_packet_loop(
                bridge_port,
                proxy_addr.port(),
                table.clone(),
            )?;

            let stop_bridge = stop.clone();
            let table_bridge = table.clone();
            let bridge_task = tokio::spawn(async move {
                loop {
                    tokio::select! {
                        biased;
                        _ = stop_bridge.notified() => break,
                        accepted = listener.accept() => {
                            match accepted {
                                Ok((stream, peer)) => {
                                    let t = table_bridge.clone();
                                    tokio::spawn(handle_bridge_client(stream, peer, t, proxy_addr));
                                }
                                Err(e) => {
                                    warn!("windivert bridge accept error: {e}");
                                    tokio::time::sleep(Duration::from_millis(50)).await;
                                }
                            }
                        }
                    }
                }
            });

            info!(
                "WinDivert process redirector active (bridge_port={bridge_port}, proxy={proxy_addr})"
            );

            Ok(Self {
                stop,
                wd_stop: Some(wd_stop),
                packet_thread: Some(packet_thread),
                bridge_task: Some(bridge_task),
            })
        }
    }

    pub fn shutdown(&mut self) {
        self.stop.notify_waiters();
        if let Some(task) = self.bridge_task.take() {
            task.abort();
        }
        #[cfg(windows)]
        {
            if let Some(stop) = self.wd_stop.take() {
                stop.trigger();
            }
            if let Some(handle) = self.packet_thread.take() {
                let _ = handle.join();
            }
        }
    }
}

impl Drop for WinDivertRedirector {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(windows)]
mod win {
    use super::*;
    use std::ffi::{c_char, c_void, CString};
    use std::os::windows::ffi::OsStrExt;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, Ordering};
    use windows_sys::Win32::Foundation::{CloseHandle, BOOL, HANDLE, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Threading::{
        OpenProcess, QueryFullProcessImageNameW, PROCESS_QUERY_LIMITED_INFORMATION,
    };

    const WINDIVERT_LAYER_NETWORK: i32 = 0;
    const WINDIVERT_SHUTDOWN_BOTH: i32 = 3;
    const WINDIVERT_MTU_MAX: usize = 40 + 0xFFFF;
    const AF_INET: u32 = 2;
    const TCP_TABLE_OWNER_PID_CONNECTIONS: u32 = 4;
    const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
    const ERROR_ACCESS_DENIED: u32 = 5;

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct WinDivertAddress {
        pub timestamp: i64,
        pub bitfields: u32,
        pub reserved2: u32,
        pub data: [u8; 64],
    }

    impl Default for WinDivertAddress {
        fn default() -> Self {
            Self {
                timestamp: 0,
                bitfields: 0,
                reserved2: 0,
                data: [0u8; 64],
            }
        }
    }

    impl WinDivertAddress {
        pub fn set_outbound(&mut self, outbound: bool) {
            if outbound {
                self.bitfields |= 1 << 17;
            } else {
                self.bitfields &= !(1 << 17);
            }
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MibTcpRowOwnerPid {
        dw_state: u32,
        dw_local_addr: u32,
        dw_local_port: u32,
        dw_remote_addr: u32,
        dw_remote_port: u32,
        dw_owning_pid: u32,
    }

    type FnOpen = unsafe extern "system" fn(*const c_char, i32, i16, u64) -> HANDLE;
    type FnRecv = unsafe extern "system" fn(
        HANDLE,
        *mut c_void,
        u32,
        *mut u32,
        *mut WinDivertAddress,
    ) -> BOOL;
    type FnSend = unsafe extern "system" fn(
        HANDLE,
        *const c_void,
        u32,
        *mut u32,
        *const WinDivertAddress,
    ) -> BOOL;
    type FnCalcChecksums =
        unsafe extern "system" fn(*mut c_void, u32, *mut WinDivertAddress, u64) -> BOOL;
    type FnShutdown = unsafe extern "system" fn(HANDLE, i32) -> BOOL;
    type FnClose = unsafe extern "system" fn(HANDLE) -> BOOL;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryW(lpLibFileName: *const u16) -> *mut c_void;
        fn GetProcAddress(hModule: *mut c_void, lpProcName: *const c_char) -> *mut c_void;
        fn GetLastError() -> u32;
    }

    #[link(name = "iphlpapi")]
    extern "system" {
        fn GetExtendedTcpTable(
            pTcpTable: *mut c_void,
            pdwSize: *mut u32,
            bOrder: BOOL,
            ulAf: u32,
            tableClass: u32,
            reserved: u32,
        ) -> u32;
    }

    #[derive(Clone, Copy)]
    struct WinDivertApi {
        open: FnOpen,
        recv: FnRecv,
        send: FnSend,
        calc_checksums: FnCalcChecksums,
        shutdown: FnShutdown,
        close: FnClose,
    }

    // Safety: function pointers from a loaded DLL that stays mapped for the
    // lifetime of the process are safe to send/share across threads.
    unsafe impl Send for WinDivertApi {}
    unsafe impl Sync for WinDivertApi {}

    fn locate_windivert_dll() -> Option<PathBuf> {
        let mut candidates = Vec::new();
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                candidates.push(dir.join("WinDivert.dll"));
                candidates.push(dir.join("runtime").join("windivert").join("WinDivert.dll"));
                if let Some(parent) = dir.parent() {
                    candidates.push(parent.join("runtime").join("windivert").join("WinDivert.dll"));
                    if let Some(grand) = parent.parent() {
                        candidates.push(grand.join("runtime").join("windivert").join("WinDivert.dll"));
                    }
                }
            }
        }
        if let Ok(cwd) = std::env::current_dir() {
            candidates.push(cwd.join("runtime").join("windivert").join("WinDivert.dll"));
            candidates.push(cwd.join("app").join("WinDivert.dll"));
        }
        candidates.into_iter().find(|p| p.is_file())
    }

    fn load_api() -> Result<WinDivertApi> {
        let dll_path = locate_windivert_dll().ok_or_else(|| {
            anyhow!("未找到 WinDivert.dll（请确认 runtime/windivert 或程序目录中存在 WinDivert.dll 与 WinDivert64.sys）")
        })?;
        let sys_path = dll_path
            .parent()
            .map(|p| p.join("WinDivert64.sys"))
            .unwrap_or_default();
        if !sys_path.is_file() {
            return Err(anyhow!(
                "缺少驱动文件 {}，请将其与 WinDivert.dll 放在同一目录",
                sys_path.display()
            ));
        }

        let wide: Vec<u16> = dll_path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let module = unsafe { LoadLibraryW(wide.as_ptr()) };
        if module.is_null() {
            let err = unsafe { GetLastError() };
            return Err(anyhow!(
                "加载 {} 失败 (Win32 error {err})",
                dll_path.display()
            ));
        }

        unsafe fn load_sym<T>(module: *mut c_void, name: &str, path: &Path) -> Result<T> {
            let c = CString::new(name)?;
            let ptr = GetProcAddress(module, c.as_ptr());
            if ptr.is_null() {
                return Err(anyhow!("{} 缺少导出函数 {name}", path.display()));
            }
            Ok(std::mem::transmute_copy(&ptr))
        }

        unsafe {
            Ok(WinDivertApi {
                open: load_sym(module, "WinDivertOpen", &dll_path)?,
                recv: load_sym(module, "WinDivertRecv", &dll_path)?,
                send: load_sym(module, "WinDivertSend", &dll_path)?,
                calc_checksums: load_sym(module, "WinDivertHelperCalcChecksums", &dll_path)?,
                shutdown: load_sym(module, "WinDivertShutdown", &dll_path)?,
                close: load_sym(module, "WinDivertClose", &dll_path)?,
            })
        }
    }

    fn lookup_pid_for_ipv4_socket(local_ip: Ipv4Addr, local_port: u16) -> Option<u32> {
        let mut size: u32 = 0;
        let first = unsafe {
            GetExtendedTcpTable(
                std::ptr::null_mut(),
                &mut size,
                0,
                AF_INET,
                TCP_TABLE_OWNER_PID_CONNECTIONS,
                0,
            )
        };
        if first != ERROR_INSUFFICIENT_BUFFER || size < 4 {
            return None;
        }
        // Add slack in case new sockets appear between the two calls.
        size += 4096;
        let mut buf = vec![0u8; size as usize];
        let rc = unsafe {
            GetExtendedTcpTable(
                buf.as_mut_ptr() as *mut c_void,
                &mut size,
                0,
                AF_INET,
                TCP_TABLE_OWNER_PID_CONNECTIONS,
                0,
            )
        };
        if rc != 0 {
            return None;
        }
        let count = u32::from_ne_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
        let row_size = std::mem::size_of::<MibTcpRowOwnerPid>();
        if 4 + count.saturating_mul(row_size) > buf.len() {
            return None;
        }
        let target_ip_net = u32::from_ne_bytes(local_ip.octets());
        let rows_ptr = unsafe { buf.as_ptr().add(4) as *const MibTcpRowOwnerPid };
        let mut port_only_match = None;
        for i in 0..count {
            let row = unsafe { std::ptr::read_unaligned(rows_ptr.add(i)) };
            let row_port = u16::from_be(row.dw_local_port as u16);
            if row_port == local_port {
                if row.dw_local_addr == target_ip_net {
                    return Some(row.dw_owning_pid);
                }
                if port_only_match.is_none() {
                    port_only_match = Some(row.dw_owning_pid);
                }
            }
        }
        port_only_match
    }

    fn query_process_name(pid: u32) -> Option<String> {
        if pid == 0 || pid == 4 {
            return None;
        }
        let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
        if handle.is_null() {
            return None;
        }
        let mut buf = [0u16; 520];
        let mut len = buf.len() as u32;
        let ok = unsafe { QueryFullProcessImageNameW(handle, 0, buf.as_mut_ptr(), &mut len) };
        unsafe { CloseHandle(handle) };
        if ok == 0 {
            return None;
        }
        let path = String::from_utf16_lossy(&buf[..len as usize]);
        path.rsplit(['\\', '/'])
            .next()
            .map(|name| name.to_ascii_lowercase())
    }

    pub struct StopHandle {
        api: WinDivertApi,
        handle: usize,
        stopping: Arc<AtomicBool>,
    }

    impl StopHandle {
        pub fn trigger(&self) {
            self.stopping.store(true, Ordering::SeqCst);
            unsafe {
                (self.api.shutdown)(self.handle as HANDLE, WINDIVERT_SHUTDOWN_BOTH);
            }
        }
    }

    pub fn spawn_packet_loop(
        bridge_port: u16,
        proxy_port: u16,
        table: RedirectTable,
    ) -> Result<(StopHandle, std::thread::JoinHandle<()>)> {
        let api = load_api()?;
        let filter = CString::new("outbound and ip and tcp and !loopback")?;
        let raw_handle = unsafe { (api.open)(filter.as_ptr(), WINDIVERT_LAYER_NETWORK, 0, 0) };
        if raw_handle == INVALID_HANDLE_VALUE || raw_handle.is_null() {
            let err = unsafe { GetLastError() };
            let hint = if err == ERROR_ACCESS_DENIED {
                "权限不足：WinDivert 透明接管需要管理员权限，请右键以管理员身份运行赤枢（或双击「启动赤枢（管理员）.cmd」）。"
            } else {
                "无法打开 WinDivert 驱动句柄（请确认未被安全软件拦截）。"
            };
            return Err(anyhow!("{hint} (Win32 error {err})"));
        }

        let handle_usize = raw_handle as usize;
        let stopping = Arc::new(AtomicBool::new(false));
        let stop_handle = StopHandle {
            api,
            handle: handle_usize,
            stopping: stopping.clone(),
        };

        let self_pid = std::process::id();
        let thread = std::thread::Builder::new()
            .name("windivert-redirect".into())
            .spawn(move || {
                let handle = handle_usize as HANDLE;
                let mut buf = vec![0u8; WINDIVERT_MTU_MAX];
                let mut pid_cache: HashMap<u32, (bool, Instant)> = HashMap::new();
                let mut last_gc = Instant::now();

                loop {
                    let mut recv_len: u32 = 0;
                    let mut addr = WinDivertAddress::default();
                    let ok = unsafe {
                        (api.recv)(
                            handle,
                            buf.as_mut_ptr() as *mut c_void,
                            buf.len() as u32,
                            &mut recv_len,
                            &mut addr,
                        )
                    };
                    if ok == 0 {
                        if stopping.load(Ordering::SeqCst) {
                            break;
                        }
                        let err = unsafe { GetLastError() };
                        if err == 995 || err == 6 || err == 232 {
                            // Operation aborted / invalid handle / pipe closed on shutdown.
                            break;
                        }
                        warn!("WinDivertRecv error {err}");
                        continue;
                    }

                    let len = recv_len as usize;
                    if let Some(meta) = parse_ipv4_tcp(&buf[..len]) {
                        let now = Instant::now();
                        if meta.src_port == bridge_port {
                            // Return path: bridge -> spoofed remote_ip:client_port.
                            let orig_dst_port = {
                                let mut map = table.lock().unwrap();
                                map.get_mut(&meta.dst_port).map(|entry| {
                                    entry.last_seen = now;
                                    entry.orig_dst_port
                                })
                            };
                            if let Some(orig_dst_port) = orig_dst_port {
                                rewrite_bridge_to_client(&mut buf[..len], meta.ihl, orig_dst_port);
                                addr.set_outbound(false);
                                unsafe {
                                    (api.calc_checksums)(
                                        buf.as_mut_ptr() as *mut c_void,
                                        recv_len,
                                        &mut addr,
                                        0,
                                    );
                                }
                            }
                        } else if meta.dst_port != bridge_port
                            && meta.dst_port != proxy_port
                            && should_intercept_ipv4(meta.dst_ip)
                        {
                            let mut redirect_it = {
                                let mut map = table.lock().unwrap();
                                if let Some(entry) = map.get_mut(&meta.src_port) {
                                    if entry.orig_dst_ip == meta.dst_ip
                                        && entry.orig_dst_port == meta.dst_port
                                    {
                                        entry.last_seen = now;
                                        true
                                    } else {
                                        false
                                    }
                                } else {
                                    false
                                }
                            };

                            if !redirect_it && meta.is_syn_only() {
                                if let Some(pid) =
                                    lookup_pid_for_ipv4_socket(meta.src_ip, meta.src_port)
                                {
                                    if pid != self_pid {
                                        let is_target = match pid_cache.get(&pid) {
                                            Some((flag, at))
                                                if now.duration_since(*at) < Duration::from_secs(10) =>
                                            {
                                                *flag
                                            }
                                            _ => {
                                                let flag = query_process_name(pid)
                                                    .is_some_and(|n| is_majsoul_process_name(&n));
                                                pid_cache.insert(pid, (flag, now));
                                                flag
                                            }
                                        };
                                        if is_target {
                                            table.lock().unwrap().insert(
                                                meta.src_port,
                                                RedirectEntry {
                                                    orig_dst_ip: meta.dst_ip,
                                                    orig_dst_port: meta.dst_port,
                                                    last_seen: now,
                                                },
                                            );
                                            debug!(
                                                "WinDivert redirecting Majsoul pid={pid} {}:{} -> {}:{}",
                                                meta.src_ip, meta.src_port, meta.dst_ip, meta.dst_port
                                            );
                                            redirect_it = true;
                                        }
                                    }
                                }
                            }

                            if redirect_it {
                                rewrite_client_to_bridge(&mut buf[..len], meta.ihl, bridge_port);
                                addr.set_outbound(false);
                                unsafe {
                                    (api.calc_checksums)(
                                        buf.as_mut_ptr() as *mut c_void,
                                        recv_len,
                                        &mut addr,
                                        0,
                                    );
                                }
                            }
                        }

                        if now.duration_since(last_gc) > Duration::from_secs(60) {
                            last_gc = now;
                            table
                                .lock()
                                .unwrap()
                                .retain(|_, v| now.duration_since(v.last_seen) < ENTRY_IDLE_TTL);
                            pid_cache.retain(|_, (_, at)| {
                                now.duration_since(*at) < Duration::from_secs(60)
                            });
                        }
                    }

                    let mut send_len: u32 = 0;
                    unsafe {
                        (api.send)(
                            handle,
                            buf.as_ptr() as *const c_void,
                            recv_len,
                            &mut send_len,
                            &addr,
                        );
                    }
                }

                unsafe {
                    (api.close)(handle);
                }
                info!("WinDivert packet redirect loop stopped cleanly");
            })
            .context("无法创建 WinDivert 重定向线程")?;

        Ok((stop_handle, thread))
    }

    #[cfg(test)]
    mod win_tests {
        use super::*;

        #[test]
        fn windivert_address_layout_is_80_bytes() {
            assert_eq!(std::mem::size_of::<WinDivertAddress>(), 80);
            let mut addr = WinDivertAddress::default();
            addr.set_outbound(true);
            assert_eq!(addr.bitfields & (1 << 17), 1 << 17);
            addr.set_outbound(false);
            assert_eq!(addr.bitfields & (1 << 17), 0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_client_hello_with_sni(hostname: &str) -> Vec<u8> {
        let host_bytes = hostname.as_bytes();
        let mut sni_ext = Vec::new();
        let list_len = (1 + 2 + host_bytes.len()) as u16;
        sni_ext.extend_from_slice(&list_len.to_be_bytes());
        sni_ext.push(0x00); // host_name
        sni_ext.extend_from_slice(&(host_bytes.len() as u16).to_be_bytes());
        sni_ext.extend_from_slice(host_bytes);

        let mut exts = Vec::new();
        exts.extend_from_slice(&0x0000u16.to_be_bytes()); // SNI type
        exts.extend_from_slice(&(sni_ext.len() as u16).to_be_bytes());
        exts.extend_from_slice(&sni_ext);

        let mut hello = Vec::new();
        hello.extend_from_slice(&[0x03, 0x03]); // TLS 1.2
        hello.extend_from_slice(&[0x11; 32]); // random
        hello.push(0); // session_id len
        hello.extend_from_slice(&2u16.to_be_bytes()); // cipher suites len
        hello.extend_from_slice(&[0x13, 0x01]);
        hello.push(1); // compression len
        hello.push(0); // null compression
        hello.extend_from_slice(&(exts.len() as u16).to_be_bytes());
        hello.extend_from_slice(&exts);

        let mut hs = Vec::new();
        hs.push(0x01); // ClientHello
        let hs_len = hello.len();
        hs.push(((hs_len >> 16) & 0xff) as u8);
        hs.push(((hs_len >> 8) & 0xff) as u8);
        hs.push((hs_len & 0xff) as u8);
        hs.extend_from_slice(&hello);

        let mut record = Vec::new();
        record.push(0x16); // Handshake
        record.extend_from_slice(&[0x03, 0x01]);
        record.extend_from_slice(&(hs.len() as u16).to_be_bytes());
        record.extend_from_slice(&hs);
        record
    }

    #[test]
    fn extracts_sni_from_tls_client_hello() {
        let ch = build_client_hello_with_sni("mjusgs.mahjongsoul.com");
        assert_eq!(
            extract_tls_sni(&ch).as_deref(),
            Some("mjusgs.mahjongsoul.com")
        );
        assert_eq!(extract_tls_sni(b"GET / HTTP/1.1\r\n\r\n"), None);
        assert_eq!(extract_tls_sni(&ch[..10]), None);
    }

    #[test]
    fn rewrites_ipv4_tcp_headers_symmetrically() {
        let mut pkt = vec![0u8; 40];
        pkt[0] = 0x45; // IPv4, IHL=20
        pkt[9] = 6; // TCP
        pkt[12..16].copy_from_slice(&[198, 18, 0, 1]); // client TUN IP
        pkt[16..20].copy_from_slice(&[156, 238, 128, 60]); // remote IP
        pkt[20..22].copy_from_slice(&50001u16.to_be_bytes()); // src port
        pkt[22..24].copy_from_slice(&8443u16.to_be_bytes()); // dst port
        pkt[33] = 0x02; // SYN

        let meta = parse_ipv4_tcp(&pkt).unwrap();
        assert!(meta.is_syn_only());
        assert_eq!(meta.src_ip, Ipv4Addr::new(198, 18, 0, 1));
        assert_eq!(meta.dst_ip, Ipv4Addr::new(156, 238, 128, 60));
        assert_eq!(meta.src_port, 50001);
        assert_eq!(meta.dst_port, 8443);

        rewrite_client_to_bridge(&mut pkt, meta.ihl, 55555);
        let redirected = parse_ipv4_tcp(&pkt).unwrap();
        assert_eq!(redirected.src_ip, Ipv4Addr::new(156, 238, 128, 60));
        assert_eq!(redirected.dst_ip, Ipv4Addr::new(198, 18, 0, 1));
        assert_eq!(redirected.src_port, 50001);
        assert_eq!(redirected.dst_port, 55555);

        // Simulate bridge reply: src=198.18.0.1:55555 -> dst=156.238.128.60:50001
        let mut reply = vec![0u8; 40];
        reply[0] = 0x45;
        reply[9] = 6;
        reply[12..16].copy_from_slice(&[198, 18, 0, 1]);
        reply[16..20].copy_from_slice(&[156, 238, 128, 60]);
        reply[20..22].copy_from_slice(&55555u16.to_be_bytes());
        reply[22..24].copy_from_slice(&50001u16.to_be_bytes());
        reply[33] = 0x12; // SYN+ACK

        rewrite_bridge_to_client(&mut reply, 20, 8443);
        let restored = parse_ipv4_tcp(&reply).unwrap();
        assert_eq!(restored.src_ip, Ipv4Addr::new(156, 238, 128, 60));
        assert_eq!(restored.dst_ip, Ipv4Addr::new(198, 18, 0, 1));
        assert_eq!(restored.src_port, 8443);
        assert_eq!(restored.dst_port, 50001);
    }

    #[test]
    fn allows_fake_ip_and_blocks_loopback() {
        // Mihomo / Clash TUN FakeIP range must be intercepted.
        assert!(should_intercept_ipv4(Ipv4Addr::new(198, 18, 0, 42)));
        assert!(should_intercept_ipv4(Ipv4Addr::new(156, 238, 128, 60)));
        assert!(!should_intercept_ipv4(Ipv4Addr::LOCALHOST));
        assert!(!should_intercept_ipv4(Ipv4Addr::new(127, 0, 0, 53)));
        assert!(!should_intercept_ipv4(Ipv4Addr::new(224, 0, 0, 251)));
    }

    #[test]
    fn rewrites_plain_websocket_upgrade_into_proxy_absolute_uri() {
        let req = b"GET /gateway HTTP/1.1\r\nHost: 203.107.63.200:7201\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n";
        let (auth, out) = rewrite_plain_ws_for_proxy(req, Ipv4Addr::new(203, 107, 63, 200), 7201)
            .expect("plain ws upgrade should be rewritten");
        assert_eq!(auth, "203.107.63.200:7201");
        assert!(out.starts_with(b"GET http://203.107.63.200:7201/gateway HTTP/1.1\r\n"));

        let req_no_port = b"GET /ws HTTP/1.1\r\nHost: game.maj-soul.com\r\nUpgrade: WebSocket\r\n\r\n";
        let (auth2, out2) = rewrite_plain_ws_for_proxy(req_no_port, Ipv4Addr::new(1, 2, 3, 4), 7201)
            .expect("missing port in Host should append orig_dst_port");
        assert_eq!(auth2, "game.maj-soul.com:7201");
        assert!(out2.starts_with(b"GET http://game.maj-soul.com:7201/ws HTTP/1.1\r\n"));

        let plain_http = b"GET /index.html HTTP/1.1\r\nHost: example.com\r\n\r\n";
        assert!(rewrite_plain_ws_for_proxy(plain_http, Ipv4Addr::new(1, 2, 3, 4), 80).is_none());
    }
}
