"""Compile the training encoder's own Rust rule/DP code for the NVIDIA device.

Generate an isolated no_std crate. The input/output ABI, compressed table
initialization, Python bindings and host caches are replaced at build time.
"""
import argparse
import gzip
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "libriichi/src"
OUT = HERE / "__pycache__/nv_encoder"


def detect_arch(device=None) -> str:
    """Detect CUDA compute capability as 'sm_XY' (e.g. 'sm_86', 'sm_89', 'sm_120')."""
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(device)
            return f"sm_{major}{minor}"
    except Exception:  # noqa: BLE001
        pass
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True, text=True, check=True,
        ).stdout.strip().splitlines()
        if out:
            cap = out[0].strip().replace(".", "")
            if cap.isdigit():
                return f"sm_{cap}"
    except Exception:  # noqa: BLE001
        pass
    raise RuntimeError("Could not auto-detect CUDA compute capability (pass --arch explicitly, e.g. --arch sm_120)")


def normalize_arch(arch: str, device=None) -> str:
    """Normalize 'auto', 'sm_120', 'sm120', or '120' -> 'sm_120'."""
    if not arch or arch == "auto":
        return detect_arch(device)
    s = arch.strip().lower()
    if s.startswith("sm_"):
        return s
    if s.startswith("sm") and s[2:].isdigit():
        return f"sm_{s[2:]}"
    if s.isdigit():
        return f"sm_{s}"
    raise ValueError(f"Invalid CUDA arch: {arch!r}")


def arch_tag(arch: str, device=None) -> str:
    """Canonical filename tag without underscore, e.g. 'sm_120' -> 'sm120'."""
    return normalize_arch(arch, device).replace("_", "")


def cubin_path(arch: str = "auto", out_dir: Path = OUT, device=None) -> Path:
    """Return arch-tagged cubin path, e.g. .../nv_encoder/device_sm120.cubin."""
    return Path(out_dir) / f"device_{arch_tag(arch, device)}.cubin"


def shuffle_path(out_dir: Path = OUT) -> Path | None:
    """Locate compiled wall_shuffle helper binary if present."""
    exe = "wall_shuffle.exe" if sys.platform == "win32" else "wall_shuffle"
    for cand in (
        Path(out_dir) / exe,
        HERE / "__pycache__/cargo/release" / exe,
        HERE / "wall_shuffle/target/release" / exe,
    ):
        if cand.is_file():
            return cand
    return None


def _cargo_bin() -> str:
    found = shutil.which("cargo")
    if found:
        return found
    cand = Path.home() / ".cargo/bin" / ("cargo.exe" if sys.platform == "win32" else "cargo")
    return str(cand)


def build_wall_shuffle(out_dir: Path = OUT) -> Path:
    """Build the tiny wall_shuffle helper binary matching libriichi's ChaCha12Rng."""
    cargo = _cargo_bin()
    target_dir = HERE / "__pycache__/cargo"
    subprocess.run(
        [cargo, "build", "--offline", "--release", "--target-dir", str(target_dir)],
        cwd=HERE / "wall_shuffle",
        check=True,
    )
    exe = "wall_shuffle.exe" if sys.platform == "win32" else "wall_shuffle"
    built = target_dir / "release" / exe
    dst = Path(out_dir) / exe
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(built, dst)
    return dst


def read(path):
    return (SRC / (path+".rs")).read_text(encoding="utf8")


def write(path, code):
    p = OUT/"src"/(path+".rs")
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(code.replace("std::","core::"),encoding="utf8")


def trim_py(s):
    return re.sub(r"^\s*#\[(?:new|pyclass|pymethods|getter|pyfunction|pyo3\([^\n]*\))\]\s*$","",s,flags=re.M)


def device_sources():
    write("macros",read("macros").split("#[cfg(doctest)]")[0])
    s=read("tile")
    write("tile", "use crate::{matches_tu8,t,tu8}; use core::cmp::Ordering;\n"+
          s[s.index("const MJAI_PAI_STRINGS_LEN"):s.index("static MJAI_PAI_STRINGS_MAP")]+
          "#[derive(Debug,Clone,Copy,PartialEq,Eq,Hash)] pub struct Tile(u8);\n"+
          s[s.index("impl Tile {"):s.index("impl TryFrom<u8>")]+
          "impl core::fmt::Display for Tile{fn fmt(&self,f:&mut core::fmt::Formatter)->core::fmt::Result{f.write_str(MJAI_PAI_STRINGS[self.0 as usize])}}")
    for name in ["rankings","vec_ops","algo/point"]:
        write(name,read(name).split("#[cfg(test)]")[0].replace("std::","core::"))
    s=read("consts")
    write("consts",trim_py(s[s.index("pub const MAX_VERSION"):s.index("pub const fn oracle_obs_shape")].rsplit("#[pyfunction]",1)[0]))
    s=read("array")
    write("array","use alloc::vec::Vec;\n"+s[:s.index("    pub fn build")]+"    pub fn build(self)->Vec<T>{ self.arr }\n}")
    s=read("algo/shanten")
    for suit in ("jihai","suhai"):
        name="shanten_"+suit
        p=OUT/"src/algo"/(name+".raw")
        p.parent.mkdir(parents=True,exist_ok=True)
        packed=gzip.decompress((SRC/"algo/data"/(name+".bin.gz")).read_bytes())
        unpacked=bytearray(len(packed)*2)
        unpacked[0::2]=bytes(v&15 for v in packed)
        unpacked[1::2]=bytes(v>>4 for v in packed)
        p.write_bytes(unpacked)
        s=re.sub(r'concat!\(\s*env!\("OUT_DIR"\),\s*"/'+name+r'\.raw"\s*\)', '"'+name+'.raw"',s)
    write("algo/shanten",s.split("#[cfg(test)]")[0])
    raw=memoryview(gzip.decompress((SRC/"algo/data/agari.bin.gz").read_bytes()))
    rows=[]
    while raw:
        key,n=struct.unpack_from("<IB",raw)
        vals=struct.unpack_from("<"+"I"*n,raw,5)
        rows.append((key,n,*vals,*([0]*(4-n))))
        raw=raw[5+4*n:]
    (OUT/"src/algo/divisions.bin").write_bytes(b"".join(struct.pack("<6I",*row) for row in sorted(rows)))
    s=read("algo/agari").split("#[cfg(test)]\nmod test")[0]
    s=s[:s.index("use std::sync::LazyLock;")]+'''
use tinyvec::ArrayVec;
const TABLE:&[u8]=include_bytes!("divisions.bin");
fn divisions(key:u32)->Option<ArrayVec<[Div;4]>> {
    let word=|row:usize,col:usize| {
        let i=24*row+4*col;
        u32::from_le_bytes(TABLE[i..i+4].try_into().unwrap())
    };
    let mut lo=0; let mut hi=TABLE.len()/24;
    while lo<hi {
        let mid=(lo+hi)/2;
        match word(mid,0).cmp(&key) {
            Ordering::Less=>lo=mid+1, Ordering::Greater=>hi=mid,
            Ordering::Equal=>return Some((0..word(mid,1) as usize).map(|i|Div::from(word(mid,2+i))).collect())
        }
    }
    None
}
'''+s[s.index("#[derive(Debug, Default)]"):]
    s=re.sub(r'AGARI_TABLE\s*\.get\(&([a-z_]+)\)',r'divisions(\1)',s)
    s=re.sub(r'pub fn ensure_init\(\) \{.*?\n\}',"",s,flags=re.S)
    write("algo/agari",s.replace("std::","core::"))
    write("algo/mod","pub mod point;pub mod shanten;pub mod agari;pub mod sp;")
    write("algo/sp/tile",read("algo/sp/tile"))
    s=read("algo/sp/candidate").split("    pub const fn csv_header")[0]+"}"
    write("algo/sp/candidate",s.replace("std::","core::"))
    s=read("algo/sp/state")
    s=s[:s.index("static HAND_CACHE_SIZE")]+'''fn neighbor_shanten(hand: &[u8;34],m:u8,discard:bool)->Option<[i8;34]>{
        Some(crate::algo::shanten::neighbors(hand,m,discard))
    }'''
    s=s.replace("Clone, PartialEq, Eq, Hash","Clone, PartialEq, Eq, Hash, PartialOrd, Ord")
    write("algo/sp/state",s)
    s=read("algo/sp/mod").replace("InitState, hand_cache_clear, hand_cache_stats","InitState")
    write("algo/sp/mod",s)
    s=read("algo/sp/calc").split("#[cfg(test)]\nmod test")[0]
    s=s.replace("use std::rc::Rc;", "use alloc::{rc::Rc,vec::Vec};").replace("use ahash::AHashMap;","use alloc::collections::BTreeMap as AHashMap;")
    s=s.replace('#[cfg(feature = "sp_reproduce_cpp_ver")]\n    real_max_tsumo:', 'real_max_tsumo:')
    start=s.index("        let candidates = static_expand!(1,")
    s=s[:start]+'''        let mut runner = SPCalculatorState::<17> {
            sup:self,state,tsumo_prob_table:&build_tsumo_prob_table(n_left_tiles),
            not_tsumo_prob_table:&build_not_tsumo_prob_table(n_left_tiles),
            draw_cache:Default::default(),discard_cache:Default::default(), real_max_tsumo:max_tsumo
        };
        let candidates=runner.calc(can_discard,cur_shanten);
'''+s[s.index("        Ok(candidates)",start):]
    start=s.index("    fn analyze_discard(")
    loops=s[start:].replace("..MAX_TSUMO","..self.real_max_tsumo").replace("== MAX_TSUMO - 1","== self.real_max_tsumo - 1").replace("< MAX_TSUMO - 1","< self.real_max_tsumo - 1")
    s=s[:start]+loops.replace("tenpai_probs.fill(1.);","tenpai_probs[..self.real_max_tsumo].fill(1.);")
    # Filter the outer decision only. Recursive future discards must still
    # maximize over the complete hand at every simulated turn.
    start=s.index("    fn analyze_discard(")
    end=s.index("    fn analyze_draw(",start)
    key="for DiscardTile { tile, shanten_diff } in discard_tiles {"
    s=s[:start]+s[start:end].replace(key,key+"\n            if !crate::wanted(tile){continue;}")+s[end:]
    start=s.index("    fn analyze_discard_simple(")
    end=s.index("    fn analyze_draw_simple(",start)
    s=s[:start]+s[start:end].replace(".into_iter()",".into_iter().filter(|d|crate::wanted(d.tile))")+s[end:]
    write("algo/sp/calc",s)
    (OUT/"src/algo/data").mkdir(exist_ok=True)
    shutil.copyfile(SRC/"algo/data/uradora_prob_table.txt",OUT/"src/algo/data/uradora_prob_table.txt")
    s=read("state/player_state")
    s=s[s.index("use derivative::Derivative;"):s.index("    /// Returns an `ActionCandidate`.")]+"}"
    s=s.replace("use pyo3::prelude::*;","").replace("use serde_json as json;","")
    write("state/player_state","use super::action::ActionCandidate;use super::item::{ChiPon,KawaItem,Sutehai};use crate::tile::Tile;\n"+trim_py(s))
    s=read("state/action")
    write("state/action","use super::PlayerState;use crate::{tile::Tile,tuz,chi_type::ChiType,mjai::Event};use anyhow::{Result,bail,ensure};\n"+
          trim_py(s[s.index("#[pyclass]"):s.index("    fn __repr__")].replace(", Serialize","")+"}\n"+
                  s[s.index("impl PlayerState {"):]))
    write("chi_type",read("chi_type"))
    s=read("state/item")
    write("state/item",s[:s.index("impl fmt::Display")].replace("use std::fmt;","").replace("use serde::Serialize;","").replace(", Serialize",""))
    s=read("state/getter").replace("use pyo3::prelude::*;","")
    s=re.sub(r'    #\[inline\]\n    #\[pyo3\(name.*?\n    \}',"",s,flags=re.S) if False else re.sub(r'    #\[pyo3\(name[^\n]+\n    fn [^}]+\}',"",s)
    write("state/getter",trim_py(s))
    s=read("mjai/event")
    enum=s[s.index("pub enum Event"):s.index("#[derive(Deserialize)]\nstruct Bounded")]
    enum=re.sub(r'^\s*#\[serde[^\n]*\]\s*$',"",enum,flags=re.M)
    impl=s[s.index("impl Event {"):s.index("    pub const fn is_in_game_announce")]
    write("mjai","use alloc::{vec::Vec,string::String};use crate::tile::Tile;#[derive(PartialEq,Clone,Debug,Default)]"+enum+impl+
          s[s.index("    pub const fn is_in_game_announce"):].split("\n    }",1)[0]+"\n    }\n}"+
          "#[derive(Default,Debug,Clone)]pub struct EventExt{pub event:Event} impl EventExt{pub fn no_meta(event:Event)->Self{Self{event}}}")
    for n in ["update","agent_helper"]:
        s=read("state/"+n).replace("std::","core::").replace('.with_context(|| format!("on event {event:?}"))',"")
        write("state/"+n,"use alloc::vec::Vec;\n"+s)
    s=read("state/obs_repr")
    s=s[:s.index("#[pymethods]")]+s[s.rindex("impl PlayerState {"):]
    s=s.replace("use ndarray::prelude::*;", "use alloc::vec::Vec;use crate::FloatOps;").replace("use numpy::{PyArray1, PyArray2};","").replace("use pyo3::prelude::*;","")
    s=s.replace("Array2<f32>","Vec<f32>").replace("Array1<bool>","[bool; ACTION_SPACE]").replace("Array1::default(ACTION_SPACE)","[false; ACTION_SPACE]")
    s=s.replace("if stage_gpu && !cfg!", "if stage_gpu && crate::split_sp(state) { self.idx += 123; } else if false && !cfg!")
    write("state/obs_repr",s.replace("(x - mu).powi(2)","((x-mu)*(x-mu))").replace("sigma.powi(2)","(sigma*sigma)"))
    write("state/mod","mod getter;mod action;mod item;mod player_state;mod agent_helper;mod obs_repr;mod update;"+
          """pub use player_state::PlayerState;pub use action::ActionCandidate;pub struct SinglePlayerTables{pub max_ev_table:alloc::vec::Vec<crate::algo::sp::Candidate>}
          impl PlayerState{
              pub fn splittable(&self)->bool{self.last_cans.can_discard && !self.riichi_accepted[0] &&
                   self.tiles_left>=4 && self.real_time_shanten()>=0}
              pub fn candidate_on_device(&self,i:usize)->Option<crate::algo::sp::Candidate>{
                   if self.tehai[i]==0 {return None;}
                   self.single_player_tables().ok()?.max_ev_table.into_iter().next()
              }
          }""")
    s=read("arena/board")
    # Strip encode_oracle_obs (wall/rinshan/ura rows 51..210) while preserving any encode_priv_51
    # method if present on BoardState.
    s=re.sub(
        r'\n\s*(?:///[^\n]*\n\s*)*(?:#\[[^\]]+\]\s*)*pub fn encode_oracle_obs\b.*?\n    \}\n',
        "\n",
        s,
        flags=re.S,
    )
    # Strip host-only init_from_seed (uses Sha3_256) and set_sim_unseen if present (host RNG helper)
    s=re.sub(
        r'\n\s*(?:///[^\n]*\n\s*)*(?:#\[[^\]]+\]\s*)*pub fn init_from_seed\b.*?\n    \}\n',
        "\n",
        s,
        flags=re.S,
    )
    s=re.sub(
        r'\n\s*(?:///[^\n]*\n\s*)*(?:#\[[^\]]+\]\s*)*pub fn set_sim_unseen\b.*?\n    \}\n',
        "\n",
        s,
        flags=re.S,
    )
    if "#[cfg(test)]" in s:
        s=s.split("#[cfg(test)]")[0]
    if "const UNSHUFFLED:" in s:
        s=s.split("const UNSHUFFLED:")[0].rstrip()
        s=s.removesuffix("#[rustfmt::skip]").rstrip()
    s=re.sub(r'\s*\.with_context\(\|\| \{\s*format!\(\s*"invalid action:.*?\}\)\?;',"?;",s,flags=re.S)
    s=re.sub(r'^use (ndarray|rand|rand_chacha|sha3)::.*?;\n',"",s,flags=re.M)
    s=s.replace("use crate::consts::oracle_obs_shape;","").replace("std::collections::VecDeque","alloc::collections::VecDeque")
    s=s.replace("Array2<f32>","Vec<f32>")
    write("arena/board","use alloc::vec::Vec;\n"+s)
    s=read("arena/result")
    write("arena/result",s[s.index("#[derive(Debug, Clone)]"):s.index("#[derive(Debug, Clone, Default)]")])
    s=read("arena/sim")
    s=s[s.index("fn action_event("):s.index("#[pyclass]",s.index("fn action_event("))]
    s=s.replace("fn action_event(","pub fn action_event(").replace("action: usize)","action: usize, selected_kan: Option<Tile>)")
    s=s.replace("state.ankan_candidates()[0]", "selected_kan.unwrap_or(state.ankan_candidates()[0])")
    s=s.replace("state.kakan_candidates()[0]", "selected_kan.unwrap_or(state.kakan_candidates()[0])")
    s=s.replace("else if cans.can_ankan {","else if cans.can_ankan && selected_kan.is_none_or(|t|state.ankan_candidates().contains(&t)) {")
    write("arena/mod","pub mod board;pub mod result;use crate::{state::PlayerState,mjai::Event,tile::Tile,must_tile,tu8};use anyhow::{Result,Context,ensure,bail};\n"+s)


def _write_cargo_toml(out_dir: Path, gpu_shuffle: bool):
    deps = '''tinyvec={version="1",features=["alloc","rustc_1_57"]}
derivative={version="2",features=["use_core"]}
anyhow={version="1",default-features=false}
'''
    features = "[features]\ndefault=[]\ngpu_shuffle=[]\n"
    if gpu_shuffle:
        deps += '''rand={version="=0.9.5",default-features=false}
rand_chacha={version="=0.9.0",default-features=false}
'''
        features = '[features]\ndefault=["gpu_shuffle"]\ngpu_shuffle=["dep:rand","dep:rand_chacha"]\n'
        deps = deps.replace('rand={', 'rand={optional=true,').replace('rand_chacha={', 'rand_chacha={optional=true,')
    (out_dir / "Cargo.toml").write_text(f'''[package]
name="device_encoder"
edition="2024"
version="0.1.0"
[lib]
crate-type=["cdylib"]
{features}[dependencies]
{deps}[profile.release]
panic="abort"
codegen-units=1
lto=true
''', encoding="utf8")


def build(arch: str = "auto", out: Path = OUT, build_shuffle: bool = True, gpu_shuffle: bool = True) -> Path:
    global OUT
    t0 = time.perf_counter()
    resolved_arch = normalize_arch(arch)
    tag = arch_tag(resolved_arch)
    OUT = Path(out).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    device_sources()
    write("lib", (HERE / "encoder_kernel.rs").read_text(encoding="utf8"))
    cargo = _cargo_bin()
    env = dict(os.environ, RUSTC_BOOTSTRAP="1", RUSTFLAGS="-Awarnings -C target-cpu=sm_80")
    triple = "nvptx64-nvidia-cuda"
    # Cargo links the Rust standard library and all dependencies by LTO before
    # emitting the assembly file. A missing *final* PTX linker is expected on
    # stable Rust installations; the CUDA assembler below performs that step.
    asm = OUT / "target" / triple / "release/deps/device_encoder.s"

    def _compile_rust(use_gpu_shuffle: bool):
        _write_cargo_toml(OUT, gpu_shuffle=use_gpu_shuffle)
        asm.unlink(missing_ok=True)
        res = subprocess.run(
            [cargo, "rustc", "--offline", "--release", "--target", triple, "--lib", "--", "--emit=asm"],
            cwd=OUT, env=env, capture_output=True, text=True,
        )
        ok = (res.returncode == 0) or ("linker `llvm-bitcode-linker` not found" in res.stderr and asm.is_file())
        return ok, res.stderr

    ok, stderr = _compile_rust(gpu_shuffle)
    if not ok and gpu_shuffle:
        print(f"[build_device] gpu_shuffle failed on {triple}, retrying without gpu_shuffle...", flush=True)
        ok, stderr = _compile_rust(False)
    if not ok:
        raise RuntimeError(stderr)

    s = asm.read_bytes()
    s = re.split(rb"(?m)^\s*\.section\s+\.debug", s, maxsplit=1)[0]
    s = re.sub(rb"(?m)^\s*\.(file|loc)\s+[^\n]*", b"", s)
    s = s.replace(b"__nv_expf", b"mj_device_exp").replace(b"memcmp", b"mj_memcmp")
    support = OUT / f"support_{tag}.ptx"
    subprocess.run(
        ["nvcc", "-O2", "-ptx", "-rdc=true", f"-arch={resolved_arch}", HERE / "device_support.cu", "-o", support],
        check=True,
    )
    helpers = support.read_bytes()
    s = re.sub(rb"(?m)^\.version [^\n]+", re.search(rb"(?m)^\.version [^\n]+", helpers)[0], s)
    s = re.sub(rb"(?m)^\.target [^\n]+", b".target " + resolved_arch.encode(), s)
    for name in [b"mj_memcmp", b"mj_device_exp"]:
        s = re.sub(rb"\.extern \.func[^\n]*? " + name + rb"\s*\([^)]*\)\s*;", b"", s)
    s = s.replace(b".address_size 64", b".address_size 64\n" + helpers[helpers.index(b".visible .func"):])
    ptx_out = OUT / f"device_{tag}.ptx"
    ptx_out.write_bytes(s)
    tagged_cubin = OUT / f"device_{tag}.cubin"
    subprocess.run(["ptxas", f"-arch={resolved_arch}", "-O1", ptx_out, "-o", tagged_cubin], check=True)
    # Keep device.cubin in sync for legacy scripts (check_device_branch.py / check_kernel.py)
    shutil.copy2(tagged_cubin, OUT / "device.cubin")
    if build_shuffle:
        try:
            build_wall_shuffle(OUT)
        except Exception as e:  # noqa: BLE001
            print(f"[build_device] warning: wall_shuffle build skipped ({e})", flush=True)
    dt = time.perf_counter() - t0
    print(f"[build_device] built {tagged_cubin} for {resolved_arch} in {dt:.1f}s", flush=True)
    return tagged_cubin


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", default="auto", help="CUDA SM arch (e.g. auto, sm_86, sm_89, sm_120)")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--no-shuffle", action="store_true", help="Skip building wall_shuffle helper binary")
    parser.add_argument("--no-gpu-shuffle", action="store_true", help="Disable in-kernel ChaCha12 shuffle")
    opts = parser.parse_args()
    build(arch=opts.arch, out=opts.out, build_shuffle=not opts.no_shuffle, gpu_shuffle=not opts.no_gpu_shuffle)


if __name__ == "__main__":
    main()
