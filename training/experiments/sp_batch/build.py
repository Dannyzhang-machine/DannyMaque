"""Make an isolated arena extension, retaining the original policy interface."""

import os, sys, shutil, subprocess, argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
WIN = os.name == "nt"
DEFAULT_ROOT = HERE.parents[2] if (HERE.parents[2] / "training/libriichi").is_dir() else Path.home() / "DannyMaque"
ROOT = Path(os.environ.get("MAQUE_ROOT", DEFAULT_ROOT)).resolve()
LIB = ROOT / "training/libriichi"
OUT = HERE / "engine"


def replace(s, old, new):
    if s.count(old) != 1:
        raise ValueError(f"Expected one occurrence: {old[:90]!r}, got {s.count(old)}")
    return s.replace(old, new)


def branch_pipeline(src):
    """Only change the copied crate. The regular training engine retains its scheduler."""
    path = src / "arena/sim.rs"
    s = path.read_text()
    if "fn run_wave(" not in s:
        print("Legacy sim.rs, building Table only. For GPU branches use the matching "
              "PrefixCache version of arena/{board,sim,mod}.rs", file=sys.stderr)
        return
    # Hash is only an index. Include every PlayerState field in equality as well.
    for file, types in (("action", ["ActionCandidate"]), ("player_state", ["PlayerState"]),
                        ("item", ["KawaItem", "Sutehai", "ChiPon"])):
        state = src / f"state/{file}.rs"
        code = state.read_text()
        for ty in types:
            decl = ("pub(super)" if file == "item" else "pub") + f" struct {ty} {{"
            code = replace(code, decl, "#[derive(PartialEq, Eq, Hash)]\n" + decl)
        state.write_text(code)
    # Reuse Job::poll for forced actions, errors, terminal and truncated states.
    # Delay set_scene until we know which requests need an encoding.
    s = replace(s, "fn poll(&mut self, agents:", "fn poll<const DEFER: bool>(&mut self, agents:")
    s = replace(s, "fn set_scenes(&mut self, agents:", "fn set_scenes<const DEFER: bool>(&mut self, agents:")
    s = s.replace("self.set_scenes(agents,", "self.set_scenes::<DEFER>(agents,")
    scene = "agents[idx.agent_idx].set_scene(idx.player_id_idx, ctx.log, state, None)?;"
    s = replace(s, scene, "if !DEFER { " + scene + " }")
    s = replace(s, "job.poll(agents)?;", "job.poll::<false>(agents)?;")
    entry = "fn run_wave(all: &mut [Job], agents: &mut [Box<dyn BatchAgent>]) -> Result<()> {"
    s = replace(s, entry, (HERE / "branch.rs").read_text() + "\n" + entry + """
    if agents.iter().all(|a| a.has_sp()) && std::env::var("SPB_BRANCH").as_deref() != Ok("0") {
        return run_sp_branches(all, agents);
    }
""")
    path.write_text(s)


def generate():
    if OUT.resolve() == LIB.resolve() or OUT.is_symlink():
        raise RuntimeError("must build in a private directory")
    for f in ["Cargo.lock", "Cargo.toml", "build.rs", "LICENSE"]:
        shutil.copy2(LIB / f, OUT / f)
    for sub in ("src", "benches"):
        shutil.copytree(LIB / sub, OUT / sub, dirs_exist_ok=True)
    src = OUT / "src"
    path = src / "algo/shanten.rs"
    path.write_text(path.read_text() + "\n" + (HERE / "shape.rs").read_text())
    dag = (HERE / "dag.rs").read_text()
    path = src / "algo/sp/calc.rs"
    s = path.read_text()
    score = s[s.index("    fn get_score(") :].split("\n}")[0].replace("self.state", "self.st")
    score = score[: score.index("        let (fu, han) = match calc.agari")].replace(
        "Option<[f32; 4]>", "Option<[u32; 2]>"
    )
    score += """
        let (fu,han)=match calc.agari(additional_yakus,num_doras)? {
            Agari::Normal{fu,han}=>(fu,han),
            Agari::Yakuman(n)=>return Some([0x80000000 | is_oya as u32 * 65536 | n as u32,0]),
        };
        let k=if self.sup.is_menzen && self.sup.prefer_riichi {self.sup.dora_indicators.len()}else{0};
        let mut indicators=0u32;
        if k==1{
            for (tid,&count) in self.st.tehai.iter().enumerate(){
                if count!=0 {
                    let visible=self.st.tiles_in_wall[must_tile!(tid).prev().as_usize()] as u32;
                    indicators+=visible<<((count-1)*8);
                }
            }
        }
        Some([fu as u32 | (han as u32)<<8 | (is_oya as u32)<<16 | (k as u32)<<17,indicators])
    }"""
    path.write_text(s + "\n" + replace(dag, "// SCORE_METHOD", score))
    path = src / "algo/sp/mod.rs"
    path.write_text(path.read_text() + "\npub(crate) use calc::SpDag;\n")
    path = src / "state/agent_helper.rs"
    s = path.read_text()
    helper = s[s.index("    pub(super) fn single_player_tables(") :].split(
        "        let mut max_ev_table = sp_calc.calc("
    )[0]
    helper = replace(
        helper,
        "pub(super) fn single_player_tables(&self) -> Result<SinglePlayerTables>",
        "pub(crate) fn batch_dag(&self) -> Result<crate::algo::sp::SpDag>",
    )
    helper = replace(
        helper,
        "ensure!(self.tiles_left >= 4",
        "ensure!(!self.riichi_accepted[0]);\n        ensure!(self.tiles_left >= 4",
    )
    helper += "        sp_calc.make_dag(init_state, can_discard, tsumos_left, cur_shanten)\n    }\n"
    path.write_text(s + "\nimpl PlayerState {\n" + helper + "}\n")
    path = src / "state/obs_repr.rs"
    s = path.read_text()
    s += (HERE / "compact.rs").read_text()
    s = replace(s, "arr: Simple2DArray<34, f32>,", "arr: ObsRows,")
    s = replace(s, "let arr = Simple2DArray::new(shape.0);", "let arr = ObsRows::new(shape.0,compact);")
    s = replace(
        s,
        "fn new(state: &'a PlayerState, version: u32, at_kan_select: bool) -> Self {",
        """fn new(state: &'a PlayerState, version: u32, at_kan_select: bool) -> Self {
        Self::create(state, version, at_kan_select, false)
    }
    fn create(state: &'a PlayerState, version: u32, at_kan_select: bool, compact:bool) -> Self {""",
    )
    s = replace(
        s,
        "fn encode_obs(mut self, stage_gpu: bool)",
        "fn encode_obs(mut self, stage_gpu: bool, dag:bool)",
    )
    s = s.replace(".encode_obs(false)", ".encode_obs(false,false)").replace(
        ".encode_obs(true)", ".encode_obs(true,false)"
    )
    s = replace(
        s,
        "if stage_gpu && !cfg!",
        """if dag {
                self.idx += 2 + 2 * 34 + 2 + 3 * MAX_NUM_TURNS;
            } else if stage_gpu && !cfg!""",
    )
    s += """
impl PlayerState {
    pub(crate) fn encode_dag(&self,kan:bool,skip:bool) -> (Array2<f32>,Array1<bool>) {
        ObsEncoderContext::create(self,4,kan,true).encode_obs(!cpu_sp(),skip)
    }
}

pub(crate) fn cpu_sp()->bool{
    static CPU: std::sync::LazyLock<bool>=std::sync::LazyLock::new(||std::env::var("SPB_CPU").as_deref()==Ok("1"));
    *CPU
}
"""
    path.write_text(s)
    path = src / "agent/mortal.rs"
    s = path.read_text()
    s = "use crate::algo::sp::SpDag;\n" + s
    s = replace(
        s,
        "    gpu_sp: bool,",
        "    gpu_sp: bool,\n    with_dag: bool,\n    verify_sp: bool,\n    launch: bool,\n    pending: Option<PyObject>,",
    )
    s = replace(
        s,
        "struct SyncFields {",
        """struct SyncFields {
    dags:Vec<SpDag>,
    refs:Vec<Option<Array2<f32>>>,""",
    )
    s = replace(
        s,
        "        let size = player_ids.len();",
        """        let (with_dag,verify_sp)=Python::with_gil(|py|->PyResult<_>{
            let o=engine.bind_borrowed(py);
            Ok((o.hasattr("react_sp")?,o.hasattr("verify_sp")? && o.getattr("verify_sp")?.extract::<bool>()?))
        })?;
        ensure!(!with_dag || (actions_only && is_oracle==false && enable_rule_based_agari_guard==false && version==4));
        let size = player_ids.len();""",
    )
    s = replace(
        s, "            batch_len: 0,", "            batch_len: 0, dags:Vec::new(), refs:Vec::new(),"
    )
    s = replace(
        s,
        "            gpu_sp,\n            actions_only,",
        "            gpu_sp, with_dag, verify_sp, launch:false, pending:None,\n            actions_only,",
    )
    s = replace(
        s,
        "        let states_batch = if states_full.len_of",
        """        if self.with_dag {
            let packet = SpDag::pack(&mut sync_fields.dags[..n]);
            let expected=if self.verify_sp {
                let mut refbatch=Array3::<f32>::zeros((n,1012,34));
                for j in 0..n {
                    refbatch.index_axis_mut(Axis(0),j).assign(&sync_fields.refs[j].take().unwrap());
                }
                Some(refbatch)
            }else{None};
            let states=states_full.slice_move(s![..n, .., ..]);
            let masks=masks_full.slice_move(s![..n, ..]);
            let result=Python::with_gil(|py|->Result<PyObject>{
                let args=(PyArray3::from_owned_array(py,states),
                    PyArray2::from_owned_array(py,masks),
                    numpy::PyArray1::from_vec(py,packet),
                    expected.map(|a| PyArray3::from_owned_array(py,a)));
                let method=if self.launch {"launch_sp"} else {"react_sp"};
                Ok(self.engine.bind_borrowed(py).call_method1(method,args)?.unbind())
            })?;
            if self.launch {
                self.pending=Some(result);
            } else {
                self.actions=Python::with_gil(|py|result.extract(py))?;
                ensure!(self.actions.len()==n);
            }
            self.last_eval_elapsed=start.elapsed();
            return Ok(());
        }
        let states_batch = if states_full.len_of""",
    )
    s = replace(
        s,
        "            if sf.batch_len == 0 {",
        """            if sf.batch_len == 0 {
                if self.with_dag {
                    sf.dags.resize_with(max_rows,SpDag::default);
                    if self.verify_sp{sf.refs.resize_with(max_rows,||None);}
                }""",
    )
    s = replace(
        s,
        "        let gpu_sp = self.gpu_sp;",
        """        let gpu_sp = self.gpu_sp;
        let shared=self.with_dag.then(||self.sync_fields.clone());
        let verify=self.verify_sp;""",
    )
    s = replace(
        s,
        "            let encode = |kan| if gpu_sp { state.encode_sp_staging(version, kan) } else { state.encode_obs(version, kan) };",
        """            let encode = |kan,slot:usize| {
                if let Some(ref shared)=shared {
                    let (ready,mask,reference)=state.sp_sample(kan,verify);
                    let mut sf=shared.lock();
                    sf.dags[slot]=ready;
                    if verify {sf.refs[slot]=reference;}
                    (Array2::zeros((0,34)),mask)
                } else if gpu_sp {state.encode_sp_staging(version,kan)} else {state.encode_obs(version,kan)}
            };""",
    )
    s = replace(s, "= encode(true);", "= encode(true,k_idx);")
    s = replace(s, "= encode(false);", "= encode(false,main_slot);")
    s = replace(
        s,
        "let obs_rows = crate::consts::obs_shape(self.version).0;",
        "let obs_rows = if self.with_dag {0} else {crate::consts::obs_shape(self.version).0};",
    )
    s = replace(
        s,
        "let obs_stride = crate::consts::obs_shape(version).0 * 34;",
        "let obs_stride = if self.with_dag {0} else {crate::consts::obs_shape(version).0 * 34};",
    )
    s = replace(
        s,
        "impl BatchAgent for MortalBatchAgent {",
        """impl BatchAgent for MortalBatchAgent {
    fn has_sp(&self)->bool{self.with_dag}
    fn sp_rows(&self)->usize{self.sync_fields.lock().batch_len}
    fn start_sp(&mut self)->Result<()>{
        ensure!(self.pending.is_none());
        self.launch=true;
        self.evaluate()?;
        self.launch=false;
        Ok(())
    }
    fn finish_sp(&mut self)->Result<()> {
        if let Some(cb)=self.pending.take(){
            self.actions=Python::with_gil(|py|->PyResult<_>{cb.call0(py)?.extract(py)})?;
            ensure!(self.actions.len()==self.last_batch_size);
        }
        self.evaluated=true;
        Ok(())
    }
""",
    )
    path.write_text(s)
    path = src / "agent/defs.rs"
    path.write_text(
        replace(
            path.read_text(),
            "pub trait BatchAgent {",
            """pub trait BatchAgent {
    fn has_sp(&self)->bool {false}
    fn sp_rows(&self)->usize {0}
    fn start_sp(&mut self)->Result<()> {unreachable!()}
    fn finish_sp(&mut self)->Result<()> {unreachable!()}""",
        )
    )
    branch_pipeline(src)
    path = src / "arena/game.rs"
    path.write_text(
        replace(
            path.read_text(),
            "        let mut to_remove = vec![];",
            """
        if agents.iter().all(|a|a.has_sp()) && std::env::var("SPB_PIPELINE").as_deref()!=Ok("0") {
"""
            + (HERE / "pipeline.rs").read_text()
            + """
        }
        let mut to_remove = vec![];""",
        )
    )
    path = src / "lib.rs"
    path.write_text(
        replace(
            path.read_text(),
            "    pyo3_log::init();",
            '    pyo3_log::init();\n    m.add("sp_batch_abi",3)?;',
        )
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=["rust", "cuda", "src"])
    p.add_argument("--tag", default="fast")
    args = p.parse_args()
    if not args.tag.replace("_", "").isalnum() or args.tag == "dp3":
        raise ValueError("choose a local alphanumeric extension tag")
    OUT.mkdir(exist_ok=True)
    if args.only != "cuda":
        generate()
        if args.only == "src":
            return
        env = dict(os.environ, PYO3_PYTHON=sys.executable)
        subprocess.run(
            ["cargo", "build", "--lib", "--release", "--offline", "--locked", "-j", "6"],
            cwd=OUT,
            env=env,
            check=True,
        )
        tmp = HERE / (args.tag + ".tmp")
        shutil.copyfile(OUT / "target/release" / ("riichi.dll" if WIN else "libriichi.so"), tmp)
        tmp.replace(HERE / (args.tag + (".pyd" if WIN else ".so")))
    if args.only != "rust":
        args_nv = [
            "nvcc",
            "-std=c++17",
            "-O3",
            "--fmad=false",
            "--prec-div=true",
            "--ftz=false",
            "--shared",
            *(["-Xcompiler=/utf-8", "-gencode=arch=compute_120,code=sm_120"] if WIN else ["-Xcompiler=-fPIC"]),
            "-gencode=arch=compute_86,code=sm_86",
            "-gencode=arch=compute_89,code=sm_89",
            "-gencode=arch=compute_86,code=compute_86",
        ]
        ref = ROOT / "training" / os.getenv("MAQUE_RL", "selfplay_v2_20261119") / "mjselfplay"
        if not (ref / "sp_features.cu").exists():
            ref = ROOT / "training/experiments/gpu_shanten"
        high = (ref / "sp_features.cu").read_text().replace("__nv_bfloat16", "float")
        kernel = HERE / "dp.cu"
        if WIN:
            export = 'extern "C" __declspec(dllexport) int '
            high = high.replace('extern "C" int ', export)
            kernel = OUT / "dp_win.cu"
            kernel.write_text((HERE / "dp.cu").read_text().replace('extern "C" int ', export))
        (OUT / "high.cu").write_text(high)
        import json

        ura = json.loads(
            (LIB / "src/algo/data/uradora_prob_table.txt")
            .read_text()
            .replace("0.,", "0.0,")
            .replace("0.]", "0.0]")
        )
        (OUT / "ura.cuh").write_text(
            "__constant__ float ura[5][13]="
            + json.dumps(ura).replace("[", "{").replace("]", "}")
            + ";\n"
        )
        subprocess.run(
            args_nv
            + [
                "-I",
                str(ref),
                "-I",
                str(OUT),
                str(OUT / "high.cu"),
                str(kernel),
                "-o",
                str(OUT / ("dp.dll" if WIN else "dp.tmp")),
            ],
            cwd=OUT,
            env=dict(os.environ, TMP=str(OUT), TEMP=str(OUT)) if WIN else None,
            check=True,
        )
        (OUT / ("dp.dll" if WIN else "dp.tmp")).replace(HERE / ("dp3.dll" if WIN else "dp3.so"))


if __name__ == "__main__":
    main()
