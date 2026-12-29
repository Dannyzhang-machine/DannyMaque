"""Build a private table-only adapter. Do not replace shared libriichi or modify the game rules."""
from pathlib import Path
import os,sys,shutil,hashlib,subprocess,json
root=Path(__file__).resolve().parents[2]
src=root/'training/libriichi'
out=root/'explanation/runs/sixway_a_01/native'
dst=out/'crate'
dst.mkdir(parents=True,exist_ok=True)
for sub in ('src','benches'):shutil.copytree(src/sub,dst/sub,dirs_exist_ok=True)
for name in ('Cargo.lock','Cargo.toml','LICENSE','build.rs'):shutil.copy2(src/name,dst/name)
p=dst/'src/agent/mortal.rs'
s=p.read_text()
for old,new in [
('    gpu_sp: bool,','    gpu_sp: bool,\n    sixway: bool,'),
('    batch_len: usize,','    batch_len: usize,\n    owners: Vec<usize>,'),
('            batch_len: 0,','            batch_len: 0,\n            owners: Vec::new(),'),
('        let size = player_ids.len();','''        let sixway = Python::with_gil(|py| engine.bind_borrowed(py).hasattr("sixway_order"))?;
        let size = player_ids.len();'''),
('            gpu_sp,','            gpu_sp,\n            sixway,'),
('            states_full.slice(s![..n, .., ..]).to_owned()', '            states_full.slice_move(s![..n, .., ..])'),
('            masks_full.slice(s![..n, ..]).to_owned()', '            masks_full.slice_move(s![..n, ..])'),
('                sf.kan_action_idxs[index] = Some(s);','                sf.kan_action_idxs[index] = Some(s);\n                if self.sixway { sf.owners.push(index); }'),
('            sf.action_idxs[index] = m_slot;','            sf.action_idxs[index] = m_slot;\n            if self.sixway { sf.owners.push(index); }'),
('                let args = (states, masks, Option::<Vec<PyObject>>::None);','''                let owners = if self.sixway {
                    ensure!(sync_fields.owners.len() == n);
                    Some(mem::take(&mut sync_fields.owners))
                } else { None };
                let args = (states, masks, owners);''')]:
    assert s.count(old)==1,old
    s=s.replace(old,new)
p.write_text(s)
env=dict(os.environ,PYO3_PYTHON=sys.executable,CARGO_PROFILE_RELEASE_LTO='false',
         CARGO_PROFILE_RELEASE_CODEGEN_UNITS='12',CARGO_PROFILE_RELEASE_DEBUG='0')
subprocess.run(['cargo','build','--offline','--locked','--lib','--release','-j','3'],cwd=dst,env=env,check=True)
lib=out/'libriichi.so'
shutil.copyfile(dst/'target/release/libriichi.so',lib)
print('built',lib,hashlib.sha256(lib.read_bytes()).hexdigest())
