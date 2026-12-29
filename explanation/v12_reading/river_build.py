"""Build a separate audit extension from the exact simulator used for human_eval_v1."""
from hand_paths import P,D,sha,load,O
from pathlib import Path
import shutil,subprocess,sys,os,json
out=D/'river_audit';out.mkdir(exist_ok=True)
orig=P/'native'
assert sha(orig/'libriichi.so')==load(O/'config.json')['native_sha']
src=out/'engine'
if not src.exists():
    shutil.copytree(orig/'libriichi_src',src,ignore=shutil.ignore_patterns('target'))
def change(name,old,new):
    f=src/'src/state'/name
    s=(orig/'libriichi_src'/'src/state'/name).read_text()
    assert s.count(old)==1
    f.write_text(s.replace(old,new))
change('agent_helper.rs','    pub(super) fn single_player_tables(&self) -> Result<SinglePlayerTables> {', '''
    pub(super) fn single_player_tables(&self) -> Result<SinglePlayerTables> {
        self.audit_tables(false)
    }
    pub(super) fn audit_tables(&self, widen: bool) -> Result<SinglePlayerTables> {''')
helper=src/'src/state/agent_helper.rs'
s=helper.read_text();assert s.count('calc_shanten_down: false,')==1
helper.write_text(s.replace('calc_shanten_down: false,','calc_shanten_down: widen,'))
change('player_state.rs','    pub fn a_ron(',r'''
    pub fn river_sp(&self, held:Vec<u8>, red:Vec<bool>, wide:bool) -> Result<(Vec<f32>,Vec<f32>,Vec<u8>,usize,i8)> {
        anyhow::ensure!(self.last_cans.can_discard && held.len()==34 && red.len()==3,"bad snapshot");
        let mut st=self.clone();
        for (i,&n) in held.iter().enumerate(){
            st.tiles_seen[i]+=n;
            anyhow::ensure!(st.tiles_seen[i]<=4,"tile count");
        }
        for (i,&r) in red.iter().enumerate(){
            anyhow::ensure!(!r || !st.akas_seen[i],"duplicate red");
            st.akas_seen[i]|=r;
        }
        let left=136-st.tiles_seen.iter().map(|&n|n as usize).sum::<usize>();
        let sh=st.real_time_shanten();
        let table=st.audit_tables(wide)?.max_ev_table;
        let mut ev=vec![0f32;34];let mut win=ev.clone();let mut done=vec![0u8;34];
        for c in table {
            let i=c.tile.deaka().as_usize();
            if !c.exp_values.is_empty(){
                ev[i]=c.exp_values[0];win[i]=c.win_probs[0];done[i]=1;
            }
        }
        Ok((ev,win,done,left,sh))
    }
    pub fn a_ron(''')
cargo=Path.home()/'.cargo/bin/cargo'
env=dict(os.environ,PYO3_PYTHON=sys.executable,CARGO_PROFILE_RELEASE_LTO='false',CARGO_PROFILE_RELEASE_CODEGEN_UNITS='12',CARGO_PROFILE_RELEASE_DEBUG='0')
env['PATH']=str(cargo.parent)+os.pathsep+env['PATH']
with (out/'build.log').open('w') as f:
    rc=subprocess.run([str(cargo),'build','--offline','--locked','--lib','--release','-j','6'],env=env,cwd=src,stdout=f,stderr=subprocess.STDOUT)
print((out/'build.log').read_text()[-1400:])
rc.check_returncode()
shutil.copy2(src/'target/release/libriichi.so',out/'libriichi.so')
(out/'build.json').write_text(json.dumps(dict(native=sha(out/'libriichi.so'),builder=sha(Path(__file__)),base=sha(orig/'libriichi.so'),sources={str(x.relative_to(src)):sha(x) for x in src.rglob('*.rs') if 'target' not in x.parts}),indent=2))
