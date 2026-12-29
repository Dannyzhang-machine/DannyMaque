"""Build a private copy of the project simulator. Never overwrite its default extension."""
import sys,os,subprocess,shutil
from pathlib import Path
base=Path(__file__).resolve().parents[2]
out=base/'explanation/runs/a_20261221/native'
src=out/'libriichi_src'
src.mkdir(parents=True,exist_ok=True)
original=base/'training/libriichi'
for name in ('build.rs','Cargo.toml','Cargo.lock','LICENSE'):
    shutil.copy2(original/name,src/name)
for name in ('benches','src'):
    shutil.copytree(original/name,src/name,dirs_exist_ok=True)
def edit(name,needle,repl):
    p=src/name
    s=p.read_text(encoding='utf8')
    assert s.count(needle)==1,(name,needle)
    p.write_text(s.replace(needle,repl),encoding='utf8')
edit('src/state/player_state.rs','    /// Returns an '+chr(96)+'ActionCandidate'+chr(96)+'.',r'''
    // Counterfactual ron for each possible discard (red fives distinguished).
    // No future wall, ura, deposits, honba or responsibility transfer in this
    // label. Match settlement itself remains untouched.
    pub fn a_ron(&self, actor:u8, legal:Vec<u8>) -> Result<Vec<i32>> {
        use crate::mjai::Event;
        let mut pay=vec![0i32;37];
        if self.at_furiten || !self.waits.iter().any(|&w|w) {return Ok(pay);}
        for tid in legal {
            let pai=Tile::try_from(tid).unwrap();
            if !self.waits[pai.deaka().as_usize()] {continue}
            let mut test=self.clone();
            if test.update(&Event::Dahai{actor,pai,tsumogiri:false})?.can_ron_agari {
                pay[tid as usize]=test.agari_points(true,&[])?.ron;
            }
        }
        Ok(pay)
    }

    /// Returns an ActionCandidate.''')
edit('src/arena/board.rs','    pub fn encode_oracle_obs',r'''
    // Only forward three seat-wise vectors of immediate payments. Do not
    // send any ordered wall, ura, or future observation to the Python engine.
    pub fn a_costs(&self, actor:u8) -> Array2<f32> {
        let mut v=Array2::zeros((3,37));
        let me=&self.player_states[actor as usize];
        if me.last_cans().can_discard {
            let hand=me.tehai();
            let red=me.akas_in_hand();
            let legal:Vec<u8>=(0..37u8).filter(|&k|{
                if k>=34 {return red[(k-34) as usize];}
                let n=hand[k as usize];
                n>0 && !(k<27 && k%9==4 && n==1 && red[k as usize/9])
            }).collect();
            for j in 0..3 {
                let target=&self.player_states[(actor as usize+j+1)%4];
                let p=target.a_ron(actor,legal.clone()).expect("A ron label");
                for k in 0..37 {v[[j,k]]=p[k] as f32;}
            }
        }
        v
    }
    pub fn encode_oracle_obs''')
edit('src/arena/game.rs','|ver| self.board.encode_oracle_obs(player_id as u8, ver)','|_| self.board.a_costs(player_id as u8)')
env=dict(os.environ,PYO3_PYTHON=sys.executable,CARGO_PROFILE_RELEASE_LTO='false',CARGO_PROFILE_RELEASE_CODEGEN_UNITS='12',CARGO_PROFILE_RELEASE_DEBUG='0')
cargo=Path.home()/'.cargo/bin'/('cargo.exe' if os.name=='nt' else 'cargo')
env['PATH']=str(cargo.parent)+os.pathsep+env['PATH']
subprocess.run([str(cargo),'build','--offline','--locked','--lib','--release','-j','4'],env=env,cwd=src,check=True)
dest=out/('libriichi.pyd' if os.name=='nt' else 'libriichi.so')
shutil.copy2(src/'target/release'/('riichi.dll' if os.name=='nt' else 'libriichi.so'),dest)
print('built',dest)
