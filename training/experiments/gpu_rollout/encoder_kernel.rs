#![no_std]
#![feature(abi_ptx, link_llvm_intrinsics, asm_experimental_arch)]
#[macro_use] extern crate alloc;
use core::alloc::{GlobalAlloc,Layout};
use core::ptr;
pub mod macros;
mod algo;
mod arena;
mod chi_type;
mod array;
mod consts;
mod mjai;
mod rankings;
mod state;
mod tile;
mod vec_ops;

unsafe extern "C" {
    fn malloc(n:usize)->*mut u8;
    fn free(p:*mut u8);
    #[link_name="llvm.nvvm.read.ptx.sreg.tid.x"] fn tid()->u32;
    #[link_name="llvm.nvvm.read.ptx.sreg.ctaid.x"] fn block()->u32;
    #[link_name="llvm.nvvm.read.ptx.sreg.ntid.x"] fn width()->u32;
    fn __nv_expf(x:f32)->f32;
}
trait FloatOps {fn exp(self)->Self;}
impl FloatOps for f32 {fn exp(self)->Self {unsafe {__nv_expf(self)}}}
struct Heap;
#[derive(Copy,Clone)]
struct Arena { base:usize, limit:u32, next:u32, free:[u32;22] }
const EMPTY:Arena=Arena{base:0,limit:0,next:16,free:[0;22]};
static mut ARENAS:[Arena;67584]=[EMPTY;67584];
unsafe fn arena()->*mut Arena {
    unsafe { (&raw mut ARENAS).cast::<Arena>().add((block()*width()+tid()+if width()==64 {2048}else{0}) as usize) }
}
unsafe impl GlobalAlloc for Heap {
    unsafe fn alloc(&self,l:Layout)->*mut u8 {
        unsafe {
            let a=&mut *arena();
            let size=l.size().max(16).next_power_of_two();
            let bin=size.trailing_zeros() as usize;
            if a.base!=0 && bin<a.free.len() && l.align()<=16 {
                let head=a.free[bin];
                if head!=0 {
                    let p=(a.base+head as usize) as *mut u8;
                    a.free[bin]=*p.cast::<u32>();
                    return p;
                }
                if size<=a.limit.saturating_sub(a.next) as usize {
                    let p=(a.base+a.next as usize) as *mut u8;
                    a.next+=size as u32;
                    return p;
                }
            }
            malloc(l.size())
        }
    }
    unsafe fn dealloc(&self,p:*mut u8,l:Layout){
        unsafe {
            let a=&mut *arena();
            if (a.base..a.base+a.limit as usize).contains(&(p as usize)) {
                let bin=l.size().max(16).next_power_of_two().trailing_zeros() as usize;
                *p.cast::<u32>()=a.free[bin];
                a.free[bin]=(p as usize-a.base) as u32;
            } else {free(p)}
        }
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn setup_arenas(base:*mut u8,n:u32,bytes:u32) {
    unsafe {
        let i=block()*width()+tid();
        if i<n { *arena()=Arena{base:base.add(i as usize*bytes as usize) as usize,limit:bytes,..EMPTY}; }
    }
}
#[global_allocator] static HEAP:Heap=Heap;
#[panic_handler]
fn panic(_: &core::panic::PanicInfo)->! {unsafe {core::arch::asm!("trap;",options(noreturn))}}

use mjai::Event;
use state::PlayerState;
use tile::Tile;
fn split_sp(s:&PlayerState)->bool {s.splittable()}
fn wanted(t:Tile)->bool {unsafe{width()!=64 || t.deaka().as_usize()==tid() as usize}}
fn tile(v:i32)->Tile {Tile::new_unchecked(if v<0 {37} else {v as u8})}
fn event(e:&[i32])->Option<Event> {
    let actor=e[1] as u8;
    let target=e[2] as u8;
    let pai=tile(e[3]);
    Some(match e[0] {
        1=>Event::Dahai{actor,pai,tsumogiri:e[8]!=0},
        2=>Event::Chi{actor,target,pai,consumed:[tile(e[4]),tile(e[5])]},
        3=>Event::Pon{actor,target,pai,consumed:[tile(e[4]),tile(e[5])]},
        4=>Event::Daiminkan{actor,target,pai,consumed:[tile(e[4]),tile(e[5]),tile(e[6])]},
        5=>Event::Ankan{actor,consumed:[tile(e[4]),tile(e[5]),tile(e[6]),tile(e[7])]},
        6=>Event::Kakan{actor,pai,consumed:[tile(e[4]),tile(e[5]),tile(e[6])]},
        7=>Event::Dora{dora_marker:pai},
        8=>Event::Reach{actor},9=>Event::ReachAccepted{actor},10=>Event::Tsumo{actor,pai},
        _=>return None,
    })
}

use alloc::{boxed::Box,vec::Vec};
use arena::board::{Board,BoardState,SimDraws,Poll};
use mjai::EventExt;
use anyhow::{Result,ensure,bail};

struct Continuation {
    board: BoardState,
    reactions: [EventExt;4],
    seat: usize,
    waiting: bool,
    kan: bool,
    root_seat: usize,
    root_turn: u8,
    max_turns: u32,
    forced: Option<usize>,
    decisions: u32,
}

/// 51-row privileged opponent hand encoding (3 opponents x 17 rows: 4 tehai counts,
/// 3 akas_in_hand, 7 shanten one-hot, 1 shanten/6, 1 waits, 1 at_furiten).
/// Never encodes wall, rinshan, dora, or ura tiles.
#[inline(never)]
fn encode_priv_51_into(board: &BoardState, seat: u8, out: &mut [f32]) {
    out.fill(0.0);
    let states = board.agent_context().player_states;
    let mut idx = 0usize;
    for k in 1..4u8 {
        let state = &states[((seat + k) % 4) as usize];
        for (tile_id, &count) in state.tehai().iter().enumerate() {
            for r in 0..count as usize {
                out[(idx + r) * 34 + tile_id] = 1.0;
            }
        }
        idx += 4;
        for (i, &has) in state.akas_in_hand().iter().enumerate() {
            if has {
                out[(idx + i) * 34..(idx + i + 1) * 34].fill(1.0);
            }
        }
        idx += 3;
        let n = state.shanten().max(0) as usize;
        let r_sh = idx + n.min(6);
        out[r_sh * 34..(r_sh + 1) * 34].fill(1.0);
        idx += 7;
        out[idx * 34..(idx + 1) * 34].fill(n as f32 / 6.0);
        idx += 1;
        for (t, &w) in state.waits().iter().enumerate() {
            if w {
                out[idx * 34 + t] = 1.0;
            }
        }
        idx += 1;
        if state.at_furiten() {
            out[idx * 34..(idx + 1) * 34].fill(1.0);
        }
        idx += 1;
    }
}

impl Continuation {
    #[inline(never)]
    fn start(desc:&[i32], deck:&[i32], h:&[i32], forced_arg:i32, max_turns:u32)->Result<Self> {
        let events:Vec<Event>=h.chunks_exact(9).skip(1).filter_map(event).collect();
        let mut after_kan=false;
        let mut prefix=alloc::collections::VecDeque::new();
        for e in &events {
            match e {
                Event::Tsumo{pai,..}=>{if !after_kan {prefix.push_back(*pai)} after_kan=false;},
                Event::Ankan{..}|Event::Kakan{..}|Event::Daiminkan{..}=>after_kan=true,
                _=>()
            }
        }
        let mut streams:[Vec<Tile>;4]=Default::default();
        for (i,index) in (14..84-prefix.len()).rev().enumerate(){streams[i%4].push(tile(deck[index]));}
        for s in &mut streams{s.reverse();}
        let raw=Board{kyoku:desc[2] as u8,honba:desc[3] as u8,kyotaku:desc[4] as u8,
            scores:core::array::from_fn(|s|desc[5+s]),
            haipai:core::array::from_fn(|s|core::array::from_fn(|j|tile(deck[84+s*13+j]))),
            yama:(14..84).rev().map(|i|tile(deck[i])).collect(),
            rinshan:(10..14).rev().map(|i|tile(deck[i])).collect(),
            dora_indicators:(1..10).step_by(2).map(|i|tile(deck[i])).collect(),
            // BoardState keeps the full ura stack in the same orientation as build_job.
            ura_indicators:(0..9).step_by(2).rev().map(|i|tile(deck[i])).collect()};
        let mut board=raw.into_sim_state(SimDraws{prefix,streams});
        let mut script=events.iter().filter(|e|!matches!(e,Event::Tsumo{..}|Event::Dora{..}|Event::ReachAccepted{..})).peekable();
        let mut reactions=Default::default();
        let root_seat=desc[0] as usize;
        for _ in 0..256 {
            ensure!(matches!(board.poll(core::mem::take(&mut reactions))?,Poll::InGame));
            let ctx=board.agent_context();
            if let Some(&ev)=script.peek() {
                let actor=ev.actor().unwrap() as usize;
                if ctx.player_states[actor].last_cans().can_act() && ctx.player_states[actor].validate_reaction(ev).is_ok() {
                    reactions[actor]=EventExt::no_meta(ev.clone());
                    script.next();
                }
                continue;
            }
            if ctx.log.len()<events.len()+1 {continue;}
            ensure!(ctx.log.len()==events.len()+1 && ctx.log[1..].iter().zip(events.iter()).all(|(a,b)|a.event==*b));
            ensure!(ctx.player_states[root_seat].last_cans().can_act());
            let root_turn=ctx.player_states[root_seat].at_turn();
            let forced=if forced_arg>=0 {Some(forced_arg as usize)} else {None};
            return Ok(Self{board,reactions,seat:0,waiting:false,kan:false,root_seat,root_turn,max_turns,forced,decisions:0});
        }
        bail!("prefix bound exceeded")
    }
    #[inline(never)]
    fn advance(&mut self, answer:usize, obs:&mut [f32], mask:&mut [u8],
               priv51:Option<&mut [f32]>, out:&mut [i32], turns_out:Option<&mut i32>)->Result<()> {
        if self.waiting {
            let s=&self.board.agent_context().player_states[self.seat];
            if answer==42 && !self.kan && s.ankan_candidates().len()+s.kakan_candidates().len()>1 {
                self.kan=true;
                return self.request(obs,mask,out);
            }
            let ev=arena::action_event(s,self.seat as u8,if self.kan {42} else {answer},
                                       if self.kan{Some(tile(answer as i32))}else{None})?;
            self.reactions[self.seat]=EventExt::no_meta(ev);
            self.seat+=1;self.waiting=false;self.kan=false;
        }
        for _ in 0..512 {
            while self.seat<4 {
                let s=&self.board.agent_context().player_states[self.seat];
                let c=s.last_cans();
                if c.can_act() {
                    let forced=if self.seat==self.root_seat{self.forced.take()}else{None};
                    let mut choice=forced;
                    if choice.is_none() {
                        self.decisions+=1;
                        if c.can_discard && !(c.can_riichi||c.can_tsumo_agari||c.can_ankan||c.can_kakan||c.can_ryukyoku) {
                            let options=s.discard_candidates_aka();
                            let mut it=options.iter().enumerate().filter(|(_,v)|**v);
                            let first=it.next().map(|(i,_)|i);
                            if it.next().is_none(){choice=first;}
                        }
                    }
                    if let Some(a)=choice {
                        self.reactions[self.seat]=EventExt::no_meta(arena::action_event(s,self.seat as u8,a,None)?);
                    } else {self.waiting=true;return self.request(obs,mask,out);}
                }
                self.seat+=1;
            }
            if matches!(self.board.poll(core::mem::take(&mut self.reactions))?,Poll::End) {
                let r=self.board.end();
                let root_ps=&self.board.agent_context().player_states[self.root_seat];
                let elapsed=root_ps.at_turn().saturating_sub(self.root_turn) as i32;
                if let Some(t_out)=turns_out { *t_out=elapsed; }
                out[0]=-1;out[1..5].copy_from_slice(&r.scores);
                out[5]=r.kyotaku_left as i32;out[6]=r.has_hora as i32;out[7]=r.can_renchan as i32;
                out[8]=r.has_abortive_ryukyoku as i32;out[9]=self.decisions as i32;
                return Ok(());
            }
            self.seat=0;
            if self.max_turns>0 && self.forced.is_none() {
                let root_ps=&self.board.agent_context().player_states[self.root_seat];
                if root_ps.last_cans().can_act() {
                    let elapsed=root_ps.at_turn().saturating_sub(self.root_turn) as u32;
                    if elapsed>=self.max_turns {
                        self.seat=self.root_seat;
                        self.kan=false;
                        self.waiting=false;
                        self.request(obs,mask,out)?;
                        if let Some(p51)=priv51 {
                            encode_priv_51_into(&self.board,self.root_seat as u8,p51);
                        }
                        let r=self.board.end();
                        out[0]=-4;
                        out[1..5].copy_from_slice(&r.scores);
                        out[5]=elapsed as i32;
                        out[6]=self.decisions as i32;
                        out[7]=r.kyotaku_left as i32;
                        out[8]=0;
                        // out[9] holds split_sp(root_ps) from self.request(...)
                        if let Some(t_out)=turns_out { *t_out=elapsed as i32; }
                        return Ok(());
                    }
                }
            }
        }
        bail!("progress bound exceeded")
    }
    #[inline(never)]
    fn request(&self,obs:&mut[f32], mask:&mut[u8],out:&mut[i32])->Result<()> {
        let s=&self.board.agent_context().player_states[self.seat];
        let (values,m)=s.encode_sp_staging(4,self.kan);
        obs.copy_from_slice(&values);for (dst,src) in mask.iter_mut().zip(m){*dst=src as u8;}
        out[0]=self.seat as i32;out[9]=i32::from(split_sp(s));
        Ok(())
    }
}

/// One lane per possible discard. Each lane owns its recursive search and
/// memo table. There are no CPU callbacks or global locks across candidates.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn sp_candidates(handles:*const usize,n:u32,status:*const i32,
        obs:*mut f32,ranking:*mut f32) {
    unsafe {
        let b=block() as usize;let t=tid() as usize;
        if b>=n as usize || t>=34 {return;}
        let st=*status.add(10*b);
        if (st<0 && st!=-4) || *status.add(10*b+9)==0{return;}
        let ranks=ranking.add((34*b+t)*6);
        *ranks.add(5)=-1.;
        let job=&*(*handles.add(b) as *const Continuation);
        let player=&job.board.agent_context().player_states[job.seat];
        let Some(c)=player.candidate_on_device(t) else {return;};
        let out=obs.add(b*1012*34);
        for tile in &c.required_tiles {
            *out.add((891+if c.shanten_down{34}else{0}+t)*34+tile.tile.deaka().as_usize())=1.;
        }
        for (i,&p) in c.tenpai_probs.iter().take_while(|p|**p>0.).enumerate(){
            *out.add((961+i)*34+t)=p;
            *out.add((978+i)*34+t)=c.win_probs[i];
            *out.add((995+i)*34+t)=c.exp_values[i];
        }
        *ranks=c.exp_values.first().copied().unwrap_or(0.);
        *ranks.add(1)=c.win_probs.first().copied().unwrap_or(0.);
        *ranks.add(2)=c.tenpai_probs.first().copied().unwrap_or(0.);
        *ranks.add(3)=if c.shanten_down{0.}else{1.};
        *ranks.add(4)=c.num_required_tiles as f32;
        *ranks.add(5)=c.tile.as_u8() as f32;
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn sp_finish(n:u32,status:*const i32,obs:*mut f32,ranking:*const f32){
    unsafe {
        let b=block() as usize;let lane=tid() as usize;
        if b>=n as usize || lane>=34 {return;}
        let st=*status.add(10*b);
        if (st<0 && st!=-4) || *status.add(10*b+9)==0{return;}
        let ranks=core::slice::from_raw_parts(ranking.add(34*b*6),34*6);
        let best=|start:usize|{
            (0..34).filter(|t|ranks[t*6+5]>=0.).max_by(|&l,&r|{
                for j in start..5{
                    let comp=ranks[l*6+j].total_cmp(&ranks[r*6+j]);
                    if !comp.is_eq(){return comp;}
                }
                tile(ranks[l*6+5] as i32).cmp_discard_priority(tile(ranks[r*6+5] as i32))
            }).unwrap()
        };
        let ev_best=best(0);let max_ev=ranks[ev_best*6];
        let out=obs.add(b*1012*34+lane);
        *out.add(889*34)=max_ev.clamp(0.,100000.)/100000.;
        *out.add(890*34)=max_ev.clamp(0.,30000.)/30000.;
        *out.add(959*34)=if lane==best(3){1.}else{0.};
        let scale=if max_ev<1.{0.}else{1./max_ev};
        if ranks[ev_best*6+2]>0. {
            for j in 995..1012{let a=out.add(j*34);*a=(*a*scale).min(1.);}
        }else{
            for j in 961..1012{*out.add(j*34)=0.;}
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn start_jobs(desc:*const i32,decks:*const i32,history:*const i32,
        cap:u32,n:u32,forced:*const i32,handles:*mut usize,status:*mut i32) {
    unsafe {
        let i=(block()*width()+tid()) as usize;if i>=n as usize{return;}
        let result=Continuation::start(core::slice::from_raw_parts(desc.add(62*i),62),
            core::slice::from_raw_parts(decks.add(136*i),136),
            core::slice::from_raw_parts(history.add(9*cap as usize*i),9*cap as usize),*forced.add(i),0);
        match result {
            Ok(job)=>{*handles.add(i)=Box::into_raw(Box::new(job)) as usize;*status.add(10*i)=0;}
            Err(_)=>{*handles.add(i)=0;*status.add(10*i)=-2;}
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn start_jobs_truncated(desc:*const i32,decks:*const i32,history:*const i32,
        cap:u32,n:u32,forced:*const i32,max_turns:*const u32,handles:*mut usize,status:*mut i32) {
    unsafe {
        let i=(block()*width()+tid()) as usize;if i>=n as usize{return;}
        let result=Continuation::start(core::slice::from_raw_parts(desc.add(62*i),62),
            core::slice::from_raw_parts(decks.add(136*i),136),
            core::slice::from_raw_parts(history.add(9*cap as usize*i),9*cap as usize),
            *forced.add(i),*max_turns.add(i));
        match result {
            Ok(job)=>{*handles.add(i)=Box::into_raw(Box::new(job)) as usize;*status.add(10*i)=0;}
            Err(_)=>{*handles.add(i)=0;*status.add(10*i)=-2;}
        }
    }
}

#[cfg(feature = "gpu_shuffle")]
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn start_jobs_seeded(desc:*const i32,base_decks:*const i32,
        slots:*const i32,unseen:*const i32,n_unseen:*const u32,seeds:*const u64,
        history:*const i32,cap:u32,n:u32,forced:*const i32,max_turns:*const u32,
        handles:*mut usize,status:*mut i32) {
    use rand::seq::SliceRandom;
    use rand::SeedableRng;
    use rand_chacha::ChaCha12Rng;
    unsafe {
        let i=(block()*width()+tid()) as usize;if i>=n as usize{return;}
        let mut deck=[0i32;136];
        deck.copy_from_slice(core::slice::from_raw_parts(base_decks.add(136*i),136));
        let nu=(*n_unseen.add(i) as usize).min(84);
        let mut pool=[0i32;84];
        pool[..nu].copy_from_slice(core::slice::from_raw_parts(unseen.add(84*i),nu));
        let mut rng=ChaCha12Rng::seed_from_u64(*seeds.add(i));
        pool[..nu].shuffle(&mut rng);
        let sl=core::slice::from_raw_parts(slots.add(84*i),nu);
        for k in 0..nu {
            let idx=sl[k] as usize;
            if idx<136 { deck[idx]=pool[k]; }
        }
        let result=Continuation::start(core::slice::from_raw_parts(desc.add(62*i),62),
            &deck,
            core::slice::from_raw_parts(history.add(9*cap as usize*i),9*cap as usize),
            *forced.add(i),*max_turns.add(i));
        match result {
            Ok(job)=>{*handles.add(i)=Box::into_raw(Box::new(job)) as usize;*status.add(10*i)=0;}
            Err(_)=>{*handles.add(i)=0;*status.add(10*i)=-2;}
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn step_jobs(handles:*mut usize,n:u32,answers:*const i64,
        obs:*mut f32,mask:*mut u8,status:*mut i32) {
    unsafe {
        let i=(block()*width()+tid()) as usize;if i>=n as usize{return;}
        let slot=handles.add(i);if *slot==0{return;}
        let job=*slot as *mut Continuation;
        let out=core::slice::from_raw_parts_mut(status.add(10*i),10);
        if (*job).advance(*answers.add(i) as usize,core::slice::from_raw_parts_mut(obs.add(1012*34*i),1012*34),
                          core::slice::from_raw_parts_mut(mask.add(46*i),46),None,out,None).is_err(){out[0]=-3;}
        if out[0]<0 && out[0]!=-4 {drop(Box::from_raw(job));*slot=0;}
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn step_jobs_truncated(handles:*mut usize,n:u32,answers:*const i64,
        obs:*mut f32,mask:*mut u8,priv51:*mut f32,status:*mut i32,turns_out:*mut i32) {
    unsafe {
        let i=(block()*width()+tid()) as usize;if i>=n as usize{return;}
        let slot=handles.add(i);if *slot==0{return;}
        let job=*slot as *mut Continuation;
        let out=core::slice::from_raw_parts_mut(status.add(10*i),10);
        let p51=core::slice::from_raw_parts_mut(priv51.add(51*34*i),51*34);
        let t_out=&mut *turns_out.add(i);
        if (*job).advance(*answers.add(i) as usize,core::slice::from_raw_parts_mut(obs.add(1012*34*i),1012*34),
                          core::slice::from_raw_parts_mut(mask.add(46*i),46),Some(p51),out,Some(t_out)).is_err(){
            out[0]=-3;
        }
        if out[0]<0 && out[0]!=-4 {drop(Box::from_raw(job));*slot=0;}
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn finish_truncated(handles:*mut usize,n:u32,status:*mut i32) {
    unsafe {
        let i=(block()*width()+tid()) as usize;if i>=n as usize{return;}
        let st=status.add(10*i);
        if *st==-4 {
            *st=-5;
            let slot=handles.add(i);
            if *slot!=0 {
                drop(Box::from_raw(*slot as *mut Continuation));
                *slot=0;
            }
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn encode_priv_51(handles:*const usize,n:u32,seats:*const u32,
        priv51:*mut f32,status:*const i32) {
    unsafe {
        let i=(block()*width()+tid()) as usize;
        if i>=n as usize || *handles.add(i)==0 {return;}
        let st=*status.add(10*i);
        if st<0 && st!=-4 {return;}
        let job=&*(*handles.add(i) as *const Continuation);
        let seat=*seats.add(i) as u8;
        let p51=core::slice::from_raw_parts_mut(priv51.add(51*34*i),51*34);
        encode_priv_51_into(&job.board,seat,p51);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn root_features(handles:*mut usize,n:u32,obs:*mut f32,mask:*mut u8,status:*mut i32){
    unsafe {
        let i=(block()*width()+tid()) as usize;if i>=n as usize || *handles.add(i)==0{return;}
        let job=&mut *(*handles.add(i) as *mut Continuation);
        job.seat=job.root_seat;
        let out=core::slice::from_raw_parts_mut(status.add(10*i),10);
        if job.request(core::slice::from_raw_parts_mut(obs.add(i*1012*34),1012*34),
                       core::slice::from_raw_parts_mut(mask.add(i*46),46),out).is_err(){out[0]=-3;}
    }
}
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn release_jobs(handles:*mut usize,n:u32){
    unsafe {
        let i=(block()*width()+tid()) as usize;
        if i<n as usize && *handles.add(i)!=0{drop(Box::from_raw(*handles.add(i) as *mut Continuation));*handles.add(i)=0;}
    }
}

/// The descriptor contains player, dealer, round, honba, sticks, four scores,
/// first dora and the four starting hands (in absolute seat order).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn encode_history(descriptors:*const i32, history:*const i32,
        capacity:u32, count:u32, obs:*mut f32, masks:*mut u8, errors:*mut u8) {
    unsafe {
        let i=(block()*width()+tid()) as usize;
        if i>=count as usize {return;}
        let desc=core::slice::from_raw_parts(descriptors.add(i*62),62);
        let start=Event::StartKyoku{bakaze:tile(27+desc[2]/4),kyoku:(desc[2]%4+1) as u8,
            oya:desc[1] as u8,honba:desc[3] as u8,kyotaku:desc[4] as u8,
            scores:core::array::from_fn(|s|desc[5+s]),dora_marker:tile(desc[9]),
            tehais:core::array::from_fn(|s|core::array::from_fn(|j|tile(desc[10+s*13+j])))};
        let mut state=PlayerState::new(desc[0] as u8);
        let mut ok=state.update(&start).is_ok();
        let h=core::slice::from_raw_parts(history.add(i*capacity as usize*9),capacity as usize*9);
        for row in h.chunks_exact(9).skip(1) {
            if let Some(ev)=event(row) {
                if state.update(&ev).is_err(){ok=false;break;}
            }
        }
        errors.add(i).write(u8::from(!ok));
        if ok {
            let (features,mask)=state.encode_obs(4,false);
            ptr::copy_nonoverlapping(features.as_ptr(),obs.add(i*1012*34),1012*34);
            for t in 0..46 { masks.add(i*46+t).write(mask[t] as u8); }
        }
    }
}
