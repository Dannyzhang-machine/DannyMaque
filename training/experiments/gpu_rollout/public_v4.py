"""Build the public-history part of Mortal v4 on device from public events.

The history consists of kind, actor, target, tile, four consumed tiles and
tsumogiri. Only exposed tiles are stored in the history.
"""
import jax
import jax.numpy as j

DISCARD, CHI, PON, OPEN_KAN, CLOSED_KAN, ADDED_KAN, DORA, REACH, ACCEPT, DRAW = range(1, 11)
DEAKA = j.array([*range(34), 4, 13, 22, 34])
DORA_OF = j.array([1,2,3,4,5,6,7,8,0,10,11,12,13,14,15,16,17,9,
                   19,20,21,22,23,24,25,26,18,28,29,30,27,32,33,31,34])


def deaka(tile):
    return DEAKA[j.where(tile >= 0, tile, 37)]


def public_rows(state, events):
    k, actor, target, tile = events[:, :4].T
    consumed, tsumogiri = events[:,4:8], events[:,8].astype(bool)
    t = j.arange(len(events))
    tiles = j.arange(34)
    p = state.current_player.astype(j.int32)
    r = state.round_state
    seats = (p + j.arange(4)) % 4
    hand = state.players.hand[p].astype(j.int32)
    red = state.players.hand_with_red[p,34:] > 0
    scores = r.score * 100
    discard = k == DISCARD
    call = (k == CHI) | (k == PON)
    meld = call | (k == OPEN_KAN)
    kan = (k >= OPEN_KAN) & (k <= ADDED_KAN)
    physical = deaka(tile)
    onehot = tiles == physical[:,None]
    exposed_indicator = k == DORA
    dora_ids = DORA_OF[physical]
    indicator_dora = (tiles == dora_ids[:,None]) & exposed_indicator[:,None]
    dora = indicator_dora.sum(axis=0)
    dora_at_discard = (j.cumsum(indicator_dora,axis=0) * onehot).sum(axis=1) > 0
    reach_pending = j.cumsum(((k==REACH).astype(int)-(k==ACCEPT).astype(int))[:,None] *
                             (actor[:,None]==j.arange(4)),axis=0)
    reach_discard = reach_pending[t, actor.clip(0,3)] > 0
    def previous(condition):
        return jax.lax.associative_scan(j.maximum,j.where(condition,t,-1))
    last_discard = previous(discard)
    previous_discard = j.concatenate((j.array([-1]),last_discard[:-1]))
    last_call = previous(call)
    active_call = last_call > previous_discard
    cp = deaka(consumed[last_call.clip(0),:2])
    low = (tiles==cp.min(axis=1)[:,None]) & active_call[:,None]
    high = (tiles==cp.max(axis=1)[:,None]) & active_call[:,None]
    kan_tile = j.where(k==CLOSED_KAN,deaka(consumed[:,0]),physical)
    kan_events = kan[:,None] & (tiles==kan_tile[:,None])
    last_kan = jax.lax.associative_scan(j.maximum,j.where(kan_events,t[:,None],-1),axis=0)
    kan_features = last_kan > previous_discard[:,None]

    def const(x):
        return j.broadcast_to(j.asarray(x).reshape(-1,1),(j.asarray(x).size,34))
    def oh(x):
        return j.asarray(x).reshape(-1,1)==tiles
    def grouped(count, akas):
        return j.concatenate((count[None,:]>j.arange(4)[:,None],const(akas)))
    rank = ((scores > scores[p]) | ((scores==scores[p]) & (j.arange(4)<p))).sum()
    rows = [hand[None,:]>j.arange(4)[:,None], const(red),
            const(j.stack((j.clip(scores[seats]/100000,0,1),j.clip(scores[seats]/30000,0,1)),axis=1)),
            const(j.arange(4)==rank),const(j.arange(4)==r.round%4),
            const(j.array([r.honba,r.kyotaku]).clip(0,10)/10),
            oh(27+r.round//4),oh(27+(p-r.dealer)%4),const((j.minimum(r.round//4,1)*4+r.round%4)/7),
            grouped((onehot & exposed_indicator[:,None]).sum(0),
                    ((tile[:,None]==j.arange(34,37)) & exposed_indicator[:,None]).any(0))]
    skip = ((k==PON)|(k==OPEN_KAN))[:,None] & (((seats-target[:,None])%4)>0) & (
        ((seats-target[:,None])%4)<((actor-target)%4)[:,None])
    by_seat = discard[:,None] & (actor[:,None]==seats)
    pad = j.arange(4) < (r.dealer-p)%4
    positions = j.cumsum(skip | by_seat,axis=0) + pad - 1
    lengths = positions[-1]+1
    decay = j.exp(-0.2*(lengths.max()-1-positions).astype(j.float32))
    overviews, last_tedashi, last_riichi = [],[],[]
    for rel in range(4):
        mine = by_seat[:,rel]
        wanted = j.concatenate((j.arange(6),lengths[rel]-1-j.arange(18)))
        matches = mine[None,:] & (positions[:,rel][None,:]==wanted[:,None])
        pos = j.argmax(matches,axis=1)
        valid = matches.any(axis=1)
        item = [kan_features[pos],onehot[pos],const(tile[pos]>=34),const(dora_at_discard[pos])]
        if rel:
            item = [low[pos],high[pos],*item,const(~tsumogiri[pos]),const(reach_discard[pos])]
        rows.append((j.stack(item,axis=1) & valid[:,None,None]).reshape(-1,34))
        kinds = [mine] if rel==0 else [mine,mine & ~tsumogiri,mine & reach_discard]
        for subset in kinds:
            rows.append(j.max(j.where(onehot & subset[:,None], decay[:,rel,None],0),axis=0)[None,:])
        overviews.append(grouped((onehot & mine[:,None]).sum(0),
                                 ((tile[:,None]==j.arange(34,37)) & mine[:,None]).any(0)))
        if rel:
            for cond,group in ((~tsumogiri,last_tedashi),(reach_discard,last_riichi)):
                last = j.max(j.where(mine & cond,t,-1))
                group.append(j.concatenate((onehot[last,None,:],const(tile[last]>=34),
                                            const(dora_at_discard[last]))) & (last>=0))
    # Every called discard remains visible in the river. Only the consumed
    # tiles add newly exposed copies when reconstructing visibility.
    base = (deaka(consumed)[:,:,None]==tiles).sum(1)
    exposed = j.where((meld | (k==CLOSED_KAN))[:,None],base,0) + ((k==ADDED_KAN)[:,None] & onehot)
    seen = hand + (onehot & (discard | exposed_indicator)[:,None]).sum(0) + exposed.sum(0)
    red_ids = j.arange(34,37)
    cr = (consumed[:,:,None]==red_ids).sum(1)
    red_events = ((tile[:,None]==red_ids) & (discard | exposed_indicator | (k==ADDED_KAN))[:,None])
    seen_red = red.sum() + red_events.sum() + (cr * (meld | (k==CLOSED_KAN))[:,None]).sum()
    full = exposed + (meld[:,None] & onehot)
    red_owned = ((cr.sum(1)*(meld | (k==CLOSED_KAN))) +
                 ((meld | (k==ADDED_KAN)) & (tile>=34)))
    meld_scores = (full * dora).sum(1) + red_owned
    owned = ((seats[:,None]==actor) * meld_scores).sum(1).at[0].add((hand*dora).sum()+red.sum())
    unseen = exposed_indicator.sum()*4+3 - (seen*dora).sum()-seen_red
    rows += [const((70-(k==DRAW).sum())/69),const(owned.clip(0,12)/12),const(unseen.clip(0,23)/23),
             *overviews]
    ankans = []
    for seat in range(4):
        mine = actor==seats[seat]
        meld_slot = j.cumsum(mine & meld)-1
        for slot in range(4):
            pick = mine & meld & (meld_slot==slot)
            counts = (pick[:,None]*full).sum(0)
            added = mine & (k==ADDED_KAN) & j.any(onehot & (counts==3),axis=1)
            counts += (added[:,None]*onehot).sum(0)
            rows += [counts[None,:]>j.arange(4)[:,None],const(j.any((pick | added) & (red_owned>0)))]
        ankans.append(j.any((mine & (k==CLOSED_KAN))[:,None] & (kan_tile[:,None]==tiles),axis=0)[None,:])
    rows.extend([*ankans,seen[None,:]/4,*last_tedashi,*last_riichi])
    for kind in (REACH,ACCEPT):
        rows.append(const(j.any((actor[None,:]==seats[1:,None]) & (k==kind),axis=1)))
    return j.concatenate(rows,axis=0).astype(j.float32)
