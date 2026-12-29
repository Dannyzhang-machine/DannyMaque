"""给回放扩展加标签 ron_points [B, 3, 34]：轮到自己打牌时，打出这张会不会被这家荣和、荣和多少点（不含里宝和本场）。
0 = 不会，-1 = 不适用（不是自己打牌，或场上已见四张）。做法是把这张牌假打给听牌的对手，由规则代码判断，所以役和振听都算在内。
用法：python patch_rs.py <复制出来的 value 目录>，不改原目录。"""
import sys
from pathlib import Path
V = Path(sys.argv[1])
def edit(path, pairs):
    t = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    for a, b in pairs:
        assert t.count(a) == 1, (path.name, a, t.count(a)); t = t.replace(a, b)
    path.write_text(t, encoding="utf-8", newline="\n")
edit(V / "mjvalue_rs/Cargo.toml", [("../../../external/libriichi", "../../../../external/libriichi")])
edit(V / "scripts/build_rust.sh", [("cd ../.. && pwd", "cd ../../.. && pwd")])
edit(V / "mjvalue_rs/src/game.rs", [
    ("    pub oracle: Vec<u16>, // f16 位模式，[51*34]；未请求时为空\n", "    pub oracle: Vec<u16>, // f16 位模式，[51*34]；未请求时为空\n    pub ron: Vec<i32>, // [3*34]，见 ron_points；未请求时为空\n"),
    ("    event_idx: u32,\n    oracle: Vec<u16>,\n}", "    event_idx: u32,\n    oracle: Vec<u16>,\n    ron: Vec<i32>,\n}\n\n"
     "/// 轮到 seat 打牌时，打出每种牌会被三家各荣和多少点。0 = 不会，-1 = 不适用。\n"
     "fn ron_points(states: &[PlayerState; 4], seat: u8, cans: &ActionCandidate) -> Vec<i32> {\n"
     "    if !cans.can_discard {\n        return vec![-1; 3 * OBS_TILES];\n    }\n    let mut out = vec![0; 3 * OBS_TILES];\n"
     "    for k in 1..4u8 {\n        let opp = &states[((seat + k) % 4) as usize];\n        if opp.shanten() != 0 {\n            continue;\n        }\n"
     "        for (t, &w) in opp.waits().iter().enumerate() {\n            if !w {\n                continue;\n            }\n"
     "            let Ok(pai) = Tile::try_from(t as u8) else { continue };\n            let mut st = opp.clone();\n"
     "            out[(k as usize - 1) * OBS_TILES + t] = match st.update(&Event::Dahai { actor: seat, pai, tsumogiri: false }) {\n"
     "                Ok(c) if c.can_ron_agari => st.agari_points(true, &[]).map_or(-1, |p| p.ron),\n                Ok(_) => 0,\n                Err(_) => -1,\n            };\n        }\n    }\n    out\n}"),
    ("                oracle: c.oracle,\n", "                oracle: c.oracle,\n                ron: c.ron,\n"),
    ("                oracle: if opts.with_oracle { encode_oracle(&states, seat) } else { Vec::new() },\n",
     "                oracle: if opts.with_oracle { encode_oracle(&states, seat) } else { Vec::new() },\n                ron: if opts.with_oracle { ron_points(&states, seat, &cans) } else { Vec::new() },\n")])
edit(V / "mjvalue_rs/src/lib.rs", [
    ("    let mut mask = Vec::with_capacity(b * game::ACTION_SPACE);\n",
     "    if batch.iter().all(|s| s.ron.len() == 3 * OBS_TILES) && !batch.is_empty() {\n        let ron: Vec<i32> = batch.iter().flat_map(|s| s.ron.iter().copied()).collect();\n"
     "        d.set_item(\"ron_points\", PyArray1::from_vec(py, ron).reshape([b, 3, OBS_TILES])?)?;\n    }\n    let mut mask = Vec::with_capacity(b * game::ACTION_SPACE);\n")])
edit(V / "mjvalue/data.py", [("    if \"traj\" in raw:\n", "    if \"ron_points\" in raw:\n        out[\"ron\"] = torch.from_numpy(raw[\"ron_points\"])\n    if \"traj\" in raw:\n")])
