#!/usr/bin/env python3
"""Build Stage 2 Executable SDPO + DAPO Task Bank (`sdpo_task_bank.jsonl`) for Dio-30b-Unleashed v3.

Zero eval contamination (cross-checked against ALL 27 tasks in `h2h`, `h2h_hard`,
`eval_gamedev_suite`, `voxel_city`, and `voxel_world`), AND strictly disjoint from
the Stage 1 QAD held-out validation splits!

Produces ~460 real executable tasks across 8 verifiable domains:
  1. `python_exec`    (~200 MBPP+ sanitized Python algorithmic tasks with real `test_code`)
  2. `threejs_chrome` (36 diverse standalone Three.js r147 3D scenes -> real Headless Chrome CDP!)
  3. `webgl_chrome`   (24 diverse pure raw WebGL/WebGL2 3D scenes -> real Headless Chrome CDP!)
  4. `rust_exec`      (28 Rust systems/game-math modules with real `#[test]` harnesses -> real `rustc --test`!)
  5. `wgsl_shader`    (24 WebGPU WGSL fragment/compute/vertex shaders -> strict WGSL verifier)
  6. `godot4_gdscript`/ `godot4_shader` (24 Godot 4 tasks -> strict Godot 4 verifier)
  7. `roblox_luau`    (20 `--!strict` Roblox Luau server/gameplay scripts)
  8. `blender_bpy`    (20 Blender 4.x `bpy`/`bmesh` procedural modeling tasks)
  9. `math_exact`     (80 exact-answer math tasks)
"""
from __future__ import annotations

import gzip
import json
import os
import random
import tarfile
from collections import Counter

from build_corpus import build_eval_ngrams, is_contaminated

OUT_ROOT = "data/glimmer-v8-qad"
OUT_PATH = os.path.join(OUT_ROOT, "sdpo_task_bank.jsonl")
CODE_BANK = "data/glimmer-v7-onpolicy/code_prompt_bank.json"
MATH_BANK = "data/glimmer-v7-onpolicy/math_prompt_bank.json"
QAD_TAR = os.path.join(OUT_ROOT, "dio-v3-qad-pack.tar")


THREEJS_THEMES = [
    ("lighthouse_cliff", "a coastal cliffside lighthouse with rotating lantern beam, rocky headland, ocean waves, and instanced sea gulls"),
    ("suspension_bridge", "a twilight suspension bridge spanning a river canyon with twin steel towers, catenary cables, deck lamps, and moving traffic blocks"),
    ("orbital_ring", "a sunlit orbital space station ring with docking spokes, solar array wings, starfield backdrop, and slowly rotating habitat modules"),
    ("medieval_keep", "a sunlit stone medieval hilltop fortress with crenellated curtain walls, corner watchtowers, banner flags, and courtyard timber roofs"),
    ("coral_reef", "an underwater sunlit coral reef canyon with instanced branching corals, drifting fish shoals, caustics-tinted seafloor, and rising bubbles"),
    ("crystal_cavern", "a bioluminescent subterranean crystal cavern with faceted glowing quartz clusters, stalactites, dark basalt floor, and point lights"),
    ("wind_island", "a floating sky island archipelago with spinning wind turbines, wooden bridges, layered cliff strata, and drifting volumetric cloud clusters"),
    ("japanese_garden", "a serene Japanese pagoda garden with arched crimson footbridge, koi pond plane, stone lanterns, and instanced cherry blossom trees"),
    ("canyon_viaduct", "a red-rock desert canyon with multi-arch stone viaduct, winding river bed, mesa plateaus, and an animated locomotive train"),
    ("alpine_lodge", "a snowy alpine mountain ridge with A-frame timber ski lodges, instanced pine forest, glowing cabin windows, and falling snow particles"),
    ("clocktower_plaza", "a brass steampunk clocktower courtyard with interlocking rotating gears, arched colonnade, cobblestones, and warm lantern lighting"),
    ("solar_observatory", "a desert astronomical observatory dome with open slit telescope, tracking parabolic dishes, access road, and twilight sky gradient"),
    ("submarine_dock", "an industrial drydock harbor bay with gantry cranes, concrete piers, a surfaced hull silhouette, beacon lights, and rippling water"),
    ("desert_oasis", "a golden sand-dune desert oasis with palm tree grove, reflective lagoon pool, terraced adobe market stalls, and sunset directional light"),
    ("greenhouse_dome", "a geodesic glass botanical conservatory with steel ribs, raised stone planters, lush tiered foliage meshes, and warm sunbeams"),
    ("volcanic_caldera", "an active volcanic basalt caldera with glowing magma fissures, obsidian spires, rising ember particles, and dramatic rim lighting"),
    ("arctic_station", "an Antarctic polar research outpost with elevated geodesic pods, radar mast, snowcats, wind-sculpted ice ridges, and aurora sky"),
    ("canal_venice", "a European canal waterway with stepped plaster facades, arched stone footbridges, mooring poles, boats, and warm evening reflections"),
    ("mayan_temple", "a jungle stepped stone pyramid temple with grand central staircase, braziers, towering instanced canopy trees, and atmospheric fog"),
    ("monorail_hub", "a futuristic elevated transit station with curved cantilevered canopy, twin guideways, gliding monorail cars, and plaza benches"),
    ("windmill_valley", "a rolling green hillside valley with spinning Dutch timber windmills, stone fence rows, wheat patches, and dirt farm lanes"),
    ("ancient_aqueduct", "a terraced Roman-style multi-tier stone aqueduct crossing an olive grove valley under golden Mediterranean afternoon light"),
    ("shipyard_gantry", "a coastal container terminal with rail-mounted crane gantries, stacked multicolored cargo containers via InstancedMesh, and tugboats"),
    ("canyon_dam", "a hydroelectric concrete arch dam wedged between steep granite walls, spillway mist particles, reservoir lake, and transmission pylons"),
    ("bamboo_shrine", "a misty mountain bamboo grove with vermilion torii gates climbing a stone stairway, mossy boulders, and filtered directional sunlight"),
    ("amphitheater", "a classical circular stone amphitheater with tiered seating rings, perimeter colonnade arches, central arena stage, and olive trees"),
    ("radio_array", "a high-altitude desert radio telescope array of 25 synchronized parabolic dish antennas mounted on instanced concrete pads"),
    ("mining_quarry", "a terraced open-pit quarry mine with stepped excavation benches, conveyor truss bridges, haul trucks, and floodlight towers"),
    ("fishing_pier", "a weathered timber boardwalk pier stretching over gentle waves with wooden pilings, boathouse shack, string lanterns, and moored skiffs"),
    ("ice_cathedral", "a frozen glacial ice-pillar cathedral with translucent pale-blue arches, crystalline floor reflections, and hovering snow motes"),
    ("treehouse_canopy", "a giant redwood canopy village with suspended rope bridges, wooden platforms wrapping massive trunks, and lantern glows"),
    ("spaceport_pad", "a lunar crater launchpad complex with blast deflectors, gantry umbilical tower, parked lander craft, rover tracks, and Earthrise"),
    ("vineyard_terrace", "a sunlit terraced hillside vineyard with neat instanced trellis rows, stone winery villa, cypress trees, and warm late-day shadows"),
    ("waterwheel_mill", "a forested creek timber watermill with turning wooden paddle wheel, wooden flume trough, stone bridge, and mossy boulders"),
    ("neon_arcade_alley", "a rain-slicked twilight pedestrian alleyway with glowing signboard geometry, overhead cable spans, vending booths, and wet specular ground"),
    ("floating_market", "a river delta wooden market with instanced colorful awning boats, riverside stilt stalls, hanging lanterns, and gently bobbing hulls"),
]

WEBGL_THEMES = [
    ("lit_torus_knot", "a smoothly shaded 3D procedural torus mesh with vertex normals, directional + ambient Phong lighting, and smooth orbital rotation"),
    ("terrain_heightfield", "a procedurally generated 3D mountain heightfield grid with elevation-based snow/rock/grass coloring and directional sun shading"),
    ("spinning_icosahedron", "a faceted low-poly 3D geodesic sphere floating above a lit checkerboard ground plane with dynamic orbiting point lighting"),
    ("ocean_wave_mesh", "an animated 3D sine-wave ocean surface grid with real-time vertex displacement, computed wave normals, and specular sun glints"),
    ("crystal_obelisk", "a cluster of rotating 3D hexagonal crystal spires with metallic rim lighting and depth-tested ground reflections"),
    ("orbital_orrery", "a 3D mechanical solar system orrery with glowing central sun, orbiting planets, tilted rings, and circular orbital path lines"),
    ("pyramid_valley", "three lit 3D stone pyramids over a rippled desert plane with warm sunset lighting and slowly orbiting perspective camera"),
    ("procedural_archway", "a 3D architectural vaulted colonnade of lit pillars and overhead lintels rendered with perspective projection and depth testing"),
    ("helix_sculpture", "a double-helix 3D geometric ribbon sculpture composed of indexed triangles with iridescent normal-mapped shading"),
    ("wireframe_radar", "a 3D holographic terrain mesh rendered with dual solid-shaded triangles and glowing contour highlights over a grid"),
    ("floating_monoliths", "a ring of levitating dark stone monoliths bobbing vertically around a glowing energy core with animated lighting"),
    ("cube_matrix", "a 3D animated 5x5x5 wave lattice of shaded cubes undulating sinusoidally with hue-shifted per-vertex colors"),
    ("planet_atmosphere", "a procedural 3D textured-in-shader planet sphere with continents, oceans, cloud bands, and Fresnel atmospheric limb glow"),
    ("canyon_flyover", "a continuous forward-scrolling 3D procedural canyon terrain mesh with depth fog and banded geological strata colors"),
    ("lighthouse_beacon", "a 3D coastal tower with sweeping light cone over a dark undulating water plane rendered purely in WebGL"),
    ("stained_prism", "a rotating 3D multifaceted glass prism casting spectral RGB gradient shading across a lit gallery floor"),
    ("gear_mechanism", "three interlocking 3D extruded toothed gears rotating in synchronized opposite directions with metallic Blinn-Phong lighting"),
    ("abstract_ribbon", "a flowing 3D parametric Möbius-strip ribbon with smooth two-sided normal lighting and vibrant gradient shader"),
    ("castle_turrets", "a 3D fortress silhouette built from combined cylinder towers, cone roofs, and wall boxes rendered with directional shadows"),
    ("aurora_peaks", "a dark jagged 3D alpine mountain range beneath an animated multi-layered procedural shader aurora curtain"),
    ("subway_tunnel", "an infinite-feeling 3D cylindrical tiled tunnel with receding overhead ring lights and perspective motion"),
    ("fractal_menger", "a 3D recursive geometric cube-arch sculpture rotating under crisp three-point Phong lighting"),
    ("windmill_hill", "a 3D hillside with a tower and four smoothly rotating sail blades rendered via hierarchical matrix transforms"),
    ("synthwave_grid", "a retro 3D perspective glowing valley grid with sunset horizon gradient and undulating side mountain meshes"),
]

RUST_TASKS = [
    ("ring_buffer", "Write a generic fixed-capacity Rust ring buffer `pub struct RingBuffer<T, const N: usize>` with `new()`, `push(&mut self, val: T) -> Result<(), T>`, `pop(&mut self) -> Option<T>`, `len(&self) -> usize`, and `is_empty(&self) -> bool`.",
     "#[test] fn test_ring() { let mut r: RingBuffer<i32, 2> = RingBuffer::new(); assert!(r.is_empty()); assert!(r.push(10).is_ok()); assert!(r.push(20).is_ok()); assert_eq!(r.push(30), Err(30)); assert_eq!(r.pop(), Some(10)); assert!(r.push(30).is_ok()); assert_eq!(r.pop(), Some(20)); assert_eq!(r.pop(), Some(30)); assert_eq!(r.pop(), None); }"),
    ("ray_aabb", "Write a Rust 3D slab-method ray-AABB intersection function `pub fn ray_aabb(origin: [f32; 3], dir: [f32; 3], bmin: [f32; 3], bmax: [f32; 3]) -> Option<(f32, f32)>` handling zero direction components cleanly (no NaN) and returning `Some((tmin.max(0.0), tmax))` when `tmax >= tmin.max(0.0)`.",
     "#[test] fn test_ray_aabb() { let hit = ray_aabb([0.0,0.0,-5.0], [0.0,0.0,1.0], [-1.0,-1.0,-1.0], [1.0,1.0,1.0]); assert!(hit.is_some()); let (t0,t1)=hit.unwrap(); assert!((t0-4.0).abs()<1e-4 && (t1-6.0).abs()<1e-4); assert!(ray_aabb([5.0,0.0,-5.0], [0.0,0.0,1.0], [-1.0,-1.0,-1.0], [1.0,1.0,1.0]).is_none()); }"),
    ("quat_slerp", "Write a Rust quaternion struct `pub struct Quat { pub x: f32, pub y: f32, pub z: f32, pub w: f32 }` with `normalize(&self) -> Self`, `dot(&self, o: &Self) -> f32`, and shortest-path `slerp(a: Quat, b: Quat, t: f32) -> Quat` handling negative dot product and near-parallel nlerp fallback.",
     "#[test] fn test_quat() { let id = Quat{x:0.0,y:0.0,z:0.0,w:1.0}; let q90 = Quat{x:0.0,y:(std::f32::consts::FRAC_PI_4).sin(),z:0.0,w:(std::f32::consts::FRAC_PI_4).cos()}; let mid = Quat::slerp(id, q90, 0.5); let len = (mid.x*mid.x+mid.y*mid.y+mid.z*mid.z+mid.w*mid.w).sqrt(); assert!((len-1.0).abs()<1e-4); assert!((mid.y - (std::f32::consts::FRAC_PI_8).sin()).abs()<1e-3); }"),
    ("sparse_set", "Write a Rust ECS `pub struct SparseSet<T>` storing `dense: Vec<T>`, `entities: Vec<usize>`, and `sparse: Vec<Option<usize>>` with O(1) `insert(&mut self, entity: usize, val: T)`, `get(&self, entity: usize) -> Option<&T>`, `remove(&mut self, entity: usize) -> Option<T>` (swap-remove), and `len(&self) -> usize`.",
     "#[test] fn test_sparse() { let mut s = SparseSet::new(); s.insert(5, 'a'); s.insert(12, 'b'); s.insert(2, 'c'); assert_eq!(s.get(12), Some(&'b')); assert_eq!(s.remove(5), Some('a')); assert_eq!(s.get(5), None); assert_eq!(s.get(2), Some(&'c')); assert_eq!(s.len(), 2); }"),
    ("astar_grid", "Write a Rust 4-neighbor grid A* pathfinder `pub fn astar(w: usize, h: usize, blocked: &[bool], start: (usize, usize), goal: (usize, usize)) -> Option<Vec<(usize, usize)>>` using `BinaryHeap` and Manhattan heuristic, returning the shortest path inclusive of start and goal.",
     "#[test] fn test_astar() { let mut b = vec![false; 25]; b[1*5+1]=true; b[2*5+1]=true; b[3*5+1]=true; let p = astar(5, 5, &b, (0,2), (4,2)).unwrap(); assert_eq!(p.first(), Some(&(0,2))); assert_eq!(p.last(), Some(&(4,2))); assert_eq!(p.len(), 9); }"),
    ("lru_cache", "Write a Rust `pub struct LruCache<K, V>` (using standard library only) with `new(cap: usize)`, `get(&mut self, k: &K) -> Option<&V>`, and `put(&mut self, k: K, v: V)` where `K: Eq + std::hash::Hash + Clone`.",
     "#[test] fn test_lru() { let mut c = LruCache::new(2); c.put(1, 10); c.put(2, 20); assert_eq!(c.get(&1), Some(&10)); c.put(3, 30); assert_eq!(c.get(&2), None); assert_eq!(c.get(&1), Some(&10)); assert_eq!(c.get(&3), Some(&30)); }"),
    ("barycentric", "Write a Rust 2D point-in-triangle barycentric coordinate function `pub fn barycentric(p: [f32; 2], a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> Option<[f32; 3]>` returning `None` for degenerate triangles and `Some([u, v, w])` with `u+v+w == 1`.",
     "#[test] fn test_bary() { let b = barycentric([0.25, 0.25], [0.0,0.0], [1.0,0.0], [0.0,1.0]).unwrap(); assert!((b[0]-0.5).abs()<1e-4 && (b[1]-0.25).abs()<1e-4 && (b[2]-0.25).abs()<1e-4); assert!(barycentric([0.0,0.0],[0.0,0.0],[1.0,1.0],[2.0,2.0]).is_none()); }"),
    ("frustum_sphere", "Write a Rust frustum plane culling function `pub fn sphere_in_frustum(planes: &[[f32; 4]; 6], center: [f32; 3], radius: f32) -> bool` where each plane `[nx, ny, nz, d]` has unit normal pointing inward (`dot(n, p) + d >= -radius` for all 6 planes).",
     "#[test] fn test_frustum() { let pl = [[1.,0.,0.,5.],[-1.,0.,0.,5.],[0.,1.,0.,5.],[0.,-1.,0.,5.],[0.,0.,1.,5.],[0.,0.,-1.,5.]]; assert!(sphere_in_frustum(&pl, [0.,0.,0.], 1.0)); assert!(sphere_in_frustum(&pl, [5.5,0.,0.], 1.0)); assert!(!sphere_in_frustum(&pl, [7.0,0.,0.], 1.0)); }"),
    ("morton_2d", "Write Rust 2D Morton Z-order curve encode/decode functions `pub fn morton_encode(x: u16, y: u16) -> u32` and `pub fn morton_decode(code: u32) -> (u16, u16)` using bit-interleaving.",
     "#[test] fn test_morton() { for (x, y) in [(0,0), (1,0), (0,1), (5,9), (1234, 4321), (65535, 65535)] { assert_eq!(morton_decode(morton_encode(x, y)), (x, y)); } assert_eq!(morton_encode(1, 0), 1); assert_eq!(morton_encode(0, 1), 2); }"),
    ("bezier_cubic", "Write Rust cubic Bézier evaluator `pub fn cubic_bezier(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3], t: f32) -> [f32; 3]` and derivative `pub fn cubic_bezier_tangent(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3], t: f32) -> [f32; 3]`.",
     "#[test] fn test_bez() { let p = cubic_bezier([0.,0.,0.],[0.,1.,0.],[1.,1.,0.],[1.,0.,0.], 0.5); assert!((p[0]-0.5).abs()<1e-5 && (p[1]-0.75).abs()<1e-5); let d = cubic_bezier_tangent([0.,0.,0.],[0.,1.,0.],[1.,1.,0.],[1.,0.,0.], 0.0); assert!((d[1]-3.0).abs()<1e-5); }"),
    ("verlet_rope", "Write a Rust 2D Verlet rope solver `pub fn step_rope(pos: &mut [[f32; 2]], prev: &mut [[f32; 2]], seg_len: f32, gravity: f32, dt: f32, iters: usize)` keeping index 0 pinned and enforcing segment distance constraints.",
     "#[test] fn test_rope() { let mut p = [[0.,0.],[1.,0.],[2.,0.]]; let mut pr = p; step_rope(&mut p, &mut pr, 1.0, -9.8, 0.016, 8); assert_eq!(p[0], [0.,0.]); let d = ((p[1][0]-p[0][0]).powi(2)+(p[1][1]-p[0][1]).powi(2)).sqrt(); assert!((d-1.0).abs()<1e-2); }"),
    ("bitset_iter", "Write a compact Rust `pub struct BitSet` backed by `Vec<u64>` with `new(n_bits: usize)`, `set(&mut self, i: usize)`, `clear(&mut self, i: usize)`, `contains(&self, i: usize) -> bool`, `count_ones(&self) -> usize`, and `iter_ones(&self) -> Vec<usize>`.",
     "#[test] fn test_bits() { let mut b = BitSet::new(130); b.set(0); b.set(64); b.set(129); b.set(5); b.clear(5); assert!(b.contains(64) && !b.contains(5)); assert_eq!(b.count_ones(), 3); assert_eq!(b.iter_ones(), vec![0, 64, 129]); }"),
    ("interval_merge", "Write a Rust interval merger `pub fn merge_intervals(mut ivs: Vec<(i64, i64)>) -> Vec<(i64, i64)>` merging overlapping or touching `[start, end]` intervals and returning sorted non-overlapping intervals.",
     "#[test] fn test_iv() { assert_eq!(merge_intervals(vec![(5,8),(1,3),(2,5),(10,12)]), vec![(1,8),(10,12)]); assert_eq!(merge_intervals(vec![]), vec![]); }"),
    ("rle_codec", "Write a Rust byte run-length encoder/decoder `pub fn rle_encode(data: &[u8]) -> Vec<u8>` and `pub fn rle_decode(encoded: &[u8]) -> Result<Vec<u8>, String>` splitting runs longer than 255 bytes and rejecting odd-length or zero-count encoded buffers.",
     "#[test] fn test_rle() { let src = vec![7u8; 300]; let enc = rle_encode(&src); assert_eq!(rle_decode(&enc).unwrap(), src); assert!(rle_decode(&[1]).is_err()); assert!(rle_decode(&[0, 5]).is_err()); }"),
    ("token_bucket", "Write a Rust rate-limiter `pub struct TokenBucket` with `new(capacity: f64, refill_per_sec: f64)` and `try_acquire(&mut self, now_sec: f64, cost: f64) -> bool` that refills lazily up to capacity and rejects negative/oversized costs.",
     "#[test] fn test_tb() { let mut tb = TokenBucket::new(10.0, 2.0); assert!(tb.try_acquire(0.0, 7.0)); assert!(!tb.try_acquire(1.0, 6.0)); assert!(tb.try_acquire(2.0, 6.0)); }"),
    ("trie_prefix", "Write a Rust string `pub struct Trie` with `new()`, `insert(&mut self, word: &str)`, `contains(&self, word: &str) -> bool`, and `starts_with(&self, prefix: &str) -> Vec<String>` returning matching words sorted lexicographically.",
     "#[test] fn test_trie() { let mut t = Trie::new(); for w in [\"cargo\",\"car\",\"cat\",\"dog\"] { t.insert(w); } assert!(t.contains(\"car\") && !t.contains(\"ca\")); assert_eq!(t.starts_with(\"ca\"), vec![\"car\",\"cargo\",\"cat\"]); }"),
    ("mat4_mul", "Write a Rust column-major 4x4 matrix multiplier `pub fn mat4_mul(a: [f32; 16], b: [f32; 16]) -> [f32; 16]` and `pub fn mat4_translate(tx: f32, ty: f32, tz: f32) -> [f32; 16]`.",
     "#[test] fn test_m4() { let m = mat4_mul(mat4_translate(1.,2.,3.), mat4_translate(4.,5.,6.)); assert_eq!((m[12],m[13],m[14],m[15]), (5.,7.,9.,1.)); }"),
    ("fnv1a_hash", "Write a Rust 64-bit FNV-1a hash function `pub fn fnv1a_64(bytes: &[u8]) -> u64` using offset basis `0xcbf29ce484222325` and prime `0x100000001b3`.",
     "#[test] fn test_fnv() { assert_eq!(fnv1a_64(b\"\"), 0xcbf29ce484222325); assert_eq!(fnv1a_64(b\"foobar\"), 0x85944171f73967e8); }"),
    ("smooth_damp", "Write a Rust critically-damped spring smoother `pub fn smooth_damp(current: f32, target: f32, velocity: &mut f32, smooth_time: f32, max_speed: f32, dt: f32) -> f32` matching Game Programming Gems 4.",
     "#[test] fn test_sd() { let mut v = 0.0; let mut x = 0.0; for _ in 0..120 { x = smooth_damp(x, 10.0, &mut v, 0.2, 50.0, 0.016); } assert!((x - 10.0).abs() < 0.05); }"),
    ("hex_codec", "Write Rust `pub fn hex_encode(bytes: &[u8]) -> String` (lowercase) and `pub fn hex_decode(s: &str) -> Result<Vec<u8>, String>` rejecting odd lengths or invalid hex digits.",
     "#[test] fn test_hex() { assert_eq!(hex_encode(&[0xde, 0xad, 0x05]), \"dead05\"); assert_eq!(hex_decode(\"DeAd05\").unwrap(), vec![0xde, 0xad, 0x05]); assert!(hex_decode(\"abc\").is_err()); assert!(hex_decode(\"zz\").is_err()); }"),
    ("bloom_filter", "Write a Rust `pub struct BloomFilter` with `new(n_bits: usize, k_hashes: usize)`, `insert(&mut self, item: &[u8])`, and `might_contain(&self, item: &[u8]) -> bool` using double hashing (zero false negatives).",
     "#[test] fn test_bloom() { let mut bf = BloomFilter::new(1024, 3); for w in [b\"alpha\".as_slice(), b\"beta\", b\"gamma\"] { bf.insert(w); } assert!(bf.might_contain(b\"alpha\") && bf.might_contain(b\"gamma\")); }"),
    ("disjoint_set", "Write a Rust Union-Find `pub struct DisjointSet` with path compression and union-by-rank: `new(n: usize)`, `find(&mut self, x: usize) -> usize`, `union(&mut self, a: usize, b: usize) -> bool`, and `connected(&mut self, a: usize, b: usize) -> bool`.",
     "#[test] fn test_dsu() { let mut d = DisjointSet::new(5); assert!(d.union(0, 1)); assert!(d.union(1, 2)); assert!(!d.union(0, 2)); assert!(d.connected(0, 2) && !d.connected(0, 3)); }"),
    ("circular_deque", "Write a Rust dynamically growable `pub struct VecDequeMini<T>` with `new()`, `push_front`, `push_back`, `pop_front`, `pop_back`, and `len` using a circular backing `Vec<Option<T>>`.",
     "#[test] fn test_dq() { let mut q = VecDequeMini::new(); q.push_back(1); q.push_front(0); q.push_back(2); q.push_front(-1); assert_eq!(q.len(), 4); assert_eq!(q.pop_front(), Some(-1)); assert_eq!(q.pop_back(), Some(2)); }"),
    ("convex_hull_2d", "Write a Rust Andrew's monotone chain 2D convex hull `pub fn convex_hull(mut pts: Vec<(i64, i64)>) -> Vec<(i64, i64)>` returning counter-clockwise unique hull vertices without collinear interior points.",
     "#[test] fn test_hull() { let h = convex_hull(vec![(0,0),(2,0),(2,2),(0,2),(1,1),(1,0)]); assert_eq!(h.len(), 4); }"),
]

WGSL_TOPICS = [
    ("cel_toon", "a stylized 3-band cel/toon `@fragment` shader with world-space rim lighting, quantized diffuse steps, and shadow tint", ["@fragment"]),
    ("bloom_extract", "a WebGPU `@compute` (`@workgroup_size(8, 8)`) bright-pass threshold + soft knee bloom extraction shader reading `texture_2d<f32>` and writing `texture_storage_2d<rgba16float, write>`", ["@compute", "@workgroup_size"]),
    ("triplanar_terrain", "a triplanar-mapped 3D terrain `@fragment` shader blending top grass vs steep cliff rock via `abs(world_normal)` weights", ["@fragment"]),
    ("ssao_hemisphere", "a screen-space ambient occlusion `@fragment` shader sampling depth & normal textures over a cosine-weighted kernel", ["@fragment"]),
    ("foliage_wind", "a vertex + fragment (`@vertex` + `@fragment`) animated foliage wind-sway shader displacing vertices by height-weighted sine turbulence", ["@vertex", "@fragment"]),
    ("particle_sim", "a WebGPU `@compute` (`@workgroup_size(64)`) GPU particle physics update shader reading/writing `var<storage, read_write>` buffer with gravity, drag, and floor bounce", ["@compute", "read_write"]),
    ("chromatic_post", "a post-processing `@fragment` shader applying radial chromatic aberration, subtle film grain, vignette, and sRGB gamma encode", ["@fragment"]),
    ("dissolve_burn", "an alpha-discarding procedural noise dissolve `@fragment` shader with glowing emissive burn edge controlled by a uniform threshold", ["@fragment", "discard"]),
    ("hologram_scanline", "a sci-fi Fresnel hologram `@fragment` shader with animated horizontal scanlines, edge glow, and flickering alpha", ["@fragment"]),
    ("parallax_occlusion", "a tangent-space parallax occlusion mapping `@fragment` shader with ray-marched heightfield layers and self-shadowing", ["@fragment"]),
    ("skybox_atmosphere", "a procedural Rayleigh + Mie atmospheric sky dome `@fragment` shader with sun disk and horizon haze", ["@fragment"]),
    ("fxaa_edge", "a luma-based FXAA edge-smoothing `@fragment` shader sampling North/South/East/West texels and blending along edge direction", ["@fragment"]),
    ("heightmap_normals", "a `@compute` (`@workgroup_size(8, 8)`) shader generating world-space Sobel normal map from a heightfield storage buffer", ["@compute", "@workgroup_size"]),
    ("voronoi_caustics", "an animated dual-layer Voronoi underwater caustics `@fragment` shader projecting shimmering light bands onto world XZ coordinates", ["@fragment"]),
    ("outline_sobel", "a depth-and-normal Sobel edge detection post-process `@fragment` shader drawing crisp ink outlines over a 3D scene", ["@fragment"]),
    ("radial_blur", "a zoom/radial motion-blur `@fragment` shader with configurable center, sample count, and falloff strength", ["@fragment"]),
    ("iridescent_film", "a thin-film interference soap-bubble/oil-slick `@fragment` shader computing wavelength phase shift from view-normal angle", ["@fragment"]),
    ("fog_volumetric", "an exponential height-fog + sun-scattering in-scatter `@fragment` shader reconstructing distance from linear depth", ["@fragment"]),
    ("skin_subsurface", "a wrapped-diffuse + translucent subsurface scattering approximation `@fragment` shader for stylized characters", ["@fragment"]),
    ("tiled_light_cull", "a `@compute` (`@workgroup_size(16, 16)`) forward+ tile light-culling shader testing sphere lights against tile frustum planes", ["@compute", "var<workgroup>"]),
]

GODOT4_TASKS = [
    ("godot4_gdscript", "inventory_resource", "Write a Godot 4 GDScript `Resource`-based stackable inventory system (`class_name InventoryData extends Resource`) with `@export var slots: Array[Resource]`, `signal inventory_changed`, `add_item`, `remove_item`, and `swap_slots`.", ["class_name", "signal"]),
    ("godot4_gdscript", "camera_spring_arm", "Write a Godot 4 GDScript third-person orbit camera rig (`extends Node3D`) using `@export` sensitivity/pitch clamps, `InputEventMouseMotion`, `SpringArm3D` collision offset, and smooth `lerpf` follow.", ["extends Node3D", "@export"]),
    ("godot4_gdscript", "fsm_state_machine", "Write a typed Godot 4 finite state machine (`class_name StateMachine extends Node`) managing child states with `enter()`, `exit()`, `physics_update(delta: float)`, and `transition_to(state_name: StringName)`.", ["extends Node", "StringName"]),
    ("godot4_gdscript", "nav_agent_patrol", "Write a Godot 4 AI patrol + chase enemy controller (`extends CharacterBody3D`) using `NavigationAgent3D`, `get_next_path_position()`, line-of-sight `PhysicsRayQueryParameters3D`, and parameterless `move_and_slide()`.", ["CharacterBody3D", "NavigationAgent3D", "move_and_slide()"]),
    ("godot4_gdscript", "object_pool_3d", "Write a typed Godot 4 projectile object pool (`extends Node`) pre-instantiating `PackedScene` nodes, activating/recycling them without runtime `instantiate()` spikes, and auto-returning expired projectiles.", ["@export", "PackedScene"]),
    ("godot4_gdscript", "interaction_ray", "Write a Godot 4 first-person interaction scanner (`extends RayCast3D`) emitting `signal target_changed(target: Node)` and calling `interact(actor: Node)` on focused interactables cleanly.", ["extends RayCast3D", "signal"]),
    ("godot4_gdscript", "save_json_manager", "Write a Godot 4 atomic JSON save/load manager (`extends Node`) using `FileAccess.open`, `JSON.parse_string`, schema version migration, and `DirAccess.rename_absolute` temp-file swap.", ["FileAccess", "JSON"]),
    ("godot4_gdscript", "hitbox_hurtbox", "Write a Godot 4 decoupled combat `Area3D` Hitbox/Hurtbox script with invulnerability frames (`Timer`), knockback vector calculation, `signal damaged(amount: float, impulse: Vector3)`, and per-swing hit deduplication.", ["extends Area3D", "signal"]),
    ("godot4_gdscript", "day_night_cycle", "Write a Godot 4 dynamic day-night controller (`extends Node3D`) rotating a `DirectionalLight3D` sun, lerping `WorldEnvironment` sky colors & energy across dawn/noon/dusk/night, and emitting hour-change signals.", ["DirectionalLight3D", "@export"]),
    ("godot4_gdscript", "procedural_chunk_mesh", "Write a Godot 4 procedural terrain chunk builder (`extends MeshInstance3D`) using `SurfaceTool`, `FastNoiseLite`, smooth vertex normals, height-based vertex colors, and `create_trimesh_collision()`.", ["SurfaceTool", "FastNoiseLite"]),
    ("godot4_gdscript", "audio_pool_sfx", "Write a Godot 4 spatial sound effect pool (`extends Node`) managing reusable `AudioStreamPlayer3D` instances with pitch jitter, bus routing, and polyphony voice stealing.", ["AudioStreamPlayer3D"]),
    ("godot4_gdscript", "dialogue_runner", "Write a Godot 4 branching dialogue controller (`extends Node`) loading node dicts with conditions/choices, emitting `line_ready` and `choices_ready` signals, and tracking state flags.", ["signal", "func "]),
    ("godot4_shader", "dissolve_spatial", "Write a Godot 4 `.gdshader` (`shader_type spatial`) noise-based burn dissolve shader with `uniform sampler2D noise_tex`, `uniform float progress : hint_range(0.0, 1.0)`, glowing `EMISSION` edge band, and `ALPHA_SCISSOR_THRESHOLD`.", ["shader_type spatial", "hint_range"]),
    ("godot4_shader", "shield_forcefield", "Write a Godot 4 `.gdshader` (`shader_type spatial; render_mode blend_add, cull_disabled, depth_draw_never;`) hexagonal sci-fi forcefield with Fresnel rim, intersection glow via `hint_depth_texture`, and `INV_PROJECTION_MATRIX`.", ["hint_depth_texture", "INV_PROJECTION_MATRIX"]),
    ("godot4_shader", "grass_wind_spatial", "Write a Godot 4 `.gdshader` (`shader_type spatial; render_mode cull_disabled;`) instanced wind-animated grass blade shader bending upper vertices in `vertex()` using world-space noise and `TIME`.", ["shader_type spatial", "void vertex()"]),
    ("godot4_shader", "crt_canvas_post", "Write a Godot 4 `.gdshader` (`shader_type canvas_item;`) retro CRT screen post-process shader using `uniform sampler2D screen_texture : hint_screen_texture`, barrel distortion, scanlines, and chromatic offset.", ["shader_type canvas_item", "hint_screen_texture"]),
    ("godot4_shader", "triplanar_moss", "Write a Godot 4 `.gdshader` (`shader_type spatial`) world-space triplanar stone shader blending upward-facing moss based on world normal Y and height noise.", ["shader_type spatial", "void fragment()"]),
    ("godot4_shader", "hologram_glitch", "Write a Godot 4 `.gdshader` (`shader_type spatial`) sci-fi hologram shader with occasional vertex horizontal glitch offset, Fresnel rim emission, and scrolling scanlines.", ["shader_type spatial", "EMISSION"]),
]

LUAU_TOPICS = [
    ("datastore_retry", "a `--!strict` Roblox Luau DataStore session-lock loader/saver module using `DataStoreService`, `UpdateAsync`, exponential `task.wait` backoff retries, and `BindToClose` flush", ["DataStoreService", "UpdateAsync"]),
    ("projectile_server", "a `--!strict` Roblox Luau server-authoritative parabolic projectile simulator stepping rays in `RunService.Heartbeat` with `Workspace:Raycast` and `RaycastParams.new()`", ["RaycastParams.new()", ":Raycast("]),
    ("round_state_machine", "a `--!strict` Roblox Luau match round controller transitioning cleanly between Intermission, Active, and Summary states with `Players` minimum check and `task.wait` timers", ["Players", "task.wait"]),
    ("loot_table_weighted", "a `--!strict` Roblox Luau typed weighted loot drop module supporting pity counters, rarity tiers, and deterministic `Random.new(seed)` rolls", ["Random.new"]),
    ("inventory_replicated", "a `--!strict` Roblox Luau server inventory manager validating stack limits, item IDs against a server catalog table, and syncing diffs over a `RemoteEvent`", ["RemoteEvent", "OnServerEvent"]),
    ("crafting_validator", "a `--!strict` Roblox Luau server crafting handler verifying recipe ingredients atomically before deducting resources and granting output items via `RemoteFunction`", ["RemoteFunction", "OnServerInvoke"]),
    ("zone_spatial_query", "a `--!strict` Roblox Luau safe-zone / hazard-zone detector using `Workspace:GetPartBoundsInBox` with `OverlapParams.new()` to apply buffs/damage ticks cleanly", ["OverlapParams.new()"]),
    ("pathfinding_npc", "a `--!strict` Roblox Luau NPC patrol-and-chase module using `PathfindingService:CreatePath`, blocked-waypoint recomputation, and clean cleanup on target death", ["PathfindingService"]),
    ("quest_tracker", "a `--!strict` Roblox Luau typed quest progression module tracking kill/collect objectives per `Player`, persisting state, and preventing double reward claims", ["Player"]),
    ("ability_cooldowns", "a `--!strict` Roblox Luau server-side ability cooldown & stamina ledger keyed by `Player.UserId` using `os.clock()` with automatic cleanup on `PlayerRemoving`", ["os.clock()", "PlayerRemoving"]),
    ("vehicle_chassis_guard", "a `--!strict` Roblox Luau server anti-speed/anti-teleport sanity monitor tracking player `HumanoidRootPart.Position` deltas per `RunService.Heartbeat`", ["RunService", "Magnitude"]),
    ("leaderboard_ordered", "a `--!strict` Roblox Luau global top-25 leaderboard updater reading `OrderedDataStore:GetSortedAsync` safely inside `pcall` with cache throttling", ["OrderedDataStore", "pcall"]),
    ("placement_grid_validator", "a `--!strict` Roblox Luau server tycoon/building grid placement validator checking plot bounds, grid snapping, occupancy table, and currency cost before cloning model", ["OnServerEvent", "Vector3"]),
    ("shop_purchase_handler", "a `--!strict` Roblox Luau server currency shop handler checking catalog prices exclusively on the server, preventing integer overflow/negative quantities, and firing receipt updates", ["OnServerEvent"]),
    ("party_matchmaker", "a `--!strict` Roblox Luau typed party lobby manager handling invite expiry, leader transfer on disconnect, and max-party-size enforcement", ["PlayerRemoving"]),
    ("status_effects", "a `--!strict` Roblox Luau typed buff/debuff status effect scheduler stacking/refreshing durations using `os.clock()` and ticking periodic damage safely", ["os.clock()"]),
]

BLENDER_TOPICS = [
    ("medieval_lantern", "a wrought-iron hanging medieval street lantern with beveled hexagonal frame, glass pane material slot, arched hook bracket, and clean UV unwrap", ["bmesh.ops.bevel"]),
    ("stone_archway", "a modular Gothic pointed stone archway with chamfered voussoir blocks, plinth bases, UV projection, and rough limestone Principled BSDF material", ["bmesh.ops.bevel"]),
    ("wooden_barrel", "a coopered oak tavern barrel with bulged staves, extruded iron hoops, end-cap bevels, UV seams, and dual wood/metal Principled BSDF materials", ["bmesh.ops"]),
    ("crate_reinforced", "a beveled industrial cargo crate with recessed side panels, corner metal braces, clean box UVs, and painted metallic Principled BSDF shader", ["bmesh.ops"]),
    ("spiral_staircase", "a modular stone spiral staircase with central newel column, radial wedge treads, chamfered edges, UVs, and Principled BSDF material", ["bmesh.ops"]),
    ("anvil_prop", "a blacksmith iron anvil with tapered horn, stepped base, hardy hole indentation, beveled edges, UVs, and forged iron Principled BSDF shader", ["bmesh.ops.bevel"]),
    ("bridge_segment", "a modular arched timber-and-stone footbridge segment with side railings, beveled deck planks, UVs, and Principled BSDF material", ["bmesh.ops"]),
    ("treasure_chest", "a hinged vaulted-lid wooden chest with iron strap bands, keyhole plate, beveled trims, UVs, and Principled BSDF materials", ["bmesh.ops"]),
    ("torii_gate", "a traditional timber torii gate with curved kasagi lintel, cylindrical pillars, stone plinths, clean UVs, and vermilion lacquer Principled BSDF", ["bmesh.ops"]),
    ("sci_fi_console", "an angled sci-fi control terminal desk with recessed display bay, beveled casing, indicator strips, UVs, and matte-metal Principled BSDF shader", ["bmesh.ops.bevel"]),
    ("column_doric", "a fluted classical Doric stone column with echinus capital, abacus slab, beveled base plinth, UVs, and marble Principled BSDF shader", ["bmesh.ops"]),
    ("windmill_blade", "a wooden lattice windmill sail arm with beveled main spar, cross-bars, canvas frame panels, UVs, and weathered wood Principled BSDF material", ["bmesh.ops"]),
    ("lantern_post", "a cast-iron Victorian street lamp post with octagonal stepped base, tapered shaft, ornate brackets, UVs, and dark iron Principled BSDF shader", ["bmesh.ops"]),
    ("well_roof", "a village cobblestone water well with circular masonry curb, dual timber posts, pitched roof eaves, UVs, and stone Principled BSDF material", ["bmesh.ops"]),
    ("dungeon_door", "an arched heavy plank dungeon door with recessed frame, beveled iron studs, ring handle, UVs, and oak/iron Principled BSDF materials", ["bmesh.ops"]),
    ("crystal_cluster", "a procedural cluster of 7 hexagonal pointed quartz crystals emerging from a faceted rock base with UVs and glossy transmissive Principled BSDF", ["bmesh.ops"]),
]


def load_qad_val_prompts() -> set[str]:
    val_prompts: set[str] = set()
    if not os.path.isfile(QAD_TAR):
        return val_prompts
    with tarfile.open(QAD_TAR, "r") as tf:
        for m in tf.getmembers():
            if "val_" in m.name and m.name.endswith(".jsonl.gz"):
                for line in gzip.open(tf.extractfile(m), "rt", encoding="utf-8"):
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    val_prompts.add(r["messages"][0]["content"][:250].strip().lower())
    return val_prompts


def main():
    os.makedirs(OUT_ROOT, exist_ok=True)
    rng = random.Random(20261223)
    eval_ngrams = build_eval_ngrams()
    val_prompts = load_qad_val_prompts()

    tasks: list[dict] = []
    skipped = Counter()

    def add_task(tid: str, kind: str, prompt: str, effort: str, **extra):
        c = is_contaminated(prompt, eval_ngrams)
        if c:
            skipped[f"{kind}:contam:{c}"] += 1
            return
        if prompt[:250].strip().lower() in val_prompts:
            skipped[f"{kind}:val_overlap"] += 1
            return
        tasks.append({"id": tid, "kind": kind, "effort": effort, "prompt": prompt, **extra})

    # 1. Clean Python executable tasks — HARD BLOCKLIST on public coding benchmarks (HumanEval/MBPP)
    #    so Stage 2 RL NEVER contaminates HumanEval+ or MBPP+.
    PUBLIC_BENCH_BLOCK_RE = re.compile(r"(?:humaneval|human_eval|mbpp|livecodebench|bigcodebench)", re.I)
    cb = json.load(open(CODE_BANK, encoding="utf-8"))
    rng.shuffle(cb)
    py_added = 0
    for item in cb:
        if py_added >= 200:
            break
        item_id = str(item.get("id", ""))
        item_src = str(item.get("source", ""))
        if PUBLIC_BENCH_BLOCK_RE.search(item_id) or PUBLIC_BENCH_BLOCK_RE.search(item_src):
            skipped["python_exec:public_bench_blocklist"] += 1
            continue
        prompt = item["prompt"].strip() + "\n\nReturn ONLY a single ```python code block with the complete implementation (standard library only)."
        eff = "high" if (py_added % 2 == 0) else "medium"
        before = len(tasks)
        add_task(f"sdpo_py_{item_id}", "python_exec", prompt, eff, test_code=item["test_code"])
        if len(tasks) > before:
            py_added += 1

    # 2. Three.js r147 Headless Chrome 3D scenes (36 diverse scenes, split medium/high)
    for idx, (slug, desc) in enumerate(THREEJS_THEMES):
        eff = "high" if (idx % 2 == 0) else "medium"
        prompt = (
            f"Build a complete, self-contained interactive 3D HTML scene depicting {desc}.\n"
            "Requirements:\n"
            "- Load Three.js locally via `<script src=\"three.min.js\"></script>` (Three.js r147 UMD global `THREE`, zero external URLs or CDN imports).\n"
            "- Fill the viewport with a WebGLRenderer, directional + ambient lighting, real shadows, rich 3D geometry (use `THREE.InstancedMesh` where repeating elements appear), a well-framed perspective camera looking at the scene, resize handling, and a smooth `requestAnimationFrame` animation loop.\n"
            "- Zero runtime errors or console warnings. Return ONLY a single ```html code block."
        )
        add_task(f"sdpo_three_{slug}", "threejs_chrome", prompt, eff, min_colors=10, wait_ms=1100)

    # 3. Raw WebGL Headless Chrome 3D scenes (24 diverse scenes, split medium/high)
    for idx, (slug, desc) in enumerate(WEBGL_THEMES):
        eff = "high" if (idx % 2 == 0) else "medium"
        prompt = (
            f"Build a complete, self-contained interactive 3D HTML page using pure raw WebGL (`canvas.getContext('webgl')`, zero external libraries or URLs) rendering {desc}.\n"
            "Requirements:\n"
            "- Create a full-viewport `<canvas>`, compile valid vertex & fragment GLSL shaders, upload `Float32Array` geometry/normal/color buffers, enable depth testing, set up perspective & model-view matrices, and animate smoothly via `requestAnimationFrame`.\n"
            "- Zero WebGL or JavaScript runtime errors. Return ONLY a single ```html code block."
        )
        add_task(f"sdpo_webgl_{slug}", "webgl_chrome", prompt, eff, min_colors=10, wait_ms=900)

    # 4. Rust real rustc --test tasks (24 tasks)
    for idx, (slug, desc, rtest) in enumerate(RUST_TASKS):
        eff = "high" if (idx % 2 == 0) else "medium"
        prompt = f"{desc}\n\nStandard library only, Rust 2021 edition, zero warnings where practical. Return ONLY a single ```rust code block (no `fn main`)."
        add_task(f"sdpo_rust_{slug}", "rust_exec", prompt, eff, rust_test=rtest)

    # 5. WGSL WebGPU shaders (20 tasks)
    for idx, (slug, desc, reqs) in enumerate(WGSL_TOPICS):
        eff = "high" if (idx % 2 == 0) else "medium"
        prompt = f"Write a complete, production-ready pure WebGPU WGSL shader implementing {desc}. Include explicit `@group/@binding` resource declarations and pure WGSL types (`f32`, `vec3<f32>`/`vec3f`, etc.) with zero GLSL syntax. Return ONLY a single ```wgsl code block."
        add_task(f"sdpo_wgsl_{slug}", "wgsl_shader", prompt, eff, required_tokens=reqs)

    # 6. Godot 4 GDScript & `.gdshader` (18 tasks)
    for idx, (kind, slug, desc, reqs) in enumerate(GODOT4_TASKS):
        eff = "high" if (idx % 2 == 0) else "medium"
        lang = "gdshader" if kind == "godot4_shader" else "gdscript"
        prompt = f"{desc}\nUse strictly Godot 4.x APIs only. Return ONLY a single ```{lang} code block."
        add_task(f"sdpo_{slug}", kind, prompt, eff, required_tokens=reqs)

    # 7. Roblox Luau `--!strict` (16 tasks)
    for idx, (slug, desc, reqs) in enumerate(LUAU_TOPICS):
        eff = "high" if (idx % 2 == 0) else "medium"
        prompt = f"Write {desc}. Use modern typed Roblox Luau (`--!strict`, `task.*`, `RaycastParams`/`OverlapParams` where applicable). Return ONLY a single ```luau code block."
        add_task(f"sdpo_luau_{slug}", "roblox_luau", prompt, eff, required_tokens=reqs)

    # 8. Blender 4 `bpy` + `bmesh` (16 tasks)
    for idx, (slug, desc, reqs) in enumerate(BLENDER_TOPICS):
        eff = "high" if (idx % 2 == 0) else "medium"
        prompt = f"Write a complete Blender 4.2+ Python (`bpy` + `bmesh`) procedural modeling script generating {desc}. Use Blender 4.x Principled BSDF sockets (no removed Blender 3.x properties like `use_auto_smooth`), create clean UVs, and call `bm.free()`. Return ONLY a single ```python code block."
        add_task(f"sdpo_bpy_{slug}", "blender_bpy", prompt, eff, required_tokens=reqs)

    # 9. Exact Math (80 clean tasks)
    mb = json.load(open(MATH_BANK, encoding="utf-8"))
    rng.shuffle(mb)
    math_added = 0
    for item in mb:
        if math_added >= 80:
            break
        prompt = item["prompt"].strip() + "\n\nSolve carefully and give your exact final answer inside \\boxed{...}."
        eff = "high" if (math_added % 2 == 0) else "medium"
        before = len(tasks)
        add_task(f"sdpo_{item['id']}", "math_exact", prompt, eff, answer=str(item["answer"]))
        if len(tasks) > before:
            math_added += 1

    rng.shuffle(tasks)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    by_kind = Counter(t["kind"] for t in tasks)
    by_eff = Counter(t["effort"] for t in tasks)
    print(f"=== BUILT {OUT_PATH}: {len(tasks)} executable SDPO tasks ===", flush=True)
    print("  by_kind:", dict(by_kind), flush=True)
    print("  by_effort:", dict(by_eff), flush=True)
    print("  skipped:", dict(skipped), flush=True)


if __name__ == "__main__":
    main()
