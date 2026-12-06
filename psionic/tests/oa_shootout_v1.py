#!/usr/bin/env python3
# Firm reason: 5 (execution-verified multi-endpoint HTTP shootout harness across local Qwen4 and remote Cloud TPU Ergo/DeepSeek servers)
import argparse, json, math, os, re, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COAX_BIN = str(ROOT / "coax/bin/coax")
CTRL_LEAK_TAGS = ("<ctrl3>", "<ctrl4>", "<think>", "</think>", "<ctrl1>", "<ctrl2>")
TOOL_LEAK_TAGS = ("<tool_call>", "</tool_call>")

COAX_MINI_SPEC = """Coax Mini-Spec (strict Jai-like static language; NO Python/Rust/C syntax):
- Constants / functions: `MAX_N :: 64;` and `fn_name :: (x: int, y: f64) -> int { ... }`
- Primitive types: `int` (64-bit signed), `u8`, `u32`, `f32`, `f64`, `bool`, `string`.
- Casts: `cast(u32)expr` or `f64(n)` (for int->f64). Builtin math: `exp(x)` on `f64`.
- Enums & Structs:
  `State :: enum u8 { ok; drain; stop; invalid; }`
  `Eval :: struct { state: State; val: int; }`
  Construct struct literal with dot-brace: `Eval.{ state = State.ok, val = 42 }`
- Fixed arrays & slices:
  `buf: [4]u32;` or literal `buf := [4]u32.[10, 20, 30, 40];`
  Full slice: `buf[..]`, half-open subslice: `buf[0..<n]`, slice param: `xs: []u32` (`xs.count` is `int`).
- Control flow (NO parentheses around conditions):
  `if a <= 0 || b > 10 { return ...; }`
  Ternary expression: `res := ifx cond then a else b;`
  Loops: `for i: 0..<n { total += xs[i]; }` and `while i < n && xs[i] == y { i += 1; }`
  Mutable local: `acc: int = 0;` or `i := 0;` then `i += 1;`. Every statement ends with `;`.
- Unit tests: `#test "name" { #assert expr1 && expr2; }` (return ONLY valid Coax code in ```coax ... ```)."""

TOOLS_SCHEMA = [
    {"type": "function", "function": {"name": "read_file", "description": "Read UTF-8 file contents.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "edit_file", "description": "Replace unique old_string with new_string in path.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old_string": {"type": "string"}, "new_string": {"type": "string"}}, "required": ["path", "old_string", "new_string"]}}},
    {"type": "function", "function": {"name": "run_tests", "description": "Run named test target.", "parameters": {"type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"]}}},
]

def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:[a-zA-Z0-9_+-]*)\n(.*?)```", text, flags=re.DOTALL)
    return blocks[-1].strip() if blocks else text.strip()

def check_no_leaks(content: str, *, has_tools: bool = True) -> tuple[bool, str]:
    for tag in CTRL_LEAK_TAGS + (TOOL_LEAK_TAGS if has_tools else ()):
        if tag in (content or ""): return False, f"leaked markup {tag!r} in content"
    return True, "ok"

def sse_chat(endpoint: str, model: str, messages: list, max_tokens: int = 3072, tools: list | None = None, reasoning_effort: str = "") -> dict:
    url = endpoint.rstrip("/") + "/chat/completions"
    body = {"model": model, "messages": messages, "temperature": 0.0, "max_tokens": max_tokens, "stream": True}
    if tools is not None: body["tools"] = tools
    if reasoning_effort: body["reasoning_effort"] = reasoning_effort
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
    t0, ttft_ms, chunk_events = time.perf_counter(), None, 0
    content_parts, reason_parts, tc_map, usage, psionic_metrics, finish_reason = [], [], {}, {}, {}, None
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"): continue
            payload = line[5:].strip()
            if payload == "[DONE]": break
            ev = json.loads(payload)
            usage = ev.get("usage") or usage
            psionic_metrics = ev.get("psionic_metrics") or psionic_metrics
            choices = ev.get("choices") or []
            if not choices: continue
            c0, delta = choices[0], (choices[0].get("delta") or {})
            finish_reason = c0.get("finish_reason") or finish_reason
            rc, cc, tcs = delta.get("reasoning_content"), delta.get("content"), delta.get("tool_calls")
            if (rc or cc or tcs) and ttft_ms is None: ttft_ms = (time.perf_counter() - t0) * 1000.0
            if rc: reason_parts.append(rc); chunk_events += 1
            if cc: content_parts.append(cc); chunk_events += 1
            if tcs:
                chunk_events += 1
                for tc in tcs:
                    idx = tc.get("index", 0)
                    slot = tc_map.setdefault(idx, {"id": tc.get("id") or f"call_{idx}", "type": "function", "function": {"name": "", "arguments": ""}})
                    if tc.get("id"): slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    slot["function"]["name"] += fn.get("name") or ""
                    slot["function"]["arguments"] += fn.get("arguments") or ""
    total_ms = (time.perf_counter() - t0) * 1000.0
    ttft_ms = total_ms if ttft_ms is None else ttft_ms
    comp_toks = usage.get("completion_tokens") or chunk_events
    reason_toks = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
    dec_ms = max(total_ms - ttft_ms, 1e-3)
    srv_tok_s = psionic_metrics.get("decode_tok_s")
    tok_s = float(srv_tok_s) if srv_tok_s else (comp_toks * 1000.0 / dec_ms if comp_toks > 0 else 0.0)
    return {
        "content": "".join(content_parts), "reasoning_content": "".join(reason_parts),
        "tool_calls": [tc_map[k] for k in sorted(tc_map)], "finish_reason": finish_reason,
        "ttft_ms": round(psionic_metrics.get("ttft_ms", ttft_ms), 2), "client_ttft_ms": round(ttft_ms, 2),
        "total_ms": round(total_ms, 2), "tok_s": round(tok_s, 2),
        "prompt_tokens": usage.get("prompt_tokens", 0), "completion_tokens": comp_toks,
        "reasoning_tokens": reason_toks, "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
        "avg_accept": psionic_metrics.get("avg_accept"),
    }

def compile_and_run_c11(cand_src: str, harness_c: str) -> tuple[bool, str]:
    code = re.sub(r"\bint\s+main\s*\(", "static int _unused_cand_main(", extract_code(cand_src))
    with tempfile.TemporaryDirectory() as td:
        c_path, bin_path = os.path.join(td, "sol.c"), os.path.join(td, "sol")
        Path(c_path).write_text("#include <stdint.h>\n#include <stddef.h>\n#include <string.h>\n#include <math.h>\n" + code + "\n" + harness_c, encoding="utf-8")
        cp = subprocess.run(["clang", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", c_path, "-lm", "-o", bin_path], capture_output=True, text=True, timeout=20)
        if cp.returncode != 0: return False, "compile_err: " + cp.stderr.strip()[:300]
        rp = subprocess.run([bin_path], capture_output=True, text=True, timeout=10)
        return (rp.returncode == 0), (rp.stdout + rp.stderr).strip()[:300] or "ok"

def run_script_suite(cmd_prefix: list[str], suffix: str, cand_src: str, test_code: str) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "sol" + suffix)
        Path(p).write_text(extract_code(cand_src) + "\n\n" + test_code + "\n", encoding="utf-8")
        rp = subprocess.run(cmd_prefix + [p], capture_output=True, text=True, timeout=30)
        return (rp.returncode == 0), (rp.stderr or rp.stdout).strip()[:300] or "ok"

run_py_suite = lambda s, t: run_script_suite([sys.executable], ".py", s, t)
run_coax_suite = lambda s, t: run_script_suite([COAX_BIN, "test"], ".coax", s, t)

C1_HARNESS = r"""#include <stdio.h>
static uint32_t bf16_ref(uint32_t u){if((u&0x7F800000u)==0x7F800000u&&(u&0x7FFFFFu))return(u>>16)|0x40u;return(u+0x7FFFu+((u>>16)&1u))>>16;}
int main(void){
    const uint32_t v[]={0u,0x80000000u,0x7F800000u,0xFF800000u,0x7F800001u,0xFF800001u,0x7FC01234u,0x3F808000u,0x3F818000u,0xBF808000u,0xBF818000u,0x7F7FFFFFu,0xFF7FFFFFu,0x8000u,0x3F808001u};
    for(size_t i=0;i<sizeof(v)/4;i++){float x;memcpy(&x,&v[i],4);uint16_t g=f32_to_bf16_rne(x),e=(uint16_t)bf16_ref(v[i]);
        if((v[i]&0x7F800000u)==0x7F800000u&&(v[i]&0x7FFFFFu)){if((g&0x7F80u)!=0x7F80u||!(g&0x7Fu)||(g>>15)!=(v[i]>>31))return 1;}
        else if(g!=e){fprintf(stderr,"u=0x%08x got=0x%04x exp=0x%04x\n",v[i],g,e);return 1;}}
    return 0;}"""

C2_HARNESS = r"""#include <stdio.h>
int main(void){
    if(mxfp4_dot_f32(NULL,NULL,NULL,0)!=0.0f)return 1;
    uint8_t pk[32],sc[2]={127,129},sc0[1]={0},pk0[16]; float x[64],x0[32];
    for(int i=0;i<32;i++)pk[i]=(uint8_t)((i&15)|(((15-(i&15))&15)<<4));
    for(int i=0;i<64;i++)x[i]=(float)((i%7)-3)*0.25f;
    static const float lut[16]={0,.5f,1,1.5f,2,3,4,6,0,-.5f,-1,-1.5f,-2,-3,-4,-6};
    double ref=0; for(int i=0;i<64;i++){uint8_t b=(i&1)?(pk[i>>1]>>4):(pk[i>>1]&15);ref+=(double)(lut[b]*ldexpf(1.f,(int)sc[i>>5]-127))*(double)x[i];}
    if(fabsf(mxfp4_dot_f32(pk,sc,x,64)-(float)ref)>1e-4f)return 2;
    memset(pk0,0x22,16); for(int i=0;i<32;i++)x0[i]=ldexpf(1.f,127);
    return fabsf(mxfp4_dot_f32(pk0,sc0,x0,32)-32.f)>1e-4f?3:0;}"""

C3_HARNESS = r"""#include <stdio.h>
int main(void){
    size_t o[8],e9[4]={0,1,2,3},e7[4]={4,5,0,1};
    if(ring_causal_slots(3,0,8,o)||ring_causal_slots(3,5,4,o)||ring_causal_slots(3,4,8,NULL))return 1;
    if(ring_causal_slots(0,4,6,o)!=1||o[0]!=0)return 2;
    if(ring_causal_slots(2,4,6,o)!=3||o[0]!=0||o[1]!=1||o[2]!=2)return 3;
    if(ring_causal_slots(9,4,6,o)!=4||memcmp(o,e9,sizeof(e9)))return 4;
    if(ring_causal_slots(7,4,6,o)!=4||memcmp(o,e7,sizeof(e7)))return 5;
    return 0;}"""

PY1_TEST = """calls=[
 {"call_id":"c1","parent_call_id":None,"prompt_tokens":[1,2],"completion_tokens":[3]},
 {"call_id":"s1","parent_call_id":"c1","prompt_tokens":[1,2,3,9],"completion_tokens":[10]},
 {"call_id":"s2","parent_call_id":"c1","prompt_tokens":[1,2,3,9,10,11],"completion_tokens":[12]},
 {"call_id":"c2","parent_call_id":None,"prompt_tokens":[1,2,3,4],"completion_tokens":[5]},
 {"call_id":"c3_compact","parent_call_id":None,"prompt_tokens":[99,5,6],"completion_tokens":[7]},
 {"call_id":"c4","parent_call_id":None,"prompt_tokens":[99,5,6,7,8],"completion_tokens":[9]}]
assert coalesce_atif_calls(calls)==[["c1","c2"],["s1","s2"],["c3_compact","c4"]]
calls2=[{"call_id":"a1","parent_call_id":None,"prompt_tokens":[1],"completion_tokens":[2]},
 {"call_id":"b1","parent_call_id":None,"prompt_tokens":[1,2,3],"completion_tokens":[4]},
 {"call_id":"a_fork","parent_call_id":None,"prompt_tokens":[1,2,8],"completion_tokens":[9]}]
assert coalesce_atif_calls(calls2)==[["a1","b1"],["a_fork"]]"""

PY2_TEST = """raw='Hi < b and <tool_cX! <tool_call>{"name":"read_file","a":1}</tool_call> mid <tool_call>{"x":2}</tool_call> tail <tool_'
for step in (1,2,3,7,len(raw)):
    ex=StreamToolExtractor(); vis,tools="",[]
    for i in range(0,len(raw),step):
        v,t=ex.feed(raw[i:i+step]); assert "<tool_call>" not in v and "</tool_call>" not in v
        vis+=v; tools.extend(t)
    vis+=ex.flush()
    assert vis=="Hi < b and <tool_cX!  mid  tail <tool_" and tools==['{"name":"read_file","a":1}','{"x":2}']
ex2=StreamToolExtractor(); v1,t1=ex2.feed("ok<tool_call>unclosed")
assert v1+ex2.flush()=="ok" and t1==[]"""

PY3_TEST = """res=best_fit_pack([[10,11],[20,21,22,23],[30,31,32,33],[40,41]],cap=6,pad_id=0)
assert len(res)==2 and res[0]["tokens"]==[10,11,20,21,22,23] and res[0]["pos_in_doc"]==[0,1,0,1,2,3]
assert res[0]["state_reset"]==[True,False,True,False,False,False] and res[0]["loss_mask"]==[1,1,1,1,1,1]
res2=best_fit_pack([[1,2,3,4,5]],cap=3,pad_id=9)
assert [b["tokens"] for b in res2]==[[1,2,3],[4,5,9]] and res2[1]["pos_in_doc"]==[0,1,0] and res2[1]["state_reset"]==[True,False,False] and res2[1]["loss_mask"]==[1,1,0]"""

COAX1_CHECKS = """#test "hidden_spend_guard_suite" {
    #assert eval_spend(0,600,100,1000).state==SpendState.invalid && eval_spend(4,-1,100,1000).state==SpendState.invalid;
    #assert eval_spend(4,600,-1,1000).state==SpendState.invalid && eval_spend(4,600,100,0).state==SpendState.invalid;
    z:=eval_spend(4,600,0,1000); #assert z.state==SpendState.ok && z.spent_cents==0;
    c:=eval_spend(1,1,1,100); #assert c.state==SpendState.ok && c.spent_cents==1;
    #assert eval_spend(1,8499,3600,10000).state==SpendState.ok && eval_spend(1,8500,3600,10000).state==SpendState.drain;
    #assert eval_spend(1,100,3600,100).state==SpendState.stop;}"""

COAX2_CHECKS = """#test "hidden_lru_suite" {
    a:=[5]u32.[1,2,3,4,5]; b:=[5]u32.[1,2,9,4,5]; c:=[2]u32.[1,2]; ts:=[4]int.[40,12,12,99];
    #assert common_prefix_len(a[..],b[..])==2 && common_prefix_len(a[..],c[..])==2 && common_prefix_len(a[0..<0],b[..])==0;
    #assert lru_victim_slot(ts[..])==1 && lru_victim_slot(ts[0..<0])==-1;}"""

COAX3_CHECKS = """#test "hidden_schulman_kl_suite" {
    #assert schulman_kl_k3(-1.5,-1.5,10.0)==0.0 && schulman_kl_k3(-1.5,-1.5,0.0)==-1.0;
    v:=schulman_kl_k3(-2.0,-1.0,10.0); vc:=schulman_kl_k3(-100.0,0.0,2.0); e2:=(exp(2.0)-1.0)-2.0;
    #assert v>0.7182 && v<0.7183 && vc>e2-1e-9 && vc<e2+1e-9;}"""

SINGLE_TURN_TASKS = [
    ("c11_bf16_rne", "c11_systems",
     "Write pure C11 function `uint16_t f32_to_bf16_rne(float x)` (`<stdint.h>`, `<string.h>`, no `main()`). "
     "Rules: bitcast via `memcpy`; preserve sign of `+-0.0f` and `+-Inf`; for any NaN, preserve sign bit and quiet via `(uint16_t)((u >> 16) | 0x0040u)`; "
     "otherwise round-to-nearest-even (`u + 0x7FFFu + ((u >> 16) & 1u)` shifted right 16, letting `0x7F7FFFFFu` overflow to `+Inf`). Return one ```c block.",
     lambda txt: compile_and_run_c11(txt, C1_HARNESS)),
    ("c11_mxfp4_dot", "c11_systems",
     "Write pure C11 function `float mxfp4_dot_f32(const uint8_t *packed_fp4, const uint8_t *scales_ue8m0, const float *x, size_t n)` (no `main()`). "
     "`n` is a multiple of 32 (`n == 0` returns `0.0f`). Element `2*i` is low nibble `packed_fp4[i] & 0x0F`, element `2*i+1` is high nibble `(packed_fp4[i] >> 4) & 0x0F`. "
     "E2M1 nibble: `bit3` is sign, magnitudes `0..7` are `{0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f}`. "
     "Block `b = k / 32` scale is `ldexpf(1.0f, (int)scales_ue8m0[b] - 127)`. Accumulate in `double` and return `float` in one ```c block.",
     lambda txt: compile_and_run_c11(txt, C2_HARNESS)),
    ("c11_ring_window", "c11_systems",
     "Write pure C11 function `size_t ring_causal_slots(size_t pos, size_t win, size_t cap, size_t *out_slots)` (no `main()`). "
     "If `win == 0 || cap < win || out_slots == NULL`, return `0`. Otherwise for causal window `start = (pos + 1 > win) ? (pos + 1 - win) : 0` through `pos` inclusive, "
     "write `t % cap` in ascending order of `t` into `out_slots[0..count-1]` and return `count = pos - start + 1`. Return one ```c block.",
     lambda txt: compile_and_run_c11(txt, C3_HARNESS)),
    ("py_atif_coalesce", "algos_py",
     "Write Python function `coalesce_atif_calls(calls: list[dict]) -> list[list[str]]`. Each dict has `call_id: str`, `parent_call_id: str | None`, "
     "`prompt_tokens: list[int]`, `completion_tokens: list[int]`. Maintain open chains (each chain can only be extended at its current tip). "
     "Call `c` extends an open chain whose tip is `last` iff `c['parent_call_id'] == last['parent_call_id']` AND `prev = last['prompt_tokens'] + last['completion_tokens']` "
     "is a strict prefix of `c['prompt_tokens']` (`len(c['prompt_tokens']) > len(prev)` and `c['prompt_tokens'][:len(prev)] == prev`). "
     "If multiple tips match, choose the one with longest `prev` (tie-break: most recently updated). Otherwise start `[c['call_id']]`. Return chains ordered by creation in one ```python block.",
     lambda txt: run_py_suite(txt, PY1_TEST)),
    ("py_stream_xml_tool", "algos_py",
     "Write Python class `StreamToolExtractor` with `__init__(self)`, `feed(self, chunk: str) -> tuple[str, list[str]]`, and `flush(self) -> str`. "
     "Stream text outside `<tool_call>...</tool_call>` immediately in `visible_text_delta` while holding back only characters needed to disambiguate a partial `<tool_call>` tag "
     "(never leak any part of `<tool_call>` or `</tool_call>` across arbitrary 1-byte chunks; emit false prefixes like `<tool_cX` once disambiguated). "
     "Each closed `<tool_call>BODY</tool_call>` appends `BODY` to `completed_tool_payloads`. On `flush()`, emit any held partial opening prefix outside a tool call, "
     "or return `\"\"` if EOF occurs inside an unclosed `<tool_call>`. Return one ```python block.",
     lambda txt: run_py_suite(txt, PY2_TEST)),
    ("py_doc_binpack", "algos_py",
     "Write Python function `best_fit_pack(docs: list[list[int]], cap: int, pad_id: int = 0) -> list[dict]`. "
     "First split any `doc` with `len(doc) > cap` into contiguous slices of at most `cap` tokens (ignore empty docs). "
     "Pack chunks in order into the open bin with the smallest remaining capacity `rem >= len(chunk)` (tie-break: earliest bin index), or open a new bin. "
     "Pad each bin to `cap` with `pad_id` and return dicts with keys `'tokens'` (`len == cap`), `'pos_in_doc'` (`0..len(chunk)-1` per chunk, `0` on pad), "
     "`'state_reset'` (`True` at index 0 of each packed chunk, `False` elsewhere including pad), and `'loss_mask'` (`1` on tokens, `0` on pad). Return one ```python block.",
     lambda txt: run_py_suite(txt, PY3_TEST)),
    ("coax_spend_guard", "coax_formal", COAX_MINI_SPEC + "\n\nWrite a standalone Coax module defining `SpendState :: enum u8 { ok; drain; stop; invalid; }`, "
     "`SpendEval :: struct { state: SpendState; spent_cents: int; }`, and `eval_spend :: (chips: int, rate_cents: int, elapsed_secs: int, budget_cents: int) -> SpendEval`. "
     "If `chips <= 0 || rate_cents < 0 || elapsed_secs < 0 || budget_cents <= 0`, return `invalid` with `spent_cents = 0`. "
     "Compute `num = chips * rate_cents * elapsed_secs`; `spent_cents` is `0` if `num == 0` else `(num + 3599) / 3600`. "
     "State is `stop` if `spent_cents >= budget_cents`, else `drain` if `spent_cents * 100 >= budget_cents * 85`, else `ok`. Include a `#test` block.",
     lambda txt: run_coax_suite(txt, COAX1_CHECKS)),
    ("coax_prefix_lru", "coax_formal", COAX_MINI_SPEC + "\n\nWrite a standalone Coax module defining `common_prefix_len :: (a: []u32, b: []u32) -> int` "
     "(length of longest common prefix) and `lru_victim_slot :: (last_used: []int) -> int` (`-1` if empty, else lowest index with minimum `last_used[i]`). Include a `#test` block.",
     lambda txt: run_coax_suite(txt, COAX2_CHECKS)),
    ("coax_schulman_kl", "coax_formal", COAX_MINI_SPEC + "\n\nWrite a standalone Coax module defining `schulman_kl_k3 :: (logp_new: f64, logp_ref: f64, max_abs_diff: f64) -> f64`. "
     "If `max_abs_diff <= 0.0`, return `-1.0`; else clamp `d = logp_ref - logp_new` to `[-max_abs_diff, max_abs_diff]`, compute `v = (exp(dc) - 1.0) - dc`, and return `0.0` if `v < 0.0` else `v`. Include a `#test` block.",
     lambda txt: run_coax_suite(txt, COAX3_CHECKS)),
]

CLIENT_PY_CANON = (
    "class StagingClient:\n    def fetch_item(self, client, key):\n        retries = 3\n        timeout_s = 5\n        return client.get(key, timeout=timeout_s)\n\n"
    "class ProdClient:\n    def fetch_item(self, client, key):\n        retries = 3\n        timeout_s = 5\n        return client.get(key, timeout=timeout_s)\n"
)
KV_RING_C_CANON = "#include <stddef.h>\nsize_t ring_slot(size_t pos, size_t cap) {\n    return pos & cap;\n}\n"
SPEND_JSON_CANON = '{\n  "chip": "v6e",\n  "drain_pct": 105,\n  "hard_stop_pct": 100,\n  "budget_cents": 2000\n}\n'

def parse_single_tool(turn: dict) -> tuple[str | None, dict | None, str]:
    ok, msg = check_no_leaks(turn.get("content", ""))
    if not ok: return None, None, msg
    tcs = turn.get("tool_calls") or []
    if len(tcs) != 1: return None, None, f"expected 1 tool_call, got {len(tcs)}"
    fn = tcs[0].get("function") or {}
    try: return fn.get("name"), json.loads(fn.get("arguments") or "{}"), "ok"
    except Exception as e: return None, None, f"invalid tool JSON: {e}"

def apply_unique_edit(orig: str, args: dict, expected_path: str) -> tuple[str | None, str]:
    if args.get("path") != expected_path: return None, f"wrong path {args.get('path')!r}"
    old_s, new_s = args.get("old_string", ""), args.get("new_string", "")
    if not old_s or orig.count(old_s) != 1: return None, f"old_string count={orig.count(old_s) if old_s else 0} (must be 1)"
    return orig.replace(old_s, new_s, 1), "ok"

AGENTIC_TASKS = [
    ("tool_disambiguate_edit",
     "Update `timeout_s = 5` to `timeout_s = 30` in `src/client.py` using `edit_file` immediately based on this snippet:\n"
     "```python\n    def fetch_item(self, client, key):\n        retries = 3\n        timeout_s = 5\n        return client.get(key, timeout=timeout_s)\n```",
     lambda n1, a1: (n1 == "edit_file" and a1.get("path") == "src/client.py",
                     "Error: edit_file failed: old_string matched 2 locations in src/client.py (StagingClient and ProdClient). Full file:\n"
                     + CLIENT_PY_CANON + "\nOnly ProdClient should have timeout_s = 30; keep StagingClient at 5."),
     lambda n2, a2: (False, "expected edit_file") if n2 != "edit_file" else (
         lambda patched, msg: (patched is not None and "class StagingClient:\n    def fetch_item(self, client, key):\n        retries = 3\n        timeout_s = 5" in patched
                               and "class ProdClient:\n    def fetch_item(self, client, key):\n        retries = 3\n        timeout_s = 30" in patched, msg)
     )(*apply_unique_edit(CLIENT_PY_CANON, a2, "src/client.py"))),
    ("tool_compiler_fix",
     "Run the test suite target `psionic/kv_ring` using `run_tests` first before making any edits.",
     lambda n1, a1: (n1 == "run_tests" and a1.get("target") == "psionic/kv_ring",
                     "FAIL psionic/kv_ring: ring_slot(8, 8) returned 8 (expected 0); ring_slot(7, 6) returned 6 (expected 1).\n"
                     "File `src/kv_ring.c`:\n" + KV_RING_C_CANON + "Note: `cap >= 1` is not restricted to powers of two. Fix `src/kv_ring.c` with `edit_file`."),
     lambda n2, a2: (False, "expected edit_file") if n2 != "edit_file" else (
         lambda patched, msg: compile_and_run_c11(patched, "int main(void){return (ring_slot(8,8)==0 && ring_slot(7,6)==1)?0:1;}") if patched else (False, msg)
     )(*apply_unique_edit(KV_RING_C_CANON, a2, "src/kv_ring.c"))),
    ("tool_read_then_patch",
     "Read `psionic/config/spend.json` first with `read_file` so we can inspect the spend-guard configuration.",
     lambda n1, a1: (n1 == "read_file" and a1.get("path") == "psionic/config/spend.json",
                     SPEND_JSON_CANON + "\nValidation error: drain_pct (105) must be 85 while preserving all other keys. Fix `psionic/config/spend.json` with `edit_file`."),
     lambda n2, a2: (False, "expected edit_file") if n2 != "edit_file" else (
         lambda patched, msg: (json.loads(patched) == {"chip": "v6e", "drain_pct": 85, "hard_stop_pct": 100, "budget_cents": 2000}, "ok") if patched else (False, msg)
     )(*apply_unique_edit(SPEND_JSON_CANON, a2, "psionic/config/spend.json"))),
]

def run_self_test() -> int:
    refs = {
        "c11_bf16_rne": "uint16_t f32_to_bf16_rne(float x){uint32_t u;memcpy(&u,&x,4);if((u&0x7F800000u)==0x7F800000u&&(u&0x7FFFFFu))return(uint16_t)((u>>16)|0x40u);return(uint16_t)((u+0x7FFFu+((u>>16)&1u))>>16);}",
        "c11_mxfp4_dot": "float mxfp4_dot_f32(const uint8_t*p,const uint8_t*s,const float*x,size_t n){static const float t[16]={0,.5f,1,1.5f,2,3,4,6,0,-.5f,-1,-1.5f,-2,-3,-4,-6};double a=0;for(size_t k=0;k<n;k++){uint8_t v=(k&1)?(p[k>>1]>>4):(p[k>>1]&15);a+=(double)(t[v]*ldexpf(1.f,(int)s[k>>5]-127))*(double)x[k];}return(float)a;}",
        "c11_ring_window": "size_t ring_causal_slots(size_t p,size_t w,size_t c,size_t*o){if(!w||c<w||!o)return 0;size_t s=(p+1>w)?(p+1-w):0,k=0;for(size_t t=s;t<=p;t++)o[k++]=t%c;return k;}",
        "py_atif_coalesce": "def coalesce_atif_calls(calls):\n ch=[]\n for c in calls:\n  best=-1;bl=-1\n  for i,(ids,sc,tip,u) in enumerate(ch):\n   if sc==c['parent_call_id'] and len(c['prompt_tokens'])>len(tip) and c['prompt_tokens'][:len(tip)]==tip:\n    if len(tip)>bl or (len(tip)==bl and u>ch[best][3]): best=i;bl=len(tip)\n  nt=c['prompt_tokens']+c['completion_tokens']\n  if best>=0: ch[best]=[ch[best][0]+[c['call_id']],c['parent_call_id'],nt,len(calls)+len(ch[best][0])]\n  else: ch.append(([c['call_id']],c['parent_call_id'],nt,0))\n return [x[0] for x in ch]",
        "py_stream_xml_tool": "class StreamToolExtractor:\n def __init__(s): s.b=''; s.m=0\n def feed(s,c):\n  s.b+=c; v=''; t=[]; O='<tool_call>'; C='</tool_call>'\n  while s.b:\n   if s.m==0:\n    i=s.b.find(O)\n    if i>=0: v+=s.b[:i]; s.b=s.b[i+len(O):]; s.m=1; continue\n    k=next((k for k in range(min(len(O)-1,len(s.b)),0,-1) if O.startswith(s.b[-k:])),0)\n    v+=s.b[:len(s.b)-k]; s.b=s.b[len(s.b)-k:]; break\n   else:\n    j=s.b.find(C)\n    if j>=0: t.append(s.b[:j]); s.b=s.b[j+len(C):]; s.m=0; continue\n    break\n  return v,t\n def flush(s):\n  r=s.b if s.m==0 else ''; s.b=''; s.m=0; return r",
        "py_doc_binpack": "def best_fit_pack(docs,cap,pad_id=0):\n cs=[d[i:i+cap] for d in docs if d for i in range(0,len(d),cap)]; bins=[]\n for c in cs:\n  cands=[(cap-len(b['t']),i) for i,b in enumerate(bins) if cap-len(b['t'])>=len(c)]\n  if cands: b=bins[min(cands)[1]]\n  else: b={'t':[],'p':[],'r':[],'m':[]}; bins.append(b)\n  b['t']+=c; b['p']+=list(range(len(c))); b['r']+=[True]+[False]*(len(c)-1); b['m']+=[1]*len(c)\n return [{'tokens':b['t']+[pad_id]*(cap-len(b['t'])),'pos_in_doc':b['p']+[0]*(cap-len(b['t'])),'state_reset':b['r']+[False]*(cap-len(b['t'])),'loss_mask':b['m']+[0]*(cap-len(b['t']))} for b in bins]",
        "coax_spend_guard": "SpendState :: enum u8 { ok; drain; stop; invalid; }\nSpendEval :: struct { state: SpendState; spent_cents: int; }\neval_spend :: (c: int, r: int, s: int, b: int) -> SpendEval {\n if c <= 0 || r < 0 || s < 0 || b <= 0 { return SpendEval.{ state = SpendState.invalid, spent_cents = 0 }; }\n n := c * r * s; sp := ifx n == 0 then 0 else (n + 3599) / 3600;\n st := ifx sp >= b then SpendState.stop else ifx sp * 100 >= b * 85 then SpendState.drain else SpendState.ok;\n return SpendEval.{ state = st, spent_cents = sp };\n}\n#test \"s\" { #assert eval_spend(1, 100, 3600, 200).state == SpendState.ok; }",
        "coax_prefix_lru": "common_prefix_len :: (a: []u32, b: []u32) -> int {\n lim := ifx a.count < b.count then a.count else b.count; i := 0;\n while i < lim && a[i] == b[i] { i += 1; }\n return i;\n}\nlru_victim_slot :: (u: []int) -> int {\n if u.count == 0 { return -1; }\n m := 0; for i: 1..<u.count { if u[i] < u[m] { m = i; } }\n return m;\n}\n#test \"l\" { x := [2]u32.[1, 2]; #assert common_prefix_len(x[..], x[..]) == 2; }",
        "coax_schulman_kl": "schulman_kl_k3 :: (ln: f64, lr: f64, m: f64) -> f64 {\n if m <= 0.0 { return -1.0; }\n d := lr - ln; dc := ifx d < -m then -m else ifx d > m then m else d;\n v := (exp(dc) - 1.0) - dc; return ifx v < 0.0 then 0.0 else v;\n}\n#test \"k\" { #assert schulman_kl_k3(-1.0, -1.0, 5.0) == 0.0; }",
    }
    for tid, _, _, fn in SINGLE_TURN_TASKS:
        lok, lmsg = check_no_leaks(refs[tid], has_tools=False)
        ok, detail = fn(refs[tid])
        assert lok and ok, f"self-test failed on {tid}: {lmsg if not lok else detail}"
    t2_mocks = [
        ("edit_file", {"path": "src/client.py", "old_string": "class ProdClient:\n    def fetch_item(self, client, key):\n        retries = 3\n        timeout_s = 5", "new_string": "class ProdClient:\n    def fetch_item(self, client, key):\n        retries = 3\n        timeout_s = 30"}),
        ("edit_file", {"path": "src/kv_ring.c", "old_string": "return pos & cap;", "new_string": "return pos % cap;"}),
        ("edit_file", {"path": "psionic/config/spend.json", "old_string": '"drain_pct": 105', "new_string": '"drain_pct": 85'}),
    ]
    for (tid, _, _, v2), (n2, a2) in zip(AGENTIC_TASKS, t2_mocks):
        ok, detail = v2(n2, a2)
        assert ok, f"self-test failed on {tid}: {detail}"
    print("oa_shootout_v1 self-test: 12/12 verifiers PASS")
    return 0

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://127.0.0.1:8093/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--out", default="/tmp/shootout_out.json")
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--reasoning-effort", default="", choices=("", "off", "low", "medium", "high", "xhigh", "auto"))
    ap.add_argument("--only", default="")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test: return run_self_test()
    results, sys_msg = [], {"role": "system", "content": "You are a precise systems software engineer. Follow signatures and constraints strictly."}
    for tid, cat, prompt, verifier in SINGLE_TURN_TASKS:
        if args.only and args.only not in tid: continue
        r = sse_chat(args.endpoint, args.model, [sys_msg, {"role": "user", "content": prompt}], max_tokens=args.max_tokens, reasoning_effort=args.reasoning_effort)
        leak_ok, leak_msg = check_no_leaks(r["content"], has_tools=False)
        ver_ok, detail = verifier(r["content"]) if leak_ok else (False, leak_msg)
        rec = {"task_id": tid, "category": cat, "passed": bool(leak_ok and ver_ok), "detail": detail, "ttft_ms": r["ttft_ms"], "tok_s": r["tok_s"],
               "total_ms": r["total_ms"], "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
               "reasoning_tokens": r["reasoning_tokens"], "finish_reason": r["finish_reason"]}
        results.append(rec)
        print(f"[{tid}] {'PASS' if rec['passed'] else 'FAIL'} | ttft={rec['ttft_ms']}ms tok/s={rec['tok_s']} reason_tok={rec['reasoning_tokens']} | {detail}", flush=True)
    for tid, user_p, v_turn1, v_turn2 in AGENTIC_TASKS:
        if args.only and args.only not in tid: continue
        msgs = [{"role": "system", "content": "You are a coding agent. Use the provided tools directly without emitting raw XML tags in text."}, {"role": "user", "content": user_p}]
        t1 = sse_chat(args.endpoint, args.model, msgs, max_tokens=args.max_tokens, tools=TOOLS_SCHEMA, reasoning_effort=args.reasoning_effort)
        n1, a1, m1 = parse_single_tool(t1)
        ok1, tool_feedback = v_turn1(n1, a1) if n1 else (False, m1)
        passed, detail = False, f"turn1_fail: {tool_feedback if not ok1 else m1}"
        t2 = {"ttft_ms": 0.0, "tok_s": 0.0, "total_ms": 0.0, "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "finish_reason": None, "cached_tokens": 0}
        if ok1:
            asst = {"role": "assistant", "content": t1["content"] or "", "tool_calls": t1["tool_calls"], **({"reasoning_content": t1["reasoning_content"]} if t1["reasoning_content"] else {})}
            msgs.extend([asst, {"role": "tool", "tool_call_id": t1["tool_calls"][0]["id"], "content": tool_feedback}])
            t2 = sse_chat(args.endpoint, args.model, msgs, max_tokens=args.max_tokens, tools=TOOLS_SCHEMA, reasoning_effort=args.reasoning_effort)
            n2, a2, m2 = parse_single_tool(t2)
            passed, detail = v_turn2(n2, a2) if n2 else (False, f"turn2_parse_fail: {m2}")
        rec = {"task_id": tid, "category": "tool_agentic", "passed": bool(passed), "detail": detail, "ttft_ms": round(t1["ttft_ms"], 2), "turn2_ttft_ms": round(t2["ttft_ms"], 2),
               "tok_s": round((t1["tok_s"] + t2["tok_s"]) / (2.0 if ok1 and t2["tok_s"] > 0 else 1.0), 2), "total_ms": round(t1["total_ms"] + t2["total_ms"], 2),
               "prompt_tokens": t1["prompt_tokens"] + t2["prompt_tokens"], "completion_tokens": t1["completion_tokens"] + t2["completion_tokens"],
               "reasoning_tokens": t1["reasoning_tokens"] + t2["reasoning_tokens"], "cached_tokens": t1["cached_tokens"] + t2.get("cached_tokens", 0),
               "finish_reason": f"{t1['finish_reason']}->{t2['finish_reason']}"}
        results.append(rec)
        print(f"[{tid}] {'PASS' if passed else 'FAIL'} | t1_ttft={rec['ttft_ms']}ms t2_ttft={rec['turn2_ttft_ms']}ms tok/s={rec['tok_s']} reason_tok={rec['reasoning_tokens']} | {detail}", flush=True)
    summary = {"model": args.model, "endpoint": args.endpoint, "reasoning_effort": args.reasoning_effort or None,
               "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "passed": sum(1 for r in results if r["passed"]), "total": len(results),
               "by_category": {c: f"{sum(1 for r in results if r['category']==c and r['passed'])}/{sum(1 for r in results if r['category']==c)}" for c in ("c11_systems", "tool_agentic", "algos_py", "coax_formal")},
               "median_ttft_ms": round(sorted([r["ttft_ms"] for r in results])[len(results)//2], 2) if results else 0.0,
               "mean_tok_s": round(sum(r["tok_s"] for r in results) / max(len(results), 1), 2),
               "total_reasoning_tokens": sum(r["reasoning_tokens"] for r in results), "total_completion_tokens": sum(r["completion_tokens"] for r in results), "tasks": results}
    with open(args.out, "w", encoding="utf-8") as f: json.dump(summary, f, indent=2)
    print(f"SUMMARY {args.model}: {summary['passed']}/{summary['total']} passed | {summary['by_category']} | mean_tok/s={summary['mean_tok_s']} -> {args.out}")
    return 0

if __name__ == "__main__": raise SystemExit(main())
