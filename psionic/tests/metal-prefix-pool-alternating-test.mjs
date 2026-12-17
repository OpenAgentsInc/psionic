#!/usr/bin/env node
// Firm reason: 5 (live loopback HTTP integration test for Metal --max-slots 1 4-slot prefix pool and /health prefix_pool_stats telemetry)
import { spawn } from "node:child_process"
import fs from "node:fs"
import os from "node:os"
import path from "node:path"

const home = os.homedir()
const binPath =
  process.env["PSIONIC_QWEN4_BIN"] ||
  path.resolve(import.meta.dirname, "../build/psionic-qwen4-serve")
const kernelsPath =
  process.env["PSIONIC_QWEN4_KERNELS"] ||
  path.resolve(import.meta.dirname, "../build/qwen4-kernels.metal")
const modelDir = path.join(home, ".openagents", "models", "qwen4-35b-a3b")
const modelPath = path.join(modelDir, "Qwen4-35B-A3B-Q4_K_M.gguf")
const dflashDir = path.join(modelDir, "dflash2")
const loraPath = path.join(modelDir, "psionic-surgical-lora", "adapter_model.safetensors")
const port = Number.parseInt(process.env["TEST_PORT"] || "18093", 10)
const baseUrl = `http://127.0.0.1:${port}`

function assert(cond, msg) {
  if (!cond) {
    throw new Error(`ASSERTION FAILED: ${msg}`)
  }
}

async function fetchJson(url, init) {
  const res = await fetch(url, { ...init, signal: AbortSignal.timeout(45_000) })
  const text = await res.text()
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} from ${url}: ${text.slice(0, 400)}`)
  }
  return JSON.parse(text)
}

async function waitHealthy(timeoutMs = 90_000) {
  const deadline = Date.now() + timeoutMs
  while (Date.now() < deadline) {
    try {
      const h = await fetchJson(`${baseUrl}/health`)
      if (h && h.status === "ok") return h
    } catch {
      // keep waiting
    }
    await new Promise((r) => setTimeout(r, 500))
  }
  throw new Error(`Timed out waiting for ${baseUrl}/health`)
}

async function chatTurn(messages) {
  const body = {
    model: "qwen4-35b-a3b",
    messages,
    max_tokens: 16,
    temperature: 0,
    enable_thinking: false,
    stream: false
  }
  const resp = await fetchJson(`${baseUrl}/v1/chat/completions`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body)
  })
  const promptTokens = resp?.usage?.prompt_tokens ?? 0
  const cachedTokens = resp?.usage?.prompt_tokens_details?.cached_tokens ?? 0
  const content = resp?.choices?.[0]?.message?.content ?? ""
  const hitPct = promptTokens > 0 ? (cachedTokens / promptTokens) * 100 : 0
  return { promptTokens, cachedTokens, hitPct, content }
}

const sysA =
  "You are Specialist Alpha analyzing deterministic compiler IR passes. " +
  Array.from(
    { length: 45 },
    (_, i) => `AlphaRule-${i}: preserve SSA dominance invariant #${i * 7 + 3} across CFG edge splits.`
  ).join(" ")

const sysB =
  "You are Specialist Beta auditing distributed consensus state machines. " +
  Array.from(
    { length: 45 },
    (_, i) => `BetaRule-${i}: verify Raft log term monotonicity #${i * 11 + 5} before quorum commit.`
  ).join(" ")

const tmpCacheDir = fs.mkdtempSync(path.join(os.tmpdir(), "psionic-metal-prefix-test-"))
const logPath = path.join(tmpCacheDir, "serve.log")
const logFd = fs.openSync(logPath, "w")

const args = [
  "--model",
  modelPath,
  "--kernels",
  kernelsPath,
  "--host",
  "127.0.0.1",
  "--port",
  String(port),
  "--max-slots",
  "1",
  "--prefix-slots",
  "4",
  "--auto-prefix-cache",
  "--prefix-cache-dir",
  tmpCacheDir
]
if (fs.existsSync(dflashDir)) args.push("--dflash2", dflashDir)
if (fs.existsSync(loraPath)) args.push("--lora", loraPath)

const child = spawn(binPath, args, { stdio: ["ignore", logFd, logFd] })
fs.closeSync(logFd)

try {
  const h0 = await waitHealthy(90_000)
  console.log("Initial /health prefix_pool_stats:", JSON.stringify(h0.prefix_pool_stats))
  assert(h0.backend === "psionic-metal", `expected psionic-metal, got ${h0.backend}`)
  assert(h0.max_slots === 1, `expected max_slots=1, got ${h0.max_slots}`)
  assert(h0.prefix_pool_stats?.max_slots === 4, "expected max_slots=4")
  assert(h0.prefix_pool_stats?.max_tokens > 0, `expected max_tokens>0, got ${h0.prefix_pool_stats?.max_tokens}`)
  assert(h0.prefix_pool_stats?.active_slots === 0, "expected active_slots=0 at boot")

  // Turn A1 (cold)
  const convA = [
    { role: "system", content: sysA },
    { role: "user", content: "Reply with the exact token ALPHA_ONE and nothing else." }
  ]
  const rA1 = await chatTurn(convA)
  const hA1 = await fetchJson(`${baseUrl}/health`)
  console.log("A1:", { ...rA1, stats: hA1.prefix_pool_stats })
  assert(rA1.cachedTokens === 0, `A1 expected 0 cached tokens, got ${rA1.cachedTokens}`)
  assert(hA1.prefix_pool_stats.active_slots === 1, `A1 expected active_slots=1, got ${hA1.prefix_pool_stats.active_slots}`)
  assert(hA1.prefix_pool_stats.g1_slots === 1, `A1 expected g1_slots=1`)
  assert(hA1.prefix_pool_stats.g1_used_mb > 0, `A1 expected g1_used_mb>0`)
  assert(hA1.prefix_pool_stats.misses >= 1, `A1 expected misses>=1`)

  // Turn B1 (cold, distinct conversation)
  const convB = [
    { role: "system", content: sysB },
    { role: "user", content: "Reply with the exact token BETA_ONE and nothing else." }
  ]
  const rB1 = await chatTurn(convB)
  const hB1 = await fetchJson(`${baseUrl}/health`)
  console.log("B1:", { ...rB1, stats: hB1.prefix_pool_stats })
  assert(rB1.cachedTokens === 0, `B1 expected 0 cached tokens, got ${rB1.cachedTokens}`)
  assert(hB1.prefix_pool_stats.active_slots === 2, `B1 expected active_slots=2, got ${hB1.prefix_pool_stats.active_slots}`)
  assert(hB1.prefix_pool_stats.g1_slots === 1, `B1 expected g1_slots=1`)
  assert(hB1.prefix_pool_stats.g2_slots === 1, `B1 expected g2_slots=1`)
  assert(hB1.prefix_pool_stats.g2_used_mb > 0, `B1 expected g2_used_mb>0`)
  assert(hB1.prefix_pool_stats.misses >= 2, `B1 expected misses>=2`)

  // Turn A2 (alternating back to A -> must hit G2 DRAM backup!)
  convA.push({ role: "assistant", content: rA1.content })
  convA.push({ role: "user", content: "Now reply with ALPHA_TWO." })
  const rA2 = await chatTurn(convA)
  const hA2 = await fetchJson(`${baseUrl}/health`)
  console.log("A2:", { ...rA2, stats: hA2.prefix_pool_stats })
  assert(rA2.hitPct >= 85, `A2 expected >=85% cache hit across alternation, got ${rA2.hitPct.toFixed(1)}% (${rA2.cachedTokens}/${rA2.promptTokens})`)
  assert(hA2.prefix_pool_stats.g2_hits >= 1, `A2 expected g2_hits>=1, got ${hA2.prefix_pool_stats.g2_hits}`)
  assert(hA2.prefix_pool_stats.last_g2_restore_ms > 0, `A2 expected last_g2_restore_ms>0`)
  assert(hA2.prefix_pool_stats.active_slots === 2, `A2 expected active_slots=2 (coalesced)`)

  // Turn B2 (alternating back to B -> must hit G2 DRAM backup!)
  convB.push({ role: "assistant", content: rB1.content })
  convB.push({ role: "user", content: "Now reply with BETA_TWO." })
  const rB2 = await chatTurn(convB)
  const hB2 = await fetchJson(`${baseUrl}/health`)
  console.log("B2:", { ...rB2, stats: hB2.prefix_pool_stats })
  assert(rB2.hitPct >= 85, `B2 expected >=85% cache hit across alternation, got ${rB2.hitPct.toFixed(1)}% (${rB2.cachedTokens}/${rB2.promptTokens})`)
  assert(hB2.prefix_pool_stats.g2_hits >= 2, `B2 expected g2_hits>=2, got ${hB2.prefix_pool_stats.g2_hits}`)

  // Turn B3 (consecutive same conversation B -> must hit G1 live GPU KV!)
  convB.push({ role: "assistant", content: rB2.content })
  convB.push({ role: "user", content: "Now reply with BETA_THREE." })
  const rB3 = await chatTurn(convB)
  const hB3 = await fetchJson(`${baseUrl}/health`)
  console.log("B3:", { ...rB3, stats: hB3.prefix_pool_stats })
  assert(rB3.hitPct >= 85, `B3 expected >=85% cache hit on G1, got ${rB3.hitPct.toFixed(1)}%`)
  assert(hB3.prefix_pool_stats.g1_hits >= 1, `B3 expected g1_hits>=1, got ${hB3.prefix_pool_stats.g1_hits}`)
  assert(hB3.prefix_pool_stats.last_g1_restore_ms > 0, `B3 expected last_g1_restore_ms>0`)

  // Turn A3 (alternating back to A again -> must hit G2 DRAM backup!)
  convA.push({ role: "assistant", content: rA2.content })
  convA.push({ role: "user", content: "Now reply with ALPHA_THREE." })
  const rA3 = await chatTurn(convA)
  const hA3 = await fetchJson(`${baseUrl}/health`)
  console.log("A3:", { ...rA3, stats: hA3.prefix_pool_stats })
  assert(rA3.hitPct >= 85, `A3 expected >=85% cache hit across second alternation, got ${rA3.hitPct.toFixed(1)}%`)
  assert(hA3.prefix_pool_stats.g2_hits >= 3, `A3 expected g2_hits>=3, got ${hA3.prefix_pool_stats.g2_hits}`)

  console.log("PASS: Metal --max-slots 1 alternating 2-conversation 4-slot prefix pool & /health prefix_pool_stats verified!")
} catch (err) {
  try {
    console.error("--- serve.log tail ---")
    console.error(fs.readFileSync(logPath, "utf8").slice(-2000))
  } catch {
    // ignore
  }
  throw err
} finally {
  if (child.exitCode === null) {
    child.kill("SIGTERM")
    await new Promise((r) => setTimeout(r, 1500))
    if (child.exitCode === null) child.kill("SIGKILL")
  }
  fs.rmSync(tmpCacheDir, { recursive: true, force: true })
}
