import { Plugin } from "@opencode/plugin"
import { spawn } from "node:child_process"

const HOST = process.env.NEON_ROUTER_HOST || "127.0.0.1"
const PORT = Number(process.env.NEON_ROUTER_PORT || "8787")
const HEALTH_URL = `http://${HOST}:${PORT}/health`
const PYTHON = process.env.NEON_ROUTER_PYTHON || "python3"
const ENV_FILE = process.env.GEMINI_OFFLOAD_ENV_FILE || `${process.env.HOME}/.config/gemini-offload/.env`
const FLOCK = process.env.NEON_ROUTER_FLOCK || "flock"
const LOCK_FILE = process.env.NEON_ROUTER_LOCK || "/tmp/neon-router-gateway.lock"

let inFlight: Promise<void> | null = null

async function isHealthy(): Promise<boolean> {
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), 800)
  try {
    const res = await fetch(HEALTH_URL, { signal: controller.signal })
    return res.ok
  } catch {
    return false
  } finally {
    clearTimeout(timer)
  }
}

async function waitForHealthy(attempts = 24): Promise<boolean> {
  for (let i = 0; i < attempts; i++) {
    if (await isHealthy()) return true
    await new Promise((r) => setTimeout(r, 250))
  }
  return false
}

async function startGateway(): Promise<void> {
  if (await isHealthy()) return
  // flock guarantees a single gateway process across repeated plugin loads.
  const child = spawn(
    FLOCK,
    ["-n", LOCK_FILE, PYTHON, "-m", "gemini_offload.gateway", "--host", HOST, "--port", String(PORT)],
    {
      detached: true,
      stdio: "ignore",
      env: {
        ...process.env,
        GEMINI_OFFLOAD_ENV_FILE: ENV_FILE,
      },
    },
  )
  child.on("error", (err) => {
    console.error("[neon-router-autostart] failed to spawn gateway:", err)
  })
  child.unref()
  const ok = await waitForHealthy()
  if (!ok) {
    console.error("[neon-router-autostart] gateway did not become healthy on " + HEALTH_URL)
  }
}

function ensureGateway(): Promise<void> {
  if (!inFlight) {
    inFlight = startGateway().finally(() => {
      inFlight = null
    })
  }
  return inFlight
}

// Keeps the local Neon Router gateway alive while OpenCode runs.
export default Plugin.define({
  id: "neon-router-autostart",
  async setup() {
    void ensureGateway()
    const timer = setInterval(() => void ensureGateway(), 20_000)
    return () => clearInterval(timer)
  },
})
