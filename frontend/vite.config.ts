import { resolve } from "node:path"
import tailwindcss from "@tailwindcss/vite"
import react from "@vitejs/plugin-react"
import { defineConfig } from "vite"

// Build output goes to ../web, which FastAPI serves at /static (index.html at "/").
export default defineConfig({
  base: "/static/",
  plugins: [react(), tailwindcss()],
  resolve: { alias: { "@": resolve(import.meta.dirname, "./src") } },
  build: { outDir: "../web", emptyOutDir: true },
  server: { proxy: { "/api": "http://localhost:8000" } },
})
