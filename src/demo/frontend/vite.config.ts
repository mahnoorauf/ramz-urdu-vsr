import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// base "./" lets the built page work from any folder or from the FastAPI server at "/".
// In development, /api calls go to the backend started with:
//   uvicorn --app-dir src/demo/backend server:app --port 8000
export default defineConfig({
  base: "./",
  plugins: [react(), tailwindcss()],
  server: { port: 5173, proxy: { "/api": "http://127.0.0.1:8000" } },
});
