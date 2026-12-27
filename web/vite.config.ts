import { defineConfig } from "vitest/config";

// Relative paths, because GitHub Pages serves the site from a subfolder.
export default defineConfig({
  base: "./",
  test: { include: ["tests/*.test.ts"] },
});
