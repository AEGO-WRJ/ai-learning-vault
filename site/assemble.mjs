import { copyFileSync, mkdirSync, readdirSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = fileURLToPath(new URL('../', import.meta.url))
function copy(source, destination) {
  const output = join(root, '_site', destination)
  mkdirSync(dirname(output), { recursive: true })
  copyFileSync(join(root, source), output)
}

for (const name of ['index.html', 'styles.css', 'app.js']) copy('site/' + name, name)
copy('assets/app-icon.svg', 'media/app-icon.svg')
for (const name of readdirSync(join(root, 'assets/screenshots'))) {
  if (name.endsWith('.png')) copy('assets/screenshots/' + name, 'media/screenshots/' + name)
}
for (const plate of ['attention-evolution', 'flash-attention-evo', 'megatron-tp-sp', 'grpo-dapo-rlvr']) {
  copy(`frontend/public/diagrams/${plate}.png`, `media/diagrams/${plate}.png`)
}
