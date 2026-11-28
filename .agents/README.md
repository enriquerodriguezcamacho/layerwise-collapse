# Claude Code + Codex por turnos

`orchestrator.py` hace que Claude Code y Codex desarrollen el proyecto solos, issue a issue,
usando tus logins de suscripción en WSL (sin API keys).

```
cola de issues (etiqueta queue, en orden, respetando "Depende de: #N")
   │
   ├─ implementa A ──► tests ──(fallan)──► A arregla (hasta 2 veces)
   │                     │
   │                     ▼
   │                 PR abierto ──► revisa B (solo lectura, veredicto JSON)
   │                                   │
   │                        request_changes ──► A aplica cambios ──► revisa B otra vez
   │                                   │
   │                                approve ──► merge squash + cierra issue
   │                                              + B crea issues de seguimiento
   └─ siguiente issue: implementa B, revisa A ...
```

- **Asignación**: etiqueta `agent:claude` / `agent:codex`. Si un issue no la tiene, se le asigna
  al agente al que le toca (alternan). Si se la pones tú, se respeta.
- **Lo que se le dice a cada agente**: `.agents/prompts/*.md` (implementar, arreglar tests,
  revisar, aplicar revisión). Las reglas comunes están en `AGENTS.md`.
- **Atascos**: si los tests no pasan o el revisor sigue rechazando, el issue queda con
  `status:needs-human`, el trabajo queda en su rama y el orquestador sigue con otro issue
  que no dependa de él. Tras 3 atascos seguidos, para.
- **Límites de uso** de la suscripción: espera 20 min y reintenta, hasta 6 h.
- **Rutas protegidas**: si un agente toca `.agents/`, `.github/`, `AGENTS.md` o `CLAUDE.md`,
  se revierte.
- Todo es configurable en `.agents/config.json` (modelos, tiempos, rondas, permisos).

## Preparación en WSL (una vez)

```bash
# Paquetes base (Ubuntu en WSL2)
sudo apt update && sudo apt install -y git curl gh tmux python3-venv python3-pip bubblewrap

# Claude Code (necesita plan Pro o superior) y Codex (cuenta de ChatGPT)
curl -fsSL https://claude.ai/install.sh | bash
curl -fsSL https://chatgpt.com/codex/install.sh | sh
exec bash                       # recarga el PATH
claude --version && codex --version

# Logins
claude                          # sigue el login en el navegador con tu cuenta Pro; luego /exit
codex login                     # login con ChatGPT; si el navegador no vuelve: codex login --device-auth
codex login status
gh auth login                   # GitHub.com, HTTPS, login por navegador
gh auth setup-git

# Repo (en el disco de Linux, no en /mnt/c: es mucho más rápido)
cd ~ && git clone https://github.com/enriquerodriguezcamacho/layerwise-collapse.git
cd layerwise-collapse
git config user.name "Enrique Rodríguez" && git config user.email "<tu email de GitHub>"
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
python -m pytest -q             # debe pasar

# Abre cada agente una vez dentro del repo para marcar la carpeta como de confianza
claude                          # acepta la carpeta y /exit
codex                           # acepta la carpeta y sal con Ctrl+C

# Comprueba que los dos funcionan en modo automático
claude -p "Lee AGENTS.md y resume sus reglas en 3 líneas"
codex exec --sandbox workspace-write "Ejecuta python -m pytest -q y dime cuántos tests pasan"
```

Si el último comando de Codex falla por el sandbox, pon `"sandbox": "danger-full-access"`
en `.agents/config.json` (ver Problemas típicos).

Prueba corta antes de irte (un solo issue, mirando):

```bash
python .agents/orchestrator.py status
python .agents/orchestrator.py run --max-issues 1
```

## Toda la noche

En Windows: Configuración > Sistema > Energía > suspender "Nunca" con el cargador puesto, y
Windows Update > Pausar actualizaciones (para que no reinicie de madrugada).

Se lanza dentro de `tmux` para que, si se cierra la ventana de la terminal, el proceso siga.

**Terminal 1** (trabaja):

```bash
cd ~/layerwise-collapse && git pull && source .venv/bin/activate
tmux new -s noche
source .venv/bin/activate && mkdir -p .agents/runs
python .agents/orchestrator.py run 2>&1 | tee -a .agents/runs/noche.log
# Ctrl+B y luego D para salir sin pararlo; tmux attach -t noche para volver
```

**Terminal 2** (estado de la cola):

```bash
cd ~/layerwise-collapse && source .venv/bin/activate
watch -n 120 python .agents/orchestrator.py status
```

**Terminal 3** (qué está haciendo ahora):

```bash
tail -f ~/layerwise-collapse/.agents/runs/noche.log
```

Parar al terminar el issue en curso: `touch .agents/STOP` (bórralo para volver a arrancar).
Para cortar ya: `Ctrl+C` en la terminal 1; al relanzar, el issue `status:in-progress` se
retoma desde cero.

Por la mañana: `status`, los PRs mergeados en GitHub y los issues con `status:needs-human`
(el comentario del orquestador dice por qué se atascó). Los logs completos de cada agente
están en `.agents/runs/issue-N/`.

## Comandos

```bash
python .agents/orchestrator.py status                  # cola y siguiente turno
python .agents/orchestrator.py run                     # hasta vaciar la cola
python .agents/orchestrator.py run --max-issues 3
python .agents/orchestrator.py run --issue 7           # solo ese issue
python .agents/orchestrator.py run --no-merge          # para tras la revisión
python .agents/orchestrator.py run --dry-run           # simula sin agentes ni escrituras
python .agents/orchestrator.py setup                   # crea etiquetas
python .agents/orchestrator.py seed .agents/backlog.json   # crea issues (no duplica)
```

Para añadir trabajo, crea un issue con la etiqueta `queue` (y `Depende de: #N` si aplica).

## Problemas típicos

- **Codex falla con errores de sandbox en WSL** (Landlock/bubblewrap): pon
  `"sandbox": "danger-full-access"` en `config.json` (Codex podrá ejecutar cualquier comando).
- **Claude no puede ejecutar algún comando**: añádelo a `claude.allowed_tools`, p. ej.
  `"Bash(make *)"`. Para quitar todos los permisos pon `"permission_mode": "bypassPermissions"`.
- **`git push` pide credenciales**: `gh auth setup-git`.
- **El árbol tiene cambios sin commitear**: el orquestador no arranca; haz commit o
  `git stash` antes. Si un agente se quedó a medias, su trabajo está en `git stash list`.

## Modo manual (si prefieres pilotarlos tú)

Con cada agente abierto en su terminal, dentro del repo:

- Implementar (al que le toque): *"Implementa el issue #N de este repo
  (`gh issue view N`). Sigue AGENTS.md, crea la rama `agent/<tu-nombre>/issue-N` desde main,
  añade tests, deja `python -m pytest -q` en verde, haz commit y abre un PR con
  `Closes #N`."*
- Revisar (el otro): *"Revisa el PR #M (`gh pr diff M`) contra el issue que cierra y
  AGENTS.md. No modifiques archivos. Comenta en el PR con `gh pr comment M` un veredicto
  approve/request_changes y comentarios blocker/major/minor."*
