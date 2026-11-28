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

Necesitas `git`, `gh`, Python ≥ 3.10, y los CLIs `claude` y `codex` con sesión iniciada.

```bash
claude --version && codex --version && gh --version   # comprobar que están
gh auth login            # si no lo has hecho (GitHub.com, HTTPS, login por navegador)
gh auth setup-git        # para que git push use esa sesión
codex login              # login con tu cuenta de ChatGPT
claude                   # si no tienes sesión, /login dentro y luego /exit

git clone https://github.com/enriquerodriguezcamacho/layerwise-collapse.git
cd layerwise-collapse
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
python -m pytest -q      # debe pasar
git config user.name "Enrique Rodríguez"; git config user.email "<tu email de GitHub>"
```

Prueba corta antes de irte (un solo issue, mirando):

```bash
python .agents/orchestrator.py status
python .agents/orchestrator.py run --max-issues 1
```

## Toda la noche

Que Windows no se suspenda (Configuración > Sistema > Energía > Suspender: Nunca, con el
cargador puesto) y no cierres las terminales.

**Terminal 1** (trabaja):

```bash
cd ~/layerwise-collapse && source .venv/bin/activate
mkdir -p .agents/runs
python .agents/orchestrator.py run 2>&1 | tee -a .agents/runs/noche.log
```

**Terminal 2** (vigilar):

```bash
cd ~/layerwise-collapse && source .venv/bin/activate
watch -n 120 python .agents/orchestrator.py status     # cola, quién lleva cada issue
# o bien: tail -f .agents/runs/noche.log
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
