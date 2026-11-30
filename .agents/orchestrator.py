#!/usr/bin/env python3
"""Orquestador secuencial Claude Code <-> Codex sobre issues de GitHub.

Cada turno:
  1. Elige el siguiente issue de la cola (etiqueta ``queue``, dependencias cerradas).
  2. Se lo asigna a un agente (etiqueta ``agent:claude`` / ``agent:codex``), alternando.
  3. El agente implementa en una rama ``agent/<agente>/issue-<n>``.
  4. El orquestador pasa los tests; si fallan, el mismo agente intenta arreglarlo.
  5. Abre un PR y el OTRO agente lo revisa (veredicto en JSON). Si pide cambios, el
     implementador los aplica (hasta ``max_review_rounds``).
  6. Merge (squash), cierra el issue y crea los issues de seguimiento que proponga el revisor.
  7. El revisor de este turno es el implementador del siguiente.

Solo depende de la librería estándar, ``git``, ``gh`` (autenticado) y los CLIs ``claude`` y
``codex``. Toda la interacción con GitHub va por la API REST (``gh api``).

Uso:
    python .agents/orchestrator.py setup                 # crea las etiquetas
    python .agents/orchestrator.py seed .agents/backlog.json
    python .agents/orchestrator.py status
    python .agents/orchestrator.py run [--max-issues N] [--issue N] [--dry-run]

Para parar de forma limpia al acabar el issue en curso: ``touch .agents/STOP``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path
from string import Template

ROOT = Path(__file__).resolve().parents[1]
AGENTS_DIR = ROOT / ".agents"
RUNS_DIR = AGENTS_DIR / "runs"
AGENTS = ("claude", "codex")

LABEL_QUEUE = "queue"
LABEL_WIP = "status:in-progress"
LABEL_HUMAN = "status:needs-human"
LABEL_GPU = "needs-gpu"
LABELS = {
    LABEL_QUEUE: ("0e8a16", "En la cola de los agentes"),
    LABEL_WIP: ("fbca04", "Un agente está trabajando en ello"),
    LABEL_HUMAN: ("d93f0b", "Los agentes se han atascado: necesita intervención humana"),
    LABEL_GPU: ("5319e7", "La ejecución real necesita la DGX"),
    "agent:claude": ("d4a373", "Asignado a Claude Code"),
    "agent:codex": ("1d76db", "Asignado a Codex"),
    "fase:1": ("c5def5", "Replicación"),
    "fase:2": ("c5def5", "Diagnóstico"),
    "fase:3": ("c5def5", "Mitigación"),
    "infra": ("ededed", "Infraestructura del proyecto"),
}

# Rutas que los agentes no pueden tocar (se revierten tras cada ejecución).
PROTECTED = (".agents", ".github", "AGENTS.md", "CLAUDE.md")
# Credenciales que no deben llegar a procesos que no las necesitan.
SECRET_ENV = ("ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN", "OPENAI_API_KEY", "CODEX_API_KEY",
              "GH_TOKEN", "GITHUB_TOKEN")
AGENT_ENV = {
    "claude": ("ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN"),
    "codex": ("OPENAI_API_KEY", "CODEX_API_KEY"),
}

DEP_RE = re.compile(r"(?im)^\s*(?:depende de|depends on)\s*:?\s*(.+)$")


class StopRun(Exception):
    """Fallo que requiere intervención humana; detiene el bucle."""


# --------------------------------------------------------------------------- utilidades

def log(msg: str) -> None:
    print(f"[orq {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def other(agent: str) -> str:
    return AGENTS[1] if agent == AGENTS[0] else AGENTS[0]


def load_config() -> dict:
    return json.loads((AGENTS_DIR / "config.json").read_text())


# Prompts y schema se leen una sola vez al arrancar: así no dependen de la rama en la que
# esté el árbol de trabajo ni de lo que un agente haga en mitad de la ejecución.
_PROMPTS: dict[str, str] = {p.name: p.read_text() for p in (AGENTS_DIR / "prompts").glob("*.md")}
REVIEW_SCHEMA = (AGENTS_DIR / "review.schema.json").read_text()


def render(name: str, **kw) -> str:
    return Template(_PROMPTS[name]).safe_substitute({k: str(v) for k, v in kw.items()})


def run(cmd: list[str], *, input: str | None = None, check: bool = True,
        timeout: float | None = None, env: dict | None = None) -> subprocess.CompletedProcess:
    r = subprocess.run(cmd, cwd=ROOT, input=input, text=True, capture_output=True,
                       timeout=timeout, env=env)
    if check and r.returncode != 0:
        raise RuntimeError(f"`{' '.join(cmd[:4])}...` falló ({r.returncode}):\n"
                           f"{r.stderr[-3000:]}\n{r.stdout[-1500:]}")
    return r


def scrubbed_env(keep: tuple[str, ...] = ()) -> dict:
    """Entorno sin credenciales, salvo las de ``keep`` (y sin variables vacías de ``keep``)."""
    env = {k: v for k, v in os.environ.items() if k not in SECRET_ENV or k in keep}
    for k in keep:
        if not env.get(k):
            env.pop(k, None)
    return env


def labels_of(issue: dict) -> set[str]:
    return {lab["name"] if isinstance(lab, dict) else lab for lab in issue.get("labels", [])}


def parse_deps(body: str | None) -> list[int]:
    """Números de issue en las líneas ``Depende de: #3, #5``."""
    deps: list[int] = []
    for m in DEP_RE.finditer(body or ""):
        deps += [int(x) for x in re.findall(r"#(\d+)", m.group(1))]
    return deps


def pick_next(issues: list[dict], only: int | None = None) -> dict | None:
    """Siguiente issue a trabajar entre los abiertos.

    Prioridad: un issue que quedó ``in-progress`` (reanudación) y luego el issue de la cola
    con menor número cuyas dependencias estén todas cerradas.
    """
    open_numbers = {i["number"] for i in issues}
    ordered = sorted(issues, key=lambda i: i["number"])
    if only is not None:
        ordered = [i for i in ordered if i["number"] == only]
    for i in ordered:
        L = labels_of(i)
        if LABEL_WIP in L and LABEL_HUMAN not in L:
            return i
    for i in ordered:
        L = labels_of(i)
        if LABEL_HUMAN in L or (LABEL_QUEUE not in L and only is None):
            continue
        if any(d in open_numbers for d in parse_deps(i.get("body"))):
            continue
        return i
    return None


def choose_agent(issue: dict, last_agent: str | None, first_agent: str) -> str:
    """Respeta una etiqueta ``agent:*`` existente; si no, alterna con el último que implementó."""
    for a in AGENTS:
        if f"agent:{a}" in labels_of(issue):
            return a
    return other(last_agent) if last_agent else first_agent


# --------------------------------------------------------------------------- GitHub (REST)

class GitHub:
    def __init__(self, repo: str, dry_run: bool = False):
        self.repo = repo
        self.dry_run = dry_run

    def api(self, method: str, path: str, payload: dict | None = None, ok_codes=()) -> object:
        if self.dry_run and method != "GET":
            log(f"(dry-run) {method} {path} {json.dumps(payload or {}, ensure_ascii=False)[:200]}")
            return {"number": 0}
        cmd = ["gh", "api", "--method", method, path, "-H", "Accept: application/vnd.github+json"]
        if payload is not None:
            cmd += ["--input", "-"]
        r = run(cmd, input=json.dumps(payload) if payload is not None else None, check=False)
        if r.returncode != 0:
            if any(f"HTTP {c}" in (r.stderr + r.stdout) for c in ok_codes):
                return {}
            raise RuntimeError(f"gh api {method} {path} falló:\n{r.stderr[-2000:]}{r.stdout[-1000:]}")
        return json.loads(r.stdout) if r.stdout.strip() else {}

    def r(self, path: str) -> str:
        return f"repos/{self.repo}/{path}"

    def list_issues(self, state: str = "open", labels: str | None = None) -> list[dict]:
        out, page = [], 1
        while True:
            q = {"state": state, "per_page": 100, "page": page}
            if labels:
                q["labels"] = labels
            batch = self.api("GET", self.r("issues?" + urllib.parse.urlencode(q)))
            out += [i for i in batch if "pull_request" not in i]
            if len(batch) < 100:
                return out
            page += 1

    def last_implementer(self) -> str | None:
        best, when = None, ""
        for a in AGENTS:
            q = urllib.parse.urlencode({"state": "closed", "labels": f"agent:{a}",
                                        "sort": "updated", "direction": "desc", "per_page": 5})
            for i in self.api("GET", self.r(f"issues?{q}")):
                if "pull_request" in i or not i.get("closed_at"):
                    continue
                if i["closed_at"] > when:
                    best, when = a, i["closed_at"]
        return best

    def ensure_label(self, name: str, color: str, desc: str) -> None:
        self.api("POST", self.r("labels"), {"name": name, "color": color, "description": desc},
                 ok_codes=(422,))

    def add_labels(self, n: int, labels: list[str]) -> None:
        self.api("POST", self.r(f"issues/{n}/labels"), {"labels": labels})

    def remove_label(self, n: int, label: str) -> None:
        self.api("DELETE", self.r(f"issues/{n}/labels/{urllib.parse.quote(label, safe='')}"),
                 ok_codes=(404,))

    def comment(self, n: int, body: str) -> None:
        self.api("POST", self.r(f"issues/{n}/comments"), {"body": body[:65000]})

    def create_issue(self, title: str, body: str, labels: list[str]) -> int:
        return self.api("POST", self.r("issues"),
                        {"title": title, "body": body, "labels": labels})["number"]

    def close_issue(self, n: int) -> None:
        # 422 = ya lo ha cerrado GitHub al mergear el PR con "Closes #n".
        self.api("PATCH", self.r(f"issues/{n}"), {"state": "closed", "state_reason": "completed"},
                 ok_codes=(422,))

    def find_pr(self, branch: str) -> int | None:
        owner = self.repo.split("/")[0]
        q = urllib.parse.urlencode({"head": f"{owner}:{branch}", "state": "open"})
        prs = self.api("GET", self.r(f"pulls?{q}"))
        return prs[0]["number"] if prs else None

    def create_pr(self, title: str, head: str, base: str, body: str) -> int:
        return self.api("POST", self.r("pulls"),
                        {"title": title, "head": head, "base": base, "body": body[:65000]})["number"]

    def update_pr(self, n: int, body: str) -> None:
        self.api("PATCH", self.r(f"pulls/{n}"), {"body": body[:65000]})

    def merge_pr(self, n: int, title: str) -> None:
        self.api("PUT", self.r(f"pulls/{n}/merge"),
                 {"merge_method": "squash", "commit_title": title})

    def delete_branch(self, branch: str) -> None:
        self.api("DELETE", self.r(f"git/refs/heads/{branch}"), ok_codes=(404, 422))


# --------------------------------------------------------------------------- git

class Git:
    def __init__(self, base: str, dry_run: bool = False):
        self.base = base
        self.dry_run = dry_run

    def __call__(self, *args: str, check: bool = True) -> str:
        return run(["git", *args], check=check).stdout.strip()

    def repo_slug(self) -> str:
        if os.environ.get("AGENTS_REPO"):
            return os.environ["AGENTS_REPO"]
        url = self("remote", "get-url", "origin")
        m = re.search(r"github\.com[:/](.+?)(?:\.git)?/?$", url)
        if not m:
            raise SystemExit(f"No reconozco el remoto origin como GitHub: {url}")
        return m.group(1)

    def ensure_clean(self) -> None:
        if self("status", "--porcelain"):
            raise SystemExit("El árbol de trabajo tiene cambios sin commitear. Haz commit o stash "
                             "antes de lanzar el orquestador.")

    def start_branch(self, branch: str) -> None:
        self("checkout", self.base)
        self("pull", "--ff-only", "origin", self.base)
        self("checkout", "-B", branch)

    def revert_protected(self) -> list[str]:
        """Deshace cambios de los agentes en rutas protegidas. Devuelve las rutas tocadas."""
        touched = [p for p in self("status", "--porcelain", "--", *PROTECTED).splitlines() if p]
        if touched:
            self("restore", "--source", self.base, "--staged", "--worktree", "--", *PROTECTED,
                 check=False)
            self("clean", "-fdq", "--", *PROTECTED)
        return touched

    def remote_branch_exists(self, branch: str) -> bool:
        return bool(self("ls-remote", "--heads", "origin", branch, check=False))

    def resume_branch(self, branch: str) -> list[str]:
        """Retoma una rama ya subida y la pone al día con la base.

        Si el merge con la base da conflictos, deja el merge a medias (con los marcadores
        de conflicto en los archivos) y devuelve la lista de archivos en conflicto para que
        el agente los resuelva; el commit posterior del orquestador cierra el merge.
        """
        self("checkout", self.base)
        self("pull", "--ff-only", "origin", self.base)
        self("fetch", "origin", f"{branch}:refs/remotes/origin/{branch}")
        self("checkout", "-B", branch, f"origin/{branch}")
        r = run(["git", "merge", "--no-edit", f"origin/{self.base}"], check=False)
        if r.returncode == 0:
            return []
        conflicts = self("diff", "--name-only", "--diff-filter=U").splitlines()
        if not conflicts:
            self("merge", "--abort", check=False)
            raise StopRun(f"No se pudo actualizar `{branch}` con `{self.base}`:\n\n```\n"
                          f"{(r.stdout + r.stderr)[-2000:]}\n```")
        if any(c.startswith(PROTECTED) for c in conflicts):
            self("merge", "--abort", check=False)
            raise StopRun(f"Conflicto en rutas protegidas al actualizar `{branch}`: {conflicts}")
        return conflicts

    def conflict_markers(self) -> list[str]:
        """Archivos que aún contienen marcadores de conflicto."""
        unmerged = self("diff", "--name-only", "--diff-filter=U").splitlines()
        grep = run(["git", "grep", "-l", "-E", "^(<<<<<<< |>>>>>>> )"], check=False).stdout.split()
        marker = re.compile(r"^(<<<<<<< |>>>>>>> )", re.M)
        out = []
        for f in sorted(set(unmerged) | set(grep)):
            p = ROOT / f
            if p.is_file() and marker.search(p.read_text(errors="replace")):
                out.append(f)
        return out

    def discard_changes(self) -> list[str]:
        """Descarta cambios no commiteados (no toca archivos ignorados como .agents/runs)."""
        changed = [line for line in self("status", "--porcelain").splitlines() if line]
        if changed:
            self("reset", "-q", "--hard")
            self("clean", "-fdq")
        return changed

    def has_changes(self) -> bool:
        return bool(self("status", "--porcelain"))

    def commit_all(self, message: str) -> bool:
        self("add", "-A")
        if not self("diff", "--cached", "--name-only"):
            return False
        run(["git", "commit", "-q", "-F", "-"], input=message)
        return True

    def diff_vs_base(self) -> str:
        return self("diff", f"{self.base}...HEAD")

    def push(self, branch: str) -> None:
        if self.dry_run:
            log(f"(dry-run) git push {branch}")
            return
        self("-c", "push.negotiate=true", "push", "--force-with-lease", "-u", "origin", branch)

    def back_to_base(self, branch: str | None = None) -> None:
        self("checkout", self.base)
        self("pull", "--ff-only", "origin", self.base, check=False)
        if branch:
            self("branch", "-D", branch, check=False)


# --------------------------------------------------------------------------- agentes

class Agents:
    def __init__(self, cfg: dict, args: argparse.Namespace):
        self.cfg = cfg
        self.args = args
        self.timeout = cfg["agent_timeout_min"] * 60

    def _exec(self, agent: str, cmd: list[str], logfile: Path) -> int:
        """Ejecuta un CLI de agente. Si choca con el límite de uso de la suscripción, espera
        y reintenta (hasta ``rate_limit_max_wait_h``) en lugar de abandonar."""
        logfile.parent.mkdir(parents=True, exist_ok=True)
        log(f"{agent}: ejecutando (log en {logfile.relative_to(ROOT)})")
        if self.args.dry_run:
            return 0
        waited = 0.0
        retry = self.cfg["rate_limit_retry_min"] * 60
        max_wait = self.cfg["rate_limit_max_wait_h"] * 3600
        while True:
            with open(logfile, "w") as f:
                try:
                    p = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, text=True,
                                       timeout=self.timeout, env=scrubbed_env(AGENT_ENV[agent]),
                                       stdin=subprocess.DEVNULL)
                except subprocess.TimeoutExpired:
                    raise StopRun(f"{agent} superó el tiempo límite ({self.cfg['agent_timeout_min']} min)")
            text = logfile.read_text(errors="replace")
            failed = p.returncode != 0 or re.search(r'"is_error"\s*:\s*true', text)
            if not (failed and is_rate_limited(text)):
                return p.returncode
            if waited >= max_wait:
                raise StopRun(f"{agent}: límite de uso durante más de {self.cfg['rate_limit_max_wait_h']} h")
            log(f"{agent}: límite de uso alcanzado; reintento en {self.cfg['rate_limit_retry_min']} min")
            time.sleep(retry)
            waited += retry

    def work(self, agent: str, prompt: str, rundir: Path) -> str:
        """Ejecuta al agente con permiso de edición. Devuelve su mensaje final."""
        rundir.mkdir(parents=True, exist_ok=True)
        (rundir / "prompt.md").write_text(prompt)
        if agent == "claude":
            c = self.cfg["claude"]
            cmd = ["claude", "-p", prompt, "--output-format", "json",
                   "--permission-mode", c["permission_mode"],
                   "--allowedTools", ",".join(c["allowed_tools"])]
            cmd += ["--model", c["model"]] if c.get("model") else []
            cmd += c.get("extra_args", [])
            code = self._exec(agent, cmd, rundir / "claude.json")
            return self._claude_result(rundir / "claude.json", code)
        c = self.cfg["codex"]
        out = rundir / "last_message.md"
        cmd = ["codex", "exec", "--cd", str(ROOT), "--sandbox", self.args.codex_sandbox or c["sandbox"],
               "-o", str(out)]
        if c.get("network_access") and (self.args.codex_sandbox or c["sandbox"]) == "workspace-write":
            cmd += ["-c", "sandbox_workspace_write.network_access=true"]
        cmd += ["-m", c["model"]] if c.get("model") else []
        cmd += c.get("extra_args", []) + [prompt]
        code = self._exec(agent, cmd, rundir / "codex.log")
        if self.args.dry_run:
            return "(dry-run)"
        if code != 0:
            raise StopRun(f"codex terminó con código {code}; ver {rundir / 'codex.log'}")
        return out.read_text() if out.exists() else ""

    def review(self, agent: str, prompt: str, rundir: Path) -> dict:
        """Revisión en solo lectura; devuelve el JSON del schema ``review.schema.json``."""
        rundir.mkdir(parents=True, exist_ok=True)
        (rundir / "prompt.md").write_text(prompt)
        schema = rundir / "review.schema.json"
        schema.write_text(REVIEW_SCHEMA)
        if self.args.dry_run:
            self._exec(agent, ["true"], rundir / "review.log")
            return {"verdict": "approve", "summary": "(dry-run)", "comments": [],
                    "follow_up_issues": []}
        if agent == "claude":
            c = self.cfg["claude"]
            cmd = ["claude", "-p", prompt, "--output-format", "json",
                   "--json-schema", schema.read_text(), "--permission-mode", "dontAsk",
                   "--allowedTools", ",".join(c["review_tools"])]
            cmd += ["--model", c["model"]] if c.get("model") else []
            code = self._exec(agent, cmd, rundir / "claude.json")
            data = json.loads((rundir / "claude.json").read_text() or "{}")
            if code != 0 or data.get("is_error"):
                raise StopRun(f"claude falló revisando; ver {rundir / 'claude.json'}")
            result = data.get("structured_output") or extract_json(data.get("result", ""))
        else:
            c = self.cfg["codex"]
            out = rundir / "review.json"
            # workspace-write para que el revisor pueda ejecutar los tests; lo que escriba se
            # descarta después de la revisión.
            cmd = ["codex", "exec", "--cd", str(ROOT), "--sandbox", c.get("review_sandbox", "read-only"),
                   "--output-schema", str(schema), "-o", str(out)]
            cmd += ["-m", c["model"]] if c.get("model") else []
            cmd += [prompt]
            code = self._exec(agent, cmd, rundir / "codex.log")
            if code != 0 or not out.exists():
                raise StopRun(f"codex falló revisando; ver {rundir / 'codex.log'}")
            result = extract_json(out.read_text())
        if not isinstance(result, dict) or result.get("verdict") not in ("approve", "request_changes"):
            raise StopRun(f"{agent} devolvió una revisión sin formato válido; ver {rundir}")
        result.setdefault("comments", [])
        result.setdefault("follow_up_issues", [])
        return result

    def _claude_result(self, path: Path, code: int) -> str:
        if self.args.dry_run:
            return "(dry-run)"
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError:
            raise StopRun(f"salida de claude no es JSON; ver {path}")
        if code != 0 or data.get("is_error"):
            raise StopRun(f"claude terminó con error: {str(data.get('result'))[:500]}")
        if data.get("total_cost_usd"):
            log(f"claude: coste estimado {data['total_cost_usd']:.2f} USD")
        return data.get("result", "")


RATE_RE = re.compile(r"usage limit|rate[ _-]?limit|limit reached|hit your .*limit|"
                     r"too many requests|\b429\b|quota exceeded|insufficient_quota", re.I)


def is_rate_limited(text: str) -> bool:
    return bool(RATE_RE.search(text[-5000:]))


def extract_json(text: str) -> object:
    """Primer objeto JSON de un texto (tolera vallas ```json)."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return None


# --------------------------------------------------------------------------- un turno

def run_tests(cfg: dict, args) -> tuple[bool, str]:
    if args.dry_run:
        return True, ""
    cmd = [sys.executable if c == "{python}" else c for c in cfg["test_command"]]
    log("tests: " + " ".join(cmd))
    try:
        r = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, env=scrubbed_env(),
                           timeout=cfg["test_timeout_min"] * 60)
    except subprocess.TimeoutExpired:
        return False, f"Los tests superaron {cfg['test_timeout_min']} min."
    out = (r.stdout + r.stderr)[-12000:]
    log("tests: " + ("OK" if r.returncode == 0 else f"FALLAN (código {r.returncode})"))
    return r.returncode == 0, out


def format_review(reviewer: str, rnd: int, rv: dict) -> str:
    lines = [f"### Revisión de **{reviewer}** (ronda {rnd}): `{rv['verdict']}`", "", rv.get("summary", "")]
    if rv["comments"]:
        lines += ["", "| Severidad | Archivo | Comentario |", "|---|---|---|"]
        for c in rv["comments"]:
            loc = f"`{c.get('file', '')}:{c.get('line', 0)}`" if c.get("file") else ""
            text = str(c.get("comment", "")).replace("|", "\\|").replace("\n", " ")
            lines.append(f"| {c.get('severity', '')} | {loc} | {text} |")
    return "\n".join(lines)


def blocking(rv: dict) -> list[dict]:
    return [c for c in rv["comments"] if c.get("severity") in ("blocker", "major")]


def process_issue(issue: dict, agent: str, cfg: dict, gh: GitHub, git: Git, ag: Agents, args) -> None:
    n, title = issue["number"], issue["title"]
    reviewer = other(agent)
    branch = f"agent/{agent}/issue-{n}"
    rundir = RUNS_DIR / f"issue-{n}"
    log(f"=== Issue #{n} «{title}»: implementa {agent}, revisa {reviewer}")

    for a in AGENTS:
        if a != agent:
            gh.remove_label(n, f"agent:{a}")
    gh.add_labels(n, [f"agent:{agent}", LABEL_WIP])
    prev_review = load_last_review(rundir)
    resumed = git.remote_branch_exists(branch)
    conflicts: list[str] = []
    if resumed:
        conflicts = git.resume_branch(branch)
        if conflicts:
            log(f"conflictos al actualizar con {git.base}: {conflicts}; los resolverá {agent}")
        gh.comment(n, f"Retomando el trabajo de **{agent}** en `{branch}` (revisa **{reviewer}**).")
    else:
        gh.comment(n, f"Turno de **{agent}** (implementa) y **{reviewer}** (revisa). Rama `{branch}`.")
        git.start_branch(branch)

    done = gh.list_issues("closed", LABEL_QUEUE)
    done_list = "\n".join(f"- #{i['number']} {i['title']}" for i in sorted(done, key=lambda i: i["number"])) or "- (ninguno)"
    ctx = dict(agent=agent, partner=reviewer, number=n, title=title, body=issue.get("body") or "",
               branch=branch, base=git.base, done_list=done_list,
               git_log=git("log", "--oneline", "-15", git.base),
               test_cmd="python -m pytest -q", gpu_note=(
                   "Este issue tiene la etiqueta needs-gpu: implementa el código y la config, "
                   "pero verifica solo con un smoke test en CPU con un modelo tiny."
                   if LABEL_GPU in labels_of(issue) else ""))

    conflict_note = CONFLICT_NOTE.format(base=git.base, files="\n".join(f"- `{c}`" for c in conflicts)) \
        if conflicts else ""
    if resumed and prev_review and prev_review.get("verdict") == "request_changes":
        # Retoma un PR atascado: primero atiende la última revisión pendiente.
        pr0 = gh.find_pr(branch) or "?"
        summary = ag.work(agent, conflict_note + render("fix_review.md", **ctx, pr=pr0,
                                        review=json.dumps(prev_review, ensure_ascii=False, indent=2)),
                          rundir / f"5-resume-{int(time.time())}")
    elif resumed:
        summary = ag.work(agent, conflict_note + render("implement.md", **ctx) + RESUME_NOTE.format(base=git.base),
                          rundir / f"5-resume-{int(time.time())}")
    else:
        summary = ag.work(agent, render("implement.md", **ctx), rundir / "1-implement")
    _guard(git, n, gh)
    ok, test_log = run_tests(cfg, args)
    for k in range(cfg["max_fix_attempts"]):
        if ok:
            break
        summary = ag.work(agent, render("fix_tests.md", **ctx, test_log=test_log),
                          rundir / f"2-fix-tests-{k + 1}")
        _guard(git, n, gh)
        ok, test_log = run_tests(cfg, args)

    leftover = git.conflict_markers()
    if leftover:
        raise StopRun(f"Quedan marcadores de conflicto sin resolver en: {leftover}")
    if not git.has_changes() and not resumed and not args.dry_run:
        raise StopRun(f"{agent} no produjo cambios para #{n}.\n\nResumen del agente:\n{summary[:3000]}")
    trailer = f"\n\nImplementado-por: {agent}\nRevisado-por: {reviewer}\nCloses #{n}"
    git.commit_all(f"{title} (#{n}){trailer}")
    git.push(branch)

    if not ok:
        raise StopRun(f"Los tests siguen fallando tras {cfg['max_fix_attempts']} intentos. "
                      f"La rama `{branch}` tiene el trabajo.\n\n```\n{test_log[-4000:]}\n```")

    pr_body = (f"Closes #{n}\n\nImplementado por **{agent}**, revisado por **{reviewer}**.\n\n"
               f"{summary}")
    pr = gh.find_pr(branch) if not args.dry_run else None
    if pr:
        gh.update_pr(pr, pr_body)
    else:
        pr = gh.create_pr(f"{title} (#{n})", branch, git.base, pr_body)
    gh.add_labels(pr, [f"agent:{agent}"])
    log(f"PR #{pr} abierto")

    rv: dict = {}
    for rnd in range(1, cfg["max_review_rounds"] + 1):
        diff = git.diff_vs_base()
        (rundir / f"3-review-{rnd}").mkdir(parents=True, exist_ok=True)
        (rundir / f"3-review-{rnd}" / "diff.patch").write_text(diff)
        # En la plantilla de revisión $agent es quien revisa y $partner quien implementó.
        rv = ag.review(reviewer, render("review.md", **{**ctx, "agent": reviewer, "partner": agent},
                                        summary=summary, pr=pr, round=rnd,
                                        diff_path=f".agents/runs/issue-{n}/3-review-{rnd}/diff.patch",
                                        diff_stat=git("diff", "--stat", f"{git.base}...HEAD")),
                       rundir / f"3-review-{rnd}")
        (rundir / f"3-review-{rnd}" / "verdict.json").write_text(json.dumps(rv, ensure_ascii=False, indent=2))
        discarded = git.discard_changes()   # el revisor no debe dejar cambios
        if discarded:
            log(f"descartados cambios del revisor: {discarded[:5]}")
        gh.comment(pr, format_review(reviewer, rnd, rv))
        if rv["verdict"] == "approve" or not blocking(rv):
            break
        if rnd == cfg["max_review_rounds"]:
            raise StopRun(f"{reviewer} sigue pidiendo cambios tras {rnd} rondas en el PR #{pr}.")
        summary = ag.work(agent, render("fix_review.md", **ctx, pr=pr,
                                        review=json.dumps(rv, ensure_ascii=False, indent=2)),
                          rundir / f"4-fix-review-{rnd}")
        _guard(git, n, gh)
        ok, test_log = run_tests(cfg, args)
        if not ok:
            raise StopRun(f"Tras aplicar la revisión los tests fallan (PR #{pr}).\n\n```\n{test_log[-4000:]}\n```")
        git.commit_all(f"Aplica revisión de {reviewer} (#{n})")
        git.push(branch)

    if args.no_merge:
        gh.remove_label(n, LABEL_WIP)
        gh.comment(n, f"PR #{pr} aprobado por {reviewer}. Pendiente de merge manual (--no-merge).")
        raise StopRun(None)

    gh.merge_pr(pr, f"{title} (#{n})")
    log(f"#{n} mergeado")
    # A partir de aquí el trabajo ya está en main: un fallo de limpieza no es un atasco.
    git.back_to_base(branch)
    finish_steps = [
        ("cerrar issue", lambda: gh.close_issue(n)),     # GitHub suele cerrarlo solo por "Closes #n"
        ("quitar etiqueta", lambda: gh.remove_label(n, LABEL_WIP)),
        ("borrar rama", lambda: gh.delete_branch(branch)),
        ("issues de seguimiento", lambda: create_followups(gh, rv, n, pr, reviewer, cfg, args)),
    ]
    for name, step in finish_steps:
        try:
            step()
        except Exception as e:  # noqa: BLE001
            log(f"aviso: no se pudo {name} en #{n}: {str(e)[:200]}")
    log(f"#{n} cerrado")


CONFLICT_NOTE = """## ANTES DE NADA: conflictos de merge

Al actualizar esta rama con `{base}` han salido conflictos en:
{files}

Resuélvelos editando esos archivos (quita los marcadores `<<<<<<<`, `=======`, `>>>>>>>`),
conservando a la vez lo que ya hay en `{base}` y el trabajo de esta rama. No ejecutes
`git merge --abort`, `git commit` ni `git checkout`: el orquestador cierra el merge.
Después ejecuta los tests.

---

"""


RESUME_NOTE = """

## Trabajo previo

Esta rama ya contiene trabajo de un turno anterior sobre este issue (puede que haya un PR
abierto con revisiones). Revisa `git log` y `git diff {base}...HEAD`, continúa desde ahí y
no empieces de cero.
"""


def load_last_review(rundir: Path) -> dict | None:
    """Última revisión guardada en disco para un issue (si la hay)."""
    dirs = sorted(rundir.glob("3-review-*"), key=lambda p: int(p.name.rsplit("-", 1)[-1]))
    for d in reversed(dirs):
        for name in ("verdict.json", "review.json"):
            f = d / name
            if f.exists():
                data = extract_json(f.read_text())
                if isinstance(data, dict) and "verdict" in data:
                    return data
    return None


def create_followups(gh: GitHub, rv: dict, n: int, pr: int, reviewer: str, cfg: dict, args) -> None:
    created = []
    k = min(cfg["max_followups_per_issue"], args.followups_left)
    for fu in rv.get("follow_up_issues", [])[:k]:
        args.followups_left -= 1
        labels = [LABEL_QUEUE]
        if fu.get("agent") in AGENTS:
            labels.append(f"agent:{fu['agent']}")
        body = f"{fu['body']}\n\n_Propuesto por {reviewer} al revisar #{n} (PR #{pr})._"
        created.append(gh.create_issue(fu["title"], body, labels))
    if created:
        gh.comment(n, "Issues de seguimiento creados: " + ", ".join(f"#{c}" for c in created))


def _guard(git: Git, n: int, gh: GitHub) -> None:
    touched = git.revert_protected()
    if touched:
        log(f"revertidos cambios en rutas protegidas: {touched}")


# --------------------------------------------------------------------------- comandos

def cmd_run(args, cfg, gh: GitHub, git: Git) -> int:
    for tool in ("git", "gh", *AGENTS):
        if not shutil.which(tool) and not args.dry_run:
            raise SystemExit(f"No encuentro `{tool}` en el PATH.")
    git.ensure_clean()
    ag = Agents(cfg, args)
    args.followups_left = cfg["max_followups_per_run"]
    done = failures = stuck = 0
    completed: set[int] = set()
    last_agent = gh.last_implementer()
    while args.max_issues is None or done < args.max_issues:
        if (AGENTS_DIR / "STOP").exists():
            log("encontrado .agents/STOP: paro.")
            return 2 if stuck else 0
        # El listado de GitHub tarda unos segundos en reflejar un issue recién cerrado por
        # "Closes #n": se excluyen los ya terminados en esta ejecución y se comprueba el
        # estado real antes de empezar.
        open_issues = [i for i in gh.list_issues("open") if i["number"] not in completed]
        issue = pick_next(open_issues, args.issue)
        if not issue:
            log("no hay issues listos en la cola." + (f" {stuck} issue(s) necesitan revisión humana."
                                                      if stuck else ""))
            return 2 if stuck else 0
        if not args.dry_run and gh.api("GET", gh.r(f"issues/{issue['number']}")).get("state") != "open":
            completed.add(issue["number"])
            continue
        agent = choose_agent(issue, last_agent, cfg["first_agent"])
        last_agent = agent
        try:
            process_issue(issue, agent, cfg, gh, git, ag, args)
            completed.add(issue["number"])
            failures = 0
        except (StopRun, RuntimeError) as e:
            reason = e.args[0] if e.args else None
            if git.has_changes():   # conserva el trabajo a medias del agente
                git("stash", "push", "-u", "-m", f"wip-issue-{issue['number']}", check=False)
            git.back_to_base()
            if reason is None:          # parada voluntaria (--no-merge)
                return 0
            failures += 1
            stuck += 1
            log(f"ATASCO en #{issue['number']}: {str(reason)[:300]}")
            gh.remove_label(issue["number"], LABEL_WIP)
            gh.add_labels(issue["number"], [LABEL_HUMAN])
            gh.comment(issue["number"], f"**El orquestador se ha atascado con este issue.**\n\n"
                       f"{reason}\n\nCuando lo resuelvas, quita la etiqueta `{LABEL_HUMAN}`.")
            if (not cfg["continue_on_failure"] or args.issue is not None
                    or failures >= cfg["max_consecutive_failures"]):
                return 2
            log("sigo con el siguiente issue que no dependa de este.")
            continue
        done += 1
        if args.issue is not None or args.dry_run:
            break
    return 0


def cmd_status(args, cfg, gh: GitHub, git: Git) -> int:
    issues = gh.list_issues("open")
    open_numbers = {i["number"] for i in issues}
    nxt = pick_next(issues)
    last = gh.last_implementer()
    print(f"Repo: {gh.repo} | último implementador: {last or '-'}")
    for i in sorted(issues, key=lambda i: i["number"]):
        L = labels_of(i)
        deps = [d for d in parse_deps(i.get("body")) if d in open_numbers]
        state = ("NECESITA HUMANO" if LABEL_HUMAN in L else "en curso" if LABEL_WIP in L
                 else f"bloqueado por {', '.join('#%d' % d for d in deps)}" if deps
                 else "listo" if LABEL_QUEUE in L else "fuera de cola")
        owner = next((a for a in AGENTS if f"agent:{a}" in L), "-")
        mark = ">>" if nxt and nxt["number"] == i["number"] else "  "
        print(f"{mark} #{i['number']:<4} [{owner:6}] {state:22} {i['title']}")
    if nxt:
        print(f"\nSiguiente: #{nxt['number']} -> {choose_agent(nxt, last, cfg['first_agent'])}")
    return 0 if nxt else 1


def cmd_setup(args, cfg, gh: GitHub, git: Git) -> int:
    for name, (color, desc) in LABELS.items():
        gh.ensure_label(name, color, desc)
        log(f"etiqueta {name}")
    return 0


def cmd_seed(args, cfg, gh: GitHub, git: Git) -> int:
    """Crea los issues de un backlog JSON. Las dependencias se dan por clave y se
    traducen a números. Idempotente: no duplica títulos existentes."""
    backlog = json.loads(Path(args.file).read_text())
    existing = {i["title"]: i["number"] for i in gh.list_issues("all")}
    keymap: dict[str, int] = {}
    for item in backlog:
        if item["title"] in existing:
            keymap[item["key"]] = existing[item["title"]]
            log(f"ya existe #{existing[item['title']]} {item['title']}")
            continue
        deps = [keymap[k] for k in item.get("depends_on", [])]
        body = item["body"].rstrip()
        if deps:
            body += "\n\nDepende de: " + ", ".join(f"#{d}" for d in deps)
        n = gh.create_issue(item["title"], body, [LABEL_QUEUE, *item.get("labels", [])])
        keymap[item["key"]] = n
        log(f"creado #{n} {item['title']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="procesa issues de la cola")
    r.add_argument("--max-issues", type=int, default=None)
    r.add_argument("--issue", type=int, default=None, help="procesa solo este issue")
    r.add_argument("--dry-run", action="store_true", help="no ejecuta agentes ni escribe en GitHub")
    r.add_argument("--no-merge", action="store_true", help="para tras la revisión, sin mergear")
    r.add_argument("--codex-sandbox", default=None,
                   choices=["read-only", "workspace-write", "danger-full-access"])
    sub.add_parser("status", help="muestra la cola")
    sub.add_parser("setup", help="crea las etiquetas")
    s = sub.add_parser("seed", help="crea issues desde un backlog JSON")
    s.add_argument("file")
    s.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    git = Git(cfg["base_branch"], getattr(args, "dry_run", False))
    gh = GitHub(git.repo_slug(), getattr(args, "dry_run", False))
    return {"run": cmd_run, "status": cmd_status, "setup": cmd_setup, "seed": cmd_seed}[args.cmd](
        args, cfg, gh, git)


if __name__ == "__main__":
    sys.exit(main())
