"""Comprobaciones de los criterios de aceptación del informe (``docs/report.md``, issue #18).

1. Cada cita ``ruta.py::función`` apunta a una función o clase que existe en ese archivo.
2. Cada número decimal de las secciones de resultados, discusión y conclusiones aparece en
   ``docs/resultados/`` (salvo en los huecos marcados como ``> PENDIENTE``).
3. Las imágenes y enlaces relativos del informe existen.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "report.md"
RESULTS = ROOT / "docs" / "resultados"

CITATION = re.compile(r"`((?:src/layercollapse|scripts)/\w+\.py)::(\w+)`")
DECIMAL = re.compile(r"(?<![\w.,])\d+[.,]\d+(?![\w])")
CHECKED_SECTIONS = ("5. Resultados", "6. Discusión", "8. Conclusiones")


def _sections(text: str) -> dict[str, str]:
    """Texto de cada sección de nivel 2 (``## título``), indexado por título."""
    parts = re.split(r"^## (.+)$", text, flags=re.MULTILINE)
    return {title.strip(): body for title, body in zip(parts[1::2], parts[2::2])}


def _defined_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {
        node.name for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }


def _normalize(number: str) -> str:
    """Decimal con punto (el informe usa coma en el texto y punto en las tablas)."""
    return number.replace(",", ".")


@pytest.fixture(scope="module")
def report() -> str:
    return REPORT.read_text(encoding="utf-8")


def test_report_has_required_sections(report):
    titles = list(_sections(report))
    for required in ("Introducción", "Trabajo relacionado", "Métodos", "Configuración experimental",
                     "Resultados", "Discusión", "Limitaciones", "Conclusiones",
                     "Uso de herramientas de IA", "Referencias"):
        assert any(required in title for title in titles), required


def test_code_citations_exist(report):
    citations = CITATION.findall(report)
    assert len(citations) >= 20
    missing = [f"{path}::{name}" for path, name in set(citations)
               if not (ROOT / path).is_file() or name not in _defined_names(ROOT / path)]
    assert not missing, f"citas a código inexistente: {missing}"


def test_every_metric_formula_is_cited(report):
    """Cada fórmula que exige el issue cita la función que la implementa."""
    cited = {name for _, name in CITATION.findall(report)}
    for name in ("matrix_entropy", "prompt_entropy", "effective_rank", "curvature",
                 "dataset_entropy", "infonce", "lidar", "dime", "qk_grad_norms",
                 "compression_layer", "collapse_onset", "drop_concentration",
                 "collapse_profile", "differentiable_matrix_entropy", "EarlyStopping"):
        assert name in cited, name


def test_result_numbers_come_from_docs_resultados(report):
    sources = " ".join(_normalize(p.read_text(encoding="utf-8")) for p in RESULTS.rglob("*.md"))
    sections = _sections(report)
    unknown = []
    for title in CHECKED_SECTIONS:
        body = next(text for name, text in sections.items() if title in name)
        pending = False
        for line in body.splitlines():
            # Un hueco PENDIENTE es un bloque de cita que puede ocupar varias líneas.
            pending = line.startswith("> PENDIENTE") or (pending and line.startswith(">"))
            if pending or line.startswith("#"):
                continue
            unknown += [n for n in DECIMAL.findall(line) if _normalize(n) not in sources]
    assert not unknown, f"números que no salen de docs/resultados/: {sorted(set(unknown))}"


def test_pending_gaps_are_marked(report):
    assert report.count("> PENDIENTE (#17, GPU)") >= 3


def test_relative_links_exist(report):
    links = re.findall(r"\]\(([^)#\s]+)\)", report)
    relative = [link for link in links if not re.match(r"[a-z]+://", link)]
    assert relative, "el informe debería enlazar las figuras de resultados"
    missing = [link for link in relative if not (REPORT.parent / link).exists()]
    assert not missing, missing
