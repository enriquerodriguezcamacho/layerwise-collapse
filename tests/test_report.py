"""Comprobaciones de los criterios de aceptación del informe (``docs/report.md``, issue #18).

Qué se comprueba y con qué fuerza:

1. **Citas de código** (comprobación de referencias). Cada cita ``ruta.py::nombre`` apunta a
   una función o clase que existe en ese archivo, y cada fórmula que pide el issue cita su
   implementación y al menos un test. Esto **no** verifica que la fórmula escrita coincida con
   el código: esa correspondencia se apoya en los docstrings, en los tests con solución
   analítica citados en la sección 3.13 del informe y en la revisión manual.
2. **Tablas de resultados** (comprobación estricta). Las tablas por capa de las secciones
   5.1–5.3 deben coincidir celda a celda (misma capa, misma columna) con su archivo de
   ``docs/resultados/pythia-70m/``, y la tabla de diagnóstico (5.4) con las claves de
   ``diagnostico.md``.
3. **Cifras en la prosa** (comprobación débil). Cada número decimal de la prosa de las secciones
   5, 6 y 8 debe aparecer en algún archivo de ``docs/resultados/``, pero **no** se comprueba que
   corresponda a la métrica ni a la capa que dice el texto, ni el redondeo. Quedan fuera del test
   los enteros (p. ej., «151», «capa 3»), los porcentajes y puntos de probing escritos como
   enteros, y los huecos marcados como ``> PENDIENTE``. Esas cifras se revisan a mano.
4. Las imágenes y enlaces relativos del informe existen.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "report.md"
RESULTS = ROOT / "docs" / "resultados"
PYTHIA = RESULTS / "pythia-70m"

CITATION = re.compile(r"`((?:src/layercollapse|scripts|tests)/\w+\.py)::(\w+)`")
DECIMAL = re.compile(r"(?<![\w.,])\d+[.,]\d+(?![\w])")
CHECKED_SECTIONS = ("5. Resultados", "6. Discusión", "8. Conclusiones")

# Tablas por capa: archivo fuente -> correspondencia columna del informe -> columna de la fuente.
PER_LAYER_TABLES = {
    "metricas_por_capa.md": {
        "capa": "layer", "prof.": "depth", "H_prompt": "prompt_entropy",
        "erank": "effective_rank", "curvatura": "curvature", "H_dataset": "dataset_entropy",
        "erank_dataset": "dataset_effective_rank", "InfoNCE": "infonce", "LiDAR": "lidar",
        "DiME": "dime",
    },
    "probing_por_capa.md": {
        "capa": "layer", "prof.": "depth", "acc. test": "accuracy", "acc. val.": "val_accuracy",
        "λ_L2": "l2",
    },
    "gradientes_por_capa.md": {
        "capa": "layer", "prof.": "depth", "‖∂L/∂W_Q‖_F": "q", "‖∂L/∂W_K‖_F": "k",
    },
}

# Tabla de diagnóstico: fila del informe -> plantilla con las claves de diagnostico.md.
DIAGNOSIS_ROWS = {
    "capa de máxima compresión (profundidad)": "{compression_layer} ({compression_depth})",
    "pico del rango efectivo": "capa {rank_peak_layer}",
    "inicio del colapso de rango (profundidad)": "capa {rank_onset_layer} ({rank_onset_depth})",
    "concentración / tipo": "{rank_concentration} / {rank_kind}",
    "pico de la norma de gradientes / tipo": "capa {grad_peak_layer} / {grad_kind}",
    "mejor capa de probing (profundidad)": "{best_probe_layer} ({best_probe_depth})",
    "accuracy mejor capa / capa final / diferencia":
        "{best_probe_accuracy} / {final_probe_accuracy} / {probe_gap}",
}

# Fórmulas que exige el issue: cada una debe citar su implementación en el informe.
REQUIRED_FORMULAS = (
    "matrix_entropy", "prompt_entropy", "effective_rank", "curvature", "dataset_entropy",
    "infonce", "lidar", "dime", "qk_grad_norms", "compression_layer", "collapse_onset",
    "drop_concentration", "collapse_profile", "differentiable_matrix_entropy", "EarlyStopping",
)


def _sections(text: str) -> dict[str, str]:
    """Texto de cada sección de nivel 2 (``## título``), indexado por título."""
    parts = re.split(r"^## (.+)$", text, flags=re.MULTILINE)
    return {title.strip(): body for title, body in zip(parts[1::2], parts[2::2])}


def _subsection(text: str, title: str) -> str:
    """Texto de la subsección ``### título`` hasta el siguiente encabezado ``##``/``###``."""
    match = re.search(rf"^### {re.escape(title)}\n(.*?)(?=^##)", text, flags=re.MULTILINE | re.DOTALL)
    assert match, title
    return match.group(1)


def _tables(text: str) -> list[list[list[str]]]:
    """Tablas markdown del texto como listas de filas (sin la fila separadora ``|---|``)."""
    tables, current = [], []
    for line in text.splitlines() + [""]:
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                current.append(cells)
        elif current:
            tables.append(current)
            current = []
    return tables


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


def test_every_required_formula_cites_its_implementation(report):
    """Comprobación de referencias: cada fórmula del issue cita la función de ``src/``.

    No verifica el contenido de la fórmula (ver el docstring del módulo).
    """
    cited = {name for path, name in CITATION.findall(report) if path.startswith("src/")}
    missing = [name for name in REQUIRED_FORMULAS if name not in cited]
    assert not missing, missing


def test_formula_verification_table_links_code_and_tests(report):
    """Cada fila de la sección 3.13 cita implementación y tests, y cubre las fórmulas del issue."""
    table = _tables(_subsection(report, "3.13 Verificación de las fórmulas"))
    assert len(table) == 1
    header, *rows = table[0]
    assert header == ["Fórmula", "Implementación", "Tests con solución analítica"]
    covered = set()
    for formula, impl, tests in rows:
        impl_refs = CITATION.findall(impl)
        test_refs = CITATION.findall(tests)
        assert impl_refs and all(p.startswith("src/") for p, _ in impl_refs), formula
        assert test_refs and all(p.startswith("tests/") for p, _ in test_refs), formula
        covered |= {name for _, name in impl_refs}
    missing = set(REQUIRED_FORMULAS) - covered
    assert not missing, sorted(missing)


@pytest.mark.parametrize("source", sorted(PER_LAYER_TABLES))
def test_per_layer_tables_match_sources(report, source):
    """Cada celda (capa, columna) de la tabla del informe es igual a la de su fuente."""
    mapping = PER_LAYER_TABLES[source]
    (src_header, *src_rows), = _tables((PYTHIA / source).read_text(encoding="utf-8"))
    expected = [dict(zip(src_header, row)) for row in src_rows]

    results = next(body for title, body in _sections(report).items() if "5. Resultados" in title)
    candidates = [t for t in _tables(results) if t[0] == list(mapping)]
    assert len(candidates) == 1, f"falta o se repite la tabla de {source}"
    _, *rows = candidates[0]
    assert all(len(row) == len(mapping) for row in rows)
    got = [dict(zip(mapping.values(), row)) for row in rows]
    assert got == [{col: row[col] for col in mapping.values()} for row in expected]


def test_diagnosis_table_matches_source(report):
    (_, *src_rows), = _tables((PYTHIA / "diagnostico.md").read_text(encoding="utf-8"))
    values = {key: value for key, value in src_rows}
    table, = _tables(_subsection(report, "5.4 Diagnóstico"))
    _, *rows = table
    got = dict(rows)
    assert set(got) == set(DIAGNOSIS_ROWS)
    for label, template in DIAGNOSIS_ROWS.items():
        assert got[label] == template.format(**values), label


def test_result_numbers_in_prose_come_from_docs_resultados(report):
    """Comprobación débil: los decimales de la prosa aparecen en algún archivo de resultados.

    Las tablas se excluyen (tienen su comprobación estricta) y también los huecos PENDIENTE.
    """
    sources = " ".join(_normalize(p.read_text(encoding="utf-8")) for p in RESULTS.rglob("*.md"))
    sections = _sections(report)
    unknown = []
    for title in CHECKED_SECTIONS:
        body = next(text for name, text in sections.items() if title in name)
        pending = False
        for line in body.splitlines():
            # Un hueco PENDIENTE es un bloque de cita que puede ocupar varias líneas.
            pending = line.startswith("> PENDIENTE") or (pending and line.startswith(">"))
            if pending or line.startswith(("#", "|")):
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
