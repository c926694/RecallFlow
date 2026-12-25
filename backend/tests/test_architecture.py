import ast
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1] / "app"
CORE_DIR = APP_DIR / "core"


def _iter_py_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)


def test_no_module_docstring_shebang_or_try_import() -> None:
    for path in _iter_py_files(APP_DIR):
        src = path.read_text(encoding="utf-8")
        assert not src.startswith("#!"), f"禁止文件顶部出现 shebang: {path}"
        tree = ast.parse(src, filename=str(path))
        if tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant) and isinstance(tree.body[0].value.value, str):
            raise AssertionError(f"禁止文件顶部出现模块级 docstring: {path}")
        for node in ast.walk(tree):
            if isinstance(node, ast.Try):
                for stmt in node.body:
                    if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                        raise AssertionError(f"禁止在 try-except 中 import: {path}")


def test_core_has_zero_framework_or_module_dependencies() -> None:
    forbidden_prefixes = ("app.modules", "app.infra", "app.transport", "app.bootstrap", "fastapi", "sqlalchemy")
    for path in _iter_py_files(CORE_DIR):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden_prefixes), f"core 禁止导入 {alias.name}: {path}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden_prefixes), f"core 禁止导入 {node.module}: {path}"


def test_no_physical_foreign_key_or_sql_join() -> None:
    for path in _iter_py_files(APP_DIR):
        src = path.read_text(encoding="utf-8")
        assert "ForeignKey(" not in src, f"禁止使用物理外键 ForeignKey: {path}"
        assert " JOIN " not in src.upper(), f"禁止在 SQL 中使用 JOIN: {path}"
