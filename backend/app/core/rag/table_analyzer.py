import asyncio
import csv
import io
import json
import re
import sqlite3
from typing import Any

from openpyxl import load_workbook

from app.common.text import truncate_chars

_QUOTED_RE = re.compile(r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|`(?:``|[^`])*`|\[[^\]]*\]")
_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
_FORBIDDEN_SQL_WORDS = {
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "ALTER",
    "CREATE",
    "PRAGMA",
    "ATTACH",
    "DETACH",
    "VACUUM",
    "REPLACE",
    "REINDEX",
    "ANALYZE",
    "LOAD_EXTENSION",
    "BEGIN",
    "COMMIT",
    "ROLLBACK",
}
_FORBIDDEN_FUNCTIONS = {"load_extension", "readfile", "writefile", "edit", "fts3_tokenizer"}


def validate_read_only_sql(statement: str) -> str:
    cleaned = statement.strip().rstrip(";").strip()
    unquoted = _QUOTED_RE.sub(" ", cleaned)
    if any(ch in unquoted for ch in (";", "'", "\x00", '"', "`", "[", "]")) or "--" in unquoted or "/*" in unquoted:
        raise ValueError("只允许单条只读 SELECT 或 WITH ... SELECT 查询")
    words = _WORD_RE.findall(unquoted.upper())
    if not words or words[0] not in {"SELECT", "WITH"} or "SELECT" not in words:
        raise ValueError("只允许单条只读 SELECT 或 WITH ... SELECT 查询")
    for w in words:
        if w.startswith("PRAGMA_") or w in _FORBIDDEN_SQL_WORDS:
            raise ValueError("只允许单条只读 SELECT 或 WITH ... SELECT 查询")
    return cleaned


def _sqlite_authorizer(action: int, arg1: str | None, arg2: str | None, dbname: str | None, _source: str | None) -> int:
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ:
        if not dbname or (arg1 == "dataset" and dbname == "main"):
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION:
        if (arg2 or "").lower() in _FORBIDDEN_FUNCTIONS:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _infer_col_type(current: str, value: str) -> str:
    val = value.strip()
    if current == "TEXT" or not val:
        return current
    try:
        int(val)
        return "REAL" if current == "REAL" else "INTEGER"
    except ValueError:
        pass
    try:
        float(val)
        return "REAL"
    except ValueError:
        return "TEXT"


def _load_rows(ext: str, content: bytes) -> tuple[list[dict[str, str]], list[list[str]]]:
    sheets: list[tuple[str, list[list[str]]]] = []
    if ext == "csv":
        text = content.decode("utf-8", errors="replace").lstrip("\ufeff")
        rows = [[c.strip() for c in row] for row in csv.reader(io.StringIO(text))]
        sheets.append(("sheet1", rows))
    else:
        wb = load_workbook(io.BytesIO(content), read_only=True, data_only=True)
        try:
            for name in wb.sheetnames:
                ws = wb[name]
                rows = [["" if v is None else str(v).strip() for v in r] for r in ws.iter_rows(values_only=True)]
                sheets.append((name, rows))
        finally:
            wb.close()

    include_sheet = len(sheets) > 1
    columns: list[dict[str, str]] = []
    col_map: dict[str, int] = {}
    if include_sheet:
        columns.append({"name": "__sheet_name", "type": "TEXT"})
        col_map["__sheet_name"] = 0

    all_rows: list[list[str]] = []
    for sheet_name, rows in sheets:
        if not rows:
            continue
        width = max(len(r) for r in rows)
        order: list[int] = []
        seen: set[str] = set()
        for i in range(width):
            raw_name = rows[0][i].strip() if i < len(rows[0]) else ""
            name = raw_name or f"column_{i + 1}"
            if include_sheet and name.lower() == "__sheet_name":
                name = "__sheet_name_value"
            base = name
            suffix = 2
            while name.lower() in seen:
                name = f"{base}_{suffix}"
                suffix += 1
            key = name.lower()
            seen.add(key)
            if key not in col_map:
                col_map[key] = len(columns)
                columns.append({"name": name, "type": ""})
            order.append(col_map[key])

        for row in rows[1:]:
            values = [""] * len(columns)
            if include_sheet:
                values[0] = sheet_name
            for i, val in enumerate(row):
                idx = order[i]
                values[idx] = val
                columns[idx]["type"] = _infer_col_type(columns[idx]["type"], val)
            all_rows.append(values)

    if not columns or (include_sheet and len(columns) == 1):
        raise ValueError("表格没有有效列")
    for col in columns:
        if not col["type"]:
            col["type"] = "TEXT"
    return columns, all_rows


def _analyze_sync(ext: str, content: bytes, action: str, sql: str) -> dict[str, Any]:
    columns, rows = _load_rows(ext, content)
    conn = sqlite3.connect(":memory:")
    try:
        col_defs = ", ".join(f'"{c["name"].replace(chr(34), chr(34) * 2)}" {c["type"]}' for c in columns)
        conn.execute(f"CREATE TABLE dataset ({col_defs})")
        placeholders = ", ".join("?" for _ in columns)
        insert_rows = [[None if v.strip() == "" else v for v in r] for r in rows]
        conn.executemany(f"INSERT INTO dataset VALUES ({placeholders})", insert_rows)
        conn.commit()
        conn.execute("PRAGMA query_only=ON")
        conn.set_authorizer(_sqlite_authorizer)

        if action == "schema":
            stmt = "SELECT * FROM dataset LIMIT 5"
            limit = 5
        else:
            stmt = validate_read_only_sql(sql)
            limit = 100

        cur = conn.execute(stmt)
        out_cols = [desc[0] for desc in (cur.description or [])]
        out_rows = [list(r) for r in cur.fetchmany(limit)]
        data: dict[str, Any] = {
            "table_name": "dataset",
            "columns": columns if action == "schema" else out_cols,
            "rows": out_rows,
        }
        if action == "schema":
            fields = ", ".join(f"{c['name']} {c['type']}" for c in columns)
            snippet = truncate_chars(f"表名 dataset\n字段 {fields}\n样例 {json.dumps(out_rows[:3], ensure_ascii=False)}", 400)
        else:
            snippet = truncate_chars(f"SQL {stmt}\n列名 {', '.join(out_cols)}\n结果 {json.dumps(out_rows[:4], ensure_ascii=False)}", 400)
        data["snippet"] = snippet
        return data
    finally:
        conn.close()


async def analyze_table_bytes(ext: str, content: bytes, action: str, sql: str = "") -> dict[str, Any]:
    ext_clean = ext.lstrip(".").lower()
    if ext_clean not in {"csv", "xlsx", "xls"}:
        raise ValueError("仅支持 CSV 或 XLSX 表格文档")
    return await asyncio.to_thread(_analyze_sync, ext_clean, content, action, sql)
