# -*- coding: utf-8 -*-
"""统一加载项目配置与路径。所有相对路径均基于项目根目录解析。"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent.parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import json
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.json"


def load_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["_config_path"] = str(path)
    return cfg


def resolve_path(relative_or_abs: str | Path, project_root: Path = PROJECT_ROOT) -> Path:
    p = Path(relative_or_abs)
    return p if p.is_absolute() else (project_root / p).resolve()


def ensure_project_dirs(cfg: Dict[str, Any], project_root: Path = PROJECT_ROOT) -> None:
    """确保配置中的目录都存在（只创建空目录，不删除或覆盖任何文件）。"""
    for key, rel in cfg["paths"].items():
        if key.endswith("_dir"):
            resolve_path(rel, project_root).mkdir(parents=True, exist_ok=True)
    resolve_path(cfg["model"]["download_root"], project_root).mkdir(parents=True, exist_ok=True)
    resolve_path(cfg["label_studio"]["data_dir"], project_root).mkdir(parents=True, exist_ok=True)
    resolve_path(cfg["label_studio"]["export_dir"], project_root).mkdir(parents=True, exist_ok=True)
