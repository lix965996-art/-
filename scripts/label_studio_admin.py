# -*- coding: utf-8 -*-
"""
Label Studio 自动化部署、项目配置、任务导入、人工标注与导出的管理脚本。

部署方式：官方 pip 包 label-studio（独立虚拟环境 .venv-labelstudio），无需 Docker。
音频加载方式：在 Label Studio 项目中注册官方 Local Files 本地源存储指向项目 data/audio 目录，
             再通过官方 JSON 导入接口创建多数据字段任务（引用 /data/local-files/?d=... 音频地址，
             并在 data 中附带标准参考文本、Whisper 识别文本、用例编号与噪声条件）。
             好处：音频由 LS 原生支持 HTTP Range 的流式接口返回，浏览器直接播放和拖动进度条。

安全与数据诚信说明：
- 仅在本机 localhost:8080 监听，数据库与上传音频均存放在项目内 label_studio/data/；
- 自动验收测试提交的少量标注会在备注中明确写明“自动化验收测试提交”，不冒充真实人工听音结论；
- 本地登录账号与 Token 仅用于本机离线练习，写在 label_studio/local_credentials.json 供查阅。
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent.parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import unquote

import requests

from scripts.config_loader import PROJECT_ROOT, load_config, resolve_path
from scripts.label_studio_helper import build_ls_tasks, load_human_annotations

import secrets

PROJECT_TITLE = "智能座舱语音交互测试标注"


def _load_or_init_local_creds() -> Tuple[str, str, str]:
    cred_path = PROJECT_ROOT / "label_studio" / "local_credentials.json"
    saved: Dict[str, Any] = {}
    if cred_path.exists():
        try:
            saved = json.loads(cred_path.read_text(encoding="utf-8"))
        except Exception:
            saved = {}
    email = os.environ.get("LABEL_STUDIO_EMAIL") or saved.get("email") or "tester@example.com"
    password = os.environ.get("LABEL_STUDIO_PASSWORD") or saved.get("password") or secrets.token_urlsafe(24)
    token = (
        os.environ.get("LABEL_STUDIO_API_TOKEN")
        or saved.get("api_token")
        or f"ls_{secrets.token_hex(16)}"
    )
    return email, password, token


DEFAULT_EMAIL, DEFAULT_PASSWORD, DEFAULT_TOKEN = _load_or_init_local_creds()


def _ls_paths(cfg: Dict[str, Any]) -> Tuple[Path, Path, Path]:
    ls_exe = PROJECT_ROOT / ".venv-labelstudio" / "Scripts" / "label-studio.exe"
    ls_py = PROJECT_ROOT / ".venv-labelstudio" / "Scripts" / "python.exe"
    data_dir = resolve_path(cfg["label_studio"]["data_dir"])
    return ls_exe, ls_py, data_dir


def _server_env(cfg: Dict[str, Any]) -> Dict[str, str]:
    env = os.environ.copy()
    _, _, data_dir = _ls_paths(cfg)
    env["LABEL_STUDIO_BASE_DATA_DIR"] = str(data_dir)
    env["LOCAL_FILES_SERVING_ENABLED"] = "true"
    env["LOCAL_FILES_DOCUMENT_ROOT"] = str(PROJECT_ROOT)
    env["LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED"] = "true"
    env["LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT"] = str(PROJECT_ROOT)
    env["SENTRY_DSN"] = ""
    env["LABEL_STUDIO_SENTRY_DSN"] = ""
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def is_server_up(url: str) -> bool:
    for probe in ("/health", "/health/"):
        try:
            r = requests.get(url.rstrip("/") + probe, timeout=3)
            if r.status_code == 200:
                return True
        except Exception:
            pass
    return False


def _save_credentials(url: str) -> Path:
    cred = {
        "url": url,
        "email": DEFAULT_EMAIL,
        "password": DEFAULT_PASSWORD,
        "api_token": DEFAULT_TOKEN,
        "note": "仅用于本机离线学习与测试自动化的本地账号（非生产环境），请妥善保管但不要用于其他系统。",
    }
    p = PROJECT_ROOT / "label_studio" / "local_credentials.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(cred, f, ensure_ascii=False, indent=2)
    return p


def start_server(wait_sec: int = 90, cfg: Optional[Dict[str, Any]] = None) -> bool:
    """启动 Label Studio（首次自动迁移 SQLite 数据库、创建本地用户和 API Token）。"""
    cfg = cfg or load_config()
    url = f"http://{cfg['label_studio']['host']}:{cfg['label_studio']['port']}"
    ls_exe, _, data_dir = _ls_paths(cfg)
    if not ls_exe.exists():
        raise FileNotFoundError(f"未找到 Label Studio 可执行文件：{ls_exe}")

    data_dir.mkdir(parents=True, exist_ok=True)
    env = _server_env(cfg)
    if is_server_up(url):
        _save_credentials(url)
        return True

    log_file = open(PROJECT_ROOT / "label_studio" / "label_studio_server.log", "a", encoding="utf-8")
    log_file.write(f"\n===== Starting Label Studio at {datetime.now().isoformat()} =====\n")
    log_file.flush()

    cmd = [
        str(ls_exe), "start",
        "--no-browser",
        "--internal-host", "127.0.0.1",
        "--host", f"http://{cfg['label_studio']['host']}:{cfg['label_studio']['port']}",
        "-p", str(cfg["label_studio"]["port"]),
        "--data-dir", str(data_dir),
        "--username", DEFAULT_EMAIL,
        "--password", DEFAULT_PASSWORD,
        "--user-token", DEFAULT_TOKEN,
        "--enable-legacy-api-token",
    ]
    subprocess.Popen(
        cmd,
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS,
    )
    _save_credentials(url)

    for _ in range(wait_sec):
        if is_server_up(url):
            return True
        time.sleep(1)
    return False


def _api_session(token: str) -> requests.Session:
    s = requests.Session()
    # 不继承系统代理，防止本机 localhost 请求被代理拦截
    s.trust_env = False
    s.headers.update({"Authorization": f"Token {token}"})
    return s


def get_session_token(url: str, max_retries: int = 3) -> str:
    """优先使用预设 Token；若已有用户但 Token 不同，则用官方 user 子命令读取其真实 auth_token。"""
    s = _api_session(DEFAULT_TOKEN)
    try:
        r = s.get(url + "/api/projects/", timeout=5)
        if r.status_code == 200:
            return DEFAULT_TOKEN
    except Exception:
        pass

    ls_exe, _, data_dir = _ls_paths(load_config())
    env = _server_env(load_config())
    res = subprocess.run(
        [str(ls_exe), "user", "--username", DEFAULT_EMAIL, "--data-dir", str(data_dir)],
        cwd=str(PROJECT_ROOT), env=env, capture_output=True, text=True, timeout=60,
    )
    out = (res.stdout or "") + "\n" + (res.stderr or "")
    import re
    m = re.search(r"['\"]token['\"]\s*:\s*['\"]([^'\"]+)['\"]", out)
    if m:
        token = m.group(1)
        # 若密码不对导致不是本用户，或 token 与默认不同，保存真实 token
        cred_p = PROJECT_ROOT / "label_studio" / "local_credentials.json"
        cred = json.loads(cred_p.read_text(encoding="utf-8")) if cred_p.exists() else {}
        cred["api_token"] = token
        cred_p.write_text(json.dumps(cred, ensure_ascii=False, indent=2), encoding="utf-8")
        s2 = _api_session(token)
        r2 = s2.get(url + "/api/projects/", timeout=5)
        if r2.status_code == 200:
            return token
    raise RuntimeError("无法获取有效的 Label Studio API Token，请查看 label_studio/label_studio_server.log")


def _extract_list(resp_json: Any) -> List[Dict[str, Any]]:
    if isinstance(resp_json, list):
        return resp_json
    if isinstance(resp_json, dict):
        return resp_json.get("results", []) or []
    return []


def ensure_project(url: str, token: str, cfg: Optional[Dict[str, Any]] = None) -> int:
    """查找或创建本项目专用的标注项目（使用 config/label_studio_config.xml 模板）。"""
    cfg = cfg or load_config()
    s = _api_session(token)
    xml_text = resolve_path(cfg["label_studio"]["config_xml"]).read_text(encoding="utf-8")

    r = s.get(url + "/api/projects/", timeout=15)
    r.raise_for_status()
    for p in _extract_list(r.json()):
        if p.get("title") == PROJECT_TITLE:
            # 确保模板与最新 XML 一致（保留已有任务与标注）
            if p.get("label_config") != xml_text:
                s.patch(url + f"/api/projects/{p['id']}/", json={"label_config": xml_text}, timeout=15)
            return int(p["id"])

    r = s.post(url + "/api/projects/", json={"title": PROJECT_TITLE, "label_config": xml_text}, timeout=20)
    r.raise_for_status()
    proj = r.json()
    return int(proj["id"])


def _list_project_tasks(url: str, token: str, project_id: int) -> List[Dict[str, Any]]:
    """通过官方 GET /api/tasks/?project=<id> 分页拉取项目全部任务。"""
    s = _api_session(token)
    collected: List[Dict[str, Any]] = []
    seen_ids = set()
    page = 1
    while True:
        r = s.get(url + "/api/tasks/", params={"project": project_id, "page": page, "page_size": 500}, timeout=30)
        r.raise_for_status()
        body = r.json()
        if isinstance(body, dict):
            items = body.get("tasks") or body.get("results") or []
            total = body.get("total", body.get("count", len(items)))
        elif isinstance(body, list):
            items = body
            total = len(body)
        else:
            items, total = [], 0
        for it in items:
            tid = it.get("id")
            if tid not in seen_ids:
                seen_ids.add(tid)
                collected.append(it)
        if not items or len(collected) >= total:
            break
        page += 1
        if page > 50:
            break
    return collected


def ensure_localfiles_storage(url: str, token: str, project_id: int) -> int:
    """确保项目已注册指向 data/audio 的 Local Files 源存储（使 /data/local-files/ 权限校验通过）。"""
    s = _api_session(token)
    audio_root = str((PROJECT_ROOT / "data" / "audio").resolve())
    r = s.get(url + "/api/storages/localfiles/", params={"project": project_id}, timeout=15)
    r.raise_for_status()
    items = _extract_list(r.json()) if isinstance(r.json(), dict) else r.json()
    import os
    norm_target = os.path.normpath(audio_root).lower()
    for st in items:
        if os.path.normpath(st.get("path", "")).lower() == norm_target:
            return int(st["id"])
    payload = {
        "project": project_id,
        "title": "座舱语音音频目录",
        "path": audio_root,
        "use_blob_urls": True,
        # 仅用于文件权限映射，不同步自动建脏任务（我们的任务统一用 JSON 精确导入）
        "regex_filter": "a^",
    }
    r2 = s.post(url + "/api/storages/localfiles", json=payload, timeout=20)
    r2.raise_for_status()
    return int(r2.json()["id"])


def import_primary_tasks(url: str, token: str, project_id: int, force_upload_missing: bool = True) -> Dict[str, int]:
    """
    用官方 JSON 导入接口批量导入多字段任务（支持模板中的多个 data key）：
    - data.audio 使用 /data/local-files/?d=... 指向本地真实 WAV 文件；
    - 任务 data 同时包含 reference_text、asr_text、meta_info、case_id、condition；
    - 幂等：已存在的 (case_id, condition) 不重复导入，仅更新文本字段（不触碰已有人工标注）。
    """
    tasks_src = build_ls_tasks(source="primary")
    if not tasks_src:
        return {"uploaded": 0, "updated_existing": 0, "skipped_no_result": 0}

    ensure_localfiles_storage(url, token, project_id)

    s = _api_session(token)
    existing_tasks = _list_project_tasks(url, token, project_id)
    existing_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for t in existing_tasks:
        d = t.get("data", {}) or {}
        key = (str(d.get("case_id", "")), str(d.get("condition", "clean")))
        existing_map[key] = t

    to_import: List[Dict[str, Any]] = []
    skipped = 0
    updated_existing = 0

    for item in tasks_src:
        d = item["data"]
        key = (str(d["case_id"]), str(d.get("condition", "clean")))
        audio_q = d["audio"]
        audio_file = PROJECT_ROOT / unquote(audio_q.split("?d=", 1)[1]) if "?d=" in audio_q else Path(audio_q)
        if not audio_file.exists():
            skipped += 1
            continue
        if key in existing_map:
            t_id = existing_map[key]["id"]
            merged = dict(existing_map[key].get("data", {}))
            for k, v in d.items():
                if k != "audio":
                    merged[k] = v
            merged["case_id"] = key[0]
            merged["condition"] = key[1]
            rp = s.patch(url + f"/api/tasks/{t_id}/", json={"data": merged}, timeout=15)
            if rp.status_code == 200:
                updated_existing += 1
            continue
        # 新任务直接构造标准 data（保留本地文件 URL）
        clean_data = {k: v for k, v in d.items()}
        clean_data["case_id"] = key[0]
        clean_data["condition"] = key[1]
        to_import.append({"data": clean_data, "meta": item.get("meta", {})})

    uploaded = 0
    # 每批 50 条 JSON 导入
    for i in range(0, len(to_import), 50):
        chunk = to_import[i:i + 50]
        r = s.post(
            url + f"/api/projects/{project_id}/import",
            params={"return_task_ids": "true"},
            json=chunk,
            timeout=60,
        )
        if r.status_code not in (200, 201):
            raise RuntimeError(f"JSON 导入任务失败: HTTP {r.status_code} {r.text[:500]}")
        body = r.json()
        if isinstance(body, dict) and body.get("task_ids") and len(body["task_ids"]) == len(chunk):
            for t_id, ch in zip(body["task_ids"], chunk):
                existing_map[(ch["data"]["case_id"], ch["data"]["condition"])] = {"id": int(t_id), "data": ch["data"]}
        else:
            # 无 task_ids 时重拉一次列表刷新映射
            existing_tasks = _list_project_tasks(url, token, project_id)
            existing_map = {(str(t.get("data", {}).get("case_id", "")), str(t.get("data", {}).get("condition", "clean"))): t for t in existing_tasks}
        uploaded += len(chunk)
        print(f"  JSON 批量导入进度：累计新导入 {uploaded} 条任务...", flush=True)

    raw_path = PROJECT_ROOT / "label_studio" / "tasks_import.json"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump(tasks_src, f, ensure_ascii=False, indent=2)

    return {"uploaded": uploaded, "updated_existing": updated_existing, "skipped_no_result": skipped}


def submit_demo_annotations(url: str, token: str, project_id: int, count: int = 6) -> List[int]:
    """
    选取尚未人工标注的若干任务，通过官方 API 提交演示标注（验证“标注”与“导出”功能真实可用）。
    注意：只在备注里标明是自动化验收测试提交；对文本字面完全一致的标记“正确识别”，
    有差异且含数字的标记“数字识别错误（自动验收测试样例）”-> 严格使用 7 个合法标签：
    使用合法标签“数字识别错误”或“语音漏识别”并在 problem_note 里注明“自动化接口验收提交，供演示标注/导出流程”。
    """
    s = _api_session(token)
    tasks = _list_project_tasks(url, token, project_id)
    from scripts.text_utils import normalize_text, compute_pair_metrics

    # 优先挑有代表性的：有字面差异的 + 正确的 混合几条
    labeled_tasks = [t for t in tasks if len(t.get("annotations", []) or []) > 0]
    unlabeled = [t for t in tasks if t["id"] not in {x["id"] for x in labeled_tasks}]
    if not unlabeled:
        return [a["id"] for t in labeled_tasks for a in t.get("annotations", [])][:count]

    candidates = []
    for t in unlabeled:
        d = t.get("data", {})
        ref, hyp = d.get("reference_text", ""), d.get("asr_text", "")
        if normalize_text(ref) != normalize_text(hyp):
            candidates.append((0, t))
    # 若全部完全一致，也照常测流程
    candidates = [t for _, t in sorted(candidates, key=lambda x: x[0])] + [t for t in unlabeled if t not in candidates]
    chosen = candidates[:count]

    ann_ids = []
    for t in chosen:
        d = t.get("data", {})
        ref, hyp = d.get("reference_text", ""), d.get("asr_text", "")
        m = compute_pair_metrics(ref, hyp)
        if m["exact_match"]:
            err_type = "正确识别"
            corrected = hyp
            note = "【自动化接口验收测试提交】字面完全一致，用于验证标注提交与导出链路，非人工听音结论。"
        else:
            if m["cer_deletions"] > 0 and m["cer_substitutions"] == 0 and m["cer_insertions"] == 0:
                err_type = "语音漏识别"
            else:
                from scripts.text_utils import describe_char_errors
                diff_note = describe_char_errors(ref, hyp)
                if any(ch.isdigit() for ch in diff_note):
                    err_type = "数字识别错误"
                else:
                    err_type = "其他错误"
            corrected = ref  # 演示将文本修正为标准参考文本
            note = "【自动化接口验收测试提交】通过 API 自动提交以验证标注/导出接口可用性，非人工听音结论。"

        payload = {
            "result": [
                {"from_name": "corrected_text", "to_name": "audio", "type": "textarea", "value": {"text": [corrected]}},
                {"from_name": "error_types", "to_name": "audio", "type": "choices", "value": {"choices": [err_type]}},
                {"from_name": "problem_note", "to_name": "audio", "type": "textarea", "value": {"text": [note]}},
            ],
            "lead_time": 8.5,
        }
        r = s.post(url + f"/api/tasks/{t['id']}/annotations/", json=payload, timeout=20)
        if r.status_code not in (200, 201):
            raise RuntimeError(f"提交标注失败 task_id={t['id']}: HTTP {r.status_code} {r.text[:300]}")
        ann_ids.append(int(r.json()["id"]))
    return ann_ids


def export_annotations(url: str, token: str, project_id: int) -> Tuple[Path, int]:
    """通过官方导出接口导出 JSON 与 CSV 到 label_studio/exports/，返回 (JSON文件路径, 导出标注总条数)。"""
    s = _api_session(token)
    exp_dir = PROJECT_ROOT / "label_studio" / "exports"
    exp_dir.mkdir(parents=True, exist_ok=True)

    r = s.get(url + f"/api/projects/{project_id}/export", params={"exportType": "JSON"}, timeout=60, allow_redirects=True)
    if r.status_code != 200:
        raise RuntimeError(f"导出标注 JSON 失败: HTTP {r.status_code} {r.text[:300]}")

    # 注意：Label Studio 1.23.x 的 Content-Type 可能写成 "application/.json"，这里直接按内容解析 JSON
    data_list = None
    try:
        parsed = r.json()
        if isinstance(parsed, list):
            data_list = parsed
        elif isinstance(parsed, dict):
            if "url" in parsed or "file_url" in parsed:
                dl_url = parsed.get("url") or parsed.get("file_url")
                if dl_url.startswith("/"):
                    dl_url = url + dl_url
                r2 = s.get(dl_url, timeout=60)
                r2.raise_for_status()
                data_list = r2.json()
    except Exception:
        import json as _json
        data_list = _json.loads(r.text)

    if not isinstance(data_list, list):
        raise RuntimeError(f"无法解析导出 JSON 响应: {r.text[:300]}")

    out_file = exp_dir / "annotations_export.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(data_list, f, ensure_ascii=False, indent=2)

    # 同步导出一份 CSV 供 Excel 直接查看
    try:
        rc = s.get(url + f"/api/projects/{project_id}/export", params={"exportType": "CSV"}, timeout=60, allow_redirects=True)
        if rc.status_code == 200 and len(rc.text) > 10:
            csv_file = exp_dir / "annotations_export.csv"
            csv_file.write_text(rc.text, encoding="utf-8-sig")
    except Exception:
        pass

    total_annotations = sum(len(t.get("annotations") or []) for t in data_list if isinstance(t, dict))
    return out_file, total_annotations


def verify_browser_login_and_audio(url: str, project_id: int) -> Dict[str, Any]:
    """
    模拟真实浏览器：账号密码登录 -> 访问项目页面 -> 携带 Session Cookie 下载任务音频（验证 <audio> 可播放）。
    """
    session = requests.Session()
    session.trust_env = False
    login_url = url + "/user/login/"
    r0 = session.get(login_url, timeout=15)
    csrf_token = session.cookies.get("csrftoken", "")
    r1 = session.post(
        login_url,
        data={"email": DEFAULT_EMAIL, "password": DEFAULT_PASSWORD, "csrfmiddlewaretoken": csrf_token},
        headers={"Referer": login_url},
        allow_redirects=True,
        timeout=15,
    )
    login_ok = r1.status_code == 200 and "/user/login" not in r1.url

    # 使用已登录 session 调 /api/projects/ 与 /projects/{id}/ 验证页面可访问
    r_proj_api = session.get(url + "/api/projects/", timeout=15)
    r_proj_page = session.get(url + f"/projects/{project_id}/", timeout=15)

    # 验证音频文件流可下载（使用 session cookie 访问音频 URL，或带 Token）
    token = get_session_token(url)
    s_api = _api_session(token)
    tasks = _list_project_tasks(url, token, project_id)
    audio_http_status = None
    audio_bytes = 0
    audio_url_sample = ""
    if tasks:
        for t in tasks:
            au = (t.get("data", {}) or {}).get("audio", "")
            if isinstance(au, str) and au.startswith("/data/"):
                full_au = url + au
                audio_url_sample = full_au
                ra = session.get(full_au, timeout=15)
                audio_http_status = ra.status_code
                audio_bytes = len(ra.content)
                if audio_http_status in (200, 206) and audio_bytes > 1000:
                    break

    return {
        "login_http_status": r1.status_code,
        "login_success": login_ok,
        "login_final_url": r1.url,
        "projects_api_status": r_proj_api.status_code,
        "project_page_status": r_proj_page.status_code,
        "audio_http_status": audio_http_status,
        "audio_downloaded_bytes": audio_bytes,
        "audio_url_sample": audio_url_sample,
    }


def run_full_setup_and_verify(import_tasks: bool = True, submit_demo: bool = True) -> Dict[str, Any]:
    cfg = load_config()
    url = f"http://{cfg['label_studio']['host']}:{cfg['label_studio']['port']}"
    up = start_server(wait_sec=90, cfg=cfg)
    if not up:
        raise RuntimeError("Label Studio 服务启动超时（90s），请查看 label_studio/label_studio_server.log")

    token = get_session_token(url)
    project_id = ensure_project(url, token, cfg)
    import_res = {"uploaded": 0, "updated_existing": 0}
    if import_tasks:
        import_res = import_primary_tasks(url, token, project_id)

    ann_ids = submit_demo_annotations(url, token, project_id, count=6) if submit_demo else []
    exp_file, total_ann = export_annotations(url, token, project_id)
    browser_check = verify_browser_login_and_audio(url, project_id)

    df_human = load_human_annotations()
    report = {
        "label_studio_url": url,
        "project_id": project_id,
        "project_title": PROJECT_TITLE,
        "server_health": True,
        "import_result": import_res,
        "demo_annotation_ids_submitted": ann_ids,
        "export_file": str(exp_file),
        "export_total_annotations": total_ann,
        "parsed_human_annotations_by_platform": len(df_human),
        **browser_check,
    }
    out_report = PROJECT_ROOT / "label_studio" / "label_studio_verification.json"
    out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    r = run_full_setup_and_verify(import_tasks=True, submit_demo=True)
    print(json.dumps(r, ensure_ascii=False, indent=2))
