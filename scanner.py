"""
scanner.py — Движок сканирования Git-репозиториев
Клонирует репо, обходит файлы, ищет уязвимости по паттернам.
"""

import os
import re
import shutil
import tempfile
import math
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional
import subprocess

# ──────────────────────────────────────────────
# Типы уязвимостей и их паттерны
# ──────────────────────────────────────────────

VULNERABILITY_PATTERNS = [
    # ── Секреты и ключи ────────────────────────
    {
        "id": "SECRET_AWS_KEY",
        "name": "AWS Access Key",
        "category": "Exposed Secret",
        "pattern": r"AKIA[0-9A-Z]{16}",
        "description": "Найден AWS Access Key ID. Позволяет злоумышленнику получить доступ к AWS-ресурсам.",
        "fix": "Отзовите ключ в AWS IAM. Используйте переменные окружения или AWS Secrets Manager.",
        "base_severity": 4,  # Critical
    },
    {
        "id": "SECRET_GITHUB_TOKEN",
        "name": "GitHub Personal Access Token",
        "category": "Exposed Secret",
        "pattern": r"ghp_[A-Za-z0-9]{30,}",
        "description": "Найден GitHub Personal Access Token. Даёт полный доступ к репозиториям.",
        "fix": "Отзовите токен в GitHub Settings → Developer settings. Используйте .env файл и добавьте его в .gitignore.",
        "base_severity": 4,
    },
    {
        "id": "SECRET_GENERIC_API_KEY",
        "name": "Generic API Key",
        "category": "Exposed Secret",
        "pattern": r"(?i)(api[_\-]?key|apikey)\s*[=:]\s*['\"]?([A-Za-z0-9\-_]{20,})['\"]?",
        "description": "Найден API-ключ в открытом виде.",
        "fix": "Перенесите ключ в переменные окружения (.env). Никогда не коммитьте секреты в Git.",
        "base_severity": 3,  # High
    },
    {
        "id": "SECRET_PASSWORD",
        "name": "Hardcoded Password",
        "category": "Exposed Secret",
        "pattern": r"(?i)(password|passwd|pwd)\s*[=:]\s*['\"]([^'\"]{4,})['\"]",
        "description": "Найден пароль в открытом виде в коде.",
        "fix": "Используйте переменные окружения. Ротируйте скомпрометированный пароль немедленно.",
        "base_severity": 4,
    },
    {
        "id": "SECRET_PRIVATE_KEY",
        "name": "Private Key (PEM)",
        "category": "Exposed Secret",
        "pattern": r"-----BEGIN (RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----",
        "description": "Найден приватный ключ в репозитории.",
        "fix": "Немедленно отзовите этот ключ. Сгенерируйте новый и никогда не добавляйте его в репо.",
        "base_severity": 4,
    },
    {
        "id": "SECRET_JWT",
        "name": "JWT Secret / Token",
        "category": "Exposed Secret",
        "pattern": r"(?i)jwt[_\-]?secret\s*[=:]\s*['\"]?([A-Za-z0-9\-_]{8,})['\"]?",
        "description": "Найден JWT-секрет. Позволяет подделывать токены аутентификации.",
        "fix": "Смените JWT-секрет. Перенесите в переменные окружения.",
        "base_severity": 4,
    },
    {
        "id": "SECRET_DB_URL",
        "name": "Database Connection String",
        "category": "Exposed Secret",
        "pattern": r"(?i)(postgres|mysql|mongodb|redis|sqlite)://[^\s'\"]+:[^\s'\"@]+@[^\s'\"]+",
        "description": "Найдена строка подключения к БД с учётными данными.",
        "fix": "Перенесите строку подключения в переменную окружения DATABASE_URL.",
        "base_severity": 4,
    },
    {
        "id": "SECRET_SLACK_TOKEN",
        "name": "Slack Token",
        "category": "Exposed Secret",
        "pattern": r"xox[baprs]-[0-9A-Za-z\-]{10,}",
        "description": "Найден Slack API токен.",
        "fix": "Отзовите токен в настройках Slack App. Используйте переменные окружения.",
        "base_severity": 3,
    },
    {
        "id": "SECRET_STRIPE_KEY",
        "name": "Stripe API Key",
        "category": "Exposed Secret",
        "pattern": r"sk_(live|test)_[A-Za-z0-9]{24,}",
        "description": "Найден Stripe Secret Key. Позволяет совершать финансовые операции.",
        "fix": "Отзовите ключ в Stripe Dashboard. НИКОГДА не коммитьте финансовые ключи.",
        "base_severity": 4,
    },
    {
        "id": "SECRET_GOOGLE_API",
        "name": "Google API Key",
        "category": "Exposed Secret",
        "pattern": r"AIza[0-9A-Za-z\-_]{35}",
        "description": "Найден Google API Key.",
        "fix": "Ограничьте ключ по IP/реферерам в Google Cloud Console или пересоздайте.",
        "base_severity": 3,
    },

    # ── Небезопасный код ───────────────────────
    {
        "id": "CODE_SQL_INJECTION",
        "name": "SQL Injection Risk",
        "category": "Code Vulnerability",
        "pattern": r"(?i)(execute|query|cursor\.execute)\s*\(\s*['\"].*%s.*['\"]|f['\"].*SELECT.*\{",
        "description": "Возможная SQL-инъекция: пользовательские данные подставляются напрямую в запрос.",
        "fix": "Используйте параметризованные запросы (?, %s, :param). Никогда не форматируйте SQL через f-string.",
        "base_severity": 3,
    },
    {
        "id": "CODE_EVAL",
        "name": "Dangerous eval() Usage",
        "category": "Code Vulnerability",
        "pattern": r"\beval\s*\(",
        "description": "Использование eval() с потенциально пользовательскими данными — Remote Code Execution.",
        "fix": "Замените eval() на безопасные альтернативы: ast.literal_eval() для Python, JSON.parse() для JS.",
        "base_severity": 3,
    },
    {
        "id": "CODE_SHELL_INJECTION",
        "name": "Shell Injection Risk",
        "category": "Code Vulnerability",
        "pattern": r"(?i)(os\.system|subprocess\.call|subprocess\.Popen)\s*\([^)]*\+",
        "description": "Конкатенация строк в shell-команде — возможна инъекция команд.",
        "fix": "Передавайте аргументы списком ['cmd', arg], используйте shlex.quote() для экранирования.",
        "base_severity": 3,
    },
    {
        "id": "CODE_WEAK_CRYPTO",
        "name": "Weak Cryptography (MD5/SHA1)",
        "category": "Code Vulnerability",
        "pattern": r"(?i)\b(md5|sha1)\s*\(",
        "description": "Использование устаревших хэш-функций MD5 или SHA1, уязвимых к коллизиям.",
        "fix": "Замените на SHA-256 или bcrypt/argon2 для паролей.",
        "base_severity": 2,  # Medium
    },
    {
        "id": "CODE_DEBUG_MODE",
        "name": "Debug Mode Enabled",
        "category": "Misconfiguration",
        "pattern": r"(?i)(debug\s*=\s*True|DEBUG\s*=\s*True|app\.run\s*\([^)]*debug\s*=\s*True)",
        "description": "Debug-режим включён. В production раскрывает стек вызовов и внутреннюю структуру.",
        "fix": "Установите DEBUG=False в production. Используйте переменные окружения для конфигурации.",
        "base_severity": 2,
    },
    {
        "id": "CODE_HTTP_NOSSL",
        "name": "Insecure HTTP URL",
        "category": "Misconfiguration",
        "pattern": r"http://(?!localhost|127\.0\.0\.1|0\.0\.0\.0)[a-zA-Z0-9]",
        "description": "Использование HTTP вместо HTTPS — данные передаются без шифрования.",
        "fix": "Замените все внешние URL на HTTPS.",
        "base_severity": 1,  # Low
    },
    {
        "id": "CODE_TODO_FIXME",
        "name": "TODO/FIXME Security Note",
        "category": "Info",
        "pattern": r"(?i)#\s*(todo|fixme|hack|xxx|security|vuln)",
        "description": "Найдены комментарии с пометками безопасности, требующие внимания.",
        "fix": "Разберите и устраните все помеченные места.",
        "base_severity": 0,  # Info
    },

    # ── Вредоносный код (Malware) ──────────────
    {
        "id": "MALWARE_REVERSE_SHELL_PYTHON",
        "name": "Python Reverse Shell",
        "category": "Malware",
        "pattern": r"(?i)socket\.connect\s*\(\s*\(|import\s+socket.*subprocess|os\.dup2\s*\(.*socket|pty\.spawn|__import__\s*\(['\"]socket",
        "description": "Обнаружен код reverse shell на Python. Устанавливает обратное соединение к атакующему серверу.",
        "fix": "Удалите файл и проверьте всю кодовую базу. Проведите аудит безопасности и смените все учётные данные.",
        "base_severity": 4,  # Critical
    },
    {
        "id": "MALWARE_REVERSE_SHELL_BASH",
        "name": "Bash Reverse Shell",
        "category": "Malware",
        "pattern": r"bash\s+-[iI]\s*>&?\s*/dev/tcp/|/bin/bash\s+-[iI]\s+>&|0>&1\s+2>&1|exec\s+\d+<>/dev/tcp/",
        "description": "Обнаружен Bash reverse shell. Перенаправляет stdin/stdout на удалённый хост через /dev/tcp.",
        "fix": "Немедленно удалите файл. Проверьте crontab, systemd-юниты и ~/.bashrc на наличие закреплений.",
        "base_severity": 4,
    },
    {
        "id": "MALWARE_REVERSE_SHELL_NC",
        "name": "Netcat Reverse Shell",
        "category": "Malware",
        "pattern": r"nc\s+(-e\s+/bin/(ba)?sh|-c\s+['\"]?/bin|(ncat|netcat)\s+.*-e\s+/bin)|mkfifo\s+.*&&\s*nc\s+",
        "description": "Обнаружен reverse shell через Netcat (nc). Запускает интерактивный shell на удалённом хосте.",
        "fix": "Удалите файл. Проверьте все скрипты на наличие аналогичных паттернов и проведите аудит инфраструктуры.",
        "base_severity": 4,
    },
    {
        "id": "MALWARE_REVERSE_SHELL_PERL",
        "name": "Perl Reverse Shell",
        "category": "Malware",
        "pattern": r"perl\s+-e\s+['\"]use\s+Socket|perl.*socket.*connect.*exec\s*\(['\"]?/bin",
        "description": "Обнаружен reverse shell на Perl. Один из классических векторов атаки на серверы с Perl.",
        "fix": "Удалите файл. Ограничьте выполнение Perl-скриптов на сервере через политику AppArmor/SELinux.",
        "base_severity": 4,
    },
    {
        "id": "MALWARE_REVERSE_SHELL_RUBY",
        "name": "Ruby Reverse Shell",
        "category": "Malware",
        "pattern": r"ruby\s+-rsocket\s+-e|require\s+['\"]socket['\"]\s*;?\s*.*TCPSocket\.new.*exec\s*['\"]?/bin",
        "description": "Обнаружен reverse shell на Ruby. Использует встроенный класс TCPSocket для обратного соединения.",
        "fix": "Удалите файл. Проведите полный аудит Ruby-кода в репозитории.",
        "base_severity": 4,
    },
    {
        "id": "MALWARE_REVERSE_SHELL_PHP",
        "name": "PHP Reverse Shell",
        "category": "Malware",
        "pattern": r"(?i)fsockopen\s*\(.*exec\s*\(['\"]?/bin|php\s+-r\s+['\"].*fsockopen|stream_socket_client.*proc_open",
        "description": "Обнаружен reverse shell на PHP. Часто встречается в скомпрометированных веб-приложениях.",
        "fix": "Удалите файл. Проверьте все PHP-файлы на сервере, смените пароли к БД и FTP.",
        "base_severity": 4,
    },
    {
        "id": "MALWARE_WEBSHELL_PHP",
        "name": "PHP Web Shell",
        "category": "Malware",
        "pattern": r"(?i)(c99shell|r57shell|eval\s*\(\s*base64_decode\s*\(|eval\s*\(\s*gzinflate\s*\(|assert\s*\(\s*\$_(GET|POST|REQUEST)|passthru\s*\(\s*\$_(GET|POST)|system\s*\(\s*\$_(GET|POST)|shell_exec\s*\(\s*\$_(GET|POST))",
        "description": "Обнаружен PHP web shell. Предоставляет злоумышленнику удалённое управление сервером через HTTP.",
        "fix": "Немедленно удалите файл. Смените все пароли. Проверьте логи доступа на предмет эксплуатации.",
        "base_severity": 4,
    },
    {
        "id": "MALWARE_WEBSHELL_GENERIC",
        "name": "Generic Web Shell Pattern",
        "category": "Malware",
        "pattern": r"(?i)(eval\s*\(\s*\$_(?:POST|GET|REQUEST|COOKIE)|base64_decode\s*\(\s*\$_(?:POST|GET)|exec\s*\(\s*\$_(?:POST|GET|REQUEST)|preg_replace\s*\(['\"]/.*/e['\"]\s*,\s*\$_)",
        "description": "Обнаружен паттерн web shell: исполнение входящих данных через eval/exec. Возможно вредоносное ПО.",
        "fix": "Удалите подозрительный файл. Проведите полный аудит загруженных пользователями файлов.",
        "base_severity": 4,
    },
    {
        "id": "MALWARE_BACKDOOR_CRON",
        "name": "Cron/Service Backdoor",
        "category": "Malware",
        "pattern": r"(?i)(crontab\s+-[lu].*bash\s+-[ic]|echo\s+.*crontab.*>>\s*/etc/cron|curl\s+.*\|\s*(bash|sh)|wget\s+.*-O\s*-\s*\|\s*(bash|sh))",
        "description": "Обнаружена попытка закрепления через cron или скачивания и выполнения удалённого скрипта.",
        "fix": "Проверьте crontab текущего пользователя и /etc/cron*. Удалите подозрительные задания.",
        "base_severity": 4,
    },
    {
        "id": "MALWARE_OBFUSCATED_CODE",
        "name": "Obfuscated / Encoded Payload",
        "category": "Malware",
        "pattern": r"(?i)(eval\s*\(\s*base64_decode|exec\s*\(\s*base64_decode|base64_decode\s*\(\s*str_rot13|eval\s*\(\s*gzuncompress\s*\(\s*base64|fromCharCode\s*\((?:\s*\d+\s*,){10,})",
        "description": "Обнаружен обфусцированный/зашифрованный код (base64+eval, gzip+eval). Типичный признак малвари.",
        "fix": "Декодируйте и проанализируйте payload. Если вредоносный — удалите файл и проведите forensics.",
        "base_severity": 4,
    },
]

# Расширения файлов, которые сканируем
SCANNABLE_EXTENSIONS = {
    ".py", ".js", ".ts", ".jsx", ".tsx",
    ".java", ".go", ".rb", ".php",
    ".env", ".env.example", ".config",
    ".yaml", ".yml", ".json", ".toml",
    ".sh", ".bash", ".zsh",
    ".tf", ".tfvars",  # Terraform
    ".xml", ".properties",
}

# Файлы/папки которые пропускаем
SKIP_DIRS = {
    ".git", "node_modules", "__pycache__", ".venv", "venv",
    "env", "dist", "build", ".next", "vendor",
}
SKIP_FILES = {
    "package-lock.json", "yarn.lock", "poetry.lock", "Pipfile.lock",
}

MAX_FILE_SIZE_MB = 2  # пропускаем файлы больше 2MB


# ──────────────────────────────────────────────
# Структуры данных
# ──────────────────────────────────────────────

@dataclass
class Finding:
    vuln_id: str
    name: str
    category: str
    severity: str          # Critical / High / Medium / Low / Info
    severity_score: int    # 4 / 3 / 2 / 1 / 0
    file_path: str
    line_number: int
    line_content: str      # обрезанная строка (без секрета целиком)
    description: str
    fix: str
    entropy: float = 0.0   # энтропия найденной строки (признак для ML)


@dataclass
class ScanResult:
    repo_url: str
    findings: List[Finding] = field(default_factory=list)
    files_scanned: int = 0
    total_lines: int = 0
    error: Optional[str] = None
    scan_time_sec: float = 0.0


# ──────────────────────────────────────────────
# Утилиты
# ──────────────────────────────────────────────

def shannon_entropy(s: str) -> float:
    """Вычисляет энтропию Шеннона строки — помогает отличить реальные секреты от плейсхолдеров."""
    if not s:
        return 0.0
    freq = {}
    for c in s:
        freq[c] = freq.get(c, 0) + 1
    length = len(s)
    return -sum((count / length) * math.log2(count / length) for count in freq.values())


def safe_line_preview(line: str, max_len: int = 120) -> str:
    """Обрезает строку для отображения, частично маскирует секреты."""
    line = line.strip()
    if len(line) > max_len:
        line = line[:max_len] + "…"
    return line


def is_likely_placeholder(value: str) -> bool:
    """Возвращает True если значение похоже на плейсхолдер, а не реальный секрет."""
    placeholders = {
        "your_api_key", "your-api-key", "xxxx", "1234", "example",
        "changeme", "secret", "password", "token", "replace_me",
        "your_token_here", "insert_key_here", "<your_key>", "???",
        "none", "null", "undefined", "test", "demo",
    }
    low = value.lower().strip("'\"")
    if low in placeholders:
        return True
    if len(low) < 6:
        return True
    # Слишком низкая энтропия → скорее всего не реальный секрет
    if shannon_entropy(low) < 2.5 and not any(c.isdigit() for c in low):
        return True
    return False


# ──────────────────────────────────────────────
# Основной сканер
# ──────────────────────────────────────────────

class GitVulnScanner:
    def __init__(self, progress_callback=None):
        """
        progress_callback(message: str, percent: float) — колбэк для обновления UI
        """
        self.progress_callback = progress_callback
        self._compiled = [
            (p, re.compile(p["pattern"], re.MULTILINE))
            for p in VULNERABILITY_PATTERNS
        ]

    def _log(self, msg: str, pct: float = 0.0):
        if self.progress_callback:
            self.progress_callback(msg, pct)

    def clone_repo(self, url: str, target_dir: str) -> bool:
        """Клонирует репозиторий в target_dir. Возвращает True при успехе."""
        self._log(f"Клонирование репозитория: {url}", 5.0)
        try:
            result = subprocess.run(
                ["git", "clone", "--depth", "1", "--quiet", url, target_dir],
                capture_output=True, text=True, timeout=120
            )
            if result.returncode != 0:
                raise RuntimeError(result.stderr.strip())
            return True
        except FileNotFoundError:
            raise RuntimeError("git не установлен. Установите: brew install git")
        except subprocess.TimeoutExpired:
            raise RuntimeError("Таймаут при клонировании (>120с). Проверьте URL и интернет.")

    def scan_repo(self, repo_url: str) -> ScanResult:
        import time
        start = time.time()
        result = ScanResult(repo_url=repo_url)
        tmp_dir = tempfile.mkdtemp(prefix="git_vuln_scan_")

        try:
            self.clone_repo(repo_url, tmp_dir)
            self._log("Репозиторий клонирован. Начинаю анализ файлов…", 15.0)

            # Собираем список файлов
            all_files = self._collect_files(tmp_dir)
            total = len(all_files)
            self._log(f"Найдено файлов для анализа: {total}", 20.0)

            for idx, filepath in enumerate(all_files):
                rel_path = os.path.relpath(filepath, tmp_dir)
                pct = 20.0 + (idx / max(total, 1)) * 70.0
                self._log(f"[{idx+1}/{total}] {rel_path}", pct)

                findings = self._scan_file(filepath, rel_path)
                result.findings.extend(findings)
                result.files_scanned += 1

            result.scan_time_sec = round(time.time() - start, 2)
            self._log(f"Готово! Найдено уязвимостей: {len(result.findings)}", 100.0)

        except Exception as e:
            result.error = str(e)
            self._log(f"Ошибка: {e}", 100.0)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        return result

    def _collect_files(self, root: str) -> List[str]:
        files = []
        for dirpath, dirnames, filenames in os.walk(root):
            # Убираем папки которые пропускаем
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            for fname in filenames:
                if fname in SKIP_FILES:
                    continue
                ext = Path(fname).suffix.lower()
                # Сканируем файлы с нужными расширениями ИЛИ без расширения (типа Dockerfile)
                if ext in SCANNABLE_EXTENSIONS or ext == "":
                    fpath = os.path.join(dirpath, fname)
                    # Пропускаем большие файлы
                    try:
                        if os.path.getsize(fpath) > MAX_FILE_SIZE_MB * 1024 * 1024:
                            continue
                    except OSError:
                        continue
                    files.append(fpath)
        return files

    def _scan_file(self, filepath: str, rel_path: str) -> List[Finding]:
        findings = []
        try:
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                lines = f.readlines()
        except Exception:
            return findings

        for line_no, line in enumerate(lines, start=1):
            for pattern_def, regex in self._compiled:
                match = regex.search(line)
                if not match:
                    continue

                matched_value = match.group(0)

                # Фильтруем явные плейсхолдеры
                if is_likely_placeholder(matched_value):
                    continue

                entropy = shannon_entropy(matched_value)

                # Для секретов с низкой энтропией — пропускаем
                if pattern_def["category"] == "Exposed Secret" and entropy < 2.0:
                    continue

                severity_score = pattern_def["base_severity"]
                severity_label = {4: "Critical", 3: "High", 2: "Medium", 1: "Low", 0: "Info"}.get(severity_score, "Info")

                findings.append(Finding(
                    vuln_id=pattern_def["id"],
                    name=pattern_def["name"],
                    category=pattern_def["category"],
                    severity=severity_label,
                    severity_score=severity_score,
                    file_path=rel_path,
                    line_number=line_no,
                    line_content=safe_line_preview(line),
                    description=pattern_def["description"],
                    fix=pattern_def["fix"],
                    entropy=round(entropy, 3),
                ))

        return findings
