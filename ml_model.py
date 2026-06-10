"""
ml_model.py — ML-классификатор серьёзности уязвимостей
Использует RandomForestClassifier из scikit-learn.
Обучается на синтетическом датасете при первом запуске.
"""

import re
import numpy as np
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import LabelEncoder
from typing import List, TYPE_CHECKING

if TYPE_CHECKING:
    from scanner import Finding


# ──────────────────────────────────────────────
# Лёгкий семантический анализ строки (keyword-based NLP)
# ──────────────────────────────────────────────
# Вместо тяжёлой embedding-модели (sentence-transformers/all-MiniLM-L6-v2)
# используем простой keyword-матчинг по тексту строки. Если рядом с
# найденным секретом/паттерном встречаются слова-маркеры тестовых/
# заглушечных данных ("mock", "fake", "example", "test", "dummy" и т.п.),
# это сильный сигнал того, что severity нужно понижать — даже если
# энтропия значения сама по себе высокая.

PLACEHOLDER_KEYWORDS = [
    "mock", "fake", "example", "sample", "dummy", "placeholder",
    "test", "demo", "fixture", "stub", "your_", "your-", "<your",
    "changeme", "change_me", "xxx", "todo", "tmp", "temp",
    "not_real", "notreal", "fictitious", "redacted", "********",
]

_PLACEHOLDER_RE = re.compile(
    r"(?i)\b(" + "|".join(re.escape(k) for k in PLACEHOLDER_KEYWORDS) + r")"
)


def has_placeholder_keywords(line_content: str) -> int:
    """
    Возвращает 1, если в строке встречаются слова-маркеры тестовых/
    заглушечных данных ("mock", "fake", "example", "test", "dummy"...),
    иначе 0. Простейшая форма семантического (NLP) анализа без тяжёлых
    embedding-зависимостей.
    """
    if not line_content:
        return 0
    return 1 if _PLACEHOLDER_RE.search(line_content) else 0


# ──────────────────────────────────────────────
# Синтетический датасет для обучения
# ──────────────────────────────────────────────
# Признаки: [base_severity, entropy, is_secret, is_code_vuln, is_misconfig,
#             has_line_match, file_type_risk, has_placeholder_keywords,
#             is_malware]
# Метка: severity_label (Critical/High/Medium/Low/Info)

TRAINING_DATA = [
    # Critical cases — секреты с высокой энтропией, без маркеров-заглушек
    ([4, 4.8, 1, 0, 0, 1, 3, 0, 0], "Critical"),
    ([4, 4.5, 1, 0, 0, 1, 2, 0, 0], "Critical"),
    ([4, 5.0, 1, 0, 0, 1, 3, 0, 0], "Critical"),
    ([4, 3.9, 1, 0, 0, 1, 2, 0, 0], "Critical"),
    ([4, 4.2, 1, 0, 0, 1, 1, 0, 0], "Critical"),
    ([4, 4.7, 1, 0, 0, 1, 3, 0, 0], "Critical"),
    ([4, 5.2, 1, 0, 0, 1, 2, 0, 0], "Critical"),
    ([4, 4.1, 0, 1, 0, 1, 2, 0, 0], "Critical"),  # SQL injection с высоким base
    ([4, 3.5, 0, 0, 0, 1, 3, 0, 0], "Critical"),
    ([4, 4.9, 1, 0, 0, 1, 3, 0, 0], "Critical"),

    # High cases
    ([3, 3.5, 1, 0, 0, 1, 2, 0, 0], "High"),
    ([3, 4.0, 1, 0, 0, 1, 1, 0, 0], "High"),
    ([3, 3.8, 0, 1, 0, 1, 2, 0, 0], "High"),  # eval() / shell injection
    ([3, 3.2, 1, 0, 0, 1, 2, 0, 0], "High"),
    ([3, 4.1, 1, 0, 0, 1, 3, 0, 0], "High"),
    ([3, 2.9, 0, 1, 0, 1, 1, 0, 0], "High"),
    ([3, 3.6, 1, 0, 0, 1, 2, 0, 0], "High"),
    ([3, 3.3, 0, 1, 0, 1, 2, 0, 0], "High"),
    ([3, 4.4, 1, 0, 0, 1, 2, 0, 0], "High"),
    ([3, 3.0, 1, 0, 0, 1, 1, 0, 0], "High"),

    # Medium cases
    ([2, 2.5, 0, 1, 0, 1, 1, 0, 0], "Medium"),
    ([2, 3.0, 0, 0, 1, 1, 1, 0, 0], "Medium"),  # debug mode
    ([2, 2.8, 0, 1, 0, 1, 2, 0, 0], "Medium"),  # weak crypto
    ([2, 2.2, 0, 0, 1, 1, 0, 0, 0], "Medium"),
    ([2, 3.1, 0, 1, 0, 1, 1, 0, 0], "Medium"),
    ([2, 2.7, 1, 0, 0, 1, 1, 0, 0], "Medium"),
    ([2, 2.4, 0, 0, 1, 1, 1, 0, 0], "Medium"),
    ([2, 2.9, 0, 1, 0, 1, 2, 0, 0], "Medium"),
    ([2, 2.6, 0, 0, 1, 1, 0, 0, 0], "Medium"),
    ([2, 3.2, 0, 1, 0, 1, 1, 0, 0], "Medium"),

    # Low cases
    ([1, 1.5, 0, 0, 1, 1, 0, 0, 0], "Low"),
    ([1, 2.0, 0, 0, 0, 1, 1, 0, 0], "Low"),
    ([1, 1.8, 0, 0, 1, 1, 0, 0, 0], "Low"),
    ([1, 2.2, 0, 0, 0, 1, 0, 0, 0], "Low"),
    ([1, 1.6, 0, 0, 1, 1, 1, 0, 0], "Low"),
    ([1, 1.9, 0, 0, 0, 1, 0, 0, 0], "Low"),
    ([1, 2.1, 0, 0, 1, 1, 0, 0, 0], "Low"),
    ([1, 1.7, 0, 0, 0, 1, 1, 0, 0], "Low"),
    ([1, 2.3, 0, 0, 1, 0, 0, 0, 0], "Low"),
    ([1, 1.4, 0, 0, 0, 1, 0, 0, 0], "Low"),

    # Info cases
    ([0, 1.0, 0, 0, 0, 1, 0, 0, 0], "Info"),
    ([0, 0.8, 0, 0, 0, 1, 0, 0, 0], "Info"),
    ([0, 1.2, 0, 0, 0, 1, 0, 0, 0], "Info"),
    ([0, 0.5, 0, 0, 0, 1, 1, 0, 0], "Info"),
    ([0, 1.1, 0, 0, 0, 0, 0, 0, 0], "Info"),
    ([0, 0.9, 0, 0, 0, 1, 0, 0, 0], "Info"),
    ([0, 0.7, 0, 0, 0, 1, 0, 0, 0], "Info"),
    ([0, 1.3, 0, 0, 0, 1, 0, 0, 0], "Info"),
    ([0, 0.6, 0, 0, 0, 0, 0, 0, 0], "Info"),
    ([0, 1.0, 0, 0, 0, 1, 0, 0, 0], "Info"),

    # Граничные случаи — понижение severity при низкой энтропии
    ([4, 2.0, 1, 0, 0, 1, 1, 0, 0], "High"),    # AWS ключ но низкая энтропия
    ([3, 1.5, 1, 0, 0, 1, 1, 0, 0], "Medium"),  # API ключ с очень низкой энтропией
    ([2, 1.0, 0, 1, 0, 1, 0, 0, 0], "Low"),     # weak crypto с низкой энтропией
    ([4, 5.5, 1, 0, 0, 1, 3, 0, 0], "Critical"),
    ([3, 4.8, 0, 1, 0, 1, 2, 0, 0], "High"),

    # ── Новые случаи: рядом с секретом есть слова "mock"/"fake"/"example"/"test" ──
    # Семантический маркер должен сильно понижать severity, даже если
    # энтропия и base_severity указывают на Critical/High.
    ([4, 4.9, 1, 0, 0, 1, 3, 1, 0], "Low"),     # "fake_aws_key = AKIA..." → явная заглушка
    ([4, 4.6, 1, 0, 0, 1, 2, 1, 0], "Low"),     # "EXAMPLE_API_KEY = ..."
    ([4, 5.1, 1, 0, 0, 1, 3, 1, 0], "Info"),    # "mock_secret = ..." в тестовом файле
    ([3, 3.9, 1, 0, 0, 1, 2, 1, 0], "Low"),     # "test_password = ..."
    ([3, 4.2, 1, 0, 0, 1, 1, 1, 0], "Low"),     # "dummy_token = ..."
    ([4, 4.0, 1, 0, 0, 1, 2, 1, 0], "Medium"),  # "sample_jwt_secret = ..." средняя энтропия
    ([3, 3.5, 1, 0, 0, 1, 2, 1, 0], "Low"),     # "placeholder_key = ..."
    ([4, 4.4, 1, 0, 0, 1, 3, 1, 0], "Low"),     # "your_stripe_key = sk_live_..." — но с "your_"
    ([2, 2.6, 0, 1, 0, 1, 1, 1, 0], "Info"),    # SQL-инъекция в строке с "# TODO test this"
    ([3, 3.7, 1, 0, 0, 1, 2, 1, 0], "Medium"),  # "fixture_token = ..."

    # ── Malware / backdoors ──────────────────────────────────────
    # Все паттерны категории "Malware" в scanner.py имеют base_severity=4
    # (reverse shells, web shells, backdoors, обфусцированный payload).
    # Такой код почти всегда Critical/High, независимо от энтропии,
    # и заглушки/тесты ("mock"/"example") встречаются крайне редко —
    # но если встречаются, severity всё равно не должна падать ниже High,
    # т.к. сам факт наличия такого паттерна в репозитории — серьёзный риск.
    ([4, 3.0, 0, 0, 0, 1, 2, 0, 1], "Critical"),  # Python reverse shell (.py)
    ([4, 2.5, 0, 0, 0, 1, 2, 0, 1], "Critical"),  # Bash reverse shell (/dev/tcp)
    ([4, 2.8, 0, 0, 0, 1, 2, 0, 1], "Critical"),  # Netcat reverse shell
    ([4, 3.2, 0, 0, 0, 1, 1, 0, 1], "Critical"),  # Perl/Ruby reverse shell
    ([4, 3.5, 0, 0, 0, 1, 2, 0, 1], "Critical"),  # PHP reverse shell
    ([4, 4.5, 0, 0, 0, 1, 2, 0, 1], "Critical"),  # PHP web shell (c99/r57, eval+base64)
    ([4, 4.2, 0, 0, 0, 1, 2, 0, 1], "Critical"),  # Generic web shell ($_GET/$_POST eval)
    ([4, 2.2, 0, 0, 0, 1, 1, 0, 1], "Critical"),  # Cron/service backdoor (curl | bash)
    ([4, 4.8, 0, 0, 0, 1, 2, 0, 1], "Critical"),  # Обфусцированный payload (base64/gzip)
    ([4, 3.8, 0, 0, 0, 1, 2, 1, 1], "High"),      # webshell в файле с "test_"/"example_" в пути
]


def _extract_features(finding) -> List[float]:
    """
    Извлекает вектор признаков из объекта Finding для классификации.

    Признаки:
    0. base_severity          — базовая серьёзность из паттерна (0-4)
    1. entropy                — энтропия Шеннона найденного значения
    2. is_secret               — 1 если категория "Exposed Secret"
    3. is_code_vuln            — 1 если категория "Code Vulnerability"
    4. is_misconfig            — 1 если категория "Misconfiguration"
    5. has_line_match          — 1 всегда (совпадение в строке найдено)
    6. file_type_risk          — риск по типу файла (0-3)
    7. has_placeholder_keywords — 1 если в строке встречаются слова
                                   "mock"/"fake"/"example"/"test"/"dummy"
                                   и т.п. (лёгкий семантический NLP-сигнал)
    8. is_malware              — 1 если категория "Malware" (reverse shell,
                                   web shell, backdoor, обфусцированный payload)
    """
    # Риск по расширению файла
    file_risk_map = {
        ".env": 3, ".tfvars": 3, ".pem": 3, ".key": 3,
        ".json": 2, ".yaml": 2, ".yml": 2, ".toml": 2,
        ".py": 2, ".js": 2, ".ts": 2, ".php": 2,
        ".sh": 2, ".bash": 2,
        ".java": 1, ".go": 1, ".rb": 1,
        ".xml": 1, ".properties": 1,
    }
    import os
    ext = os.path.splitext(finding.file_path)[1].lower()
    file_risk = file_risk_map.get(ext, 0)

    return [
        finding.severity_score,
        finding.entropy,
        1 if finding.category == "Exposed Secret" else 0,
        1 if finding.category == "Code Vulnerability" else 0,
        1 if finding.category == "Misconfiguration" else 0,
        1,  # has_line_match — всегда 1 (иначе finding не создаётся)
        file_risk,
        has_placeholder_keywords(getattr(finding, "line_content", "")),
        1 if finding.category == "Malware" else 0,
    ]


class VulnerabilityClassifier:
    """
    RandomForest классификатор для уточнения severity уязвимостей.
    Принимает во внимание контекст (тип файла, энтропию, категорию,
    семантические маркеры в тексте строки) и может повышать или
    понижать severity относительно базового значения.
    """

    SEVERITY_ORDER = ["Info", "Low", "Medium", "High", "Critical"]

    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=6,
            min_samples_split=2,
            random_state=42,
            class_weight="balanced",
        )
        self.label_encoder = LabelEncoder()
        self._trained = False
        self._train()

    def _train(self):
        """Обучает модель на синтетическом датасете."""
        X = np.array([row[0] for row in TRAINING_DATA], dtype=float)
        y_raw = [row[1] for row in TRAINING_DATA]

        self.label_encoder.fit(self.SEVERITY_ORDER)
        y = self.label_encoder.transform(y_raw)

        self.model.fit(X, y)
        self._trained = True

    def classify(self, finding) -> str:
        """
        Возвращает уточнённый severity label для finding.
        Если ML-предсказание расходится с base_severity, возвращает ML-результат.
        """
        if not self._trained:
            return finding.severity

        features = np.array([_extract_features(finding)], dtype=float)
        pred_encoded = self.model.predict(features)[0]
        pred_label = self.label_encoder.inverse_transform([pred_encoded])[0]
        return pred_label

    def classify_batch(self, findings: list) -> list:
        """Классифицирует список findings, возвращает список уточнённых severity."""
        if not findings:
            return []
        X = np.array([_extract_features(f) for f in findings], dtype=float)
        preds = self.model.predict(X)
        return list(self.label_encoder.inverse_transform(preds))

    def get_feature_importance(self) -> dict:
        """Возвращает важность признаков для отображения в UI."""
        names = [
            "Base Severity", "Entropy", "Is Secret",
            "Is Code Vuln", "Is Misconfig", "Has Match", "File Risk",
            "Placeholder Keywords", "Is Malware",
        ]
        importances = self.model.feature_importances_
        return dict(zip(names, [round(float(v), 4) for v in importances]))


# ──────────────────────────────────────────────
# Вторая модель: поиск аномальных находок
# ──────────────────────────────────────────────
# IsolationForest — модель unsupervised anomaly detection. Она не требует
# размеченных данных: обучается прямо на признаках находок текущего
# сканирования и помечает те, что сильно выбиваются из общей массы
# (например, секрет с аномально высокой энтропией в нетипичном файле).
# Используется как второй, независимый сигнал поверх RandomForest.

class AnomalyDetector:
    """
    Обёртка над IsolationForest для выявления "аномальных" находок —
    тех, что статистически сильно отличаются от остальных находок
    в этом же скане (по энтропии, типу файла, категории и т.д.).
    """

    def __init__(self, contamination: float = 0.15):
        self.contamination = contamination
        self.model = IsolationForest(
            n_estimators=100,
            contamination=contamination,
            random_state=42,
        )

    def flag_batch(self, findings: list) -> list:
        """
        Возвращает список bool той же длины, что и findings:
        True — находка помечена как аномальная (выброс).

        Если находок слишком мало (< 5), IsolationForest не обучается
        надёжно — в этом случае возвращаем все False.
        """
        if not findings or len(findings) < 5:
            return [False] * len(findings)

        X = np.array([_extract_features(f) for f in findings], dtype=float)
        preds = self.model.fit_predict(X)  # -1 = аномалия, 1 = норма
        return [p == -1 for p in preds]
