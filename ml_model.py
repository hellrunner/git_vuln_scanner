"""
ml_model.py — ML-классификатор серьёзности уязвимостей
Использует RandomForestClassifier из scikit-learn.
Обучается на синтетическом датасете при первом запуске.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from typing import List, TYPE_CHECKING

if TYPE_CHECKING:
    from scanner import Finding


# ──────────────────────────────────────────────
# Синтетический датасет для обучения
# ──────────────────────────────────────────────
# Признаки: [base_severity, entropy, is_secret, is_code_vuln, is_misconfig,
#             has_line_match, file_type_risk, is_malware]
# Метка: severity_label (Critical/High/Medium/Low/Info)

TRAINING_DATA = [
    # Critical cases — секреты с высокой энтропией
    ([4, 4.8, 1, 0, 0, 1, 3, 0], "Critical"),
    ([4, 4.5, 1, 0, 0, 1, 2, 0], "Critical"),
    ([4, 5.0, 1, 0, 0, 1, 3, 0], "Critical"),
    ([4, 3.9, 1, 0, 0, 1, 2, 0], "Critical"),
    ([4, 4.2, 1, 0, 0, 1, 1, 0], "Critical"),
    ([4, 4.7, 1, 0, 0, 1, 3, 0], "Critical"),
    ([4, 5.2, 1, 0, 0, 1, 2, 0], "Critical"),
    ([4, 4.1, 0, 1, 0, 1, 2, 0], "Critical"),
    ([4, 3.5, 0, 0, 0, 1, 3, 0], "Critical"),
    ([4, 4.9, 1, 0, 0, 1, 3, 0], "Critical"),

    # High cases
    ([3, 3.5, 1, 0, 0, 1, 2, 0], "High"),
    ([3, 4.0, 1, 0, 0, 1, 1, 0], "High"),
    ([3, 3.8, 0, 1, 0, 1, 2, 0], "High"),
    ([3, 3.2, 1, 0, 0, 1, 2, 0], "High"),
    ([3, 4.1, 1, 0, 0, 1, 3, 0], "High"),
    ([3, 2.9, 0, 1, 0, 1, 1, 0], "High"),
    ([3, 3.6, 1, 0, 0, 1, 2, 0], "High"),
    ([3, 3.3, 0, 1, 0, 1, 2, 0], "High"),
    ([3, 4.4, 1, 0, 0, 1, 2, 0], "High"),
    ([3, 3.0, 1, 0, 0, 1, 1, 0], "High"),

    # Medium cases
    ([2, 2.5, 0, 1, 0, 1, 1, 0], "Medium"),
    ([2, 3.0, 0, 0, 1, 1, 1, 0], "Medium"),
    ([2, 2.8, 0, 1, 0, 1, 2, 0], "Medium"),
    ([2, 2.2, 0, 0, 1, 1, 0, 0], "Medium"),
    ([2, 3.1, 0, 1, 0, 1, 1, 0], "Medium"),
    ([2, 2.7, 1, 0, 0, 1, 1, 0], "Medium"),
    ([2, 2.4, 0, 0, 1, 1, 1, 0], "Medium"),
    ([2, 2.9, 0, 1, 0, 1, 2, 0], "Medium"),
    ([2, 2.6, 0, 0, 1, 1, 0, 0], "Medium"),
    ([2, 3.2, 0, 1, 0, 1, 1, 0], "Medium"),

    # Low cases
    ([1, 1.5, 0, 0, 1, 1, 0, 0], "Low"),
    ([1, 2.0, 0, 0, 0, 1, 1, 0], "Low"),
    ([1, 1.8, 0, 0, 1, 1, 0, 0], "Low"),
    ([1, 2.2, 0, 0, 0, 1, 0, 0], "Low"),
    ([1, 1.6, 0, 0, 1, 1, 1, 0], "Low"),
    ([1, 1.9, 0, 0, 0, 1, 0, 0], "Low"),
    ([1, 2.1, 0, 0, 1, 1, 0, 0], "Low"),
    ([1, 1.7, 0, 0, 0, 1, 1, 0], "Low"),
    ([1, 2.3, 0, 0, 1, 0, 0, 0], "Low"),
    ([1, 1.4, 0, 0, 0, 1, 0, 0], "Low"),

    # Info cases
    ([0, 1.0, 0, 0, 0, 1, 0, 0], "Info"),
    ([0, 0.8, 0, 0, 0, 1, 0, 0], "Info"),
    ([0, 1.2, 0, 0, 0, 1, 0, 0], "Info"),
    ([0, 0.5, 0, 0, 0, 1, 1, 0], "Info"),
    ([0, 1.1, 0, 0, 0, 0, 0, 0], "Info"),
    ([0, 0.9, 0, 0, 0, 1, 0, 0], "Info"),
    ([0, 0.7, 0, 0, 0, 1, 0, 0], "Info"),
    ([0, 1.3, 0, 0, 0, 1, 0, 0], "Info"),
    ([0, 0.6, 0, 0, 0, 0, 0, 0], "Info"),
    ([0, 1.0, 0, 0, 0, 1, 0, 0], "Info"),

    # Граничные случаи — понижение severity при низкой энтропии
    ([4, 2.0, 1, 0, 0, 1, 1, 0], "High"),    # AWS ключ но низкая энтропия
    ([3, 1.5, 1, 0, 0, 1, 1, 0], "Medium"),  # API ключ с очень низкой энтропией
    ([2, 1.0, 0, 1, 0, 1, 0, 0], "Low"),     # weak crypto с низкой энтропией
    ([4, 5.5, 1, 0, 0, 1, 3, 0], "Critical"),
    ([3, 4.8, 0, 1, 0, 1, 2, 0], "High"),

    # --- Malware cases (Reverse shells, web shells) ---
    # Critical — реальные reverse shells с высокой энтропией (is_malware=1)
    ([4, 4.2, 0, 0, 0, 1, 2, 1], "Critical"),  # python reverse shell в .py файле
    ([4, 4.5, 0, 0, 0, 1, 2, 1], "Critical"),  # bash reverse shell в .sh файле
    ([4, 4.8, 0, 0, 0, 1, 2, 1], "Critical"),  # nc reverse shell с высокой энтропией
    ([4, 4.0, 0, 0, 0, 1, 2, 1], "Critical"),  # perl reverse shell
    ([4, 4.3, 0, 0, 0, 1, 2, 1], "Critical"),  # ruby reverse shell
    ([4, 4.6, 0, 0, 0, 1, 2, 1], "Critical"),  # php reverse shell
    ([4, 4.1, 0, 0, 0, 1, 2, 1], "Critical"),  # python reverse shell с высокой энтропией
    ([4, 4.7, 0, 0, 0, 1, 2, 1], "Critical"),  # nc -e bash
    ([4, 4.4, 0, 0, 0, 1, 2, 1], "Critical"),  # bash -i reverse shell
    ([4, 4.9, 0, 0, 0, 1, 2, 1], "Critical"),  # high entropy python shell
    ([4, 5.1, 0, 0, 0, 1, 2, 1], "Critical"),  # php obfuscated reverse shell
    ([4, 4.3, 0, 0, 0, 1, 2, 1], "Critical"),  # perl -e reverse shell
    ([4, 4.8, 0, 0, 0, 1, 2, 1], "Critical"),  # ruby TCPSocket shell
    ([4, 5.0, 0, 0, 0, 1, 2, 1], "Critical"),  # obfuscated bash shell
    ([4, 4.6, 0, 0, 0, 1, 2, 1], "Critical"),  # mkfifo + nc combo

    # High — web shells (is_malware=1)
    ([4, 4.0, 0, 0, 0, 1, 2, 1], "High"),      # c99 shell в .php файле
    ([4, 3.8, 0, 0, 0, 1, 2, 1], "High"),      # r57 shell
    ([4, 4.2, 0, 0, 0, 1, 2, 1], "High"),      # base64+eval backdoor
    ([4, 3.5, 0, 0, 0, 1, 2, 1], "High"),      # cron backdoor
    ([4, 3.9, 0, 0, 0, 1, 2, 1], "High"),      # r57 shell different pattern
    ([4, 4.1, 0, 0, 0, 1, 2, 1], "High"),      # $_POST exec shell
    ([4, 3.7, 0, 0, 0, 1, 2, 1], "High"),      # gzinflate eval backdoor
    ([4, 4.3, 0, 0, 0, 1, 2, 1], "High"),      # assert($_REQUEST) shell
    ([4, 3.6, 0, 0, 0, 1, 2, 1], "High"),      # passthru($_GET) shell
    ([4, 4.0, 0, 0, 0, 1, 2, 1], "High"),      # system($_POST) shell

    # Malware с низкой энтропией — ML снижает severity (is_malware=1)
    ([4, 2.0, 0, 0, 0, 1, 2, 1], "High"),      # reverse shell с низкой энтропией
    ([4, 2.5, 0, 0, 0, 1, 2, 1], "High"),      # web shell с низкой энтропией
    ([3, 3.0, 0, 0, 0, 1, 2, 1], "High"),      # shell injection с средней энтропией
    ([4, 1.8, 0, 0, 0, 1, 2, 1], "High"),      # reverse shell placeholder
    ([4, 2.2, 0, 0, 0, 1, 2, 1], "Medium"),    # web shell with low entropy
    ([4, 1.5, 0, 0, 0, 1, 2, 1], "High"),      # очень низкая энтропия → High
    ([4, 1.8, 0, 0, 0, 1, 2, 1], "Medium"),    # extremely low entropy → Medium
    ([3, 2.0, 0, 0, 0, 1, 2, 1], "Medium"),    # shell injection low entropy
    ([4, 1.2, 0, 0, 0, 1, 2, 1], "Medium"),    # very low entropy → Medium
    ([3, 1.5, 0, 0, 0, 1, 2, 1], "Low"),       # shell injection very low entropy

    # Medium — дополнительные примеры для баланса
    ([2, 2.5, 0, 1, 0, 1, 1, 0], "Medium"),    # eval() с высокой энтропией
    ([2, 2.8, 0, 1, 0, 1, 2, 0], "Medium"),    # weak crypto с высокой энтропией
    ([2, 3.0, 0, 0, 1, 1, 1, 0], "Medium"),    # debug mode в .env файле
    ([2, 2.2, 0, 1, 0, 1, 1, 0], "Medium"),    # eval() в .py файле
    ([2, 3.2, 0, 1, 0, 1, 2, 0], "Medium"),    # weak crypto в .py файле
    ([2, 2.6, 0, 0, 1, 1, 0, 0], "Medium"),    # debug mode в config
    ([2, 2.9, 0, 1, 0, 1, 1, 0], "Medium"),    # eval() с средней энтропией
    ([2, 3.1, 0, 1, 0, 1, 2, 0], "Medium"),    # eval() в .php файле
    ([2, 2.4, 0, 0, 1, 1, 1, 0], "Medium"),    # debug mode в yaml
    ([2, 2.7, 0, 1, 0, 1, 2, 0], "Medium"),    # eval() в .js файле
    ([2, 3.3, 0, 1, 0, 1, 1, 0], "Medium"),    # eval() в .ts файле
    ([2, 2.3, 0, 0, 1, 1, 0, 0], "Medium"),    # debug mode в .py
    ([2, 2.5, 0, 1, 0, 1, 2, 0], "Medium"),    # eval() в .rb файле
    ([2, 2.8, 0, 0, 1, 1, 1, 0], "Medium"),    # debug mode в config
    ([2, 3.0, 0, 1, 0, 1, 2, 0], "Medium"),    # weak crypto в .py
    ([2, 2.6, 0, 1, 0, 1, 1, 0], "Medium"),    # eval() в .go файле
    ([2, 2.9, 0, 0, 1, 1, 2, 0], "Medium"),    # debug mode в .env

    # Low cases — дополнительные примеры для баланса
    ([1, 1.5, 0, 0, 1, 1, 0, 0], "Low"),
    ([1, 2.0, 0, 0, 0, 1, 1, 0], "Low"),
    ([1, 1.8, 0, 0, 1, 1, 0, 0], "Low"),
    ([1, 2.2, 0, 0, 0, 1, 0, 0], "Low"),
    ([1, 1.6, 0, 0, 1, 1, 1, 0], "Low"),
    ([1, 1.9, 0, 0, 0, 1, 0, 0], "Low"),
    ([1, 2.1, 0, 0, 1, 1, 0, 0], "Low"),
    ([1, 1.7, 0, 0, 0, 1, 1, 0], "Low"),
    ([1, 2.3, 0, 0, 1, 0, 0, 0], "Low"),
    ([1, 1.4, 0, 0, 0, 1, 0, 0], "Low"),
    ([1, 1.8, 0, 0, 1, 1, 0, 0], "Low"),
    ([1, 2.0, 0, 0, 0, 1, 1, 0], "Low"),
    ([1, 1.6, 0, 0, 1, 1, 0, 0], "Low"),
    ([1, 2.1, 0, 0, 0, 1, 0, 0], "Low"),
    ([1, 1.9, 0, 0, 1, 1, 1, 0], "Low"),

    # Info cases — дополнительные примеры
    ([0, 1.0, 0, 0, 0, 1, 0, 0], "Info"),
    ([0, 0.8, 0, 0, 0, 1, 0, 0], "Info"),
    ([0, 1.2, 0, 0, 0, 1, 0, 0], "Info"),
    ([0, 0.5, 0, 0, 0, 1, 1, 0], "Info"),
    ([0, 1.1, 0, 0, 0, 0, 0, 0], "Info"),
    ([0, 0.9, 0, 0, 0, 1, 0, 0], "Info"),
    ([0, 0.7, 0, 0, 0, 1, 0, 0], "Info"),
    ([0, 1.3, 0, 0, 0, 1, 0, 0], "Info"),
    ([0, 0.6, 0, 0, 0, 0, 0, 0], "Info"),
    ([0, 1.0, 0, 0, 0, 1, 0, 0], "Info"),
    ([0, 0.8, 0, 0, 0, 1, 0, 0], "Info"),
    ([0, 1.1, 0, 0, 0, 0, 0, 0], "Info"),
    ([0, 0.9, 0, 0, 0, 1, 0, 0], "Info"),
    ([0, 1.0, 0, 0, 0, 1, 0, 0], "Info"),
    ([0, 0.7, 0, 0, 0, 0, 0, 0], "Info"),
]



def _extract_features(finding) -> List[float]:
    """
    Извлекает вектор признаков из объекта Finding для классификации.

    Признаки:
    0. base_severity     — базовая серьёзность из паттерна (0-4)
    1. entropy           — энтропия Шеннона найденного значения
    2. is_secret         — 1 если категория "Exposed Secret"
    3. is_code_vuln      — 1 если категория "Code Vulnerability"
    4. is_misconfig      — 1 если категория "Misconfiguration"
    5. has_line_match    — 1 всегда (совпадение в строке найдено)
    6. file_type_risk    — риск по типу файла (0-3)
    7. is_malware        — 1 если категория "Malware"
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
        1 if finding.category == "Malware" else 0,
    ]


class VulnerabilityClassifier:
    """
    RandomForest классификатор для уточнения severity уязвимостей.
    Принимает во внимание контекст (тип файла, энтропию, категорию)
    и может повышать или понижать severity относительно базового значения.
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
            "Is Code Vuln", "Is Misconfig", "Has Match", "File Risk", "Is Malware"
        ]
        importances = self.model.feature_importances_
        return dict(zip(names, [round(float(v), 4) for v in importances]))
