import streamlit as st
import pandas as pd
import json
from datetime import datetime
from collections import Counter

st.set_page_config(page_title="Git Vulnerability Scanner", page_icon="🔍", layout="centered")

SEVERITY_COLORS = {"Critical": "#e74c3c", "High": "#e67e22", "Medium": "#f1c40f", "Low": "#2ecc71", "Info": "#3498db"}
SEVERITY_EMOJI = {"Critical": "🔴", "High": "🟠", "Medium": "🟡", "Low": "🟢", "Info": "🔵"}
SEVERITY_ORDER = ["Critical", "High", "Medium", "Low", "Info"]
CATEGORY_EMOJI = {"Exposed Secret": "🔑", "Code Vulnerability": "🐛", "Misconfiguration": "⚙️", "Malware": "☠️", "Info": "ℹ️"}
CATEGORIES = ["Exposed Secret", "Code Vulnerability", "Misconfiguration", "Malware", "Info"]

@st.cache_resource
def load_classifier():
    from ml_model import VulnerabilityClassifier
    return VulnerabilityClassifier()

@st.cache_resource
def load_anomaly_detector():
    from ml_model import AnomalyDetector
    return AnomalyDetector()

with st.sidebar:
    st.markdown("### Фильтры")

    st.markdown("**Уровень угрозы**")
    show_critical = st.checkbox("🔴 Critical", value=True)
    show_high = st.checkbox("🟠 High", value=True)
    show_medium = st.checkbox("🟡 Medium", value=True)
    show_low = st.checkbox("🟢 Low", value=True)
    show_info = st.checkbox("🔵 Info", value=False)

    selected_severities = [
        sev for sev, show in zip(SEVERITY_ORDER, [show_critical, show_high, show_medium, show_low, show_info]) if show
    ]

    st.divider()
    st.markdown("**Тип угрозы**")
    selected_categories = st.multiselect("Категории", CATEGORIES, default=CATEGORIES)

    st.divider()
    st.markdown("### Датасеты")
    st.markdown(
        "**Секреты и уязвимости:**\n"
        "- [nicholasjackson/workshop-kubernetes-secrets](https://github.com/nicholasjackson/workshop-kubernetes-secrets)\n"
        "- [we45/Vulnerable-Flask-App](https://github.com/we45/Vulnerable-Flask-App)\n"
        "- [digininja/DVWA](https://github.com/digininja/DVWA)\n"
        "- [WebGoat/WebGoat](https://github.com/WebGoat/WebGoat)\n"
        "- [Yelp/detect-secrets](https://github.com/Yelp/detect-secrets)\n\n"
        "**Malware / Backdoors:**\n"
        "- [tennc/webshell](https://github.com/tennc/webshell)\n"
        "- [pentestmonkey/php-reverse-shell](https://github.com/pentestmonkey/php-reverse-shell)\n"
        "- [swisskyrepo/PayloadsAllTheThings](https://github.com/swisskyrepo/PayloadsAllTheThings)"
    )

st.title("🔍 Git Vulnerability Scanner")
st.caption("Поиск утечек секретов и уязвимостей. ML-модель: RandomForest (scikit-learn).")
st.divider()

repo_url = st.text_input("URL репозитория", placeholder="https://github.com/username/repository")

st.markdown("Примеры уязвимых репозиториев:")
c1, c2, c3 = st.columns(3)
c1.code("https://github.com/nicholasjackson/workshop-kubernetes-secrets", language=None)
c2.code("https://github.com/we45/Vulnerable-Flask-App", language=None)
c3.code("https://github.com/digininja/DVWA", language=None)

st.markdown("Примеры репозиториев с malware-паттернами:")
m1, m2, m3 = st.columns(3)
m1.code("https://github.com/tennc/webshell", language=None)
m2.code("https://github.com/pentestmonkey/php-reverse-shell", language=None)
m3.code("https://github.com/swisskyrepo/PayloadsAllTheThings", language=None)

scan_btn = st.button("Сканировать", type="primary", use_container_width=True)

if scan_btn and repo_url:
    from scanner import GitVulnScanner
    st.divider()
    progress_bar = st.progress(0)
    status_text = st.empty()

    def on_progress(msg: str, pct: float):
        progress_bar.progress(min(int(pct), 100))
        status_text.text(msg)

    scanner = GitVulnScanner(progress_callback=on_progress)
    classifier = load_classifier()

    with st.spinner("Клонирую и анализирую репозиторий…"):
        scan_result = scanner.scan_repo(repo_url)

    status_text.empty()
    progress_bar.progress(100)

    if scan_result.error:
        st.error(f"Ошибка: {scan_result.error}")
        st.stop()

    if scan_result.findings:
        ml_labels = classifier.classify_batch(scan_result.findings)
        for finding, ml_label in zip(scan_result.findings, ml_labels):
            finding.severity = ml_label
            finding.severity_score = {"Critical": 4, "High": 3, "Medium": 2, "Low": 1, "Info": 0}.get(ml_label, 0)

        anomaly_detector = load_anomaly_detector()
        anomaly_flags = anomaly_detector.flag_batch(scan_result.findings)
        for finding, is_anomaly in zip(scan_result.findings, anomaly_flags):
            finding.is_anomaly = is_anomaly

    st.session_state["scan_result"] = scan_result
    st.session_state["classifier"] = classifier
elif scan_btn and not repo_url:
    st.warning("Введите URL репозитория.")

if "scan_result" in st.session_state:
    result = st.session_state["scan_result"]
    classifier = st.session_state.get("classifier")

    findings = [
        f for f in result.findings
        if f.severity in selected_severities and f.category in selected_categories
    ]
    severity_counts = Counter(f.severity for f in result.findings)
    total_findings = len(result.findings)

    st.divider()
    st.subheader("Результаты")

    mc1, mc2, mc3, mc4, mc5 = st.columns(5)
    mc1.metric("Файлов", result.files_scanned)
    mc2.metric("Всего", total_findings)
    mc3.metric("🔴 Critical", severity_counts.get("Critical", 0))
    mc4.metric("🟠 High", severity_counts.get("High", 0))
    mc5.metric("⏱ сек", result.scan_time_sec)

    if severity_counts.get("Critical", 0) > 0:
        st.error("Уровень риска: КРИТИЧЕСКИЙ")
    elif severity_counts.get("High", 0) > 0:
        st.warning("Уровень риска: ВЫСОКИЙ")
    elif severity_counts.get("Medium", 0) > 0:
        st.warning("Уровень риска: СРЕДНИЙ")
    elif total_findings > 0:
        st.info("Уровень риска: НИЗКИЙ")
    else:
        st.success("Уязвимостей не найдено")

    st.divider()

    if not findings:
        st.info("Нет результатов с выбранными фильтрами.")
    else:
        st.subheader(f"Уязвимости ({len(findings)})")
        for sev in SEVERITY_ORDER:
            sev_findings = [f for f in findings if f.severity == sev]
            if not sev_findings:
                continue
            emoji = SEVERITY_EMOJI[sev]
            with st.expander(f"{emoji} {sev} — {len(sev_findings)} шт.", expanded=(sev in ["Critical", "High"])):
                for f in sev_findings:
                    cat_icon = CATEGORY_EMOJI.get(f.category, "")
                    anomaly_badge = " ⚠️ `аномалия`" if getattr(f, "is_anomaly", False) else ""
                    st.markdown(f"**{f.name}** {cat_icon}{anomaly_badge}  \n`{f.file_path}` · строка {f.line_number}")
                    st.code(f.line_content, language="text")
                    st.markdown(f"_{f.description}_")
                    st.markdown(f"**Как исправить:** {f.fix}")
                    st.markdown("---")

    if findings:
        st.divider()
        st.subheader("Таблица")
        table_data = pd.DataFrame([{
            "Severity": f.severity, "Тип": f.name, "Файл": f.file_path,
            "Строка": f.line_number, "Категория": f.category,
            "Аномалия": "⚠️" if getattr(f, "is_anomaly", False) else "",
        } for f in findings])
        st.dataframe(table_data, use_container_width=True, hide_index=True)

        st.divider()
        e1, e2 = st.columns(2)
        with e1:
            report = {
                "repo_url": result.repo_url, "scanned_at": datetime.now().isoformat(),
                "files_scanned": result.files_scanned, "ml_model": "RandomForestClassifier (scikit-learn)",
                "severity_breakdown": dict(severity_counts),
                "findings": [{"name": f.name, "severity": f.severity, "file": f.file_path, "line": f.line_number, "fix": f.fix} for f in result.findings],
            }
            st.download_button("Скачать JSON", data=json.dumps(report, ensure_ascii=False, indent=2), file_name=f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json", mime="application/json", use_container_width=True)
        with e2:
            st.download_button("Скачать CSV", data=table_data.to_csv(index=False).encode("utf-8"), file_name=f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv", mime="text/csv", use_container_width=True)