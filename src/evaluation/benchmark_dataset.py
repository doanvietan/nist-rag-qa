"""Bộ benchmark đánh giá 48 truy vấn NIST (EN-Exact, EN-Semantic, VI-CrossLingual, VI-Conceptual)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List

from src.config import EVAL_DIR
from src.ingestion.chunker import Chunk


# Each query defines grounded, retriever-agnostic relevance criteria verified against the 5 NIST PDFs:
# - target_docs: list of eligible doc_ids
# - grade2_all: list of regex patterns (ALL must match for Grade 2 - Highly Relevant)
# - grade1_any: list of regex patterns (ANY matches in target_docs for Grade 1 - Partially Relevant)
# - expected_answer_points: concise reference facts for RAG answer evaluation
BENCHMARK_QUERIES: List[dict] = [
    # ===================== 1. EN-EXACT (12 queries) =====================
    {
        "qid": "Q01",
        "category": "en_exact",
        "language": "en",
        "query": "What are the six Functions of the NIST CSF 2.0 Core (Govern, Identify, Protect, Detect, Respond, Recover)?",
        "target_docs": ["NIST_CSF_2.0"],
        "grade2_all": [r"\bgovern\b", r"\bidentify\b", r"\bprotect\b", r"\bdetect\b", r"\brespond\b", r"\brecover\b"],
        "grade1_any": [r"six functions", r"csf core", r"govern \(gv\)"],
        "reference_answer": "NIST CSF 2.0 Core organizes cybersecurity outcomes into six Functions: Govern (GV), Identify (ID), Protect (PR), Detect (DE), Respond (RS), and Recover (RC).",
    },
    {
        "qid": "Q02",
        "category": "en_exact",
        "language": "en",
        "query": "What is the purpose of the Govern (GV) Function and Organizational Context (GV.OC) in NIST CSF 2.0?",
        "target_docs": ["NIST_CSF_2.0"],
        "grade2_all": [r"gv\.oc|organizational context", r"\bgovern\b"],
        "grade1_any": [r"govern \(gv\)", r"gv\.rm", r"gv\.rr"],
        "reference_answer": "Govern (GV) establishes, communicates, and monitors organizational cybersecurity risk management strategy, expectations, and policy; GV.OC covers understanding the mission, stakeholder expectations, and legal/regulatory context.",
    },
    {
        "qid": "Q03",
        "category": "en_exact",
        "language": "en",
        "query": "What are NIST CSF 2.0 Implementation Tiers (Tier 1 Partial to Tier 4 Adaptive)?",
        "target_docs": ["NIST_CSF_2.0"],
        "grade2_all": [r"tier\s*1|partial", r"adaptive|tier\s*4", r"tier"],
        "grade1_any": [r"csf tiers", r"implementation tier", r"risk informed", r"repeatable"],
        "reference_answer": "CSF Tiers characterize rigor of cybersecurity risk governance and management from Tier 1 (Partial), Tier 2 (Risk Informed), Tier 3 (Repeatable), to Tier 4 (Adaptive).",
    },
    {
        "qid": "Q04",
        "category": "en_exact",
        "language": "en",
        "query": "What is the difference between a Current Profile and a Target Profile in NIST CSF 2.0?",
        "target_docs": ["NIST_CSF_2.0"],
        "grade2_all": [r"current profile", r"target profile"],
        "grade1_any": [r"csf profile", r"community profile", r"organizational profile"],
        "reference_answer": "A Current Profile specifies the Core outcomes an organization is currently achieving, while a Target Profile specifies the desired outcomes selected to meet cybersecurity risk management goals.",
    },
    {
        "qid": "Q05",
        "category": "en_exact",
        "language": "en",
        "query": "What are the roles of Policy Engine (PE), Policy Administrator (PA), and Policy Enforcement Point (PEP) in NIST SP 800-207?",
        "target_docs": ["NIST_SP_800_207"],
        "grade2_all": [r"policy engine", r"policy administrator", r"policy enforcement point"],
        "grade1_any": [r"policy decision point", r"\bpep\b", r"\bpe\b.*\bpa\b"],
        "reference_answer": "In ZTA, PE makes the ultimate decision to grant/deny access using trust algorithms, PA establishes or shuts down the communication path, and PEP enables, monitors, and terminates connections between subjects and enterprise resources.",
    },
    {
        "qid": "Q06",
        "category": "en_exact",
        "language": "en",
        "query": "What are the seven tenets of Zero Trust Architecture defined in NIST SP 800-207?",
        "target_docs": ["NIST_SP_800_207"],
        "grade2_all": [r"tenet", r"all data sources|all communication|per-session"],
        "grade1_any": [r"tenets of zero trust", r"implicit trust", r"dynamic policy"],
        "reference_answer": "The seven tenets state that all data sources and computing services are resources, all communication is secured regardless of network location, access is granted per-session via dynamic policy, assets are monitored, authentication is dynamic and strictly enforced, and telemetry improves security posture.",
    },
    {
        "qid": "Q07",
        "category": "en_exact",
        "language": "en",
        "query": "What are the three Zero Trust Architecture deployment approaches in NIST SP 800-207 (Enhanced Identity Governance, Micro-Segmentation, Software Defined Perimeter)?",
        "target_docs": ["NIST_SP_800_207"],
        "grade2_all": [r"enhanced identity governance|micro-?segmentation|software[- ]defined perimeter", r"approach|zta|zero trust|policy"],
        "grade1_any": [r"enhanced identity governance", r"micro-?segmentation", r"software[- ]defined perimeter"],
        "reference_answer": "NIST SP 800-207 describes three main approaches: Enhanced Identity Governance, Micro-Segmentation, and Network Infrastructure / Software Defined Perimeter (SDP).",
    },
    {
        "qid": "Q08",
        "category": "en_exact",
        "language": "en",
        "query": "What are the authentication requirements for Authenticator Assurance Level 3 (AAL3) in NIST SP 800-63B?",
        "target_docs": ["NIST_SP_800_63B"],
        "grade2_all": [r"\baal3\b", r"hardware|cryptographic|verifier impersonation"],
        "grade1_any": [r"authenticator assurance level 3", r"\baal3\b"],
        "reference_answer": "AAL3 provides very high confidence using hardware-based cryptographic multi-factor authentication with verifier impersonation resistance.",
    },
    {
        "qid": "Q09",
        "category": "en_exact",
        "language": "en",
        "query": "What are the NIST SP 800-63B rules for memorized secrets (passwords), minimum length, and composition rules?",
        "target_docs": ["NIST_SP_800_63B"],
        "grade2_all": [r"memorized secret", r"8 characters|length|composition|breach"],
        "grade1_any": [r"memorized secret", r"composition rules", r"64 characters"],
        "reference_answer": "SP 800-63B requires user-chosen memorized secrets to be at least 8 characters long, allow at least 64 characters, prohibit arbitrary composition rules and periodic forced changes without breach evidence, and screen against breached/common password lists.",
    },
    {
        "qid": "Q10",
        "category": "en_exact",
        "language": "en",
        "query": "What are the four functions of the NIST AI Risk Management Framework (AI RMF 1.0) Core: Govern, Map, Measure, Manage?",
        "target_docs": ["NIST_AI_100_1"],
        "grade2_all": [r"\bgovern\b", r"\bmap\b", r"\bmeasure\b", r"\bmanage\b"],
        "grade1_any": [r"ai rmf core", r"four functions", r"map.*measure.*manage"],
        "reference_answer": "The AI RMF 1.0 Core comprises four functions: Govern (cross-cutting culture and accountability), Map (establishing context and framing risks), Measure (analyzing and assessing AI risks), and Manage (prioritizing and acting on risks).",
    },
    {
        "qid": "Q11",
        "category": "en_exact",
        "language": "en",
        "query": "What are the seven characteristics of trustworthy AI systems in NIST AI 100-1?",
        "target_docs": ["NIST_AI_100_1"],
        "grade2_all": [r"valid and reliable|safe", r"accountable and transparent|explainable|privacy-enhanced|fair"],
        "grade1_any": [r"trustworthy ai", r"characteristics of trustworthy", r"harmful bias"],
        "reference_answer": "Trustworthy AI characteristics are: valid and reliable, safe, secure and resilient, accountable and transparent, explainable and interpretable, privacy-enhanced, and fair with harmful bias managed.",
    },
    {
        "qid": "Q12",
        "category": "en_exact",
        "language": "en",
        "query": "How does NIST SP 800-61r3 map incident response activities such as Incident Management (RS.MA), Analysis (RS.AN), and Mitigation (RS.MI) to CSF 2.0?",
        "target_docs": ["NIST_SP_800_61r3"],
        "grade2_all": [r"rs\.ma|rs\.an|rs\.mi", r"incident"],
        "grade1_any": [r"rs\.ma", r"rs\.an", r"rs\.mi", r"rs\.co", r"de\.ae"],
        "reference_answer": "NIST SP 800-61r3 serves as a CSF 2.0 Community Profile organizing incident response under Govern, Identify, Protect, Detect (DE.CM, DE.AE), Respond (RS.MA, RS.AN, RS.CO, RS.MI), and Recover (RC.RP, RC.CO).",
    },

    # ===================== 2. EN-SEMANTIC (12 queries) =====================
    {
        "qid": "Q13",
        "category": "en_semantic",
        "language": "en",
        "query": "Why should organizations stop forcing users to change passwords every 90 days and avoid complex character composition rules?",
        "target_docs": ["NIST_SP_800_63B"],
        "grade2_all": [r"composition|change|arbitrary|periodically", r"secret|password|verifier"],
        "grade1_any": [r"composition rules", r"compromise", r"breach", r"memorized secret"],
        "reference_answer": "SP 800-63B advises verifiers not to impose arbitrary composition rules or require periodic password changes unless there is evidence of compromise, because such rules lead to weaker predictable user choices.",
    },
    {
        "qid": "Q14",
        "category": "en_semantic",
        "language": "en",
        "query": "How should an authentication system protect against attackers guessing passwords through automated online login attempts?",
        "target_docs": ["NIST_SP_800_63B"],
        "grade2_all": [r"rate limit|throttl|consecutive failed", r"authentication|attempts|secret"],
        "grade1_any": [r"rate limiting", r"100 consecutive", r"online guessing", r"throttling"],
        "reference_answer": "Verifiers must implement rate limiting (throttling) that effectively limits consecutive failed authentication attempts (e.g., no more than 100 consecutive failed attempts for memorized secrets).",
    },
    {
        "qid": "Q15",
        "category": "en_semantic",
        "language": "en",
        "query": "How does a Zero Trust system evaluate whether to allow a request dynamically rather than trusting the corporate office network?",
        "target_docs": ["NIST_SP_800_207"],
        "grade2_all": [r"trust algorithm|dynamic|implicit trust", r"access|policy|session"],
        "grade1_any": [r"trust algorithm", r"implicit trust zone", r"network location"],
        "reference_answer": "Zero Trust removes implicit trust based on network location and uses a Policy Engine running a Trust Algorithm that evaluates identity, device posture, behavioral telemetry, and threat intelligence per request.",
    },
    {
        "qid": "Q16",
        "category": "en_semantic",
        "language": "en",
        "query": "What security threats specifically target the decision-making components or stolen credentials inside a Zero Trust deployment?",
        "target_docs": ["NIST_SP_800_207"],
        "grade2_all": [r"threat|subversion|denial of service|stolen credentials", r"zero trust|policy|zta"],
        "grade1_any": [r"threats associated with", r"subversion of zta", r"denial-of-service", r"credential"],
        "reference_answer": "SP 800-207 analyzes threats to ZTA including subversion of the ZTA decision process (PE/PA compromise), denial-of-service/network disruption, stolen credentials/insider threats, visibility on encrypted traffic, and non-person entity abuse.",
    },
    {
        "qid": "Q17",
        "category": "en_semantic",
        "language": "en",
        "query": "How can organizations manage cybersecurity risks coming from third-party vendors, suppliers, and software dependencies?",
        "target_docs": ["NIST_CSF_2.0"],
        "grade2_all": [r"supply chain|supplier|third[- ]party", r"risk|cybersecurity|gv\.sc"],
        "grade1_any": [r"supply chain", r"gv\.sc", r"suppliers"],
        "reference_answer": "CSF 2.0 addresses third-party risks through Cybersecurity Supply Chain Risk Management (GV.SC), integrating supplier assessment, contract requirements, lifecycle oversight, and incident coordination.",
    },
    {
        "qid": "Q18",
        "category": "en_semantic",
        "language": "en",
        "query": "How should an organization verify that backup systems and recovery plans actually restore operations after a major cyberattack?",
        "target_docs": ["NIST_CSF_2.0", "NIST_SP_800_61r3"],
        "grade2_all": [r"recover|restor|backup", r"integrity|plan|test|rc\.rp"],
        "grade1_any": [r"recovery plan", r"rc\.rp", r"restoration", r"backups"],
        "reference_answer": "Under Recover (RC.RP), organizations execute recovery plans, verify the integrity of backups and restored assets before returning to normal operations, and communicate recovery progress (RC.CO).",
    },
    {
        "qid": "Q19",
        "category": "en_semantic",
        "language": "en",
        "query": "What steps should security teams take to contain, eradicate, and prevent further damage during an active cyber incident?",
        "target_docs": ["NIST_SP_800_61r3"],
        "grade2_all": [r"contain|eradicat|mitigat", r"incident"],
        "grade1_any": [r"containment", r"eradication", r"rs\.mi", r"mitigation"],
        "reference_answer": "Incident mitigation (RS.MI) involves containing the incident to prevent expansion, eradicating malicious artifacts and root causes, and documenting actions while preserving evidence.",
    },
    {
        "qid": "Q20",
        "category": "en_semantic",
        "language": "en",
        "query": "Why are lessons learned and post-incident reviews essential after resolving a security breach?",
        "target_docs": ["NIST_SP_800_61r3"],
        "grade2_all": [r"lessons learned|post-incident|improvement", r"incident|future|update"],
        "grade1_any": [r"lessons learned", r"post-incident", r"after-action", r"continuous improvement"],
        "reference_answer": "Post-incident activities capture lessons learned to improve detection, controls, response playbooks, and overall cybersecurity risk management.",
    },
    {
        "qid": "Q21",
        "category": "en_semantic",
        "language": "en",
        "query": "What distinguishes explainability from interpretability when evaluating automated machine learning decisions?",
        "target_docs": ["NIST_AI_100_1"],
        "grade2_all": [r"explainab", r"interpretab"],
        "grade1_any": [r"explainable and interpretable", r"interpretability", r"explainability"],
        "reference_answer": "In AI RMF 1.0, explainability refers to a representation of the mechanisms underlying an AI system's operation, whereas interpretability refers to the meaning of AI system output in the context of its designed functional purposes.",
    },
    {
        "qid": "Q22",
        "category": "en_semantic",
        "language": "en",
        "query": "How does NIST classify different types of bias (systemic, computational/statistical, and human-cognitive) in AI systems?",
        "target_docs": ["NIST_AI_100_1"],
        "grade2_all": [r"systemic", r"computational|statistical", r"human|cognitive"],
        "grade1_any": [r"harmful bias", r"categories of ai bias", r"fairness"],
        "reference_answer": "NIST AI RMF identifies three major categories of AI bias: systemic bias, computational and statistical bias, and human-cognitive bias.",
    },
    {
        "qid": "Q23",
        "category": "en_semantic",
        "language": "en",
        "query": "What security risks arise when using SMS text messages or voice calls as out-of-band authentication factors?",
        "target_docs": ["NIST_SP_800_63B"],
        "grade2_all": [r"sms|pstn|out-of-band", r"restricted|intercept|swap|redirect|risk"],
        "grade1_any": [r"out-of-band", r"pstn", r"\bsms\b", r"restricted authenticator"],
        "reference_answer": "SP 800-63B classifies PSTN (SMS and voice) out-of-band authenticators as restricted due to risks like SIM swapping, SS7 interception, call forwarding, and VoIP redirection.",
    },
    {
        "qid": "Q24",
        "category": "en_semantic",
        "language": "en",
        "query": "How should an organization continuously monitor networks and analyze adverse events to detect anomalies early?",
        "target_docs": ["NIST_CSF_2.0", "NIST_SP_800_61r3"],
        "grade2_all": [r"continuous monitoring|de\.cm", r"adverse event|de\.ae|anomal"],
        "grade1_any": [r"de\.cm", r"de\.ae", r"continuous monitoring", r"adverse event"],
        "reference_answer": "The Detect function combines Continuous Monitoring (DE.CM) of networks, assets, and users with Adverse Event Analysis (DE.AE) to correlate alerts, assess impact, and declare incidents.",
    },

    # ===================== 3. VI-CROSSLINGUAL (12 queries) =====================
    {
        "qid": "Q25",
        "category": "vi_crosslingual",
        "language": "vi",
        "query": "Sáu chức năng cốt lõi của khung an ninh mạng NIST CSF 2.0 gồm những gì?",
        "target_docs": ["NIST_CSF_2.0"],
        "grade2_all": [r"\bgovern\b", r"\bidentify\b", r"\bprotect\b", r"\bdetect\b", r"\brespond\b", r"\brecover\b"],
        "grade1_any": [r"six functions", r"csf core", r"govern \(gv\)"],
        "reference_answer": "NIST CSF 2.0 gồm 6 chức năng: Govern (Quản trị), Identify (Nhận diện), Protect (Bảo vệ), Detect (Phát hiện), Respond (Ứng phó) và Recover (Khôi phục).",
    },
    {
        "qid": "Q26",
        "category": "vi_crosslingual",
        "language": "vi",
        "query": "Vai trò của chức năng mới Govern (GV) trong NIST CSF 2.0 là gì?",
        "target_docs": ["NIST_CSF_2.0"],
        "grade2_all": [r"\bgovern\b", r"risk management strategy|expectations|policy"],
        "grade1_any": [r"govern \(gv\)", r"gv\.oc", r"gv\.rm", r"gv\.rr"],
        "reference_answer": "Chức năng Govern (GV) thiết lập, truyền đạt và giám sát chiến lược, kỳ vọng và chính sách quản trị rủi ro an ninh mạng của tổ chức, xuyên suốt và định hướng 5 chức năng còn lại.",
    },
    {
        "qid": "Q27",
        "category": "vi_crosslingual",
        "language": "vi",
        "query": "Các thành phần logic cốt lõi (PE, PA, PEP) trong kiến trúc Zero Trust NIST SP 800-207 hoạt động như thế nào?",
        "target_docs": ["NIST_SP_800_207"],
        "grade2_all": [r"policy engine", r"policy administrator", r"policy enforcement point"],
        "grade1_any": [r"policy decision point", r"logical components", r"\bpep\b"],
        "reference_answer": "PE (Policy Engine) quyết định cấp/từ chối truy cập, PA (Policy Administrator) thiết lập hoặc ngắt kết nối, còn PEP (Policy Enforcement Point) thực thi, giám sát và chấm dứt kết nối giữa chủ thể và tài nguyên.",
    },
    {
        "qid": "Q28",
        "category": "vi_crosslingual",
        "language": "vi",
        "query": "Bảy nguyên tắc cơ bản (tenets) của kiến trúc Zero Trust theo NIST SP 800-207 là gì?",
        "target_docs": ["NIST_SP_800_207"],
        "grade2_all": [r"tenet", r"all data sources|all communication|per-session"],
        "grade1_any": [r"tenets of zero trust", r"implicit trust", r"dynamic policy"],
        "reference_answer": "7 nguyên tắc Zero Trust nhấn mạnh mọi nguồn dữ liệu/dịch vụ là tài nguyên, mọi truyền thông đều được bảo mật không phụ thuộc vị trí mạng, cấp quyền theo từng phiên dựa trên chính sách động, giám sát liên tục tài sản và xác thực động chặt chẽ.",
    },
    {
        "qid": "Q29",
        "category": "vi_crosslingual",
        "language": "vi",
        "query": "Ba mức độ đảm bảo xác thực AAL1, AAL2 và AAL3 trong NIST SP 800-63B khác nhau như thế nào?",
        "target_docs": ["NIST_SP_800_63B"],
        "grade2_all": [r"\baal1\b", r"\baal2\b", r"\baal3\b"],
        "grade1_any": [r"authenticator assurance level", r"\baal2\b", r"\baal3\b"],
        "reference_answer": "AAL1 cho phép xác thực đơn yếu tố hoặc đa yếu tố mức cơ bản; AAL2 yêu cầu xác thực đa yếu tố (MFA) bảo vệ chống tấn công mạnh hơn; AAL3 yêu cầu MFA mật mã dựa trên phần cứng và chống giả mạo bên xác minh (verifier impersonation resistance).",
    },
    {
        "qid": "Q30",
        "category": "vi_crosslingual",
        "language": "vi",
        "query": "Quy định của NIST SP 800-63B về quản lý phiên đăng nhập (session management) và thời gian hết hạn xác thực lại (reauthentication) là gì?",
        "target_docs": ["NIST_SP_800_63B"],
        "grade2_all": [r"session", r"reauthenticat|timeout|inactiv"],
        "grade1_any": [r"session management", r"reauthentication", r"12 hours", r"30 minutes"],
        "reference_answer": "SP 800-63B quy định thời gian tối đa của phiên và yêu cầu xác thực lại theo mức AAL (ví dụ AAL2: 12 giờ tối đa hoặc 30–60 phút không hoạt động; AAL3: 12 giờ tối đa hoặc 15 phút không hoạt động) và dùng session secret đủ entropy.",
    },
    {
        "qid": "Q31",
        "category": "vi_crosslingual",
        "language": "vi",
        "query": "Khung quản trị rủi ro AI NIST AI RMF 1.0 gồm bốn chức năng nào?",
        "target_docs": ["NIST_AI_100_1"],
        "grade2_all": [r"\bgovern\b", r"\bmap\b", r"\bmeasure\b", r"\bmanage\b"],
        "grade1_any": [r"ai rmf core", r"four functions", r"govern.*map"],
        "reference_answer": "NIST AI RMF 1.0 gồm 4 chức năng: Govern (Quản trị), Map (Lập bản đồ bối cảnh rủi ro), Measure (Đo lường/đánh giá rủi ro), và Manage (Quản lý/ứng phó rủi ro).",
    },
    {
        "qid": "Q32",
        "category": "vi_crosslingual",
        "language": "vi",
        "query": "Các đặc tính của một hệ thống AI đáng tin cậy (trustworthy AI) theo NIST AI 100-1 gồm những gì?",
        "target_docs": ["NIST_AI_100_1"],
        "grade2_all": [r"valid and reliable|safe", r"accountable and transparent|explainable|privacy-enhanced|fair"],
        "grade1_any": [r"trustworthy ai", r"characteristics of trustworthy", r"harmful bias"],
        "reference_answer": "Hệ thống AI đáng tin cậy cần hợp lệ và tin cậy, an toàn, bảo mật và kiên cường, có trách nhiệm giải trình và minh bạch, có thể giải thích và diễn giải, tăng cường quyền riêng tư, và công bằng (kiểm soát thiên lệch có hại).",
    },
    {
        "qid": "Q33",
        "category": "vi_crosslingual",
        "language": "vi",
        "query": "NIST SP 800-61r3 định nghĩa mối liên hệ giữa ứng phó sự cố (Incident Response) và NIST CSF 2.0 như thế nào?",
        "target_docs": ["NIST_SP_800_61r3"],
        "grade2_all": [r"csf 2\.0|cybersecurity framework", r"incident response|community profile"],
        "grade1_any": [r"community profile", r"csf 2\.0", r"incident response"],
        "reference_answer": "SP 800-61r3 đóng vai trò là Community Profile của CSF 2.0, tích hợp ứng phó sự cố vào quản trị rủi ro an ninh mạng xuyên suốt cả 6 chức năng của CSF 2.0.",
    },
    {
        "qid": "Q34",
        "category": "vi_crosslingual",
        "language": "vi",
        "query": "Cách phân loại mức độ ưu tiên và điều tra phân tích sự cố (RS.AN) trong NIST SP 800-61r3 là gì?",
        "target_docs": ["NIST_SP_800_61r3"],
        "grade2_all": [r"rs\.an|analysis|triage|prioritiz", r"incident"],
        "grade1_any": [r"rs\.an", r"rs\.ma", r"triage", r"forensic"],
        "reference_answer": "Phân tích sự cố (RS.AN) giúp xác định phạm vi, tác động, nguyên nhân gốc rễ, thu thập và bảo toàn bằng chứng, đồng thời hỗ trợ phân loại ưu tiên xử lý sự cố (RS.MA).",
    },
    {
        "qid": "Q35",
        "category": "vi_crosslingual",
        "language": "vi",
        "query": "Các cấp độ triển khai CSF Tiers (từ Partial đến Adaptive) trong NIST CSF 2.0 có ý nghĩa gì?",
        "target_docs": ["NIST_CSF_2.0"],
        "grade2_all": [r"tier", r"partial|risk informed|repeatable|adaptive"],
        "grade1_any": [r"csf tiers", r"adaptive", r"repeatable"],
        "reference_answer": "4 cấp độ CSF Tiers (Partial, Risk Informed, Repeatable, Adaptive) mô tả mức độ trưởng thành và chặt chẽ trong quản trị rủi ro an ninh mạng của tổ chức.",
    },
    {
        "qid": "Q36",
        "category": "vi_crosslingual",
        "language": "vi",
        "query": "Quản trị rủi ro chuỗi cung ứng an ninh mạng (GV.SC) trong NIST CSF 2.0 bao gồm những yêu cầu nào?",
        "target_docs": ["NIST_CSF_2.0"],
        "grade2_all": [r"supply chain|gv\.sc", r"supplier|risk|third[- ]party"],
        "grade1_any": [r"gv\.sc", r"supply chain", r"suppliers"],
        "reference_answer": "GV.SC yêu cầu thiết lập chương trình quản trị rủi ro chuỗi cung ứng, xác định vai trò trách nhiệm với nhà cung cấp, đánh giá nhà cung cấp định kỳ và đưa điều khoản an ninh mạng vào hợp đồng.",
    },

    # ===================== 4. VI-CONCEPTUAL (12 queries, ZERO English acronyms) =====================
    {
        "qid": "Q37",
        "category": "vi_conceptual",
        "language": "vi",
        "query": "Làm thế nào để ngăn chặn người dùng đặt mật khẩu yếu hoặc mật khẩu từng bị lộ trong các vụ rò rỉ dữ liệu?",
        "target_docs": ["NIST_SP_800_63B"],
        "grade2_all": [r"breach|dictionary|compromised|commonly-used", r"secret|password"],
        "grade1_any": [r"memorized secret", r"breach", r"dictionary words", r"blocklist|list"],
        "reference_answer": "Hệ thống xác minh cần đối chiếu mật khẩu người dùng chọn với danh sách mật khẩu bị lộ từ các vụ rò rỉ dữ liệu trước đây, từ điển phổ biến và chuỗi lặp/liên tiếp, đồng thời bỏ yêu cầu ép ký tự phức tạp tùy tiện.",
    },
    {
        "qid": "Q38",
        "category": "vi_conceptual",
        "language": "vi",
        "query": "Tại sao không nên gửi mã xác thực một lần qua tin nhắn điện thoại khi cần mức bảo mật cao?",
        "target_docs": ["NIST_SP_800_63B"],
        "grade2_all": [r"sms|pstn|out-of-band", r"restricted|intercept|swap|redirect|risk"],
        "grade1_any": [r"out-of-band", r"pstn", r"\bsms\b", r"restricted"],
        "reference_answer": "Tin nhắn điện thoại (SMS/PSTN) bị xếp loại là phương thức xác thực hạn chế (restricted) do nguy cơ chiếm đoạt SIM, chuyển hướng cuộc gọi/tin nhắn và nghe lén mạng viễn thông.",
    },
    {
        "qid": "Q39",
        "category": "vi_conceptual",
        "language": "vi",
        "query": "Vì sao mô hình bảo mật chu vi mạng truyền thống không còn đủ an toàn khi nhân viên làm việc từ xa và sử dụng đám mây?",
        "target_docs": ["NIST_SP_800_207"],
        "grade2_all": [r"perimeter", r"remote|cloud|implicit trust|lateral"],
        "grade1_any": [r"perimeter", r"remote", r"cloud", r"implicit trust"],
        "reference_answer": "Khi người dùng làm việc từ xa và tài nguyên nằm trên đám mây, ranh giới mạng nội bộ bị xóa nhòa; nếu kẻ tấn công vượt qua chu vi, chúng có thể di chuyển ngang tự do nhờ sự tin cậy mặc định theo vị trí mạng.",
    },
    {
        "qid": "Q40",
        "category": "vi_conceptual",
        "language": "vi",
        "query": "Hệ thống kiểm soát truy cập không tin cậy mặc định đánh giá độ tin cậy của mỗi yêu cầu dựa trên những tín hiệu đầu vào nào?",
        "target_docs": ["NIST_SP_800_207"],
        "grade2_all": [r"trust algorithm", r"asset|threat|subject|policy|access request"],
        "grade1_any": [r"trust algorithm", r"continuous diagnostics", r"threat intelligence", r"siem"],
        "reference_answer": "Thuật toán đánh giá tin cậy (Trust Algorithm) tổng hợp yêu cầu truy cập, danh tính chủ thể, cơ sở dữ liệu trạng thái tài sản (CDM), tình báo mối đe dọa, nhật ký SIEM và chính sách truy cập.",
    },
    {
        "qid": "Q41",
        "category": "vi_conceptual",
        "language": "vi",
        "query": "Làm thế nào để một doanh nghiệp chuyển đổi từng bước từ kiến trúc mạng cũ sang mô hình không tin cậy mặc định?",
        "target_docs": ["NIST_SP_800_207"],
        "grade2_all": [r"migrat", r"actor|asset|business process|candidate|hybrid"],
        "grade1_any": [r"migrating to a zero trust", r"migration", r"hybrid zta"],
        "reference_answer": "Quá trình chuyển đổi thực hiện theo từng bước: xác định chủ thể, nhận diện tài sản và quy trình nghiệp vụ, xây dựng chính sách cho quy trình thử nghiệm, triển khai giám sát rồi mở rộng dần.",
    },
    {
        "qid": "Q42",
        "category": "vi_conceptual",
        "language": "vi",
        "query": "Khi phát hiện hệ thống bị tấn công mạng, đội ứng phó cần làm gì để cô lập thiệt hại và loại bỏ mã độc?",
        "target_docs": ["NIST_SP_800_61r3"],
        "grade2_all": [r"contain|eradicat|mitigat", r"incident"],
        "grade1_any": [r"containment", r"eradication", r"mitigation", r"rs\.mi"],
        "reference_answer": "Đội ứng phó cần thực hiện cô lập (containment) để ngăn sự cố lan rộng, sau đó loại bỏ triệt để thành phần độc hại và lỗ hổng gốc rễ (eradication), đồng thời lưu giữ chứng cứ phục vụ điều tra.",
    },
    {
        "qid": "Q43",
        "category": "vi_conceptual",
        "language": "vi",
        "query": "Sau khi khắc phục xong sự cố bảo mật, tổ chức cần trao đổi thông tin và phối hợp với các bên liên quan như thế nào?",
        "target_docs": ["NIST_SP_800_61r3", "NIST_CSF_2.0"],
        "grade2_all": [r"communicat|notif|stakeholder", r"incident|recover|rs\.co|rc\.co"],
        "grade1_any": [r"rs\.co", r"rc\.co", r"information sharing", r"stakeholders"],
        "reference_answer": "Tổ chức cần thông báo kịp thời cho các bên liên quan nội bộ và bên ngoài theo quy định pháp lý/hợp đồng (RS.CO), chia sẻ thông tin sự cố và cập nhật tiến độ khôi phục (RC.CO).",
    },
    {
        "qid": "Q44",
        "category": "vi_conceptual",
        "language": "vi",
        "query": "Làm thế nào để đo lường và kiểm chứng rằng bản sao lưu an toàn trước khi khôi phục hệ thống sau sự cố?",
        "target_docs": ["NIST_CSF_2.0", "NIST_SP_800_61r3"],
        "grade2_all": [r"backup|restor|recover", r"integrity|verif|clean"],
        "grade1_any": [r"integrity of backups", r"rc\.rp", r"recovery plan", r"restoration"],
        "reference_answer": "Cần kiểm tra tính toàn vẹn của bản sao lưu và tài sản được khôi phục để đảm bảo không còn mã độc hoặc cấu hình sai lệch trước khi đưa hệ thống hoạt động trở lại bình thường.",
    },
    {
        "qid": "Q45",
        "category": "vi_conceptual",
        "language": "vi",
        "query": "Sự khác nhau giữa khả năng giải thích và khả năng diễn giải trong các hệ thống trí tuệ nhân tạo là gì?",
        "target_docs": ["NIST_AI_100_1"],
        "grade2_all": [r"explainab", r"interpretab"],
        "grade1_any": [r"explainable and interpretable", r"explainability", r"interpretability"],
        "reference_answer": "Khả năng giải thích (explainability) mô tả cơ chế vận hành bên trong tạo ra kết quả của hệ thống AI, còn khả năng diễn giải (interpretability) giúp con người hiểu ý nghĩa đầu ra của AI trong bối cảnh mục đích sử dụng.",
    },
    {
        "qid": "Q46",
        "category": "vi_conceptual",
        "language": "vi",
        "query": "Thiên lệch có hại trong trí tuệ nhân tạo bắt nguồn từ những nhóm nguyên nhân nào?",
        "target_docs": ["NIST_AI_100_1"],
        "grade2_all": [r"systemic", r"computational|statistical", r"human|cognitive"],
        "grade1_any": [r"harmful bias", r"bias", r"fairness"],
        "reference_answer": "Thiên lệch trong AI được chia thành ba nhóm chính: thiên lệch hệ thống (systemic), thiên lệch tính toán và thống kê (computational/statistical), và thiên lệch nhận thức con người (human-cognitive).",
    },
    {
        "qid": "Q47",
        "category": "vi_conceptual",
        "language": "vi",
        "query": "Làm thế nào để xây dựng văn hóa quản trị rủi ro và phân công trách nhiệm cho các hệ thống trí tuệ nhân tạo trong tổ chức?",
        "target_docs": ["NIST_AI_100_1"],
        "grade2_all": [r"culture|accountab|roles and responsibilities", r"govern|risk"],
        "grade1_any": [r"govern", r"organizational", r"accountability", r"workforce"],
        "reference_answer": "Chức năng Govern trong AI RMF yêu cầu thiết lập chính sách, vai trò và trách nhiệm rõ ràng, sự tham gia của lãnh đạo và nhóm đa ngành, đào tạo nhân sự và duy trì văn hóa quản trị rủi ro xuyên suốt vòng đời AI.",
    },
    {
        "qid": "Q48",
        "category": "vi_conceptual",
        "language": "vi",
        "query": "Cần kiểm soát danh tính, quyền truy cập và đào tạo nhận thức người dùng như thế nào để bảo vệ tài sản số của tổ chức?",
        "target_docs": ["NIST_CSF_2.0"],
        "grade2_all": [r"identity|authentication|access control|pr\.aa", r"awareness|training|pr\.at|protect"],
        "grade1_any": [r"pr\.aa", r"pr\.at", r"protect \(pr\)", r"identity management"],
        "reference_answer": "Trong chức năng Protect (PR), tổ chức triển khai quản lý danh tính, xác thực và kiểm soát truy cập (PR.AA) kết hợp đào tạo nâng cao nhận thức an toàn thông tin (PR.AT) và bảo vệ dữ liệu (PR.DS).",
    },
]


def compute_relevance_grades(query_item: dict, chunks: List[Chunk]) -> Dict[str, float]:
    """Gán nhãn độ liên quan phân cấp (Grade 2 / Grade 1 / 0) khách quan cho mọi chiến lược chunking."""
    target_docs = set(query_item["target_docs"])
    g2_patterns = [re.compile(p, re.IGNORECASE) for p in query_item["grade2_all"]]
    g1_patterns = [re.compile(p, re.IGNORECASE) for p in query_item["grade1_any"]]

    grades: Dict[str, float] = {}
    for ch in chunks:
        if ch.doc_id not in target_docs:
            continue
        blob = f"{ch.section}\n{ch.text}"
        if all(p.search(blob) for p in g2_patterns):
            grades[ch.chunk_id] = 2.0
        elif any(p.search(blob) for p in g1_patterns):
            grades[ch.chunk_id] = 1.0
    return grades


def save_benchmark_file(path: Path | None = None) -> Path:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out = path or (EVAL_DIR / "nist_benchmark.json")
    out.write_text(json.dumps(BENCHMARK_QUERIES, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def load_benchmark_file(path: Path | None = None) -> List[dict]:
    p = path or (EVAL_DIR / "nist_benchmark.json")
    if not p.exists():
        save_benchmark_file(p)
    return json.loads(p.read_text(encoding="utf-8"))
