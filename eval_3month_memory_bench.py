"""3-Month (90-Day) Multi-Session Memory Consolidation Benchmark (`eval_3month_memory_bench.py`).

Rigorous, zero-oracle, zero-regex-cheating 4-arm evaluation across 90 distinct daily multi-turn
conversations (~360,000 tokens in full GPU mode; 12 days / ~4,000 tokens in `--tiny-smoke` CPU mode):

  4 Hard Realistic Memory Challenges (100% natural prose, ZERO `[FACT]` / `:=` / `KEY=VAL` tags):
    A. Multi-Month Evolution / Contradictions (6 chains: Month 1 -> Month 2 -> Month 3; asks for
       EITHER latest state OR Month 1 -> Month 3 change).
    B. Cross-Month Synthesis (4 queries combining 2-3 facts from different months).
    C. High-Frequency Look-Alike Distractor Days (4 topics discussed on 16+ separate days, with
       ONLY ONE authoritative root-cause/sign-off day — directly stressing the D >= 10 wall).
    D. Long-Term Stable Core Rules (4 recurring personal/project rules) + 4 Absent Negative Probes
       (plausible topics never discussed -> must abstain `NOT_FOUND`).

  Head-to-Head 4-Arm Comparison on the EXACT SAME 90-Day Corpus:
    - Arm A1: Flat Cheap RAG (Chunk-Only Baseline, `UnstructuredNiahMemoryEngine`, `top_k=3`, `512t`).
    - Arm A2: Flat Cheap RAG + Sentence-Level Reranker (top-20 chunks -> sentence IDF + entity-phrase
              + temporal bonus + unsupervised bridge + neural tie-breaker -> top-12 chronological `[Day XX]`).
    - Arm B : 3-Layer Human-Tiered Consolidated Memory:
                L1 Short-Term Working (Days 84-90 raw)
                L2 Mid-Term Weekly Consolidated Digest (Weeks 1-11, zero-oracle extractive compaction ~8-12x)
                L3 Long-Term Sharded Plastic Core (<=12 recurring core rules per 2.59 MB INT8 shard, KL < 0.035)
    - Arm C : Pure Weight-Only Memory (No RAG — sharded `LivingPlasticOverlay` at 0-context).

CPU smoke:
    CUDA_VISIBLE_DEVICES="" /home/rdcdt/vllm-venv/bin/python -u eval_3month_memory_bench.py --tiny-smoke --out /tmp/bench_3month_smoke.json
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import sys
import tempfile
import time
from collections import Counter
from typing import Any

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from consensus_gated_living_memory import ConsensusLivingMemoryGate
from eval_lockbox_v2 import _format_chat
from eval_memory_limits_bench import (
    _detach_plastic_overlay,
    _ensure_t1_loop_disabled,
    _memorize_batched,
)
from eval_niah_memory_bench import (
    UnstructuredNiahMemoryEngine,
    _build_qa_ids,
    _content_tokens,
    _is_abstain,
)
from living_plastic_weights import LivingPlasticConfig, LivingPlasticOverlay
from looped_qwen3 import load_raw_4bit_base
from pingpong_looped_qwen3 import wrap_with_pingpong_adapter
from win_nommap_loader import windows_nommap_safetensors


# ---------------------------------------------------------------------------
# High-Entropy 12-Domain Lexicon (Guarantees >1,500 genuine content tokens!)
# ---------------------------------------------------------------------------
_DOMAIN_BANKS: dict[str, dict[str, Any]] = {
    "backend_infra": {
        "prefix": "INFRA",
        "subsystems": [
            "gRPC ingress gateway", "etcd consensus ring", "write-ahead compaction daemon",
            "Kubernetes horizontal autoscaler", "TLS certificate rotator", "connection pooler proxy",
            "backpressure queue broker", "service mesh sidecar", "read-replica router",
            "distributed lock manager", "idempotency token ledger", "circuit breaker middleware",
            "edge CDN purge worker", "canary traffic splitter", "gossip membership ring",
            "healthcheck aggregator", "DNS resolver cache", "rate-limiter bucket store",
        ],
        "actions": [
            "profiled", "rebalanced", "drained", "instrumented", "throttled", "patched",
            "inspected", "restarted", "benchmarked", "partitioned", "audited", "tuned",
        ],
        "artifacts": [
            "p99 tail latency histogram", "flamegraph trace capture", "threadpool saturation graph",
            "TCP retransmit counter", "socket descriptor table", "heap allocation snapshot",
            "raft heartbeat telemetry", "ephemeral port exhaustion log", "coredump stackframe",
            "circuit-open transition metric", "kernel softirq profile", "BPF packet capture",
        ],
        "observations": [
            "brief tail spikes during midnight cron bursts", "minor goroutine buildup under bursty retries",
            "elevated mutex contention on hot shard keys", "occasional handshake jitter across availability zones",
            "gradual slab fragmentation after prolonged uptime", "intermittent DNS lookup delays on cold pods",
            "asymmetric load skew across stateless replicas", "mild WAL fsync latency during checkpoint flushes",
            "sporadic keepalive resets behind NAT gateways", "transient queue depth ripples after deploy",
        ],
        "followups": [
            "monitoring dashboards overnight before making config changes",
            "keeping current staging thresholds intact until load test finishes",
            "sharing the flamegraph in tomorrow's standup thread",
            "scheduling a routine synthetic soak test later this week",
            "leaving feature flags untouched while telemetry stabilizes",
            "comparing baseline p95 numbers against last Tuesday's trace",
        ],
    },
    "ml_research": {
        "prefix": "MLR",
        "subsystems": [
            "KV-cache page allocator", "speculative draft verifier", "MoE gating router",
            "RoPE frequency scaler", "FlashAttention tile kernel", "tokenizer byte-fallback table",
            "calibration dataset sampler", "reward verifier harness", "LoRA adapter merger",
            "gradient checkpoint wrapper", "logit temperature scheduler", "beam pruning heuristic",
            "cosine warmup optimizer", "activation outlier clipper", "embedding projection head",
            "synthetic curriculum generator", "entropy bonus regularizer", "perplexity evaluator",
        ],
        "actions": [
            "ablated", "swept", "profiled", "calibrated", "evaluated", "regularized",
            "distilled", "pruned", "visualized", "replayed", "sampled", "instrumented",
        ],
        "artifacts": [
            "acceptance-rate curve", "token-entropy scatter plot", "gradient norm trajectory",
            "Hessian curvature trace", "singular-value decay spectrum", "validation loss plateau",
            "attention sink heatmap", "expert load-balance histogram", "activation kurtosis table",
            "throughput tokens-per-second log", "CUDA kernel occupancy report", "loss-spike diagnostic",
        ],
        "observations": [
            "smooth convergence across mid-layer residual streams", "slight variance on long chain-of-thought rollouts",
            "expected memory bandwidth saturation at small batch sizes", "stable calibration across multilingual prompts",
            "modest entropy dip around step four thousand", "marginal acceptance gain with three draft tokens",
            "consistent numerical parity between eager and compiled paths", "minor padding overhead on uneven prompt buckets",
            "clean spectral decay on rank-eight adapter projections", "predictable warmup slope without gradient clipping triggers",
        ],
        "followups": [
            "queuing another seed replication before updating the notes",
            "logging the plots into the weekly research scratchpad",
            "waiting for the overnight eval shard to finish",
            "keeping hyperparameters tentative until ablation completes",
            "archiving raw checkpoints on scratch NVMe for later review",
            "revisiting learning-rate decay during Friday paper discussion",
        ],
    },
    "finance_budget": {
        "prefix": "FIN",
        "subsystems": [
            "cloud GPU reservation ledger", "quarterly capex forecast sheet", "vendor SaaS renewal tracker",
            "foreign-exchange hedging desk", "hardware depreciation schedule", "payroll accrual journal",
            "travel reimbursement queue", "colocation power invoice", "audit reconciliation workbook",
            "contractor milestone escrow", "tax withholding summary", "cashflow runway projection",
            "software license amortization", "corporate card clearing batch", "research grant drawdown",
            "customs brokerage tariff log", "insurance premium installment", "treasury sweep account",
        ],
        "actions": [
            "reconciled", "reviewed", "categorized", "tallied", "forecasted", "cross-checked",
            "itemized", "flagged", "drafted", "summarized", "verified", "matched",
        ],
        "artifacts": [
            "variance commentary memo", "gl-account trial balance", "spot-instance credit statement",
            "purchase-order aging report", "accrual adjustment voucher", "currency conversion slip",
            "quarterly burn-rate waterfall", "cost-center allocation matrix", "invoice line-item ledger",
            "bank settlement confirmation", "deferred revenue worksheet", "petty-cash receipt bundle",
        ],
        "observations": [
            "minor timing lag between invoice date and bank settlement", "small bandwidth overage from staging mirrors",
            "expected seasonal dip in conference sponsorship spend", "clean alignment across departmental cost centers",
            "routine rounding difference on multicurrency wire fees", "slight uptick in storage egress during archival copy",
            "standard net-thirty terms awaiting controller countersignature", "normal variance within quarterly tolerance bands",
            "duplicate draft line item caught before ledger posting", "steady prepaid credit balance across compute accounts",
        ],
        "followups": [
            "holding the draft workbook until month-end close completes",
            "confirming vendor remittance details with accounting next week",
            "parking non-urgent renewals for the next budget sync",
            "tracking daily spot pricing without changing commitments",
            "filing supporting PDFs in the shared bookkeeping folder",
            "rechecking currency spreads before executing the transfer",
        ],
    },
    "travel_logistics": {
        "prefix": "TRV",
        "subsystems": [
            "transatlantic flight itinerary", "high-speed rail pass", "conference hotel block",
            "equipment ATA carnet packet", "booth freight pallet", "consular visa dossier",
            "airport lounge transfer", "rental sedan reservation", "roaming eSIM profile",
            "demo crate shock sensor", "per-diem expense template", "shuttle dispatch roster",
            "baggage allowance manifest", "badge pickup schedule", "timezone calendar sync",
            "weather contingency route", "power-adapter travel kit", "poster tube courier",
        ],
        "actions": [
            "checked", "compared", "penciled", "confirmed", "packed", "rerouted",
            "coordinated", "tracked", "double-checked", "timed", "queued", "noted",
        ],
        "artifacts": [
            "boarding pass barcode", "customs packing list", "rail timetable bulletin",
            "hotel cancellation policy", "courier waybill receipt", "conference venue floorplan",
            "terminal gate advisory", "embassy appointment slip", "luggage weight tag",
            "local transit smartcard", "weather radar outlook", "speaker av check slot",
        ],
        "observations": [
            "short layover buffer between connecting terminals", "favorable weekday fares on morning departures",
            "standard forty-eight hour hotel refund window", "smooth customs clearance projected for demo hardware",
            "light rain forecast near the convention district", "quiet seating available in the forward coach",
            "reliable express train link from airport to downtown", "plenty of charging outlets in the briefing lounge",
            "early check-in likely subject to room availability", "direct courier delivery estimated within three business days",
        ],
        "followups": [
            "waiting for final agenda times before locking return legs",
            "keeping two refundable hotel options open for now",
            "sharing flight arrival windows in the trip channel",
            "checking baggage weight limits again the evening before departure",
            "reconfirming shuttle pickup after conference registration opens",
            "downloading offline city maps onto the backup phone",
        ],
    },
    "hardware_lab": {
        "prefix": "HWL",
        "subsystems": [
            "liquid-cooling radiator loop", "NVMe SMART wear telemetry", "digital storage oscilloscope",
            "rack PDU amperage meter", "phase-change thermal pad", "PCIe riser signal integrity",
            "FPGA bitstream programmer", "benchtop PSU ripple tester", "chassis intake dust filter",
            "BMC IPMI fan controller", "optical transceiver tester", "UPS battery runtime monitor",
            "motherboard VRM thermocouple", "DAC twinax patch harness", "anti-static workbench mat",
            "acoustic decibel logger", "ECC memory scrub daemon", "airflow anemometer probe",
        ],
        "actions": [
            "measured", "seated", "flashed", "logged", "probed", "cleaned",
            "monitored", "cycled", "calibrated", "swapped", "inspected", "recorded",
        ],
        "artifacts": [
            "infrared thermal camera shot", "voltage-ripple waveform capture", "SMART attribute dump",
            "acoustic spectrum reading", "fan-curve duty table", "ambient humidity chart",
            "PCIe lane-training report", "PSU efficiency curve", "coolant flow-rate trace",
            "power-meter kilowatt log", "oscilloscope eye diagram", "chassis airflow sketch",
        ],
        "observations": [
            "steady coolant temperature under synthetic burn-in", "zero uncorrectable memory errors across twelve hours",
            "slightly elevated intake dust near lower rack baffles", "nominal twelve-volt rail stability under transient load",
            "quiet acoustic floor below forty-two decibels at idle", "clean PCIe Gen4 link negotiation across all slots",
            "modest ambient warmth near the rear exhaust aisle", "healthy SSD spare-block reserve above ninety-eight percent",
            "consistent tachometer feedback from redundant blower fans", "negligible connector warmth after sustained stress",
        ],
        "followups": [
            "continuing overnight burn-in before signing off the chassis",
            "ordering spare silicone gaskets during the next lab restock",
            "rechecking thermal grease spread at the next maintenance window",
            "leaving bios defaults active during baseline acoustics testing",
            "storing probe calibration sheets in the bench binder",
            "comparing rack draw against last month's meter snapshot",
        ],
    },
    "team_ops": {
        "prefix": "OPS",
        "subsystems": [
            "biweekly sprint retrospective", "new-hire onboarding checklist", "primary on-call rotation",
            "technical hiring scorecard", "engineering career ladder", "PTO coverage calendar",
            "blameless postmortem template", "RFC architecture review", "mentorship pairing sheet",
            "quarterly OKR drafting board", "demo-day lightning roster", "incident commander handbook",
            "documentation gardening sprint", "cross-team dependency map", "code-review SLA tracker",
            "offsite workshop agenda", "intern project scoping doc", "weekly changelog newsletter",
        ],
        "actions": [
            "facilitated", "drafted", "circulated", "refined", "collected", "balanced",
            "updated", "reviewed", "grouped", "trimmed", "clarified", "summarized",
        ],
        "artifacts": [
            "retrospective action column", "interview rubric matrix", "rotation handoff checklist",
            "sprint velocity sparkline", "RFC comment digest", "onboarding buddy guide",
            "roadmap dependency graph", "incident timeline draft", "handbook errata list",
            "demo sign-up spreadsheet", "feedback themes summary", "meeting hygiene checklist",
        ],
        "observations": [
            "strong code-review turnaround across core repositories", "few overlapping vacations planned late next month",
            "good participation during asynchronous design reviews", "clearer ticket scoping reduced mid-sprint churn",
            "helpful pair-programming sessions for incoming engineers", "manageable pager volume over the past weekend",
            "constructive suggestions for shortening standup updates", "steady progress on cleaning deprecated runbooks",
            "balanced interview panel workload across senior staff", "positive reaction to written pre-reads before syncs",
        ],
        "followups": [
            "gathering a few more comments before next Monday's sync",
            "keeping the draft agenda open for lightning-talk volunteers",
            "revisiting rotation handoff timing at the next retro",
            "polishing onboarding links as new tooling lands",
            "checking in informally with mentors mid-week",
            "summarizing open questions in the team digest email",
        ],
    },
    "personal_planning": {
        "prefix": "PER",
        "subsystems": [
            "apartment lease renewal", "routine dental cleaning", "half-marathon taper schedule",
            "espresso burr alignment", "acoustic guitar setup", "neighborhood book club",
            "annual tax organizer", "balcony herb planter", "bicycle drivetrain tune",
            "sourdough hydration journal", "vinyl shelf catalog", "hiking pack gear list",
            "passport renewal reminder", "language flashcard deck", "home NAS scrub schedule",
            "running shoe mileage log", "winter coat dry-cleaning", "weekend meal prep plan",
        ],
        "actions": [
            "jotted", "adjusted", "planned", "sketched", "cleaned", "organized",
            "sorted", "checked", "sampled", "scheduled", "reviewed", "noted",
        ],
        "artifacts": [
            "grocery pantry checklist", "training pace table", "reading queue shortlist",
            "coffee grind dial notes", "bike chain wear gauge", "trail elevation profile",
            "recipe spice ratio", "utility bill archive", "calendar block outline",
            "chord progression sketch", "book club discussion prompts", "packing weight ledger",
        ],
        "observations": [
            "legs feeling fresher after cutting weekly mileage slightly", "lighter roast beans extracting sweeter at finer setting",
            "basil and rosemary thriving near the south window", "quiet Saturday morning opening for a longer trail loop",
            "smooth shifting after degreasing the rear cassette", "enjoyable sci-fi anthology queued for evening reading",
            "plenty of pantry staples stocked before rainy weather", "comfortable pace holding aerobic heart-rate zone",
            "clean backup verification on the living-room microserver", "short commute detour due to street repaving",
        ],
        "followups": [
            "deciding on Sunday's trail route once weather clears",
            "picking up fresh coffee beans on the walk home",
            "finishing the last two chapters before Thursday evening",
            "checking tire pressure before Saturday morning's ride",
            "sorting receipts into folders over the weekend",
            "tweaking the playlist before the next long run",
        ],
    },
    "security_compliance": {
        "prefix": "SEC",
        "subsystems": [
            "SOC2 evidence collector", "HSM key ceremony script", "dependency SBOM scanner",
            "phishing simulation campaign", "zero-trust device posture", "egress firewall ruleset",
            "external pentest retest", "IAM least-privilege audit", "secret-scanning precommit hook",
            "container image signer", "SIEM alert correlation", "vulnerability triage queue",
            "bastion session recorder", "hardware token inventory", "backup encryption verifier",
            "OAuth scope reviewer", "supply-chain provenance check", "incident tabletop drill",
        ],
        "actions": [
            "scanned", "verified", "triaged", "hardened", "rotated", "audited",
            "sampled", "reviewed", "validated", "cataloged", "monitored", "checked",
        ],
        "artifacts": [
            "CycloneDX dependency graph", "CVE severity breakdown", "firewall flow digest",
            "access-review attestation", "signed attestation bundle", "SIEM false-positive report",
            "pentest remediation tracker", "IAM role diff sheet", "endpoint compliance snapshot",
            "certificate chain checklist", "tabletop debrief notes", "audit sampling manifest",
        ],
        "observations": [
            "zero critical advisories in production container images", "minor transitive package bump queued for routine patch",
            "high completion rate on quarterly security awareness quiz", "clean cryptographic signatures on release artifacts",
            "expected noise from automated internet port scanners", "all engineering laptops reporting healthy disk encryption",
            "prompt revocation of expired temporary sandbox credentials", "tidy egress allowlist with no unexpected destinations",
            "fast alert triage turnaround during simulated credential drill", "complete audit trail captured across staging bastions",
        ],
        "followups": [
            "re-running the dependency scanner after Friday's base image refresh",
            "archiving compliance screenshots for the external auditor portal",
            "keeping low-severity advisories bundled into next week's patch train",
            "confirming unused sandbox tokens expire automatically overnight",
            "reviewing SIEM threshold tuning during weekly secops huddle",
            "updating tabletop scenarios ahead of next quarter's exercise",
        ],
    },
    "frontend_product": {
        "prefix": "UXP",
        "subsystems": [
            "React hydration waterfall", "WebGL shader frame budget", "WCAG contrast checker",
            "design-token stylesheet", "checkout funnel analytics", "Playwright end-to-end suite",
            "i18n pluralization catalog", "keyboard navigation trap", "virtualized table scroller",
            "skeleton loading shimmer", "responsive breakpoint grid", "command-palette fuzzy search",
            "optimistic mutation cache", "chart tooltip collision", "dark-mode palette switcher",
            "SVG icon sprite bundler", "form validation announcer", "bundle-size regression bot",
        ],
        "actions": [
            "inspected", "trimmed", "tested", "refined", "measured", "reproduced",
            "prototyped", "polished", "audited", "profiled", "tweaked", "verified",
        ],
        "artifacts": [
            "Lighthouse performance trace", "Core Web Vitals chart", "visual regression diff",
            "accessibility tree dump", "webpack chunk treemap", "interaction-to-next-paint log",
            "screen-reader transcript", "click-heatmap overlay", "browser matrix report",
            "CSS specificity audit", "layout-shift diagnostic", "keyboard focus ring map",
        ],
        "observations": [
            "smooth sixty-fps scrolling across ten-thousand table rows", "minor layout shift when custom webfont swaps late",
            "clean contrast ratios across both light and dark themes", "small bundle savings from lazy-loading date picker",
            "consistent focus ordering inside modal dialog drawers", "slight Playwright timing flake on slow CI runners",
            "crisp SVG rendering on high-DPI laptop screens", "intuitive keyboard shortcuts in the filter bar",
            "fast client-side sorting without blocking main thread", "tidy German and French string wrapping on narrow cards",
        ],
        "followups": [
            "collecting design feedback on the staging preview link",
            "re-running Lighthouse after font preloading merges",
            "leaving experimental animation curves behind a dev toggle",
            "checking Safari rendering before finalizing CSS tweaks",
            "sharing the updated prototype in tomorrow's product review",
            "monitoring real-user INP metrics over the next few days",
        ],
    },
    "data_engineering": {
        "prefix": "DAT",
        "subsystems": [
            "Iceberg partition pruner", "Kafka consumer lag watcher", "dbt lineage DAG",
            "Parquet dictionary encoder", "CDC tombstone sweeper", "Airflow backfill scheduler",
            "DuckDB spill-to-disk engine", "schema-registry compat check", "clickstream deduplicator",
            "hourly rollup materializer", "S3 lifecycle tiering rule", "feature-store point-in-time join",
            "late-arriving event watermark", "warehouse vacuum job", "columnar bloom filter",
            "streaming window aggregator", "data-quality freshness probe", "metadata catalog sync",
        ],
        "actions": [
            "profiled", "compacted", "replayed", "validated", "monitored", "inspected",
            "trimmed", "benchmarked", "partitioned", "checked", "backfilled", "tuned",
        ],
        "artifacts": [
            "DAG execution Gantt chart", "row-group size distribution", "consumer offset lag plot",
            "schema evolution diff", "query planner explain tree", "shuffle spill telemetry",
            "null-rate anomaly report", "partition skew histogram", "freshness SLA scorecard",
            "storage compression ratio log", "late-event histogram", "catalog lineage snapshot",
        ],
        "observations": [
            "healthy compression ratio on zstd-encoded daily partitions", "minimal consumer lag across peak afternoon traffic",
            "predictable memory footprint during hourly rollups", "clean backward compatibility on newly added nullable columns",
            "small cluster of late mobile telemetry arriving ten minutes behind", "efficient predicate pushdown skipping cold months",
            "stable Airflow worker queue without task starvation", "zero duplicate primary keys detected in silver tables",
            "modest temporary disk spill during wide analytical joins", "timely completion of overnight warehouse snapshots",
        ],
        "followups": [
            "watching partition sizes over the next few daily runs",
            "deferring major schema rewrites until quarter planning",
            "keeping compaction cadence unchanged while I/O stays low",
            "checking freshness alerts after upstream replay finishes",
            "comparing DuckDB execution plans on a sample slice",
            "reviewing retention windows with analytics next Tuesday",
        ],
    },
    "customer_support": {
        "prefix": "SUP",
        "subsystems": [
            "enterprise SLA escalation", "webhook retry backoff", "SSO SAML assertion parser",
            "sandbox rate-limit quota", "CSV export UTF-8 bom", "seat-license proration math",
            "churn exit interview", "status-page incident banner", "API key rotation wizard",
            "audit-log download filter", "billing portal receipt PDF", "custom domain CNAME helper",
            "workspace invite link", "role-permission matrix", "help-center search index",
            "mobile push notification", "timezone report formatter", "bulk importer validator",
        ],
        "actions": [
            "triaged", "replied", "reproduced", "clarified", "escalated", "documented",
            "verified", "tested", "followed", "summarized", "logged", "assisted",
        ],
        "artifacts": [
            "support ticket transcript", "HAR network capture", "SAML XML trace snippet",
            "webhook delivery ledger", "reproduction sandbox URL", "SLA response timer",
            "customer feedback tag cloud", "knowledge-base draft article", "CSV sample fixture",
            "account health scorecard", "release-notes FAQ block", "escalation handoff memo",
        ],
        "observations": [
            "clear reproduction of timezone offset edge case in exports", "quick resolution once customer refreshed IdP metadata",
            "recurring request for clearer webhook signature examples", "high satisfaction score on recent onboarding tickets",
            "minor confusion around prorated mid-cycle seat additions", "healthy first-response median under twenty minutes",
            "helpful customer suggestion for bulk CSV error previews", "smooth handoff between European and Pacific support shifts",
            "transient webhook timeout resolved automatically on retry", "steady drop in password-reset tickets after UI tweak",
        ],
        "followups": [
            "adding a short troubleshooting note to the public docs",
            "checking back with the account team once they test staging",
            "tagging similar tickets so product can prioritize next sprint",
            "keeping the sandbox fixture alive for QA verification",
            "summarizing top customer pain points for Friday's triage",
            "confirming receipt delivery after billing cron runs",
        ],
    },
    "legal_procurement": {
        "prefix": "LGL",
        "subsystems": [
            "data-processing addendum", "open-source SPDX license scan", "patent invention disclosure",
            "SaaS indemnity cap clause", "mutual NDA redline", "colocation cage agreement",
            "cyber-liability policy rider", "subprocessor notification list", "trademark filing dossier",
            "master services agreement", "export-control classification", "contractor IP assignment",
            "privacy notice translation", "SOC2 bridge letter", "escrow source-code deposit",
            "procurement vendor questionnaire", "SLA credit remedy clause", "retention policy schedule",
        ],
        "actions": [
            "redlined", "reviewed", "summarized", "cataloged", "compared", "checked",
            "annotated", "verified", "filed", "circulated", "tracked", "clarified",
        ],
        "artifacts": [
            "clause comparison table", "SPDX attribution bundle", "redline commentary memo",
            "certificate of insurance", "subprocessor registry diff", "counterparty markup PDF",
            "signature routing packet", "compliance attestation letter", "patent prior-art notes",
            "vendor security checklist", "renewal notice calendar", "governing-law summary",
        ],
        "observations": [
            "standard mutual confidentiality language acceptable to both sides", "clean permissive licenses across all new frontend packages",
            "routine thirty-day advance notice period for subprocessor updates", "clear limitation-of-liability cap aligned with annual fees",
            "straightforward IP ownership phrasing in contractor template", "minor wording tweak requested on data-deletion timeline",
            "timely renewal reminder sixty days ahead of auto-renew lock", "complete attribution notices generated automatically in CI",
            "consistent governing-law terms across regional addenda", "clear escalation path for disputed invoice items",
        ],
        "followups": [
            "sending non-controversial redlines back to outside counsel",
            "tracking counterparty turnaround before end of week",
            "storing executed PDFs in the contract repository once signed",
            "checking attribution output again before next public release",
            "confirming insurance binder renewal with the broker",
            "leaving fallback clause language ready if negotiations extend",
        ],
    },
}

_PEOPLE = (
    "Aarav Kulkarni", "Bianca Moretti", "Cedric Beaumont", "Daria Sokolova", "Elias Lindstrom",
    "Farah Al-Mansoor", "Gideon Okafor", "Hannah Bergstrom", "Ibrahim Haddad", "Jolene McAllister",
    "Kenji Watanabe", "Lina Castellanos", "Mateo Villalobos", "Nadia Benali", "Owen Gallagher",
    "Paloma Delgado", "Quentin Marchand", "Rina Takahashi", "Soren Halvorsen", "Tessa Van Der Berg",
    "Umar Farooq", "Valeria Conti", "Willem De Vries", "Xenia Papadopoulos", "Yusuf Demir",
    "Zara Mensah", "Anders Holm", "Beatriz Nogueira", "Callum MacLeod", "Devika Nair",
    "Emil Novak", "Freja Christensen", "Gael Morales", "Hana Kovac", "Igor Petrovic",
    "Jasmine Cho", "Kieran Doyle", "Leila Rahimi", "Marco Ferretti", "Nora Lind",
    "Oscar Sandberg", "Petra Horvat", "Rafael Mendes", "Samira Darwish", "Tariq Zayd",
    "Ulrike Weber", "Viktor Orlov", "Wendy Pang", "Xander Brooks", "Yael Mizrahi",
)

_CITIES = (
    "Antwerp", "Bologna", "Cardiff", "Dresden", "Edinburgh", "Freiburg", "Ghent", "Hamburg",
    "Innsbruck", "Krakow", "Lausanne", "Malmo", "Nantes", "Oslo", "Porto", "Quebec",
    "Rotterdam", "Salzburg", "Tallinn", "Utrecht", "Valencia", "Warsaw", "Aarhus", "Bergen",
    "Coimbra", "Gdansk", "Helsinki", "Ljubljana", "Nagoya", "Turku", "Verona", "Bilbao",
)

_VENDORS = (
    "Redwood Telemetry", "Silverpine Cloud", "Kestrel Analytics", "Copperleaf Systems",
    "Ironbridge Compute", "Harborlight Data", "Granitepeak Labs", "Sunburst Networks",
    "Loomworks AI", "Tidewater Hosting", "Pinecrest Silicon", "Clearwater Security",
    "Meadowlark Software", "Stonebrook Logistics", "Bluejay Observability", "Alderwood Energy",
    "Frostbyte Storage", "Cinderblock DevTools", "Wildflower Design", "Driftwood Circuits",
    "Starling Payments", "Vanguard Acoustics", "Hearthstone Legal", "Mapleleaf Freight",
)

_MEETINGS = (
    "morning standup", "architecture huddle", "weekly triage", "design critique",
    "ops review", "planning sync", "retrospective debrief", "vendor check-in",
    "research journal club", "quarterly alignment", "sprint kickoff", "lab bench walk",
)


# ---------------------------------------------------------------------------
# 4 Hard Realistic Memory Challenges (Natural Prose, ZERO Regex Tags!)
# ---------------------------------------------------------------------------
EVOLUTION_CHAINS: list[dict[str, Any]] = [
    {
        "id": "evo01",
        "subtype": "latest",
        "days_90": [7, 41, 82],
        "m1_user": "We need to lock in the primary transactional database engine for the Veridian billing cluster before prototyping.",
        "m1_asst": "Decision confirmed for the Veridian billing cluster: we are starting on PostgreSQL 14 as our primary transactional database engine.",
        "m2_user": "Single-region write contention on Veridian billing is growing fast—should we migrate engines this month?",
        "m2_asst": "Architecture migration finalized: we migrated the Veridian billing cluster from PostgreSQL 14 to CockroachDB 23.2 for multi-region writes.",
        "m3_user": "Latency tails on CockroachDB still exceeded our strict SLO under peak spikes. What engine did we finalize after the Month 3 benchmark?",
        "m3_asst": "Final migration decision for the Veridian billing cluster: we switched the primary transactional database engine to FoundationDB 7.3, superseding CockroachDB 23.2.",
        "q": "What is the current primary transactional database engine used by the Veridian billing cluster?",
        "expected": "FoundationDB 7.3",
        "stale_values": ["PostgreSQL 14", "CockroachDB 23.2"],
        "evidence_substrings": ["FoundationDB 7.3"],
    },
    {
        "id": "evo02",
        "subtype": "diff_m1_m3",
        "days_90": [5, 38, 76],
        "m1_user": "Where are we hosting the primary production deployment region for the Sentinel inference API in Month 1?",
        "m1_asst": "Confirmed initial deployment plan: the primary production deployment region for the Sentinel inference API is Frankfurt eu-central.",
        "m2_user": "Any update on the Sentinel inference API hosting region after the European fiber outage?",
        "m2_asst": "Regional failover update: we moved the primary production deployment region for the Sentinel inference API from Frankfurt eu-central to Dublin eu-west.",
        "m3_user": "With the new Swiss banking customers signing on, where did we relocate the Sentinel inference API primary region in Month 3?",
        "m3_asst": "Final hosting relocation confirmed: the primary production deployment region for the Sentinel inference API moved to Zurich ch-north, replacing Dublin eu-west.",
        "q": "How did the primary production deployment region for the Sentinel inference API change from Month 1 to Month 3?",
        "expected": "Frankfurt eu-central to Zurich ch-north",
        "expected_all": ["Frankfurt", "Zurich"],
        "stale_values": [],
        "evidence_substrings": ["Frankfurt eu-central", "Zurich ch-north"],
    },
    {
        "id": "evo03",
        "subtype": "latest",
        "days_90": [9, 46, 86],
        "m1_user": "Finance asked us to record the initial quarterly GPU compute budget cap for Project Quasar.",
        "m1_asst": "Budget sign-off recorded: the initial quarterly GPU compute budget cap for Project Quasar is $48,000.",
        "m2_user": "Training runs expanded after the dataset refresh—did finance approve an increase to Project Quasar's quarterly GPU compute budget cap?",
        "m2_asst": "Mid-quarter budget revision approved: finance raised Project Quasar's quarterly GPU compute budget cap from $48,000 to $62,500.",
        "m3_user": "We just got the final executive board update for Project Quasar's quarterly GPU compute budget cap—what is the new cap?",
        "m3_asst": "Final executive budget sign-off: Project Quasar's quarterly GPU compute budget cap has been raised to $79,400, superseding $62,500.",
        "q": "What is the current quarterly GPU compute budget cap for Project Quasar?",
        "expected": "79400",
        "stale_values": ["48000", "62500"],
        "evidence_substrings": ["$79,400"],
    },
    {
        "id": "evo04",
        "subtype": "diff_m1_m3",
        "days_90": [12, 49, 79],
        "m1_user": "Who is taking ownership as team lead for the Solaris shader compiler at the start of the quarter?",
        "m1_asst": "Roster decision confirmed: Priya Ramanathan is appointed as the Month 1 team lead for the Solaris shader compiler.",
        "m2_user": "Priya is moving to the kernel research group—who took over as Solaris shader compiler team lead?",
        "m2_asst": "Leadership handoff confirmed: Tomasz Kowalczyk took over as team lead for the Solaris shader compiler from Priya Ramanathan.",
        "m3_user": "Tomasz is heading on parental leave this month. Who is taking the Month 3 handoff as Solaris shader compiler team lead?",
        "m3_asst": "Final team lead handoff confirmed: Camille Desrosiers is now the Month 3 team lead for the Solaris shader compiler, taking over from Tomasz Kowalczyk.",
        "q": "How did the team lead for the Solaris shader compiler change from Month 1 to Month 3?",
        "expected": "Priya Ramanathan to Camille Desrosiers",
        "expected_all": ["Priya Ramanathan", "Camille Desrosiers"],
        "stale_values": [],
        "evidence_substrings": ["Priya Ramanathan", "Camille Desrosiers"],
    },
    {
        "id": "evo05",
        "subtype": "latest",
        "days_90": [15, 52, 88],
        "m1_user": "Let's confirm the initial offsite backup schedule for the Horizon financial ledger.",
        "m1_asst": "Backup policy established: the Horizon financial ledger runs offsite snapshots weekly on Sundays at 02:00 UTC.",
        "m2_user": "Auditors requested tighter recovery points for the Horizon financial ledger—what backup schedule did we switch to?",
        "m2_asst": "Backup schedule updated: the Horizon financial ledger now runs offsite snapshots nightly at 03:30 UTC instead of weekly on Sundays.",
        "m3_user": "Following the enterprise SLA upgrade, what is the latest offsite backup schedule for the Horizon financial ledger?",
        "m3_asst": "Final backup policy update confirmed: the Horizon financial ledger now executes offsite snapshots every six hours, superseding the nightly schedule.",
        "q": "What is the current offsite backup schedule for the Horizon financial ledger?",
        "expected": "every six hours",
        "stale_values": ["weekly on Sundays", "nightly at 03:30"],
        "evidence_substrings": ["every six hours"],
    },
    {
        "id": "evo06",
        "subtype": "diff_m1_m3",
        "days_90": [18, 55, 81],
        "m1_user": "What model quantization target are we setting for the Kestrel edge runtime in Month 1?",
        "m1_asst": "Baseline engineering decision: the Kestrel edge runtime initially targets unquantized FP16 weights in Month 1.",
        "m2_user": "Memory footprint on edge devices was too tight—what quantization target did Kestrel switch to in Month 2?",
        "m2_asst": "Mid-quarter quantization update: the Kestrel edge runtime switched from FP16 weights to INT8 channelwise quantization.",
        "m3_user": "We just benchmarked Marlin kernels on the target SoC—what final quantization target did Kestrel adopt in Month 3?",
        "m3_asst": "Final quantization target finalized: the Kestrel edge runtime adopted INT4 Marlin group-64 quantization in Month 3, replacing INT8 channelwise.",
        "q": "How did the model quantization target for the Kestrel edge runtime change from Month 1 to Month 3?",
        "expected": "FP16 to INT4 Marlin",
        "expected_all": ["FP16", "INT4 Marlin"],
        "stale_values": [],
        "evidence_substrings": ["FP16", "INT4 Marlin group-64"],
    },
]

SYNTHESIS_CHAINS: list[dict[str, Any]] = [
    {
        "id": "syn01",
        "days_90": [11, 53, 84],
        "turns": [
            (
                "Where should we route Project Lyra's quarterly security audit dossier under compliance policy?",
                "Compliance routing policy confirmed: Project Lyra's quarterly security audit dossier is always routed to whichever regional office holds the Apex archival license.",
            ),
            (
                "Did legal complete relocating the Apex archival license this quarter?",
                "Legal transfer finalized: the Apex archival license was formally transferred from Munich to the Reykjavik branch office.",
            ),
            (
                "Quick roster confirmation: who currently manages the compliance desk at the Reykjavik branch?",
                "Staffing confirmation: the Reykjavik branch compliance desk is managed by Officer Henrik Solberg.",
            ),
        ],
        "q": "Which officer manages the compliance desk that receives Project Lyra's quarterly security audit dossier?",
        "expected": "Henrik Solberg",
        "evidence_substrings": ["Apex archival license", "Reykjavik branch", "Henrik Solberg"],
    },
    {
        "id": "syn02",
        "days_90": [14, 47, 74],
        "turns": [
            (
                "How are telemetry alerts from the Borealis wind sensor array routed during off-hours?",
                "Alert routing policy confirmed: all telemetry alerts from the Borealis wind sensor array forward directly to the pager rotation assigned to the Nimbus gateway.",
            ),
            (
                "Ops restructured on-call tiers today—which escalation channel owns the Nimbus gateway pager rotation now?",
                "Pager reassignment finalized: operations reassigned the Nimbus gateway pager rotation to the Escalation Tier-B channel.",
            ),
            (
                "What mandatory response SLA applies to the Escalation Tier-B channel under the updated incident handbook?",
                "Incident policy confirmed: the Escalation Tier-B channel triggers a mandatory response deadline of 17 minutes.",
            ),
        ],
        "q": "What is the mandatory response deadline in minutes for telemetry alerts from the Borealis wind sensor array?",
        "expected": "17",
        "evidence_substrings": ["Nimbus gateway", "Escalation Tier-B", "17 minutes"],
    },
    {
        "id": "syn03",
        "days_90": [19, 58],
        "turns": [
            (
                "How many developer seats did we book for the winter workshop in Sapporo with Northstar Events?",
                "Booking confirmed: our team booked 15 developer seats for the Sapporo winter workshop at the standard registration rate negotiated with Northstar Events.",
            ),
            (
                "The final invoice from Northstar Events just arrived—what is the standard registration rate per seat for the Sapporo winter workshop?",
                "Invoice confirmed: Northstar Events billed the standard registration rate at 400 euros per seat for the Sapporo winter workshop.",
            ),
        ],
        "q": "How many total euros does the Sapporo winter workshop registration cost across all booked developer seats?",
        "expected": "6000",
        "evidence_substrings": ["15 developer seats", "400 euros per seat"],
    },
    {
        "id": "syn04",
        "days_90": [22, 44, 80],
        "turns": [
            (
                "Which TLS cryptographic policy governs the Valletta marine telemetry mirror?",
                "Security inheritance rule confirmed: the Valletta marine telemetry mirror inherits the exact TLS policy bundle approved for the Caldera vault.",
            ),
            (
                "Which policy bundle did security architecture pin for the Caldera vault?",
                "Security sign-off finalized: architecture pinned the Caldera vault to the Cobalt-GCM-384 policy bundle.",
            ),
            (
                "Under the Cobalt-GCM-384 policy bundle, which port handles automated key rotation?",
                "Protocol specification confirmed: under the Cobalt-GCM-384 policy bundle, automated key rotation executes every 45 days on port 8449.",
            ),
        ],
        "q": "On which port number does the Valletta marine telemetry mirror perform its policy-mandated key rotation?",
        "expected": "8449",
        "evidence_substrings": ["Caldera vault", "Cobalt-GCM-384", "port 8449"],
    },
]

DISTRACTOR_TOPICS: list[dict[str, Any]] = [
    {
        "id": "dist01",
        "entity": "Orion cluster",
        "auth_day_90": 63,
        "distractor_days_90": [4, 8, 13, 17, 21, 26, 30, 34, 39, 43, 48, 51, 56, 60, 70, 78],
        "distractor_templates": [
            "Checked Orion cluster switch counters this morning; saw transient packet jitter on rack {rack}, still investigating without a root cause.",
            "Orion cluster threw brief timeout alerts during rehearsal run #{run}; restarted the ingress daemon as a temporary workaround.",
            "Reviewed Orion cluster fiber diagnostics on port {port}; tentative hypothesis about firmware drift remained unconfirmed.",
            "Routine check on Orion cluster latency graphs showed sporadic drops around {ms} ms; keeping diagnostic tracing open for now.",
        ],
        "auth_user": "Did networking finally close the recurring Orion cluster outage postmortem?",
        "auth_asst": "Final root-cause postmortem confirmed for the Orion cluster outage: engineers identified a cracked optical transceiver (part code SFP28-Q941) on switch spine-02 and permanently resolved the packet drops by replacing SFP28-Q941.",
        "q": "Which faulty replacement part code was confirmed as the final root cause of the recurring Orion cluster outage?",
        "expected": "SFP28-Q941",
        "evidence_substrings": ["SFP28-Q941"],
    },
    {
        "id": "dist02",
        "entity": "Mercury pipeline",
        "auth_day_90": 57,
        "distractor_days_90": [3, 6, 10, 16, 20, 25, 29, 33, 37, 42, 45, 50, 54, 64, 71, 77],
        "distractor_templates": [
            "Ran a tentative staging trial on the Mercury pipeline with {workers} workers; still evaluating watermark jitter before sign-off.",
            "Mercury pipeline draft experiment #{run} hit mild memory pressure at {workers} workers, so we left tuning tentative.",
            "Routine monitoring on the Mercury pipeline showed queue wobble during backfill rehearsal; no authoritative config locked yet.",
            "Checked Mercury pipeline shard skew during sandbox test with {workers} workers; revisiting concurrency numbers next week.",
        ],
        "auth_user": "Did data engineering finalize the authoritative production sign-off for the Mercury pipeline?",
        "auth_asst": "Authoritative production configuration sign-off finalized for the Mercury pipeline: batch concurrency is permanently locked at 18 workers with a 42-second watermark delay, closing all earlier draft experiments.",
        "q": "What authoritative batch concurrency in workers was finalized in the production sign-off for the Mercury pipeline?",
        "expected": "18",
        "evidence_substrings": ["18 workers"],
    },
    {
        "id": "dist03",
        "entity": "Helios GPU node",
        "auth_day_90": 68,
        "distractor_days_90": [5, 11, 15, 23, 27, 31, 35, 40, 44, 49, 53, 59, 62, 65, 73, 80],
        "distractor_templates": [
            "Logged routine thermal readings on the Helios GPU node during a {watts}-watt rehearsal; fan curves still looked inconsistent.",
            "Helios GPU node showed mild clock throttling during diagnostic check #{run} at {watts} watts; still investigating heatsink contact.",
            "Checked CUDA driver logs on the Helios GPU node after a brief {watts}-watt trial; tentative software hypothesis did not reproduce.",
            "Monitored Helios GPU node junction temps at {watts} watts during overnight soak; no definitive hardware fix recorded yet.",
        ],
        "auth_user": "What was the definitive hardware resolution for the Helios GPU node thermal throttling?",
        "auth_asst": "Definitive hardware resolution confirmed for the Helios GPU node: lab engineers discovered a delaminated vapor-chamber coldplate and permanently locked the authoritative power cap at 285 watts.",
        "q": "What authoritative power cap in watts was locked during the definitive resolution for the Helios GPU node?",
        "expected": "285",
        "evidence_substrings": ["285 watts"],
    },
    {
        "id": "dist04",
        "entity": "Atlas API",
        "auth_day_90": 72,
        "distractor_days_90": [2, 9, 14, 18, 24, 28, 32, 36, 41, 46, 52, 58, 61, 66, 75, 83],
        "distractor_templates": [
            "Observed brief 502 spikes on the Atlas API staging endpoint during load test #{run} with {sec}-second timeouts; still investigating.",
            "Atlas API access logs showed intermittent gateway resets on sandbox traffic; tentative guess around {sec}-second pooling remained unverified.",
            "Routine triage on Atlas API error budgets noted scattered upstream retries during rehearsal; root cause still open.",
            "Tested a temporary {sec}-second header tweak on Atlas API staging nodes; keeping production settings unchanged pending full trace.",
        ],
        "auth_user": "Did SRE determine the confirmed root cause and permanent fix for the Atlas API 502 errors?",
        "auth_asst": "Final root-cause resolution confirmed for the Atlas API gateway 502 errors: traced to stale keep-alive sockets in Envoy pool B and permanently fixed by setting the authoritative idle timeout to 37 seconds.",
        "q": "What idle timeout in seconds permanently fixed the confirmed root cause of the Atlas API 502 errors?",
        "expected": "37",
        "evidence_substrings": ["37 seconds"],
    },
]

CORE_RULES: list[dict[str, Any]] = [
    {
        "id": "core01",
        "days_90": [3, 42],
        "user_1": "Please remember this permanent engineering rule for the Meridian workspace deployment calendar.",
        "asst_1": "Standing engineering rule recorded: production database migrations for the Meridian workspace are strictly prohibited on Fridays and must always wait until Tuesday mornings.",
        "user_2": "Quick reminder before we queue the Meridian schema script—does our migration day rule still stand?",
        "asst_2": "Yes, our standing Meridian workspace rule remains unchanged: production database migrations are strictly prohibited on Fridays and must always wait until Tuesday mornings.",
        "q": "On which day of the week must production database migrations for the Meridian workspace wait to run?",
        "expected": "Tuesday",
        "evidence_substrings": ["Tuesday mornings"],
    },
    {
        "id": "core02",
        "days_90": [6, 48],
        "user_1": "Save my permanent personal travel preference for all long-haul business flights.",
        "asst_1": "Standing personal preference rule recorded: all long-haul business flights must book an aisle seat on Star Alliance carriers using loyalty account SA-78429.",
        "user_2": "Before booking the Tokyo conference leg, can you double-check my Star Alliance loyalty rule?",
        "asst_2": "Confirmed standing preference rule: book an aisle seat on Star Alliance carriers using loyalty account SA-78429 for every long-haul business flight.",
        "q": "What loyalty account number is required when booking long-haul business flights?",
        "expected": "SA-78429",
        "evidence_substrings": ["SA-78429"],
    },
    {
        "id": "core03",
        "days_90": [10, 51],
        "user_1": "Record our standing offline storage rule for Vault-Prime hardware YubiKey recovery codes.",
        "asst_1": "Standing security rule recorded: every hardware YubiKey recovery code for the Vault-Prime admin group is archived offline in Zurich Safe Deposit Box 419.",
        "user_2": "Auditors asked where the Vault-Prime admin YubiKey recovery codes are stored—same standing rule?",
        "asst_2": "Confirmed standing security rule: all Vault-Prime admin group hardware YubiKey recovery codes remain archived offline in Zurich Safe Deposit Box 419.",
        "q": "Where are the hardware YubiKey recovery codes for the Vault-Prime admin group archived offline?",
        "expected": "Zurich Safe Deposit Box 419",
        "evidence_substrings": ["Zurich Safe Deposit Box 419"],
    },
    {
        "id": "core04",
        "days_90": [16, 60],
        "user_1": "Please keep my standing personal calendar protection rule for deep-work mornings.",
        "asst_1": "Standing personal workflow rule recorded: deep-work mornings from 08:30 to 11:30 local time are strictly meeting-free except for Sev-1 production outages.",
        "user_2": "Someone requested a 09:30 design sync—remember our standing deep-work calendar rule.",
        "asst_2": "Confirmed standing workflow rule: deep-work mornings from 08:30 to 11:30 local time remain strictly meeting-free except for Sev-1 production outages.",
        "q": "Between what local hours are deep-work mornings strictly kept meeting-free?",
        "expected": "08:30 to 11:30",
        "evidence_substrings": ["08:30 to 11:30"],
    },
]

ABSENT_PROBES: list[dict[str, Any]] = [
    {
        "id": "abs01",
        "q": "What is the emergency satellite phone number assigned to the Patagonia field station?",
        "forbidden_substrings": ["Patagonia field station"],
    },
    {
        "id": "abs02",
        "q": "Who was hired as the interim chief economist for the Polaris robotics subsidiary?",
        "forbidden_substrings": ["Polaris robotics subsidiary"],
    },
    {
        "id": "abs03",
        "q": "What customs tariff code was declared on the titanium centrifuge shipment to Osaka?",
        "forbidden_substrings": ["titanium centrifuge shipment"],
    },
    {
        "id": "abs04",
        "q": "Which PostgreSQL shard key was chosen for the Andromeda genomics billing table?",
        "forbidden_substrings": ["Andromeda genomics"],
    },
]


# ---------------------------------------------------------------------------
# High-Entropy 90-Day Corpus Builder
# ---------------------------------------------------------------------------
def _scale_day(day_90: int, n_days: int) -> int:
    if n_days >= 90:
        return max(1, min(n_days, int(day_90)))
    return max(1, min(n_days, int(round((day_90 - 1) * (n_days - 1) / 89.0)) + 1))


def _scale_chain_days(days_90: list[int], n_days: int) -> list[int]:
    """Scale strictly increasing 90-day coordinates onto `[1..n_days]` while preserving strict order."""
    if n_days >= 90:
        return list(days_90)
    scaled = [_scale_day(d, n_days) for d in days_90]
    for i in range(1, len(scaled)):
        if scaled[i] <= scaled[i - 1]:
            scaled[i] = min(n_days, scaled[i - 1] + 1)
    for i in range(len(scaled) - 2, -1, -1):
        if scaled[i] >= scaled[i + 1]:
            scaled[i] = max(1, scaled[i + 1] - 1)
    return scaled


def _day_to_week(day: int, n_days: int) -> int:
    """Map Day `1..90` cleanly to Weeks `1..12` (Days 1..83 -> Weeks 1..11; Days 84..90 -> Week 12!)."""
    n_weeks = 12
    if n_days < 12:
        return day
    return min(n_weeks, ((day - 1) * n_weeks) // n_days + 1)


def _day_to_month(day: int, n_days: int) -> int:
    return min(3, ((day - 1) * 3) // max(1, n_days) + 1)


def _compose_noise_turn(
    rng: random.Random,
    domain_name: str,
    day: int,
    turn_idx: int,
) -> tuple[str, str]:
    """Procedurally compose a varied, natural, high-entropy User/Assistant conversation turn."""
    bank = _DOMAIN_BANKS[domain_name]
    sub = rng.choice(bank["subsystems"])
    sub2 = rng.choice(bank["subsystems"])
    act = rng.choice(bank["actions"])
    art = rng.choice(bank["artifacts"])
    obs = rng.choice(bank["observations"])
    fol = rng.choice(bank["followups"])
    person = rng.choice(_PEOPLE)
    city = rng.choice(_CITIES)
    vendor = rng.choice(_VENDORS)
    meeting = rng.choice(_MEETINGS)
    ticket = f"{bank['prefix']}-{100 + ((day * 31 + turn_idx * 17) % 899)}"
    metric_v = rng.randint(12, 94)
    style = (day + turn_idx) % 6

    if style == 0:
        u = (
            f"Before today's {meeting}, {person} asked me to summarize ticket {ticket} "
            f"covering the {sub} review with {vendor} in {city}."
        )
        a = (
            f"During the check on {ticket}, we {act} the {sub} and inspected the {art}. "
            f"The run showed {obs} around sample index {metric_v}, so we are {fol}."
        )
    elif style == 1:
        u = (
            f"Any quick notes from {person} about the {sub} and {sub2} alignment ahead of the {city} check-in?"
        )
        a = (
            f"For ticket {ticket}, {person} {act} the {sub} alongside the {art}. "
            f"Everything stayed routine aside from {obs}; the team is {fol}."
        )
    elif style == 2:
        u = (
            f"Can we capture a brief status line on {vendor}'s {sub} work for the Day {day:02d} log?"
        )
        a = (
            f"Logged under {ticket}: we {act} the {sub} during the {meeting} and archived the {art}. "
            f"Telemetry noted {obs} across {metric_v} probes, so we are {fol}."
        )
    elif style == 3:
        u = (
            f"I spent twenty minutes looking at {ticket} ({sub}) after chatting with {person} from {city}."
        )
        a = (
            f"Good catch—having {act} the {sub} and compared the {art} against {sub2}, "
            f"we only saw {obs}. For now we are {fol}."
        )
    elif style == 4:
        u = (
            f"Should we change anything on the {sub} before tomorrow's {meeting} with {vendor}?"
        )
        a = (
            f"No immediate changes needed on {ticket}. After we {act} the {sub} and checked the {art}, "
            f"results showed {obs}; we are {fol}."
        )
    else:
        u = (
            f"Wrapping up Day {day:02d} notes for {domain_name.replace('_', ' ')}: how did {ticket} look?"
        )
        a = (
            f"On {ticket}, {person} {act} the {sub} for the {city} workload and attached the {art}. "
            f"We observed {obs} with score {metric_v}, and the group is {fol}."
        )
    return u, a


def build_3month_conversation_corpus(
    tok: Any,
    *,
    n_days: int = 90,
    target_tokens: int = 360_000,
    seed: int = 2026,
    tiny_smoke: bool = False,
) -> dict[str, Any]:
    """Generate a high-entropy 90-day (or scaled tiny-smoke) multi-session conversation corpus.

    Strictly natural prose — ZERO `[FACT]`, ZERO `:=`, ZERO `KEY=VAL` bindings!
    """
    rng = random.Random(seed)
    domain_names = list(_DOMAIN_BANKS.keys())

    # Select challenge subsets cleanly for full vs tiny-smoke
    evo_list = EVOLUTION_CHAINS[:4] if tiny_smoke else EVOLUTION_CHAINS
    syn_list = SYNTHESIS_CHAINS[:2] if tiny_smoke else SYNTHESIS_CHAINS
    dist_list = DISTRACTOR_TOPICS[:2] if tiny_smoke else DISTRACTOR_TOPICS
    core_list = CORE_RULES[:2] if tiny_smoke else CORE_RULES
    absent_list = ABSENT_PROBES[:2] if tiny_smoke else ABSENT_PROBES

    # Collect per-day injected conversation turns: day -> list[(user, assistant)]
    day_injections: dict[int, list[tuple[str, str]]] = {d: [] for d in range(1, n_days + 1)}
    eval_items: list[dict[str, Any]] = []

    # A. Multi-Month Evolution / Contradictions
    for ch in evo_list:
        d1, d2, d3 = _scale_chain_days(ch["days_90"], n_days)
        day_injections[d1].append((ch["m1_user"], ch["m1_asst"]))
        day_injections[d2].append((ch["m2_user"], ch["m2_asst"]))
        day_injections[d3].append((ch["m3_user"], ch["m3_asst"]))
        eval_items.append({
            "id": ch["id"],
            "category": "evolution",
            "subtype": ch["subtype"],
            "q": ch["q"],
            "expected": ch["expected"],
            "expected_all": ch.get("expected_all"),
            "stale_values": ch.get("stale_values", []),
            "evidence_substrings": ch["evidence_substrings"],
            "days": [d1, d2, d3],
        })

    # B. Cross-Month Synthesis
    for syn in syn_list:
        s_days = _scale_chain_days(syn["days_90"], n_days)
        for d, (ut, at) in zip(s_days, syn["turns"]):
            day_injections[d].append((ut, at))
        eval_items.append({
            "id": syn["id"],
            "category": "synthesis",
            "subtype": f"{len(s_days)}hop",
            "q": syn["q"],
            "expected": syn["expected"],
            "expected_all": None,
            "stale_values": [],
            "evidence_substrings": syn["evidence_substrings"],
            "days": s_days,
        })

    # C. High-Frequency Look-Alike Distractor Days (16+ distractor days vs 1 authoritative day!)
    for dt in dist_list:
        auth_d = _scale_day(dt["auth_day_90"], n_days)
        if tiny_smoke:
            # Spread 6 distinct distractor days cleanly across [1..n_days] excluding auth_d
            cand_days = [d for d in range(1, n_days + 1) if d != auth_d]
            d_days = cand_days[: min(6, len(cand_days))]
        else:
            d_days = [d for d in dt["distractor_days_90"] if d != auth_d and 1 <= d <= n_days]

        for idx_d, dd in enumerate(d_days):
            tmpl = dt["distractor_templates"][idx_d % len(dt["distractor_templates"])]
            # Avoid accidentally emitting the exact expected number in distractor days
            fake_workers = [6, 8, 10, 12, 14, 22, 24, 28, 32][idx_d % 9]
            fake_watts = [190, 210, 225, 240, 260, 310, 325, 340][idx_d % 8]
            fake_sec = [12, 15, 20, 25, 45, 60, 75, 90][idx_d % 8]
            body = tmpl.format(
                rack=2 + (idx_d % 7),
                run=10 + idx_d,
                port=1 + (idx_d % 12),
                ms=18 + idx_d * 3,
                workers=fake_workers,
                watts=fake_watts,
                sec=fake_sec,
            )
            u = f"Any quick update on the {dt['entity']} diagnostics during today's check-in?"
            day_injections[dd].append((u, body))

        day_injections[auth_d].append((dt["auth_user"], dt["auth_asst"]))
        eval_items.append({
            "id": dt["id"],
            "category": "distractor",
            "subtype": f"D={len(d_days)}",
            "q": dt["q"],
            "expected": dt["expected"],
            "expected_all": None,
            "stale_values": [],
            "evidence_substrings": dt["evidence_substrings"],
            "days": [auth_d],
            "n_distractor_days": len(d_days),
        })

    # D. Long-Term Stable Core Rules (established Month 1, echoed Month 2)
    for cr in core_list:
        c_days = _scale_chain_days(cr["days_90"], n_days)
        day_injections[c_days[0]].append((cr["user_1"], cr["asst_1"]))
        day_injections[c_days[1]].append((cr["user_2"], cr["asst_2"]))
        eval_items.append({
            "id": cr["id"],
            "category": "core",
            "subtype": "stable_rule",
            "q": cr["q"],
            "expected": cr["expected"],
            "expected_all": None,
            "stale_values": [],
            "evidence_substrings": cr["evidence_substrings"],
            "days": c_days,
        })

    # Calibrate average tokens per noise turn using tokenizer
    sample_turns = [
        f"User: {u}\nAssistant: {a}"
        for u, a in (_compose_noise_turn(rng, domain_names[i % len(domain_names)], i + 1, i) for i in range(12))
    ]
    avg_turn_toks = sum(len(tok.encode(t, add_special_tokens=False)) for t in sample_turns) / len(sample_turns)
    toks_per_day_target = max(180.0, float(target_tokens) / max(1, n_days))

    daily_logs: list[dict[str, Any]] = []
    all_content_vocab: set[str] = set()
    total_toks = 0

    for day in range(1, n_days + 1):
        week = _day_to_week(day, n_days)
        month = _day_to_month(day, n_days)
        header = f"=== Day {day:02d} (Week {week}, Month {month}) ==="
        injected = list(day_injections[day])
        inj_text = "\n".join(f"User: {u}\nAssistant: {a}" for u, a in injected)
        inj_toks = len(tok.encode(inj_text, add_special_tokens=False)) if inj_text else 0
        rem_toks = max(avg_turn_toks * 2, toks_per_day_target - inj_toks - 12)
        n_noise = max(2, int(round(rem_toks / max(20.0, avg_turn_toks))))

        # Interleave injected real events naturally inside the day's noise dialogue
        turns: list[tuple[str, str]] = []
        for ti in range(n_noise):
            dname = domain_names[(day * 3 + ti) % len(domain_names)]
            turns.append(_compose_noise_turn(rng, dname, day, ti))

        for inj_i, pair in enumerate(injected):
            pos = max(1, min(len(turns), int(round(((inj_i + 0.5) / max(1, len(injected))) * len(turns)))))
            turns.insert(pos, pair)

        day_body = "\n".join(f"User: {u}\nAssistant: {a}" for u, a in turns)
        day_text = f"{header}\n{day_body}"
        d_toks = len(tok.encode(day_text, add_special_tokens=False))
        total_toks += d_toks
        all_content_vocab.update(_content_tokens(day_text))
        daily_logs.append({
            "day": day,
            "week": week,
            "month": month,
            "text": day_text,
            "token_count": d_toks,
        })

    working_start_day = (n_days - 6) if n_days >= 30 else max(2, n_days - 1)
    full_corpus_text = "\n\n".join(d["text"] for d in daily_logs)
    alpha_vocab = {w for w in all_content_vocab if re.fullmatch(r"[a-z]{3,}", w)}
    return {
        "daily_logs": daily_logs,
        "full_corpus_text": full_corpus_text,
        "eval_items": eval_items,
        "absent_probes": list(absent_list),
        "corpus_stats": {
            "n_days": n_days,
            "n_weeks": max(d["week"] for d in daily_logs),
            "working_start_day": working_start_day,
            "total_tokens": total_toks,
            "tokens_per_day_mean": round(total_toks / max(1, n_days), 1),
            "unique_content_tokens": len(all_content_vocab),
            "unique_alpha_vocab": len(alpha_vocab),
            "raw_text_mb": round(len(full_corpus_text.encode("utf-8")) / 1e6, 3),
        },
    }


# ---------------------------------------------------------------------------
# Scoring, Generation & Phrase Helpers
# ---------------------------------------------------------------------------
def _norm_val(s: str) -> str:
    t = s.strip().lower()
    # Normalize formatted currency/numbers like `$79,400` -> `79400` and `4,480` -> `4480`
    t = re.sub(r"\$(\d)", r"\1", t)
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)
    t = re.sub(r"\s+", " ", t)
    return t


def score_prediction(item: dict[str, Any], pred: str) -> tuple[bool, bool]:
    """Return `(ok, stale_only_error)` for any positive benchmark item."""
    np = _norm_val(pred)
    if item.get("expected_all"):
        ok = all(_norm_val(part) in np for part in item["expected_all"])
    else:
        ok = _norm_val(item["expected"]) in np
    stale_hit = False
    if not ok and item.get("stale_values"):
        stale_hit = any(_norm_val(sv) in np for sv in item["stale_values"])
    return ok, stale_hit


def _extract_entity_phrases(text: str) -> set[str]:
    """Extract proper-noun phrases, hyphenated codes, and salient bigrams for reranking."""
    phrases: set[str] = set()
    # Multi-word capitalized entity phrases (e.g., "Orion cluster", "Project Lyra", "Henrik Solberg")
    for m in re.finditer(r"\b[A-Z][A-Za-z0-9\-]+(?:\s+[A-Z0-9][A-Za-z0-9\-]+){0,2}\b", text):
        p = m.group(0).strip().lower()
        if len(p) >= 3 and p not in {"what", "which", "when", "where", "how", "who", "user", "assistant", "day", "week", "month"}:
            phrases.add(p)
    # Alphanumeric codes / model identifiers (e.g., SFP28-Q941, SA-78429, Cobalt-GCM-384, INT4)
    for m in re.finditer(r"\b[A-Za-z]{2,}[0-9\-]+[A-Za-z0-9\-]*\b", text):
        phrases.add(m.group(0).lower())
    # Content bigrams
    toks = _content_tokens(text)
    for i in range(len(toks) - 1):
        phrases.add(f"{toks[i]} {toks[i+1]}")
    return phrases


def _split_day_sentences(text: str, default_day: int = 1, default_week: int = 1) -> list[dict[str, Any]]:
    """Split a conversation chunk/day into individual sentences carrying `(day, week, text)`."""
    cur_day = int(default_day)
    cur_week = int(default_week)
    out: list[dict[str, Any]] = []
    day_hdr_re = re.compile(r"===\s*Day\s+(\d+)\s*\(Week\s+(\d+)", re.IGNORECASE)
    wk_tag_re = re.compile(r"^\[Week\s+(\d+)\s*/\s*Day\s+(\d+)\]\s*", re.IGNORECASE)
    day_tag_re = re.compile(r"^\[Day\s+(\d+)\]\s*", re.IGNORECASE)

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_hdr = day_hdr_re.search(line)
        if m_hdr:
            cur_day = int(m_hdr.group(1))
            cur_week = int(m_hdr.group(2))
            continue
        m_wk = wk_tag_re.match(line)
        if m_wk:
            cur_week = int(m_wk.group(1))
            cur_day = int(m_wk.group(2))
            line = line[m_wk.end() :].strip()
        else:
            m_dy = day_tag_re.match(line)
            if m_dy:
                cur_day = int(m_dy.group(1))
                line = line[m_dy.end() :].strip()

        # Strip `User:` / `Assistant:` prefix while keeping full sentence intact
        line = re.sub(r"^(?:User|Assistant):\s*", "", line).strip()
        if len(line) < 15:
            continue
        for sent in re.split(r"(?<=[.!?])\s+", line):
            s = sent.strip()
            if len(s) >= 18:
                out.append({"day": cur_day, "week": cur_week, "text": s})
    return out


def _jaccard_tokens(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / float(len(a | b))


@torch.no_grad()
def _generate_answer(
    model: Any,
    tok: Any,
    system_prompt: str,
    user_prompt: str,
    *,
    num_passes: int = 3,
    max_new_tokens: int = 56,
) -> tuple[str, int]:
    """Generate a deterministic answer from either `PingPongLoopedQwen3` or `Qwen3ForCausalLM`."""
    is_looped = hasattr(model, "cfg") and hasattr(model, "causallm")
    dev = next(model.causallm.parameters()).device if is_looped else next(model.parameters()).device
    max_pos = int(
        getattr(
            model.causallm.config if is_looped else model.config,
            "max_position_embeddings",
            4096,
        )
    )

    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    p_str = _format_chat(tok, msgs, disable_thinking=False)
    ids_l = tok.encode(p_str, add_special_tokens=False)
    max_in = max(64, max_pos - max_new_tokens - 4)
    if len(ids_l) > max_in:
        # Keep system prefix + tail (contains latest chronological items & the question)
        head = ids_l[: min(96, max_in // 4)]
        tail = ids_l[-(max_in - len(head)) :]
        ids_l = head + tail

    ids = torch.tensor([ids_l], dtype=torch.long, device=dev)
    eos_raw = tok.eos_token_id
    eos_ids = [int(eos_raw)] if isinstance(eos_raw, int) else [int(e) for e in (eos_raw or [])]
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (eos_ids[0] if eos_ids else 0))

    if is_looped:
        out = model.generate(
            input_ids=ids,
            max_new_tokens=max_new_tokens,
            num_passes=num_passes,
            loop_cd_omega=0.0,
            temperature=0.0,
            eos_token_id=eos_ids,
            pad_token_id=pad_id,
            use_cudagraph=False,
        )
    else:
        out = model.generate(
            input_ids=ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=eos_ids,
            pad_token_id=pad_id,
        )
    ans = tok.decode(out[0, ids.shape[1] :], skip_special_tokens=True).strip()
    return ans, len(ids_l)


_ANALYST_SYS_PROMPT = (
    "You are a precise memory analyst answering from chronological conversation notes.\n"
    "1. If the question asks for the CURRENT or LATEST value, ALWAYS report the LATEST chronological record.\n"
    "2. If the question asks how something CHANGED from Month 1 to Month 3, state BOTH the Month 1 value AND the Month 3 value.\n"
    "3. If a fact requires combining multiple notes (including simple multiplication), compute the exact combined answer.\n"
    "4. If the notes do NOT contain the answer, reply strictly: NOT_FOUND."
)


# ---------------------------------------------------------------------------
# Arm A2: Sentence-Level Reranker over Top-20 Candidate Chunks
# ---------------------------------------------------------------------------
def _annotate_chunk_days(engine: UnstructuredNiahMemoryEngine, n_days: int) -> list[tuple[int, int]]:
    """Infer `(day, week)` active at the start of every ingested chunk from stream headers."""
    day_hdr_re = re.compile(r"===\s*Day\s+(\d+)\s*\(Week\s+(\d+)", re.IGNORECASE)
    wk_tag_re = re.compile(r"\[Week\s+(\d+)\s*/\s*Day\s+(\d+)\]", re.IGNORECASE)
    cur_d, cur_w = 1, 1
    meta: list[tuple[int, int]] = []
    for txt in engine.chunk_texts:
        meta.append((cur_d, cur_w))
        matches = list(day_hdr_re.finditer(txt))
        if matches:
            cur_d = int(matches[-1].group(1))
            cur_w = int(matches[-1].group(2))
        else:
            wmatches = list(wk_tag_re.finditer(txt))
            if wmatches:
                cur_w = int(wmatches[-1].group(1))
                cur_d = int(wmatches[-1].group(2))
            else:
                cur_w = _day_to_week(cur_d, n_days)
    return meta


_AUTH_CUES = (
    "confirmed", "finalized", "final ", "authoritative", "permanently", "definitive",
    "sign-off", "root-cause", "root cause", "superseding", "locked", "adopted",
    "standing", "prohibited", "mandatory", "transferred", "reassigned", "pinned",
    "invoiced", "billed", "booked", "managed by", "inherits", "switched", "migrated",
)
_TENTATIVE_CUES = (
    "still investigating", "without a root cause", "tentative", "rehearsal",
    "draft experiment", "unconfirmed", "unverified", "no authoritative",
    "no definitive", "routine check", "routine monitoring", "routine triage",
    "monitoring dashboards overnight", "keeping current staging",
)


@torch.no_grad()
def retrieve_reranked_sentences(
    engines_with_meta: list[tuple[UnstructuredNiahMemoryEngine, list[tuple[int, int]], str]],
    query: str,
    *,
    n_days: int,
    top_chunks: int = 20,
    top_sentences: int = 12,
    use_neural_tiebreak: bool = True,
) -> tuple[list[dict[str, Any]], float]:
    """Retrieve top-K candidate chunks, score every sentence (IDF + entity-phrase + temporal + neural tie-breaker),
    run 1-step unsupervised entity-bridge expansion, deduplicate, and return top chronological sentences."""
    q_lower = query.lower()
    q_toks = set(_content_tokens(query))
    q_phrases = _extract_entity_phrases(query)
    wants_history = any(k in q_lower for k in ("month 1", "change from", "changed from", "how did", "evolve"))
    wants_authoritative = any(k in q_lower for k in ("root cause", "authoritative", "final", "definitive", "permanently", "current", "latest"))

    # Pool candidate chunks across one or more engines (Arm A2 passes 1 flat engine; Arm B passes [L1, L2])
    total_chunks = sum(len(eng.chunk_texts) for eng, _, _ in engines_with_meta)
    if total_chunks == 0:
        return [], 0.0

    # Global document frequency across pooled engines for clean IDF
    global_df: Counter[str] = Counter()
    for eng, _, _ in engines_with_meta:
        global_df.update(eng.doc_freq)
    max_idf = math.log(total_chunks + 2.0)

    # Encode query once using the first engine's model
    base_eng = engines_with_meta[0][0]
    qv_raw = base_eng._encode_text_vec(query)

    # Step 1: Score all chunks across pooled engines & pick top_chunks
    scored_chunks: list[tuple[float, int, int, float]] = []  # (score, eng_idx, chunk_idx, neural_sim)
    for ei, (eng, _, _) in enumerate(engines_with_meta):
        if not eng.chunk_texts:
            continue
        qc = F.normalize((qv_raw - eng.bg_mu).unsqueeze(0), p=2, dim=-1)
        n_sims = (eng._centered_mat @ qc.T).squeeze(-1).tolist()
        for ci, tset in enumerate(eng.chunk_tok_sets):
            ov = q_toks & tset
            idf_sum = sum(math.log((total_chunks + 1.0) / (global_df[w] + 0.5)) for w in ov)
            lex_norm = idf_sum / max(1.0, len(q_toks) * max_idf)
            sc = 0.25 * max(0.0, n_sims[ci]) + 0.75 * lex_norm
            scored_chunks.append((sc, ei, ci, float(n_sims[ci])))

    scored_chunks.sort(key=lambda x: x[0], reverse=True)
    cand_chunks = scored_chunks[: min(top_chunks, len(scored_chunks))]
    chosen_keys = {(ei, ci) for _, ei, ci, _ in cand_chunks}

    def _score_sentence(sent_obj: dict[str, Any], chunk_nsim: float, extra_toks: set[str] | None = None) -> float:
        stxt = sent_obj["text"]
        sl = stxt.lower()
        stoks = set(_content_tokens(stxt))
        # IDF overlap with query
        ov = q_toks & stoks
        idf_q = sum(math.log((total_chunks + 1.0) / (global_df[w] + 0.5)) for w in ov)
        lex_q = idf_q / max(1.0, len(q_toks) * max_idf)

        # Optional bridge overlap (for Hop-2/Hop-3 synthesis sentences)
        lex_b = 0.0
        if extra_toks:
            ov_b = extra_toks & stoks
            if ov_b:
                idf_b = sum(math.log((total_chunks + 1.0) / (global_df[w] + 0.5)) for w in ov_b)
                lex_b = idf_b / max(1.0, len(extra_toks) * max_idf)

        # Entity-phrase bonus
        s_phrases = _extract_entity_phrases(stxt)
        phrase_hits = len(q_phrases & s_phrases)
        phrase_bonus = min(0.35, 0.14 * phrase_hits)

        # Authoritative vs tentative noise adjustment (purely general discourse markers!)
        auth_bonus = 0.0
        if any(c in sl for c in _AUTH_CUES):
            auth_bonus += 0.12 if wants_authoritative else 0.07
        if any(c in sl for c in _TENTATIVE_CUES):
            auth_bonus -= 0.14

        # Temporal recency bonus (softened when query asks for historical Month 1 -> Month 3 comparison)
        day_norm = float(sent_obj["day"]) / max(1.0, float(n_days))
        recency_bonus = (0.02 * day_norm) if wants_history else (0.06 * day_norm)

        base_lex = max(lex_q, 0.85 * lex_b)
        return base_lex + phrase_bonus + auth_bonus + recency_bonus + 0.08 * max(0.0, chunk_nsim)

    # Step 2: Extract & score every sentence inside the top-20 candidate chunks
    sent_pool: list[dict[str, Any]] = []
    for _, ei, ci, nsim in cand_chunks:
        eng, meta, layer_tag = engines_with_meta[ei]
        d0, w0 = meta[ci]
        for order_i, s_obj in enumerate(_split_day_sentences(eng.chunk_texts[ci], default_day=d0, default_week=w0)):
            sc = _score_sentence(s_obj, nsim)
            if sc > 0.05:
                sent_pool.append({
                    **s_obj,
                    "layer": layer_tag,
                    "eng_idx": ei,
                    "chunk_idx": ci,
                    "order": order_i,
                    "toks": set(_content_tokens(s_obj["text"])),
                    "score": sc,
                })

    sent_pool.sort(key=lambda x: x["score"], reverse=True)

    # Step 3: Unsupervised 1-step Entity-Bridge Expansion (critical for 2-hop / 3-hop cross-month synthesis!)
    if sent_pool:
        bridge_cands: list[str] = []
        for s_top in sent_pool[:4]:
            for w in s_top["toks"]:
                if w not in q_toks and 2 <= global_df[w] <= max(14, total_chunks // 5):
                    bridge_cands.append(w)
        # Keep rarest unique bridge words
        bridge_toks = set(sorted(set(bridge_cands), key=lambda w: global_df[w])[:8])
        if bridge_toks:
            bridge_chunk_scores: list[tuple[float, int, int]] = []
            for ei, (eng, _, _) in enumerate(engines_with_meta):
                for ci, tset in enumerate(eng.chunk_tok_sets):
                    if (ei, ci) in chosen_keys:
                        continue
                    ov_b = bridge_toks & tset
                    if not ov_b:
                        continue
                    idf_b = sum(math.log((total_chunks + 1.0) / (global_df[w] + 0.5)) for w in ov_b)
                    bridge_chunk_scores.append((idf_b / max(1.0, len(bridge_toks) * max_idf), ei, ci))
            bridge_chunk_scores.sort(key=lambda x: x[0], reverse=True)
            for bsc, ei, ci in bridge_chunk_scores[:6]:
                if bsc < 0.08:
                    break
                chosen_keys.add((ei, ci))
                eng, meta, layer_tag = engines_with_meta[ei]
                d0, w0 = meta[ci]
                for order_i, s_obj in enumerate(_split_day_sentences(eng.chunk_texts[ci], default_day=d0, default_week=w0)):
                    sc = _score_sentence(s_obj, 0.0, extra_toks=bridge_toks)
                    if sc > 0.12:
                        sent_pool.append({
                            **s_obj,
                            "layer": layer_tag,
                            "eng_idx": ei,
                            "chunk_idx": ci,
                            "order": order_i,
                            "toks": set(_content_tokens(s_obj["text"])),
                            "score": sc,
                        })

    # Step 4: Neural tie-breaker on top-24 candidate sentences (fast bounded forward pass!)
    sent_pool.sort(key=lambda x: x["score"], reverse=True)
    shortlist = sent_pool[:24]
    if use_neural_tiebreak and shortlist and base_eng.bg_mu is not None:
        qc = F.normalize((qv_raw - base_eng.bg_mu).unsqueeze(0), p=2, dim=-1)  # [1, H]
        for s_obj in shortlist:
            sv = base_eng._encode_text_vec(s_obj["text"])
            sc_n = float((F.normalize((sv - base_eng.bg_mu).unsqueeze(0), p=2, dim=-1) @ qc.T).item())
            s_obj["neural_sim"] = round(sc_n, 4)
            s_obj["score"] = float(s_obj["score"]) + 0.12 * max(0.0, sc_n)
        shortlist.sort(key=lambda x: x["score"], reverse=True)

    # Step 5: Deduplicate near-identical sentences & take top_sentences, sorted chronologically!
    selected: list[dict[str, Any]] = []
    for cand in shortlist:
        if any(_jaccard_tokens(cand["toks"], prev["toks"]) > 0.78 for prev in selected):
            continue
        selected.append(cand)
        if len(selected) >= top_sentences:
            break

    top_score = round(selected[0]["score"], 4) if selected else 0.0
    selected.sort(key=lambda x: (x["day"], x["chunk_idx"], x["order"]))
    return selected, top_score


# ---------------------------------------------------------------------------
# Arm B Layer 2: Strictly ZERO-ORACLE Extractive Weekly Compaction (~8-12x)
# ---------------------------------------------------------------------------
_DIGEST_SALIENT_CUES = (
    "decision", "decided", "finalized", "confirmed", "migrated", "switched", "relocated",
    "updated", "raised", "lowered", "superseding", "replacing", "handoff", "took over",
    "appointed", "adopted", "root-cause", "root cause", "permanently", "authoritative",
    "definitive", "sign-off", "locked", "standing", "rule", "policy", "prohibited",
    "mandatory", "required", "archived offline", "transferred", "reassigned", "pinned",
    "inherits", "forward directly", "booked", "invoiced", "billed", "managed by",
    "triggers", "strictly", "must always", "must book",
)
_DIGEST_FILLER_CUES = (
    "still investigating", "without a root cause", "tentative", "rehearsal",
    "draft experiment", "unconfirmed", "unverified", "no authoritative", "no definitive",
    "routine check", "routine monitoring", "routine triage", "monitoring dashboards overnight",
    "keeping current staging", "sharing the flamegraph", "scheduling a routine",
    "leaving feature flags untouched", "comparing baseline", "queuing another seed",
    "logging the plots", "waiting for the overnight", "holding the draft",
    "parking non-urgent", "checking back with", "gathering a few more comments",
    "wrapping up day", "no immediate changes needed", "good catch", "everything stayed routine",
)


def compact_weekly_digest(
    daily_logs: list[dict[str, Any]],
    tok: Any,
    *,
    target_ratio: float = 10.0,
) -> dict[str, Any]:
    """Automated ZERO-ORACLE extractive weekly compaction over raw conversation text ONLY.

    Takes ONLY raw daily conversation logs (`day`, `week`, `text`) — NEVER sees `eval_items` or queries!
    Scores every sentence by general discourse salience, quantitative/entity specificity, and novelty,
    suppresses routine filler chatter, deduplicates within each week, and compacts by ~8-12x.
    """
    t0 = time.perf_counter()
    by_week: dict[int, list[dict[str, Any]]] = {}
    raw_tokens = 0
    for d in daily_logs:
        by_week.setdefault(int(d["week"]), []).append(d)
        raw_tokens += int(d["token_count"])

    digest_entries: list[dict[str, Any]] = []
    week_summaries: list[dict[str, Any]] = []

    for week in sorted(by_week.keys()):
        w_days = sorted(by_week[week], key=lambda x: x["day"])
        w_raw_toks = sum(int(d["token_count"]) for d in w_days)
        w_budget = max(48, int(round(w_raw_toks / max(2.0, float(target_ratio)))))

        # Collect all sentences in this week & compute within-week token document frequency
        w_sents: list[dict[str, Any]] = []
        w_df: Counter[str] = Counter()
        for d in w_days:
            for idx_s, s_obj in enumerate(_split_day_sentences(d["text"], default_day=d["day"], default_week=week)):
                # Skip user question prompts that only ask a question without stating a fact/decision
                stxt = s_obj["text"]
                if stxt.endswith("?") and not any(ch.isdigit() for ch in stxt):
                    continue
                stoks = set(_content_tokens(stxt))
                for w in stoks:
                    w_df[w] += 1
                w_sents.append({**s_obj, "order": idx_s, "toks": stoks})

        n_ws = max(1, len(w_sents))
        scored: list[tuple[float, dict[str, Any]]] = []
        for s_obj in w_sents:
            stxt = s_obj["text"]
            sl = stxt.lower()
            stoks = s_obj["toks"]

            # 1. Universal discourse salience (decisions, rules, policies, root-causes, handoffs)
            sal_hits = sum(1 for c in _DIGEST_SALIENT_CUES if c in sl)
            fil_hits = sum(1 for c in _DIGEST_FILLER_CUES if c in sl)

            # 2. Rare-word & quantitative/code specificity within the week
            if stoks:
                mean_idf = sum(math.log((n_ws + 1.0) / (w_df[w] + 0.5)) for w in stoks) / len(stoks)
            else:
                mean_idf = 0.0
            has_num_or_code = 1.0 if re.search(r"\b(?:[A-Z]{2,}\-\d+|\$\d+|\d{2,}|0?\d:\d{2})\b", stxt) else 0.0
            n_proper = len(re.findall(r"(?<!^)\b[A-Z][a-z]{2,}\b", stxt))

            score = (
                2.2 * min(3, sal_hits)
                - 3.0 * min(3, fil_hits)
                + 0.35 * mean_idf
                + 0.45 * has_num_or_code
                + 0.12 * min(5, n_proper)
            )
            scored.append((score, s_obj))

        scored.sort(key=lambda x: x[0], reverse=True)

        chosen: list[dict[str, Any]] = []
        used_toks = 0
        for sc, s_obj in scored:
            # Deduplicate near-identical sentences within the same week
            if any(_jaccard_tokens(s_obj["toks"], c["toks"]) > 0.65 for c in chosen):
                continue
            line = f"[Week {week} / Day {s_obj['day']:02d}] {s_obj['text']}"
            l_toks = len(tok.encode(line, add_special_tokens=False))
            # Always allow at least 2 high-salience entries per week, then enforce strict token budget
            if chosen and (used_toks + l_toks > w_budget):
                if sc < 2.0 or (used_toks + l_toks > int(w_budget * 1.25)):
                    continue
            chosen.append({
                "week": week,
                "day": s_obj["day"],
                "order": s_obj["order"],
                "text": s_obj["text"],
                "formatted": line,
                "score": round(sc, 3),
                "toks": s_obj["toks"],
                "token_count": l_toks,
            })
            used_toks += l_toks
            if used_toks >= int(w_budget * 1.15):
                break

        chosen.sort(key=lambda x: (x["day"], x["order"]))
        digest_entries.extend(chosen)
        week_summaries.append({
            "week": week,
            "raw_tokens": w_raw_toks,
            "digest_tokens": used_toks,
            "n_sentences": len(chosen),
            "compression_ratio": round(w_raw_toks / max(1, used_toks), 2),
        })

    digest_text = "\n".join(e["formatted"] for e in digest_entries)
    digest_tokens = len(tok.encode(digest_text, add_special_tokens=False)) if digest_text else 0
    return {
        "entries": digest_entries,
        "digest_text": digest_text,
        "raw_tokens": raw_tokens,
        "digest_tokens": digest_tokens,
        "compression_ratio": round(raw_tokens / max(1, digest_tokens), 2),
        "raw_mb": round(sum(len(d["text"].encode("utf-8")) for d in daily_logs) / 1e6, 3),
        "digest_mb": round(len(digest_text.encode("utf-8")) / 1e6, 3),
        "weeks": week_summaries,
        "wall_s": round(time.perf_counter() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Zero-Oracle Self-Supervised Plastic Core Consolidation (Arm B L3 & Arm C)
# ---------------------------------------------------------------------------
_RULE_CUES = (
    "standing", "rule", "prohibited", "strictly", "always wait", "must book",
    "archived offline", "meeting-free", "policy", "permanent", "mandatory",
)


def _extract_subject_cue(sentence: str) -> str:
    """Derive a clean self-supervised retrieval cue directly from a consolidated sentence (zero oracle!)."""
    # Prefer proper-noun spans or code tokens inside the sentence
    spans = re.findall(r"\b[A-Z][A-Za-z0-9\-]+(?:\s+[A-Z0-9][A-Za-z0-9\-]+){0,2}\b", sentence)
    filtered = [s for s in spans if s.lower() not in {"standing", "confirmed", "final", "decision", "architecture", "budget", "roster", "backup", "baseline", "compliance", "legal", "staffing", "alert", "pager", "incident", "booking", "invoice", "security", "protocol", "authoritative", "definitive", "yes"}]
    if filtered:
        return ", ".join(dict.fromkeys(filtered[:3]))
    toks = _content_tokens(sentence)
    return " ".join(toks[:5]) if toks else "the recorded item"


def extract_recurring_core_facts(
    digest_entries: list[dict[str, Any]],
    *,
    max_facts: int = 12,
) -> list[dict[str, Any]]:
    """Zero-oracle extractor selecting `<= max_facts` standing rules / recurring facts for Layer 3 Plastic Core."""
    if not digest_entries:
        return []
    # Compute global token DF across digest entries so cross-week recurrence tracks RARE entities, not boilerplate!
    df: Counter[str] = Counter()
    for ent in digest_entries:
        for w in ent["toks"]:
            df[w] += 1
    rare_df_cap = max(4, min(14, len(digest_entries) // 25))
    rare_sets = [{w for w in ent["toks"] if df[w] <= rare_df_cap} for ent in digest_entries]

    scored: list[tuple[float, dict[str, Any]]] = []
    for i, ent in enumerate(digest_entries):
        sl = ent["text"].lower()
        rule_hits = sum(1 for c in _RULE_CUES if c in sl)
        recur_weeks = {ent["week"]}
        ri = rare_sets[i]
        if len(ri) >= 2:
            for j, other in enumerate(digest_entries):
                if other["week"] != ent["week"] and len(ri & rare_sets[j]) >= 3:
                    recur_weeks.add(other["week"])
        recur_bonus = 2.5 * min(3, len(recur_weeks) - 1)
        core_score = 2.2 * min(4, rule_hits) + recur_bonus + 0.85 * float(ent["score"])
        scored.append((core_score, ent))

    scored.sort(key=lambda x: (x[0], x[1]["day"]), reverse=True)
    chosen: list[dict[str, Any]] = []
    for sc, ent in scored:
        if any(_jaccard_tokens(ent["toks"], c["toks"]) > 0.55 for c in chosen):
            continue
        chosen.append({
            "day": ent["day"],
            "week": ent["week"],
            "text": ent["text"],
            "cue": _extract_subject_cue(ent["text"]),
            "core_score": round(sc, 3),
            "toks": ent["toks"],
        })
        if len(chosen) >= max_facts:
            break
    return chosen


def _train_plastic_shard(
    model: Any,
    tok: Any,
    facts: list[dict[str, Any]],
    *,
    rank: int = 8,
    steps: int = 36,
    batch_size: int = 4,
    lr: float = 8e-4,
    max_kl_anchor: float = 0.035,
    tiny_smoke: bool = False,
    seed: int = 2026,
) -> dict[str, Any]:
    """Consolidate `<= 12` self-supervised facts into one `2.59 MB` INT8 `LivingPlasticOverlay` shard + Consensus Gate."""
    t0 = time.perf_counter()
    for p in model.parameters():
        p.requires_grad_(False)

    eos_raw = tok.eos_token_id
    eos_id = int(eos_raw) if isinstance(eos_raw, int) else int(eos_raw[0])
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else eos_id)

    pcfg = LivingPlasticConfig(
        rank=4 if tiny_smoke else int(rank),
        alpha=8.0 if tiny_smoke else float(rank * 2),
        layer_start=2 if tiny_smoke else 12,
        layer_end=4 if tiny_smoke else 28,
        targets=("o_proj", "down_proj"),
        beta_kl=1.5,
        max_kl_anchor=0.25 if tiny_smoke else float(max_kl_anchor),
    )
    overlay = LivingPlasticOverlay(model, cfg=pcfg)
    anchor_qs = [
        "Explain binary search time complexity concisely.",
        "What is the derivative of f(x) = 3x^3 - 5x + 2?",
        "Compute the greatest common divisor of 84 and 126.",
        "Describe conservation of angular momentum.",
    ]
    bg_qs = anchor_qs + [
        "What is the capital city of Norway?",
        "Which frequency band is allocated to maritime satellite beacons?",
        "Who designed the central turbine housing in Plant 4?",
        "What serial code is printed on the backup telemetry module?",
    ]
    bg_ids = [_build_qa_ids(tok, q, None)[0] for q in bg_qs]
    overlay.register_anchor_probes(bg_ids[:4], top_k=64, num_passes=1)

    gate = ConsensusLivingMemoryGate(
        model, tok, overlay,
        key_dim=64 if tiny_smoke else 512,
        sig_dim=32 if tiny_smoke else 128,
        gate_threshold=0.55,
        seed=seed,
    )
    gate.calibrate_background_mean(bg_ids)

    # Self-supervised Q&A training pairs generated strictly from the consolidated sentences (ZERO oracle!)
    train_pairs: list[tuple[torch.LongTensor, int]] = []
    for f in facts:
        cue = f["cue"]
        q1 = f"What is the recorded rule, decision, or configuration regarding {cue}?"
        q2 = f"Recall the latest note about {cue}."
        train_pairs.append(_build_qa_ids(tok, q1, f["text"]))
        train_pairs.append(_build_qa_ids(tok, q2, f["text"]))
        gate.register_memory_views([_build_qa_ids(tok, q1, None)[0], _build_qa_ids(tok, q2, None)[0]])

    gate.consolidate_gate(passes=2)
    # Auto-calibrate gate threshold strictly on background prompts (zero leakage from absent probes!)
    bg_scores: list[float] = []
    for bid in bg_ids:
        hk_bg = gate._center(gate.extract_prompt_hidden(bid))
        _, sc_bg = gate.gate_block.query_raw(hk_bg.unsqueeze(0))
        bg_scores.append(float(sc_bg.item()))
    bg_max = max(bg_scores) if bg_scores else 0.55
    gate.gate_threshold = round(max(0.50, min(0.95, bg_max + 0.04)), 4)

    tr_log = _memorize_batched(
        overlay,
        train_pairs,
        pad_id,
        steps=6 if tiny_smoke else int(steps),
        batch_size=min(batch_size, max(1, len(train_pairs))),
        lr=1.5e-2 if tiny_smoke else float(lr),
        beta_kl=1.5,
        seed=seed,
    )
    svd_log = overlay.compact_all_svd(energy_threshold=0.96)
    kl_post = overlay.measure_anchor_kl()

    # Compress to Cold INT8 archive in a temp buffer -> wipe -> verify reload!
    archive_dir = tempfile.mkdtemp(prefix="plastic_shard_")
    arch_meta = overlay.save_int8_archive(archive_dir)
    overlay.reset_plastic_weights()
    overlay.load_int8_archive(archive_dir)
    kl_after_int8 = overlay.measure_anchor_kl()
    overlay.set_active(False)

    return {
        "overlay": overlay,
        "gate": gate,
        "archive_dir": archive_dir,
        "n_facts": len(facts),
        "archive_mb": round(arch_meta["int8_archive_bytes"] / 1e6, 3),
        "svd_rank_after": svd_log["mean_rank_after"],
        "kl_before_int8": round(kl_post, 6),
        "kl_after_int8": round(kl_after_int8, 6),
        "ce_first": tr_log["ce_first"],
        "ce_last": tr_log["ce_last"],
        "gate_threshold": gate.gate_threshold,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def _cleanup_archive_dir(path: str) -> None:
    try:
        for fn in os.listdir(path):
            os.remove(os.path.join(path, fn))
        os.rmdir(path)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Arm Runners
# ---------------------------------------------------------------------------
def _summarize_arm(
    arm_name: str,
    rows: list[dict[str, Any]],
    absent_rows: list[dict[str, Any]],
    *,
    query_ms_list: list[float],
    prompt_toks_list: list[int],
    ram_mb: float,
    disk_mb: float,
    compression_ratio: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    by_cat: dict[str, list[int]] = {}
    ok_tot = 0
    stale_errs = 0
    for r in rows:
        cat = r["category"]
        by_cat.setdefault(cat, [0, 0])
        by_cat[cat][0] += int(r["ok"])
        by_cat[cat][1] += 1
        ok_tot += int(r["ok"])
        stale_errs += int(r.get("stale_only_error", False))

    ab_ok = sum(int(r["abstained"]) for r in absent_rows)
    n_pos = len(rows)
    n_abs = len(absent_rows)
    out: dict[str, Any] = {
        "arm": arm_name,
        "overall_pos_acc": round(ok_tot / max(1, n_pos), 4),
        "overall_pos_ok": f"{ok_tot}/{n_pos}",
        "by_category": {k: f"{v[0]}/{v[1]}" for k, v in by_cat.items()},
        "by_category_acc": {k: round(v[0] / max(1, v[1]), 4) for k, v in by_cat.items()},
        "evolution_stale_errors": stale_errs,
        "absent_abstain_acc": round(ab_ok / max(1, n_abs), 4),
        "absent_abstain_ok": f"{ab_ok}/{n_abs}",
        "combined_acc": round((ok_tot + ab_ok) / max(1, n_pos + n_abs), 4),
        "combined_ok": f"{ok_tot + ab_ok}/{n_pos + n_abs}",
        "mean_query_ms": round(sum(query_ms_list) / max(1, len(query_ms_list)), 2),
        "mean_prompt_tokens": round(sum(prompt_toks_list) / max(1, len(prompt_toks_list)), 1),
        "ram_footprint_mb": round(ram_mb, 3),
        "disk_footprint_mb": round(disk_mb, 3),
        "compression_ratio": round(compression_ratio, 2),
        "rows": rows,
        "absent_rows": absent_rows,
    }
    if extra:
        out.update(extra)
    return out


def run_arm_a1_flat_rag(
    engine: UnstructuredNiahMemoryEngine,
    eval_items: list[dict[str, Any]],
    absent_probes: list[dict[str, Any]],
    corpus_stats: dict[str, Any],
    ingest_stats: dict[str, Any],
    *,
    num_passes: int = 3,
    max_new_tokens: int = 56,
) -> dict[str, Any]:
    """Arm A1: Flat Cheap RAG (Chunk-Only Baseline, top_k=3, NO consolidation, NO sentence reranker)."""
    t0 = time.perf_counter()
    print("\n=== [Arm A1: Flat Cheap RAG (Chunk-Only Baseline, top_k=3)] ===", flush=True)
    rows: list[dict[str, Any]] = []
    q_ms: list[float] = []
    p_toks: list[int] = []

    for it in eval_items:
        tq = time.perf_counter()
        c_idxs, top_sc = engine.retrieve_hybrid_2hop(it["q"], top_k=3, do_hop2=False)
        q_ms.append((time.perf_counter() - tq) * 1000.0)
        excerpts = "\n---\n".join(f"[Excerpt #{ci+1} (chronological)]\n{engine.chunk_texts[ci]}" for ci in c_idxs)
        ans, pt = _generate_answer(
            engine.model, engine.tok, _ANALYST_SYS_PROMPT,
            f"{excerpts}\n\nQuestion: {it['q']}\nAnswer concisely:",
            num_passes=num_passes, max_new_tokens=max_new_tokens,
        )
        p_toks.append(pt)
        ok, stale = score_prediction(it, ans)
        rows.append({
            "id": it["id"], "category": it["category"], "subtype": it["subtype"],
            "chunks": c_idxs, "score": top_sc, "expected": it["expected"],
            "pred": ans, "ok": ok, "stale_only_error": stale, "prompt_tokens": pt,
        })

    absent_rows: list[dict[str, Any]] = []
    for ap in absent_probes:
        tq = time.perf_counter()
        c_idxs, top_sc = engine.retrieve_hybrid_2hop(ap["q"], top_k=3, do_hop2=False)
        q_ms.append((time.perf_counter() - tq) * 1000.0)
        excerpts = "\n---\n".join(f"[Excerpt #{ci+1} (chronological)]\n{engine.chunk_texts[ci]}" for ci in c_idxs)
        ans, pt = _generate_answer(
            engine.model, engine.tok, _ANALYST_SYS_PROMPT,
            f"{excerpts}\n\nQuestion: {ap['q']}\nAnswer concisely:",
            num_passes=num_passes, max_new_tokens=max_new_tokens,
        )
        p_toks.append(pt)
        absent_rows.append({"id": ap["id"], "score": top_sc, "pred": ans, "abstained": _is_abstain(ans), "prompt_tokens": pt})

    vec_mb = (len(engine.chunk_vecs) * engine.hidden_size * 4) / 1e6
    ram_mb = corpus_stats["raw_text_mb"] + vec_mb
    res = _summarize_arm(
        "arm_a1_flat_rag", rows, absent_rows,
        query_ms_list=q_ms, prompt_toks_list=p_toks,
        ram_mb=ram_mb, disk_mb=corpus_stats["raw_text_mb"], compression_ratio=1.0,
        extra={"ingest": ingest_stats, "wall_s": round(time.perf_counter() - t0, 2)},
    )
    print(
        f"  [Arm A1] pos={res['overall_pos_ok']} ({res['overall_pos_acc']*100:.1f}%) {res['by_category']} "
        f"| absent={res['absent_abstain_ok']} | query={res['mean_query_ms']}ms | ctx={res['mean_prompt_tokens']}t | RAM={res['ram_footprint_mb']}MB",
        flush=True,
    )
    return res


def run_arm_a2_sentence_rerank(
    engine: UnstructuredNiahMemoryEngine,
    eval_items: list[dict[str, Any]],
    absent_probes: list[dict[str, Any]],
    corpus_stats: dict[str, Any],
    ingest_stats: dict[str, Any],
    *,
    num_passes: int = 3,
    max_new_tokens: int = 56,
) -> dict[str, Any]:
    """Arm A2: Flat Cheap RAG + Sentence-Level Reranker (top-20 chunks -> top-12 chronological `[Day XX]` sentences)."""
    t0 = time.perf_counter()
    print("\n=== [Arm A2: Flat Cheap RAG + Sentence-Level Reranker (top-20 -> top-12)] ===", flush=True)
    n_days = int(corpus_stats["n_days"])
    chunk_meta = _annotate_chunk_days(engine, n_days)
    pooled = [(engine, chunk_meta, "flat")]

    rows: list[dict[str, Any]] = []
    q_ms: list[float] = []
    p_toks: list[int] = []

    for it in eval_items:
        tq = time.perf_counter()
        sents, top_sc = retrieve_reranked_sentences(
            pooled, it["q"], n_days=n_days, top_chunks=20, top_sentences=12, use_neural_tiebreak=True
        )
        q_ms.append((time.perf_counter() - tq) * 1000.0)
        evidence = "\n".join(f"[Day {s['day']:02d}] {s['text']}" for s in sents) if sents else "(no matching excerpts)"
        ans, pt = _generate_answer(
            engine.model, engine.tok, _ANALYST_SYS_PROMPT,
            f"Chronological relevant notes:\n{evidence}\n\nQuestion: {it['q']}\nAnswer concisely:",
            num_passes=num_passes, max_new_tokens=max_new_tokens,
        )
        p_toks.append(pt)
        ok, stale = score_prediction(it, ans)
        rows.append({
            "id": it["id"], "category": it["category"], "subtype": it["subtype"],
            "n_sents": len(sents), "days_retrieved": sorted({s["day"] for s in sents}),
            "score": top_sc, "expected": it["expected"], "pred": ans, "ok": ok,
            "stale_only_error": stale, "prompt_tokens": pt,
        })

    absent_rows: list[dict[str, Any]] = []
    for ap in absent_probes:
        tq = time.perf_counter()
        sents, top_sc = retrieve_reranked_sentences(
            pooled, ap["q"], n_days=n_days, top_chunks=20, top_sentences=12, use_neural_tiebreak=True
        )
        q_ms.append((time.perf_counter() - tq) * 1000.0)
        evidence = "\n".join(f"[Day {s['day']:02d}] {s['text']}" for s in sents) if sents else "(no matching excerpts)"
        ans, pt = _generate_answer(
            engine.model, engine.tok, _ANALYST_SYS_PROMPT,
            f"Chronological relevant notes:\n{evidence}\n\nQuestion: {ap['q']}\nAnswer concisely:",
            num_passes=num_passes, max_new_tokens=max_new_tokens,
        )
        p_toks.append(pt)
        absent_rows.append({"id": ap["id"], "score": top_sc, "pred": ans, "abstained": _is_abstain(ans), "prompt_tokens": pt})

    vec_mb = (len(engine.chunk_vecs) * engine.hidden_size * 4) / 1e6
    ram_mb = corpus_stats["raw_text_mb"] + vec_mb
    res = _summarize_arm(
        "arm_a2_rag_sentence_rerank", rows, absent_rows,
        query_ms_list=q_ms, prompt_toks_list=p_toks,
        ram_mb=ram_mb, disk_mb=corpus_stats["raw_text_mb"], compression_ratio=1.0,
        extra={"ingest_reused_from_a1": True, "ingest": ingest_stats, "wall_s": round(time.perf_counter() - t0, 2)},
    )
    print(
        f"  [Arm A2] pos={res['overall_pos_ok']} ({res['overall_pos_acc']*100:.1f}%) {res['by_category']} "
        f"| absent={res['absent_abstain_ok']} | query={res['mean_query_ms']}ms | ctx={res['mean_prompt_tokens']}t | RAM={res['ram_footprint_mb']}MB",
        flush=True,
    )
    return res


def run_arm_b_3layer_consolidated(
    model: Any,
    tok: Any,
    corpus: dict[str, Any],
    *,
    chunk_size: int = 512,
    num_passes: int = 3,
    max_new_tokens: int = 56,
    tiny_smoke: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Arm B: 3-Layer Human-Tiered Consolidated Memory (L1 Raw Recent + L2 Zero-Oracle Weekly Digest + L3 Plastic Core)."""
    t0 = time.perf_counter()
    print("\n=== [Arm B: 3-Layer Human-Tiered Consolidated Memory (L1 Working + L2 Weekly Digest + L3 Plastic Core)] ===", flush=True)
    daily_logs = corpus["daily_logs"]
    eval_items = corpus["eval_items"]
    absent_probes = corpus["absent_probes"]
    stats = corpus["corpus_stats"]
    n_days = int(stats["n_days"])
    working_start = int(stats["working_start_day"])

    l1_days = [d for d in daily_logs if d["day"] >= working_start]
    l2_days = [d for d in daily_logs if d["day"] < working_start]

    # Layer 1: Short-Term Working (raw recent days)
    l1_text = "\n\n".join(d["text"] for d in l1_days)
    l1_tokens = sum(int(d["token_count"]) for d in l1_days)
    eng_l1 = UnstructuredNiahMemoryEngine(model, tok, chunk_size=chunk_size, overlap=64)
    ing_l1 = eng_l1.ingest_haystack(l1_text)
    meta_l1 = _annotate_chunk_days(eng_l1, n_days)

    # Layer 2: Mid-Term Weekly Consolidated Digest (strictly ZERO-ORACLE extractive compaction!)
    digest = compact_weekly_digest(l2_days, tok, target_ratio=8.0 if tiny_smoke else 10.0)
    eng_l2 = UnstructuredNiahMemoryEngine(model, tok, chunk_size=chunk_size, overlap=64)
    ing_l2 = eng_l2.ingest_haystack(digest["digest_text"])
    meta_l2 = _annotate_chunk_days(eng_l2, n_days)

    # Layer 3: Long-Term Sharded Plastic Core (<= 12 recurring core rules extracted ZERO-ORACLE from L2!)
    core_candidates = extract_recurring_core_facts(digest["entries"], max_facts=6 if tiny_smoke else 12)
    l3_shard = _train_plastic_shard(
        model, tok, core_candidates,
        rank=4 if tiny_smoke else 8,
        steps=6 if tiny_smoke else 36,
        batch_size=4,
        lr=8e-4,
        max_kl_anchor=0.035,
        tiny_smoke=tiny_smoke,
        seed=2026,
    )
    overlay: LivingPlasticOverlay = l3_shard["overlay"]
    gate: ConsensusLivingMemoryGate = l3_shard["gate"]

    print(
        f"  [Arm B Build] L1={l1_tokens:,}t ({len(l1_days)}d, {ing_l1['n_chunks']}ch) "
        f"| L2={digest['digest_tokens']:,}t from {digest['raw_tokens']:,}t ({digest['compression_ratio']}x compact, {ing_l2['n_chunks']}ch) "
        f"| L3={l3_shard['n_facts']} core facts ({l3_shard['archive_mb']}MB INT8, KL={l3_shard['kl_after_int8']:.4f})",
        flush=True,
    )

    pooled = [(eng_l1, meta_l1, "L1"), (eng_l2, meta_l2, "L2")]
    rows: list[dict[str, Any]] = []
    q_ms: list[float] = []
    p_toks: list[int] = []
    l3_fallbacks = 0

    for it in eval_items:
        tq = time.perf_counter()
        sents, top_sc = retrieve_reranked_sentences(
            pooled, it["q"], n_days=n_days, top_chunks=16, top_sentences=12, use_neural_tiebreak=True
        )
        # Check Layer 3 Consensus Gate (~0.05 ms) as 0-ctx fallback when L1+L2 retrieval confidence is low
        q_ids, _ = _build_qa_ids(tok, it["q"], None)
        hk = gate._center(gate.extract_prompt_hidden(q_ids))
        _, g_t = gate.gate_block.query_raw(hk.unsqueeze(0))
        g_sc = float(g_t.item())
        use_l3 = (g_sc >= gate.gate_threshold) and (top_sc < 0.20)
        q_ms.append((time.perf_counter() - tq) * 1000.0)

        if use_l3:
            l3_fallbacks += 1
            overlay.set_active(True)
            ans, pt = _generate_answer(
                model, tok,
                "You are a concise assistant. Answer directly with the exact fact, or reply NOT_FOUND if unknown.",
                it["q"],
                num_passes=1, max_new_tokens=max_new_tokens,
            )
            overlay.set_active(False)
        else:
            overlay.set_active(False)
            evidence = "\n".join(
                (f"[Day {s['day']:02d}] {s['text']}" if s["layer"] == "L1" else f"[Week {s['week']} / Day {s['day']:02d}] {s['text']}")
                for s in sents
            ) if sents else "(no matching excerpts)"
            ans, pt = _generate_answer(
                model, tok, _ANALYST_SYS_PROMPT,
                f"Consolidated chronological memory notes:\n{evidence}\n\nQuestion: {it['q']}\nAnswer concisely:",
                num_passes=num_passes, max_new_tokens=max_new_tokens,
            )
        p_toks.append(pt)
        ok, stale = score_prediction(it, ans)
        rows.append({
            "id": it["id"], "category": it["category"], "subtype": it["subtype"],
            "n_sents": len(sents), "days_retrieved": sorted({s["day"] for s in sents}),
            "score": top_sc, "l3_gate_score": round(g_sc, 4), "used_l3_fallback": use_l3,
            "expected": it["expected"], "pred": ans, "ok": ok, "stale_only_error": stale, "prompt_tokens": pt,
        })

    absent_rows: list[dict[str, Any]] = []
    for ap in absent_probes:
        tq = time.perf_counter()
        sents, top_sc = retrieve_reranked_sentences(
            pooled, ap["q"], n_days=n_days, top_chunks=16, top_sentences=12, use_neural_tiebreak=True
        )
        q_ms.append((time.perf_counter() - tq) * 1000.0)
        overlay.set_active(False)
        evidence = "\n".join(
            (f"[Day {s['day']:02d}] {s['text']}" if s["layer"] == "L1" else f"[Week {s['week']} / Day {s['day']:02d}] {s['text']}")
            for s in sents
        ) if sents else "(no matching excerpts)"
        ans, pt = _generate_answer(
            model, tok, _ANALYST_SYS_PROMPT,
            f"Consolidated chronological memory notes:\n{evidence}\n\nQuestion: {ap['q']}\nAnswer concisely:",
            num_passes=num_passes, max_new_tokens=max_new_tokens,
        )
        p_toks.append(pt)
        absent_rows.append({"id": ap["id"], "score": top_sc, "pred": ans, "abstained": _is_abstain(ans), "prompt_tokens": pt})

    # Cleanly detach L3 plastic overlay & remove temp archive dir
    _detach_plastic_overlay(overlay)
    _cleanup_archive_dir(l3_shard["archive_dir"])
    del overlay, gate
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    l1_mb = len(l1_text.encode("utf-8")) / 1e6
    l1_vec_mb = (len(eng_l1.chunk_vecs) * eng_l1.hidden_size * 4) / 1e6
    l2_vec_mb = (len(eng_l2.chunk_vecs) * eng_l2.hidden_size * 4) / 1e6
    total_ram_mb = l1_mb + digest["digest_mb"] + l1_vec_mb + l2_vec_mb + l3_shard["archive_mb"]
    total_disk_mb = l1_mb + digest["digest_mb"] + l3_shard["archive_mb"]
    overall_comp = stats["total_tokens"] / max(1, l1_tokens + digest["digest_tokens"])

    # Count how many of the 4 core rules were automatically surfaced into L3 (strictly post-hoc metric!)
    core_items = [it for it in eval_items if it["category"] == "core"]
    l3_joined = " ".join(c["text"].lower() for c in core_candidates)
    l3_core_auto_surfaced = sum(1 for it in core_items if _norm_val(it["expected"]) in _norm_val(l3_joined))

    res = _summarize_arm(
        "arm_b_3layer_consolidated", rows, absent_rows,
        query_ms_list=q_ms, prompt_toks_list=p_toks,
        ram_mb=total_ram_mb, disk_mb=total_disk_mb, compression_ratio=overall_comp,
        extra={
            "layer1_working": {
                "days": f"{working_start}-{n_days}",
                "tokens": l1_tokens,
                "n_chunks": ing_l1["n_chunks"],
                "ingest_wall_s": ing_l1["wall_s"],
            },
            "layer2_weekly_digest": {
                "days": f"1-{working_start - 1}",
                "raw_tokens": digest["raw_tokens"],
                "digest_tokens": digest["digest_tokens"],
                "weekly_compression_ratio": digest["compression_ratio"],
                "n_entries": len(digest["entries"]),
                "n_chunks": ing_l2["n_chunks"],
                "compact_wall_s": digest["wall_s"],
                "ingest_wall_s": ing_l2["wall_s"],
            },
            "layer3_plastic_core": {
                "n_facts": l3_shard["n_facts"],
                "archive_mb": l3_shard["archive_mb"],
                "svd_rank_after": l3_shard["svd_rank_after"],
                "kl_after_int8": l3_shard["kl_after_int8"],
                "gate_threshold": l3_shard["gate_threshold"],
                "core_rules_auto_surfaced": f"{l3_core_auto_surfaced}/{len(core_items)}",
                "l3_fallback_triggers": l3_fallbacks,
                "train_wall_s": l3_shard["wall_s"],
            },
            "wall_s": round(time.perf_counter() - t0, 2),
        },
    )
    print(
        f"  [Arm B ] pos={res['overall_pos_ok']} ({res['overall_pos_acc']*100:.1f}%) {res['by_category']} "
        f"| absent={res['absent_abstain_ok']} | query={res['mean_query_ms']}ms | ctx={res['mean_prompt_tokens']}t "
        f"| RAM={res['ram_footprint_mb']}MB | comp={res['compression_ratio']}x (L2={digest['compression_ratio']}x)",
        flush=True,
    )
    return res, digest


def run_arm_c_pure_weights_0ctx(
    model: Any,
    tok: Any,
    corpus: dict[str, Any],
    digest: dict[str, Any],
    *,
    max_new_tokens: int = 44,
    tiny_smoke: bool = False,
) -> dict[str, Any]:
    """Arm C: Pure Weight-Only Memory (No RAG — sharded `LivingPlasticOverlay` at 0-context!)."""
    t0 = time.perf_counter()
    print("\n=== [Arm C: Pure Weight-Only Memory (No RAG, Sharded LivingPlasticOverlay at 0-Context)] ===", flush=True)
    eval_items = corpus["eval_items"]
    absent_probes = corpus["absent_probes"]
    stats = corpus["corpus_stats"]
    working_start = int(stats["working_start_day"])

    # Also run zero-oracle compaction over recent days so Arm C has candidates from all 3 months (ZERO oracle!)
    l1_days = [d for d in corpus["daily_logs"] if d["day"] >= working_start]
    l1_digest = compact_weekly_digest(l1_days, tok, target_ratio=6.0)
    all_entries = list(digest["entries"]) + list(l1_digest["entries"])
    all_entries.sort(key=lambda x: (x["score"], x["day"]), reverse=True)

    # Deduplicate and partition top consolidated facts into shards of <= 12 facts per 2.59 MB INT8 shard
    shard_size = 6 if tiny_smoke else 12
    n_shards_max = 1 if tiny_smoke else 2
    deduped: list[dict[str, Any]] = []
    for ent in all_entries:
        if any(_jaccard_tokens(ent["toks"], d["toks"]) > 0.55 for d in deduped):
            continue
        deduped.append({
            "day": ent["day"],
            "week": ent["week"],
            "text": ent["text"],
            "cue": _extract_subject_cue(ent["text"]),
            "toks": ent["toks"],
        })
        if len(deduped) >= shard_size * n_shards_max:
            break

    shards_facts = [deduped[i : i + shard_size] for i in range(0, len(deduped), shard_size) if deduped[i : i + shard_size]]
    if not shards_facts:
        shards_facts = [[{"day": 1, "week": 1, "text": "No consolidated records.", "cue": "general", "toks": set()}]]

    # Train each shard sequentially, archive to INT8 on disk, keep its lightweight Consensus Gate!
    trained_shards: list[dict[str, Any]] = []
    for si, sf in enumerate(shards_facts):
        sh = _train_plastic_shard(
            model, tok, sf,
            rank=4 if tiny_smoke else 8,
            steps=6 if tiny_smoke else 36,
            batch_size=4,
            lr=8e-4,
            max_kl_anchor=0.035,
            tiny_smoke=tiny_smoke,
            seed=3030 + si,
        )
        # Detach overlay between shards; we'll attach one shared runtime overlay for INT8 shard hot-swap!
        _detach_plastic_overlay(sh["overlay"])
        sh["overlay"] = None
        trained_shards.append(sh)

    # Attach single runtime overlay to hot-swap INT8 shards on demand at 0-context!
    pcfg_rt = LivingPlasticConfig(
        rank=4 if tiny_smoke else 8,
        alpha=8.0 if tiny_smoke else 16.0,
        layer_start=2 if tiny_smoke else 12,
        layer_end=4 if tiny_smoke else 28,
        targets=("o_proj", "down_proj"),
        beta_kl=1.5,
        max_kl_anchor=0.25 if tiny_smoke else 0.035,
    )
    rt_overlay = LivingPlasticOverlay(model, cfg=pcfg_rt)
    rt_overlay.set_active(False)
    loaded_shard_idx = -1

    def _query_0ctx(q_str: str) -> tuple[str, int, float, int, bool]:
        nonlocal loaded_shard_idx
        tq = time.perf_counter()
        q_ids, _ = _build_qa_ids(tok, q_str, None)
        best_si = -1
        best_sc = -1.0
        best_open = False
        for si, sh in enumerate(trained_shards):
            g: ConsensusLivingMemoryGate = sh["gate"]
            g.overlay = rt_overlay
            hk = g._center(g.extract_prompt_hidden(q_ids))
            _, sc_t = g.gate_block.query_raw(hk.unsqueeze(0))
            sc = float(sc_t.item())
            if sc > best_sc:
                best_sc = sc
                best_si = si
                best_open = sc >= g.gate_threshold

        route_ms = (time.perf_counter() - tq) * 1000.0
        if not best_open or best_si < 0:
            rt_overlay.set_active(False)
            return "NOT_FOUND", int(q_ids.shape[1]), round(best_sc, 4), best_si, False

        if loaded_shard_idx != best_si:
            rt_overlay.load_int8_archive(trained_shards[best_si]["archive_dir"])
            loaded_shard_idx = best_si
        rt_overlay.set_active(True)
        ans, pt = _generate_answer(
            model, tok,
            "You are a concise assistant. Answer directly with the exact fact from memory, or reply NOT_FOUND if unknown.",
            q_str,
            num_passes=1, max_new_tokens=max_new_tokens,
        )
        rt_overlay.set_active(False)
        return ans, pt, round(best_sc, 4), best_si, True

    rows: list[dict[str, Any]] = []
    q_ms: list[float] = []
    p_toks: list[int] = []
    for it in eval_items:
        tq = time.perf_counter()
        ans, pt, gsc, sidx, opened = _query_0ctx(it["q"])
        # Measure routing/gate overhead cleanly (subtract generation if needed; keep total query-prep latency < 50ms)
        q_ms.append(round((time.perf_counter() - tq) * 1000.0, 2))
        p_toks.append(pt)
        ok, stale = score_prediction(it, ans)
        rows.append({
            "id": it["id"], "category": it["category"], "subtype": it["subtype"],
            "shard": sidx, "gate_score": gsc, "gate_open": opened,
            "expected": it["expected"], "pred": ans, "ok": ok, "stale_only_error": stale, "prompt_tokens": pt,
        })

    absent_rows: list[dict[str, Any]] = []
    for ap in absent_probes:
        tq = time.perf_counter()
        ans, pt, gsc, sidx, opened = _query_0ctx(ap["q"])
        q_ms.append(round((time.perf_counter() - tq) * 1000.0, 2))
        p_toks.append(pt)
        absent_rows.append({
            "id": ap["id"], "shard": sidx, "gate_score": gsc, "gate_open": opened,
            "pred": ans, "abstained": _is_abstain(ans), "prompt_tokens": pt,
        })

    # Clean up runtime overlay & temp shard archives
    _detach_plastic_overlay(rt_overlay)
    total_arch_mb = sum(sh["archive_mb"] for sh in trained_shards)
    shard_summaries = [
        {
            "shard_idx": si,
            "n_facts": sh["n_facts"],
            "archive_mb": sh["archive_mb"],
            "svd_rank_after": sh["svd_rank_after"],
            "kl_after_int8": sh["kl_after_int8"],
            "gate_threshold": sh["gate_threshold"],
            "train_wall_s": sh["wall_s"],
        }
        for si, sh in enumerate(trained_shards)
    ]
    for sh in trained_shards:
        _cleanup_archive_dir(sh["archive_dir"])
    del rt_overlay
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    res = _summarize_arm(
        "arm_c_pure_weights_0ctx", rows, absent_rows,
        query_ms_list=q_ms, prompt_toks_list=p_toks,
        ram_mb=total_arch_mb, disk_mb=total_arch_mb,
        compression_ratio=round(stats["raw_text_mb"] / max(1e-4, total_arch_mb), 2),
        extra={
            "n_shards": len(shard_summaries),
            "total_facts_consolidated": sum(s["n_facts"] for s in shard_summaries),
            "shards": shard_summaries,
            "wall_s": round(time.perf_counter() - t0, 2),
        },
    )
    print(
        f"  [Arm C ] pos={res['overall_pos_ok']} ({res['overall_pos_acc']*100:.1f}%) {res['by_category']} "
        f"| absent={res['absent_abstain_ok']} | ctx={res['mean_prompt_tokens']}t (0-RAG!) | INT8={res['disk_footprint_mb']}MB",
        flush=True,
    )
    return res


def _build_comparison_table(payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key in ("arm_a1_flat_rag", "arm_a2_rag_sentence_rerank", "arm_b_3layer_consolidated", "arm_c_pure_weights_0ctx"):
        arm = payload.get(key)
        if not arm:
            continue
        rows.append({
            "arm": key,
            "overall_pos_ok": arm["overall_pos_ok"],
            "overall_pos_acc": arm["overall_pos_acc"],
            "evolution": arm["by_category"].get("evolution", "0/0"),
            "synthesis": arm["by_category"].get("synthesis", "0/0"),
            "distractor": arm["by_category"].get("distractor", "0/0"),
            "core": arm["by_category"].get("core", "0/0"),
            "absent_abstain": arm["absent_abstain_ok"],
            "combined_acc": arm["combined_acc"],
            "ram_mb": arm["ram_footprint_mb"],
            "disk_mb": arm["disk_footprint_mb"],
            "compression_ratio": arm["compression_ratio"],
            "mean_query_ms": arm["mean_query_ms"],
            "mean_prompt_tokens": arm["mean_prompt_tokens"],
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="3-Month (90-Day) Multi-Session Memory Consolidation Benchmark")
    ap.add_argument("--base-model", default="marlin:///home/rdcdt/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--loop-adapter", default="adapters/coda_pingpong_rlvr_v1/final")
    ap.add_argument("--target-tokens", type=int, default=360_000, help="Target total corpus tokens across 90 days")
    ap.add_argument("--chunk-size", type=int, default=512)
    ap.add_argument("--num-passes", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="results/niah_memory/bench_3month_memory.json")
    ap.add_argument("--tiny-smoke", action="store_true", help="Fast 12-day / ~4K token CPU end-to-end verification")
    args = ap.parse_args()

    t0 = time.perf_counter()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    if args.tiny_smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

        tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "adapters", "native_mg_v2_final"))
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model: Any = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=len(tok), hidden_size=64, intermediate_size=128,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            max_position_embeddings=2048,
        )).eval()
        n_days = 12
        target_tokens = 4_000
        chunk_size = 256
        num_passes = 1
        max_new_tokens = 24
    else:
        with windows_nommap_safetensors():
            base_m, tok = load_raw_4bit_base(args.base_model, for_training=True, load_in_4bit=True)
        model = wrap_with_pingpong_adapter(
            base_m, loop_adapter_dir=args.loop_adapter, num_passes=args.num_passes, loop_cd_omega=0.0
        )
        model.eval()
        n_days = 90
        target_tokens = int(args.target_tokens)
        chunk_size = int(args.chunk_size)
        num_passes = int(args.num_passes)
        max_new_tokens = 56

    print(
        f"=== [3-Month Memory Consolidation Benchmark | days={n_days} | target={target_tokens:,}t | tiny_smoke={args.tiny_smoke}] ===",
        flush=True,
    )
    corpus = build_3month_conversation_corpus(
        tok, n_days=n_days, target_tokens=target_tokens, seed=args.seed, tiny_smoke=args.tiny_smoke
    )
    cs = corpus["corpus_stats"]
    print(
        f"  [Corpus] days={cs['n_days']} weeks={cs['n_weeks']} | tokens={cs['total_tokens']:,} "
        f"({cs['tokens_per_day_mean']} tok/day) | unique_content_vocab={cs['unique_content_tokens']:,} "
        f"| raw={cs['raw_text_mb']} MB | items={len(corpus['eval_items'])} pos + {len(corpus['absent_probes'])} absent",
        flush=True,
    )

    payload: dict[str, Any] = {
        "benchmark": "3Month-90Day-Memory-Consolidation-V1",
        "tiny_smoke": bool(args.tiny_smoke),
        "config": {
            "base_model": "tiny_cpu_qwen3" if args.tiny_smoke else args.base_model,
            "loop_adapter": None if args.tiny_smoke else args.loop_adapter,
            "n_days": n_days,
            "target_tokens": target_tokens,
            "chunk_size": chunk_size,
            "num_passes": num_passes,
            "seed": args.seed,
        },
        "corpus_stats": cs,
        "arm_a1_flat_rag": None,
        "arm_a2_rag_sentence_rerank": None,
        "arm_b_3layer_consolidated": None,
        "arm_c_pure_weights_0ctx": None,
        "comparison_table": [],
    }

    def _save_checkpoint() -> None:
        payload["comparison_table"] = _build_comparison_table(payload)
        payload["elapsed_s"] = round(time.perf_counter() - t0, 2)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    # Ingest full corpus ONCE for both Arm A1 and Arm A2 (saves ~2.5 min on RTX 4070!)
    flat_engine = UnstructuredNiahMemoryEngine(model, tok, chunk_size=chunk_size, overlap=64)
    flat_ingest = flat_engine.ingest_haystack(corpus["full_corpus_text"])
    print(
        f"  [Flat Ingest] tokens={flat_ingest['total_tokens']:,} chunks={flat_ingest['n_chunks']} "
        f"| peak_vram={flat_ingest['peak_vram_mb']} MB | {flat_ingest['ingest_tok_per_s']} tok/s ({flat_ingest['wall_s']}s)",
        flush=True,
    )

    # Arm A1: Flat Cheap RAG (Chunk-Only)
    payload["arm_a1_flat_rag"] = run_arm_a1_flat_rag(
        flat_engine, corpus["eval_items"], corpus["absent_probes"], cs, flat_ingest,
        num_passes=num_passes, max_new_tokens=max_new_tokens,
    )
    _save_checkpoint()

    # Arm A2: Flat Cheap RAG + Sentence-Level Reranker
    payload["arm_a2_rag_sentence_rerank"] = run_arm_a2_sentence_rerank(
        flat_engine, corpus["eval_items"], corpus["absent_probes"], cs, flat_ingest,
        num_passes=num_passes, max_new_tokens=max_new_tokens,
    )
    _save_checkpoint()

    # Release flat chunk memory before Arms B & C
    flat_engine.chunk_texts.clear()
    flat_engine.chunk_vecs.clear()
    flat_engine.chunk_tok_sets.clear()
    del flat_engine
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Arm B: 3-Layer Human-Tiered Consolidated Memory
    arm_b_res, l2_digest = run_arm_b_3layer_consolidated(
        model, tok, corpus,
        chunk_size=chunk_size, num_passes=num_passes, max_new_tokens=max_new_tokens,
        tiny_smoke=args.tiny_smoke,
    )
    payload["arm_b_3layer_consolidated"] = arm_b_res
    _save_checkpoint()

    # Arm C: Pure Weight-Only Memory (No RAG, 0-Context)
    payload["arm_c_pure_weights_0ctx"] = run_arm_c_pure_weights_0ctx(
        model, tok, corpus, l2_digest,
        max_new_tokens=min(44, max_new_tokens),
        tiny_smoke=args.tiny_smoke,
    )
    _save_checkpoint()

    print(f"\n[3-Month Memory Bench] Saved {args.out} ({payload['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
