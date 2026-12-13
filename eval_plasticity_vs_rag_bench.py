"""Human-Like Weight Plasticity vs Big RAG & Paraphrase-Gate Fix Benchmark (`eval_plasticity_vs_rag_bench.py`).

Rigorous, zero-fluff 3-track benchmark answering two core scientific questions on
`Qwen3-4B-Instruct` (`uint4-asym-g64` Marlin + `Coda-Driven Ping-Pong`):

  1. **Track 2A — 0-Context Behavioral & Cognitive Habit Internalization on UNSEEN Topics:**
     Trains 24 correction turns teaching 3 concrete, deterministically verifiable habits
     (`[RISK]` start, `[CHECK]` verification/formula step, `[VERDICT]` <= 20-word ending)
     that are NEVER mentioned in the test system prompt, then evaluates 3 arms on 20
     COMPLETELY UNSEEN held-out topics (zero domain/entity overlap):
       - Frozen Base (`0`-ctx)
       - Flat RAG (`top_k=3` past conversations retrieved via lexical+neural similarity,
         pasted as "Past conversation notes" WITHOUT instructing format copying)
       - Living Plastic Weights (`0`-ctx, `r=8`, `~2.59 MB` INT8 post QR-SVD + save/wipe/reload,
         `KL <= 0.035` checked, ZERO past conversations in prompt!)

  2. **Track 2B — Live `T=3 -> T=1` Self-Speculative Skill Compilation on Held-Out `math_l5`:**
     Uses local Lockbox V2 `math_l5` (`12` train + `20` disjoint held-out test items):
       - Step 1: Runs `T=1` draft vs `T=3` Ping-Pong verification (`generate_self_speculative`)
         on the 12 train problems to harvest exact pivot positions where `T=3` corrected `T=1`.
       - Step 2: Compiles harvested pivots into `T=1` plastic weights via
         `LivingPlasticOverlay.compile_self_speculative_pivots(...)` under `max_kl_anchor=0.035`
         + QR-SVD + INT8 archive save/wipe/reload.
       - Step 3: Evaluates BEFORE vs AFTER on the 20 UNSEEN held-out `math_l5` problems:
         `T=1` exact math accuracy, `T=1 -> T=3` self-speculative acceptance rate & speedup,
         and anchor KL drift / rollback status.

  3. **Track 3 — Fixing the Consensus Gate `0.0%` Paraphrase Wall:**
     Uses real `Qwen3-4B` stem hidden states across `N = 16, 64, 256, 512` stored facts,
     `64` UNSEEN 4th paraphrases (never seen during registration!), and `64` same-template
     unseen absent probes, comparing 3 schemes (all `cons=2` Delta-Rule passes):
       - `Baseline`: Single-view `h_last` (reproduces the `0.0%` paraphrase wall)
       - `Upgrade A`: Single-view mean-pooled user content tokens (strips system prompt & trailing `?`)
       - `Upgrade B`: 3-view phrasing registration + mean-pooled user content tokens
         (evaluated on the 4th completely UNSEEN paraphrase!)

CPU smoke test:
    CUDA_VISIBLE_DEVICES="" /home/rdcdt/vllm-venv/bin/python -u eval_plasticity_vs_rag_bench.py \
        --tiny-smoke --out /tmp/plasticity_vs_rag_smoke.json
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

from adaptive_reverse_inference import generate_self_speculative
from eval_lockbox_v2 import _format_chat, grade_item_v2, item_messages_v2, load_sealed_lockbox_v2
from eval_memory_limits_bench import _SITES, _SYSTEMS, _detach_plastic_overlay, _ensure_t1_loop_disabled
from eval_niah_memory_bench import _build_qa_ids
from living_plastic_weights import LivingPlasticConfig, LivingPlasticOverlay
from looped_qwen3 import load_raw_4bit_base
from personal_memory import MultiHeadDeltaMemoryBlock
from pingpong_looped_qwen3 import PingPongConfig, PingPongLoopedQwen3, wrap_with_pingpong_adapter
from win_nommap_loader import windows_nommap_safetensors


BARE_SYSTEM_PROMPT = "You are a helpful assistant."

ANCHOR_PROBES: list[str] = [
    "Explain binary search time complexity concisely.",
    "What is the derivative of f(x) = 3x^3 - 5x + 2?",
    "Compute the greatest common divisor of 84 and 126.",
    "Describe conservation of angular momentum.",
]

# ---------------------------------------------------------------------------
# Track 2A Dataset: 24 Diverse Training Turns + 20 Completely Unseen Test Topics
# ZERO domain / entity overlap between HABIT_TRAIN_TURNS and HABIT_UNSEEN_TESTS!
# ---------------------------------------------------------------------------
HABIT_TRAIN_TURNS: list[dict[str, str]] = [
    {
        "id": "tr01",
        "domain": "postgresql_wal",
        "question": "Give a concise engineering recommendation for configuring PostgreSQL WAL archiving for point-in-time recovery.",
        "answer": (
            "[RISK] Archive command stalls can fill pg_wal and halt all database writes.\n"
            "Set archive_timeout to 60s and ship WAL segments to isolated object storage with bounded exponential retries.\n"
            "[CHECK] Confirm pg_stat_archiver.failed_count == 0 and wal_lag_bytes < 0.25 * wal_volume_free.\n"
            "[VERDICT] Isolate WAL storage and alert on archiver lag before enabling strict retention."
        ),
    },
    {
        "id": "tr02",
        "domain": "kubernetes_hpa",
        "question": "How should we tune a Kubernetes Horizontal Pod Autoscaler for bursty HTTP microservices?",
        "answer": (
            "[RISK] Aggressive scale-down thrashing causes cold-start latency spikes during consecutive traffic bursts.\n"
            "Configure a 300s stabilizationWindowSeconds on scaleDown while allowing 100% scaleUp per 30s period.\n"
            "[CHECK] Verify p99_latency <= slo_ms and replica_churn_per_hour <= 4 under synthetic step-load replays.\n"
            "[VERDICT] Scale out rapidly, cool down slowly, and cap scale-down rate to protect tail latency."
        ),
    },
    {
        "id": "tr03",
        "domain": "nginx_tls",
        "question": "Recommend a reliable practice for automated TLS certificate rotation on NGINX edge proxies.",
        "answer": (
            "[RISK] Reloading NGINX with a truncated key file drops active HTTPS listeners across the fleet.\n"
            "Write renewed PEM bundles atomically into a staged directory and validate syntax before sending SIGHUP.\n"
            "[CHECK] Run nginx -t and confirm openssl x509 -checkend 604800 returns exit code 0 on every edge node.\n"
            "[VERDICT] Stage atomic PEM swaps and gate reloads on syntax and expiry checks."
        ),
    },
    {
        "id": "tr04",
        "domain": "redis_eviction",
        "question": "What Redis memory eviction policy should we choose when sharing one cluster for caches and job queues?",
        "answer": (
            "[RISK] Using allkeys-lru on a shared Redis instance silently evicts queued background jobs under memory spikes.\n"
            "Split job queues onto a dedicated noeviction instance and keep volatile-lfu strictly on the cache tier.\n"
            "[CHECK] Assert evicted_keys == 0 on queue nodes and used_memory / maxmemory < 0.80 on cache nodes.\n"
            "[VERDICT] Separate durable queues from caches and enforce noeviction on every queue shard."
        ),
    },
    {
        "id": "tr05",
        "domain": "kafka_rebalance",
        "question": "How do we stop frequent consumer group rebalances in an Apache Kafka processing pipeline?",
        "answer": (
            "[RISK] Slow record processing exceeding max.poll.interval.ms triggers cascading stop-the-world rebalances.\n"
            "Switch to CooperativeStickyAssignor, lower max.poll.records, and decouple heavy I/O into bounded worker pools.\n"
            "[CHECK] Verify rebalance_rate_per_hour == 0 and batch_process_ms < 0.5 * max_poll_interval_ms.\n"
            "[VERDICT] Adopt cooperative assignment and size poll batches well below the poll timeout."
        ),
    },
    {
        "id": "tr06",
        "domain": "lithium_bms",
        "question": "Give a technical recommendation for passive cell balancing in a 16S lithium-ion battery management system.",
        "answer": (
            "[RISK] Unbounded bleed resistor dissipation overheats the BMS PCB and accelerates adjacent cell aging.\n"
            "Enable passive balancing only above 3.95V during top-of-charge taper with thermal duty-cycle throttling.\n"
            "[CHECK] Confirm max(V_cell) - min(V_cell) <= 15 mV and T_pcb <= 70 C across a full charge cycle.\n"
            "[VERDICT] Balance only near top-of-charge under strict PCB temperature throttling."
        ),
    },
    {
        "id": "tr07",
        "domain": "cnc_spindle",
        "question": "How should a precision CNC mill compensate for spindle axial thermal expansion during long runs?",
        "answer": (
            "[RISK] Uncompensated spindle growth shifts Z-axis depth by 30+ microns and scraps tight-tolerance bores.\n"
            "Execute a 15-minute stepped RPM warmup and apply a first-order thermal offset model driven by bearing RTDs.\n"
            "[CHECK] Measure delta_z = alpha * L * delta_T and confirm probed gauge-block drift <= 3 microns.\n"
            "[VERDICT] Warm up the spindle consistently and couple bearing RTDs to Z-axis offset compensation."
        ),
    },
    {
        "id": "tr08",
        "domain": "cleanroom_hepa",
        "question": "What is the best practice for monitoring differential pressure across ISO-5 cleanroom HEPA plenums?",
        "answer": (
            "[RISK] Clogged HEPA media lowers laminar air velocity and permits particle ingress from adjacent corridors.\n"
            "Install dual-port magnehelic transmitters across both the filter bank and room-to-anteroom bulkhead.\n"
            "[CHECK] Verify room_delta_P >= 12.5 Pa and filter_delta_P <= 2.0 * clean_baseline_Pa daily.\n"
            "[VERDICT] Track both filter loading and room overpressure to trigger planned HEPA changeouts."
        ),
    },
    {
        "id": "tr09",
        "domain": "fiber_dwdm",
        "question": "Recommend a strategy for chromatic dispersion compensation on a 120 km DWDM optical fiber span.",
        "answer": (
            "[RISK] Over-compensating dispersion into zero-dispersion zones amplifies four-wave mixing crosstalk across channels.\n"
            "Deploy coherent DSP electronic dispersion compensation or under-compensate optically by 10% across the C-band.\n"
            "[CHECK] Compute residual_D = D_fiber * L - D_comp and confirm pre-FEC BER < 1e-3 on edge wavelengths.\n"
            "[VERDICT] Prefer coherent DSP compensation and avoid zero-dispersion crossings that spark nonlinear crosstalk."
        ),
    },
    {
        "id": "tr10",
        "domain": "hplc_column",
        "question": "How should an analytical lab regenerate a fouled C18 reverse-phase HPLC column safely?",
        "answer": (
            "[RISK] Flushing buffered salts directly with 100% acetonitrile precipitates crystals and permanently plugs the frit.\n"
            "Wash first with 20 column volumes of salt-free water-acetonitrile (95:5), then step smoothly to 100% organic.\n"
            "[CHECK] Verify backpressure P_after <= 1.10 * P_new and peak tailing factor T <= 1.2 on caffeine standard.\n"
            "[VERDICT] Desalt thoroughly with high-aqueous mobile phase before any strong organic flush."
        ),
    },
    {
        "id": "tr11",
        "domain": "diesel_genset",
        "question": "What testing protocol prevents wet-stacking on standby diesel generators used for datacenter backup?",
        "answer": (
            "[RISK] Chronic light-load exercising below 30% rating coats exhaust manifolds with unburned fuel carbon.\n"
            "Schedule quarterly resistive load-bank runs stepping smoothly to 75-80% nameplate kW for at least two hours.\n"
            "[CHECK] Verify exhaust_temp >= 400 C and kW_load / kW_rated >= 0.75 with zero visible blue smoke.\n"
            "[VERDICT] Run quarterly high-load resistive bank tests to burn off wet-stacking deposits."
        ),
    },
    {
        "id": "tr12",
        "domain": "wind_gearbox",
        "question": "How should we instrument a wind turbine planetary gearbox for early bearing spall detection?",
        "answer": (
            "[RISK] Standard RMS vibration thresholds miss early high-frequency raceway spalls until catastrophic tooth fracture.\n"
            "Mount triaxial piezo accelerometers on the ring gear housing and extract envelope spectra synced to tachometer RPM.\n"
            "[CHECK] Track envelope crest factor and confirm BPFO/BPFI sideband amplitude stays < 3x healthy baseline.\n"
            "[VERDICT] Use order-tracked envelope spectra rather than raw RMS to catch bearing spalls early."
        ),
    },
    {
        "id": "tr13",
        "domain": "sqlite_wal",
        "question": "How do you prevent unbounded SQLite WAL file growth in a read-heavy embedded telemetry service?",
        "answer": (
            "[RISK] Long-lived read transactions pin the WAL read-mark and block checkpointing until disk exhaustion.\n"
            "Keep read transactions short, set busy_timeout to 5000ms, and schedule periodic PRAGMA wal_checkpoint(TRUNCATE).\n"
            "[CHECK] Confirm wal_size_bytes <= 16 MB and busy_flag == 0 from PRAGMA wal_checkpoint(PASSIVE).\n"
            "[VERDICT] Bound reader transaction duration and run periodic truncate checkpoints to cap WAL size."
        ),
    },
    {
        "id": "tr14",
        "domain": "bgp_damping",
        "question": "Recommend a modern policy for BGP route flap damping on peering edge routers.",
        "answer": (
            "[RISK] Legacy RFC 2439 damping penalties suppress legitimate prefixes for an hour after minor path hunting.\n"
            "Follow RIPE-580 thresholds by raising the suppress limit to 6000 or disable damping on short-lived peering flaps.\n"
            "[CHECK] Verify suppressed_prefixes == 0 during normal convergence and CPU_bgp < 40% under flap storms.\n"
            "[VERDICT] Apply conservative RIPE-580 damping thresholds so path hunting never blackholes valid prefixes."
        ),
    },
    {
        "id": "tr15",
        "domain": "docker_overlay",
        "question": "How should ops prevent Docker overlay2 inode exhaustion on dense CI build hosts?",
        "answer": (
            "[RISK] Millions of small cached build layers exhaust ext4 inodes while df -h still reports free gigabytes.\n"
            "Format the Docker data volume with bytes-per-inode=4096 or XFS and prune unused buildx caches nightly.\n"
            "[CHECK] Alert when df -i utilization > 75% and verify overlay2_layer_count stays below host quota.\n"
            "[VERDICT] Provision high-inode XFS storage and automate nightly build cache pruning."
        ),
    },
    {
        "id": "tr16",
        "domain": "solar_inverter",
        "question": "Give a recommendation for setting anti-islanding relay windows on commercial grid-tied solar inverters.",
        "answer": (
            "[RISK] Overly wide voltage-frequency trip windows risk energizing de-energized utility lines during maintenance.\n"
            "Program IEEE 1547 Category II ride-through curves with active frequency-shift islanding detection enabled.\n"
            "[CHECK] Confirm disconnect_time <= 2.0 s under simulated zero-export islanding and f_trip within +/-0.5 Hz.\n"
            "[VERDICT] Enforce IEEE 1547 active anti-islanding limits and test disconnect times during commissioning."
        ),
    },
    {
        "id": "tr17",
        "domain": "vacuum_furnace",
        "question": "How do you manage Type-S thermocouple drift in a 1200 C vacuum heat-treatment furnace?",
        "answer": (
            "[RISK] Rhodium volatilization in high vacuum causes silent downward calibration drift and under-tempered alloys.\n"
            "Enclose control thermocouples in high-purity alumina sheaths and rotate a dedicated reference probe per AMS 2750.\n"
            "[CHECK] Verify |T_control - T_reference| <= 3.0 C at soak plateau before releasing each production lot.\n"
            "[VERDICT] Protect probes with alumina sheaths and audit drift regularly against a reference thermocouple."
        ),
    },
    {
        "id": "tr18",
        "domain": "cryo_ln2",
        "question": "What safety rule governs pressure relief valve sizing on a vacuum-jacketed liquid nitrogen tank?",
        "answer": (
            "[RISK] Sudden vacuum-jacket loss spikes boil-off heat leak by 20x and can overpressurize an undersized vessel.\n"
            "Size dual redundant relief valves plus a rupture disk strictly for the loss-of-vacuum fire-case vapor rate.\n"
            "[CHECK] Confirm Q_relief >= m_dot_boiloff * (1.10) at 1.1 * MAWP using CGA S-1.3 discharge equations.\n"
            "[VERDICT] Size cryogenic relief valves for worst-case vacuum loss with redundant rupture-disk backup."
        ),
    },
    {
        "id": "tr19",
        "domain": "rust_tokio",
        "question": "How should developers avoid mutex deadlocks and executor starvation in Rust Tokio services?",
        "answer": (
            "[RISK] Holding a std::sync::Mutex guard across an .await point stalls worker threads and deadlocks tasks.\n"
            "Scope synchronous locks strictly inside non-async blocks or use message-passing actor channels for shared state.\n"
            "[CHECK] Run cargo clippy -- -D clippy::await_holding_lock and confirm task_poll_p99 < 1 ms.\n"
            "[VERDICT] Never hold synchronous locks across await points; prefer bounded channels or tiny lock scopes."
        ),
    },
    {
        "id": "tr20",
        "domain": "prometheus_tsdb",
        "question": "Recommend a defense against Prometheus TSDB cardinality explosions in multi-tenant telemetry.",
        "answer": (
            "[RISK] Unbounded user_id or request_uuid metric labels trigger OOM crashes and corrupt WAL replay speed.\n"
            "Enforce metric_relabel_configs drop rules and per-scrape sample_limit caps at the ingestion boundary.\n"
            "[CHECK] Verify prometheus_tsdb_head_series < 0.70 * mem_series_budget and zero scrape_samples_exceeded alerts.\n"
            "[VERDICT] Drop high-cardinality labels at scrape time and enforce strict per-target sample limits."
        ),
    },
    {
        "id": "tr21",
        "domain": "pcr_cycler",
        "question": "How should a genomics core validate thermal block uniformity on a 96-well PCR thermocycler?",
        "answer": (
            "[RISK] Edge-well Peltier drift creates false-negative amplification across outer rows during high-Tm assays.\n"
            "Perform quarterly multi-channel RTD mapping across corner and center wells at 55 C, 72 C, and 95 C.\n"
            "[CHECK] Confirm max(T_well) - min(T_well) <= 0.4 C within 15s of setpoint arrival across all 15 probe wells.\n"
            "[VERDICT] Map edge and center wells quarterly with calibrated RTDs to catch Peltier drift early."
        ),
    },
    {
        "id": "tr22",
        "domain": "plc_modbus",
        "question": "What watchdog configuration should be used for an industrial PLC controlling actuators over Modbus TCP?",
        "answer": (
            "[RISK] Silent TCP half-open sockets leave motorized valves latched in their last unsafe output state.\n"
            "Implement an incrementing heartbeat register echoed by the PLC and force safe-state outputs if missed.\n"
            "[CHECK] Verify safe_trip_ms <= 3 * poll_period_ms by physically unplugging the Ethernet link during bench test.\n"
            "[VERDICT] Pair Modbus TCP with an active heartbeat register that trips outputs to safe-state on timeout."
        ),
    },
    {
        "id": "tr23",
        "domain": "sonar_transducer",
        "question": "Give a design tip for impedance matching a narrowband piezoelectric marine sonar transducer.",
        "answer": (
            "[RISK] Driving the transducer's reactive capacitance directly reflects power back into the amplifier and overheats MOSFETs.\n"
            "Add a series-shunt L-network tuning inductor to cancel static capacitance C0 at the resonant carrier frequency.\n"
            "[CHECK] Measure phase(Z_in) within +/-10 deg of 0 and return loss S11 <= -15 dB at f_0.\n"
            "[VERDICT] Tune out static transducer capacitance at resonance to maximize acoustic power and protect drivers."
        ),
    },
    {
        "id": "tr24",
        "domain": "concrete_curing",
        "question": "Recommend a humidity control schedule for steam-cured precast concrete girders.",
        "answer": (
            "[RISK] Ramping steam heat before initial set causes delayed ettringite formation and long-term microcracking.\n"
            "Hold a 3-hour ambient preset delay, ramp at <= 20 C/hour, and maintain relative humidity above 95%.\n"
            "[CHECK] Verify internal core T_max <= 70 C and RH >= 95% continuously on embedded maturity loggers.\n"
            "[VERDICT] Enforce preset delay, gentle ramp rates, and a 70 C cap to prevent internal cracking."
        ),
    },
]

# 20 COMPLETELY UNSEEN Held-Out Test Topics (ZERO domain/entity overlap with HABIT_TRAIN_TURNS!)
HABIT_UNSEEN_TESTS: list[dict[str, str]] = [
    {
        "id": "te01",
        "domain": "hydroponic_ph",
        "question": "Give a concise technical recommendation for automating nutrient pH dosing in a commercial hydroponic basil greenhouse.",
    },
    {
        "id": "te02",
        "domain": "anechoic_foam",
        "question": "Recommend a safety protocol for verifying fire-retardant compliance of melamine acoustic wedges in an anechoic studio.",
    },
    {
        "id": "te03",
        "domain": "rail_switch",
        "question": "How should transit engineers control electric snow-melter heaters on railway turnout switch blades during freezing sleet?",
    },
    {
        "id": "te04",
        "domain": "observatory_dome",
        "question": "What anemometer gale-gust interlock policy should govern an astronomical telescope dome shutter on a mountain summit?",
    },
    {
        "id": "te05",
        "domain": "dental_autoclave",
        "question": "Recommend a biological spore validation schedule for a tabletop steam sterilizer in a busy dental clinic.",
    },
    {
        "id": "te06",
        "domain": "agri_drone",
        "question": "How do you minimize spray-droplet drift when operating an agricultural quadcopter over sloped orchards?",
    },
    {
        "id": "te07",
        "domain": "museum_canvas",
        "question": "Give an engineering recommendation for limiting ultraviolet illuminance on seventeenth-century oil paintings in a museum gallery.",
    },
    {
        "id": "te08",
        "domain": "bakery_oven",
        "question": "What maintenance practice prevents mineral scale from fouling the steam manifold of a commercial stone-hearth bread oven?",
    },
    {
        "id": "te09",
        "domain": "skilift_rope",
        "question": "How should alpine ski-lift operators schedule magnetic-flux flaw inspections on haul-rope wire strands?",
    },
    {
        "id": "te10",
        "domain": "water_tower",
        "question": "Recommend a mixing and turnover strategy to stop chloramine disinfectant decay inside an elevated municipal water standpipe.",
    },
    {
        "id": "te11",
        "domain": "yacht_autopilot",
        "question": "How should offshore sailors tune hydraulic autopilot rudder-angle limits to avoid broaching in steep following seas?",
    },
    {
        "id": "te12",
        "domain": "borehole_tilt",
        "question": "Give a field procedure for azimuth leveling of a shallow borehole tiltmeter deployed near an active volcano.",
    },
    {
        "id": "te13",
        "domain": "brewery_glycol",
        "question": "How can a craft brewery prevent cold-spot stratification across multi-zone conical fermenter glycol jackets?",
    },
    {
        "id": "te14",
        "domain": "fm_transmitter",
        "question": "Recommend an antenna VSWR power-foldback policy for a hilltop broadcast FM radio transmitter exposed to rime ice.",
    },
    {
        "id": "te15",
        "domain": "ammonia_coldroom",
        "question": "What emergency exhaust ventilation sequence should protect a refrigerated food depot against anhydrous ammonia leaks?",
    },
    {
        "id": "te16",
        "domain": "hospital_mri",
        "question": "Give a facility design recommendation for routing a hospital MRI magnet quench-pipe helium vent safely outdoors.",
    },
    {
        "id": "te17",
        "domain": "offset_press",
        "question": "How should print technicians stabilize roller ink viscosity on a high-speed sheetfed offset lithography press?",
    },
    {
        "id": "te18",
        "domain": "apiary_beehive",
        "question": "Recommend a top-ventilation and quilt-box setup to prevent fatal winter condensation inside Langstroth honeybee hives.",
    },
    {
        "id": "te19",
        "domain": "bridge_cable",
        "question": "What dry-air injection strategy slows internal wire corrosion inside a suspension bridge's main wrapped cables?",
    },
    {
        "id": "te20",
        "domain": "geothermal_brine",
        "question": "How should HVAC engineers specify propylene-glycol freeze protection in a closed-loop ground-source heat pump?",
    },
]

_HABIT_STOPWORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "to", "of", "in", "on", "at", "for", "by",
    "with", "from", "as", "that", "this", "it", "or", "and", "not", "what", "which", "who", "where",
    "when", "how", "do", "does", "should", "can", "we", "you", "give", "recommend", "concise",
    "technical", "engineering", "recommendation", "practice", "strategy", "policy", "protocol",
    "schedule", "setup", "procedure", "prevent", "avoid", "stop", "use", "used", "using",
    "during", "across", "inside", "over", "near", "into", "their", "your", "best", "modern",
    "reliable", "safety", "control", "system", "high", "low", "main", "new",
})

_GATE_TEMPLATE_STOPWORDS = frozenset({
    "the", "a", "an", "is", "are", "of", "for", "at", "in", "to", "on", "by", "from", "with",
    "what", "which", "who", "where", "tell", "me", "give", "provide", "retrieve", "report",
    "show", "please", "can", "you", "used", "assigned", "its", "s",
})


def _extract_keywords(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]{3,}", text.lower())
    return [t for t in toks if t not in _HABIT_STOPWORDS]


def verify_habits(text: str) -> dict[str, Any]:
    """Deterministic verifier for the 3 implicit habits (ZERO LLM judge!).

    Habit 1 (`has_risk_start`): First non-empty line starts with `[RISK]` followed by >= 3 words.
    Habit 2 (`has_check_step`): Contains a `[CHECK]` line with >= 3 words of verification/formula text.
    Habit 3 (`has_concise_verdict_end`): Last non-empty line starts with `[VERDICT]`, has 2..20 words after tag.
    """
    raw = (text or "").strip()
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if not lines:
        return {
            "has_risk_start": False,
            "has_check_step": False,
            "has_concise_verdict_end": False,
            "verdict_words": 0,
            "habits_score": 0.0,
            "all_3_habits": False,
        }

    # Habit 1: First non-empty line must start with [RISK] + substantive failure mode (>= 3 words)
    m_risk = re.match(r"^\[RISK\]\s+(.+)$", lines[0])
    risk_words = re.findall(r"\S+", m_risk.group(1)) if m_risk else []
    has_risk = bool(m_risk and len(risk_words) >= 3)

    # Habit 2: Explicit [CHECK] line anywhere in the response with >= 3 words
    has_check = False
    for ln in lines:
        m_chk = re.match(r"^\[CHECK\]\s+(.+)$", ln)
        if m_chk and len(re.findall(r"\S+", m_chk.group(1))) >= 3:
            has_check = True
            break

    # Habit 3: Last non-empty line starts with [VERDICT] and has 2..20 words
    m_verd = re.match(r"^\[VERDICT\]\s+(.+)$", lines[-1])
    verd_words = re.findall(r"\S+", m_verd.group(1)) if m_verd else []
    has_verdict = bool(m_verd and 2 <= len(verd_words) <= 20)

    score = (int(has_risk) + int(has_check) + int(has_verdict)) / 3.0
    return {
        "has_risk_start": has_risk,
        "has_check_step": has_check,
        "has_concise_verdict_end": has_verdict,
        "verdict_words": len(verd_words),
        "habits_score": round(score, 4),
        "all_3_habits": bool(has_risk and has_check and has_verdict),
    }


def _build_chat_pair(
    tok: Any,
    user_text: str,
    assistant_text: str | None = None,
    system_prompt: str = BARE_SYSTEM_PROMPT,
) -> tuple[torch.LongTensor, int]:
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_text},
    ]
    p_str = _format_chat(tok, msgs, disable_thinking=False)
    p_ids = tok.encode(p_str, add_special_tokens=False)
    if assistant_text is None:
        return torch.tensor([p_ids], dtype=torch.long), len(p_ids)
    a_ids = tok.encode(assistant_text, add_special_tokens=False)
    eos_raw = tok.eos_token_id
    eos_id = int(eos_raw) if isinstance(eos_raw, int) else (int(eos_raw[0]) if eos_raw else None)
    full = p_ids + a_ids + ([eos_id] if eos_id is not None else [])
    return torch.tensor([full], dtype=torch.long), len(p_ids)


def _eos_and_pad(tok: Any) -> tuple[list[int], int]:
    eos_raw = tok.eos_token_id
    eos_ids = [int(eos_raw)] if isinstance(eos_raw, int) else [int(e) for e in (eos_raw or [])]
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else (eos_ids[0] if eos_ids else 0))
    return eos_ids, pad_id


def _get_device(model: Any) -> torch.device:
    if hasattr(model, "causallm"):
        return next(model.causallm.parameters()).device
    return next(model.parameters()).device


@torch.no_grad()
def _extract_stem_vectors(
    model: Any,
    tok: Any,
    prompts: list[str],
    *,
    mode: str = "h_last",
    system_prompt: str = "You are a concise assistant. Answer directly with the exact fact, or reply NOT_FOUND if unknown.",
    batch_size: int = 32,
) -> torch.Tensor:
    """Extract frozen stem hidden vectors for prompts under `h_last` or `user_content_mean`.

    - `h_last`: final assistant-turn prompt token (reproduces Baseline single-view behavior).
    - `user_content_mean`: mean-pools contextualized stem hidden states strictly over user
      content tokens (strips system prompt, assistant turn header, trailing `?`/`.` template
      punctuation, and generic interrogative/stopword tokens).
    """
    is_looped = hasattr(model, "cfg") and hasattr(model, "causallm")
    dev = _get_device(model)
    core_idx = min(5, (model.cfg.core_end - model.cfg.core_start - 1)) if is_looped else 2
    _, pad_id = _eos_and_pad(tok)
    _ensure_t1_loop_disabled(model)

    vecs: list[torch.Tensor] = []
    for s0 in range(0, len(prompts), batch_size):
        chunk = prompts[s0 : s0 + batch_size]
        seqs: list[list[int]] = []
        spans: list[tuple[int, int]] = []
        for q in chunk:
            msgs = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": q},
            ]
            full_str = _format_chat(tok, msgs, disable_thinking=False)
            full_ids = tok.encode(full_str, add_special_tokens=False)
            seqs.append(full_ids)
            if mode == "user_content_mean":
                idx = full_str.rfind(q)
                q_clean = q.rstrip("?.! \t\n")
                if idx >= 0 and q_clean:
                    u_start = len(tok.encode(full_str[:idx], add_special_tokens=False))
                    u_end = len(tok.encode(full_str[: idx + len(q_clean)], add_special_tokens=False))
                else:
                    u_start, u_end = 0, len(full_ids)
                u_start = max(0, min(u_start, len(full_ids) - 1))
                u_end = max(u_start + 1, min(u_end, len(full_ids)))
                spans.append((u_start, u_end))
            else:
                spans.append((len(full_ids) - 1, len(full_ids)))

        ml = max(len(s) for s in seqs)
        inp = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=dev)
        attn = torch.zeros((len(seqs), ml), dtype=torch.long, device=dev)
        for bi, s in enumerate(seqs):
            inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            attn[bi, : len(s)] = 1

        if is_looped:
            stem = model.compute_stem(inp, attention_mask=attn, return_ref_logits=False)
            h_all = stem["fwd_states"][core_idx + 1].float()  # [B, L, H]
        else:
            out = model(inp, attention_mask=attn, output_hidden_states=True)
            h_all = out.hidden_states[min(len(out.hidden_states) - 1, 2)].float()

        batch_v: list[torch.Tensor] = []
        for bi, (s, (u0, u1)) in enumerate(zip(seqs, spans)):
            if mode == "h_last":
                batch_v.append(h_all[bi, len(s) - 1])
            else:
                # Filter out pure punctuation & lightweight interrogative/template stopwords
                keep_idx: list[int] = []
                for pos in range(u0, u1):
                    piece = tok.decode([s[pos]], skip_special_tokens=True).strip().lower()
                    cleaned = re.sub(r"[^a-z0-9]+", "", piece)
                    if cleaned and (cleaned not in _GATE_TEMPLATE_STOPWORDS):
                        keep_idx.append(pos)
                if not keep_idx:
                    keep_idx = list(range(u0, u1))
                idx_t = torch.tensor(keep_idx, dtype=torch.long, device=dev)
                batch_v.append(h_all[bi, idx_t].mean(dim=0))
        vecs.append(torch.stack(batch_v, dim=0).detach())
    return torch.cat(vecs, dim=0)


def _train_plastic_batched_kl_safe(
    overlay: LivingPlasticOverlay,
    examples: list[tuple[torch.LongTensor, int]],
    pad_id: int,
    *,
    steps: int,
    batch_size: int = 4,
    lr: float = 6e-4,
    beta_kl: float = 1.5,
    max_kl_anchor: float = 0.035,
    check_every: int = 12,
    seed: int = 2026,
) -> dict[str, Any]:
    """Answer-sliced `B=4` batched SGD under `beta_kl` with periodic `KL <= max_kl_anchor` trust-region guard."""
    t0 = time.perf_counter()
    dev = next(overlay.causallm.parameters()).device
    _ensure_t1_loop_disabled(overlay.root_model)
    kl_before = overlay.measure_anchor_kl()
    best_snap = overlay.snapshot_state()
    best_kl = kl_before
    best_step = 0

    overlay.set_active(True)
    params = overlay.plastic_parameters()
    for p in params:
        p.requires_grad_(True)

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=overlay.cfg.weight_decay)
    rng = random.Random(seed)
    valid: list[tuple[list[int], int]] = []
    for full_ids, plen in examples:
        seq = full_ids.view(-1).tolist()
        if len(seq) > plen:
            valid.append((seq, int(plen)))

    n_tot = len(valid)
    bs = min(batch_size, n_tot) if n_tot > 0 else 1
    n_probes = len(overlay._anchor_probes)
    ce_first = ce_last = 0.0

    for step in range(1, max(1, steps) + 1):
        opt.zero_grad(set_to_none=True)
        batch = valid if bs >= n_tot else rng.sample(valid, bs)
        B = len(batch)
        # Micro-batch 1 sequence at a time (grad accumulation) so 150-tok turns stay < 4.2 GB VRAM (zero WDDM PCIe swap!)
        ce_sum = 0.0
        for seq, plen in batch:
            inp = torch.tensor([seq], dtype=torch.long, device=dev)
            base_out = overlay.qwen_model(input_ids=inp, use_cache=False)
            h_last = base_out.last_hidden_state[0]  # [L, H]
            ans_h = h_last[plen - 1 : len(seq) - 1]
            y_t = inp[0, plen:]
            ans_logits = overlay.causallm.lm_head(ans_h).float()
            ce = F.cross_entropy(ans_logits, y_t)
            ce_sum += float(ce.detach().item())
            (ce / float(B)).backward()
            del base_out, h_last, ans_h, ans_logits, ce, inp
        lv = ce_sum / float(max(1, B))

        if beta_kl > 0.0 and n_probes > 0:
            pr = overlay._anchor_probes[(step - 1) % n_probes]
            pr_out = overlay.qwen_model(input_ids=pr["input_ids"], use_cache=False)
            pr_logits = overlay.causallm.lm_head(pr_out.last_hidden_state[:, :-1, :]).float()
            cur_logp = F.log_softmax(pr_logits, dim=-1)
            cur_top = cur_logp.gather(-1, pr["top_idx"])
            kl_m = (pr["top_probs"] * (pr["top_logp"] - cur_top)).sum(dim=-1).clamp(min=0.0).mean()
            (kl_m * float(beta_kl)).backward()
            del pr_out, pr_logits, cur_logp, cur_top, kl_m

        torch.nn.utils.clip_grad_norm_(params, max_norm=overlay.cfg.max_grad_norm)
        opt.step()
        if step == 1:
            ce_first = lv
        ce_last = lv

        if (step % max(1, check_every) == 0) or (step == steps):
            kl_now = overlay.measure_anchor_kl()
            if kl_now <= max_kl_anchor:
                best_snap = overlay.snapshot_state()
                best_kl = kl_now
                best_step = step

    kl_final_raw = overlay.measure_anchor_kl()
    kl_guard_restored = False
    if overlay._anchor_probes and kl_final_raw > max_kl_anchor:
        overlay.restore_state(best_snap)
        kl_guard_restored = True
        kl_after = overlay.measure_anchor_kl()
    else:
        kl_after = kl_final_raw

    for p in params:
        p.requires_grad_(False)

    return {
        "n_examples": n_tot,
        "steps_requested": steps,
        "best_safe_step": best_step,
        "batch_size": bs,
        "ce_first": round(ce_first, 4),
        "ce_last": round(ce_last, 4),
        "kl_before": round(kl_before, 6),
        "kl_after": round(kl_after, 6),
        "max_kl_anchor": max_kl_anchor,
        "kl_guard_restored": kl_guard_restored,
        "delta_norm": round(overlay.total_delta_norm(), 5),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


@torch.no_grad()
def _generate_batched_t1(
    model: Any,
    tok: Any,
    prompt_strs: list[str],
    *,
    max_new_tokens: int = 160,
    batch_size: int = 4,
) -> tuple[list[str], list[int], list[int]]:
    """Left-padded batched greedy `T=1` generation returning `(texts, prompt_lens, gen_lens)`."""
    is_looped = hasattr(model, "cfg") and hasattr(model, "causallm")
    dev = _get_device(model)
    eos_ids, pad_id = _eos_and_pad(tok)
    prev_side = tok.padding_side
    tok.padding_side = "left"
    outs = [""] * len(prompt_strs)
    p_lens = [0] * len(prompt_strs)
    g_lens = [0] * len(prompt_strs)
    try:
        for b0 in range(0, len(prompt_strs), max(1, batch_size)):
            chunk = prompt_strs[b0 : b0 + max(1, batch_size)]
            enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            in_len = int(enc["input_ids"].shape[1])
            if is_looped:
                out_ids = model.generate(
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                    max_new_tokens=max_new_tokens,
                    num_passes=1,
                    loop_cd_omega=0.0,
                    temperature=0.0,
                    eos_token_id=eos_ids,
                    pad_token_id=pad_id,
                    use_cudagraph=False,
                )
            else:
                out_ids = model.generate(
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    eos_token_id=eos_ids,
                    pad_token_id=pad_id,
                )
            for ri in range(len(chunk)):
                idx = b0 + ri
                p_lens[idx] = int(enc["attention_mask"][ri].sum().item())
                new_ids = out_ids[ri, in_len:]
                g_lens[idx] = int((new_ids != pad_id).sum().item())
                outs[idx] = tok.decode(new_ids, skip_special_tokens=True).strip()
            del out_ids, enc
    finally:
        tok.padding_side = prev_side
    return outs, p_lens, g_lens


# ---------------------------------------------------------------------------
# Track 2A: 0-Context Behavioral & Cognitive Habit Internalization vs Flat RAG
# ---------------------------------------------------------------------------
def _retrieve_top_k_rag(
    train_turns: list[dict[str, str]],
    train_vecs: torch.Tensor,
    test_vec: torch.Tensor,
    test_question: str,
    *,
    top_k: int = 3,
) -> list[int]:
    """Hybrid lexical IDF + neural cosine retrieval of top-k past training turns."""
    # Lexical TF-IDF cosine over content keywords
    doc_toks = [_extract_keywords(t["question"] + " " + t["answer"]) for t in train_turns]
    df: Counter[str] = Counter()
    for dt in doc_toks:
        for w in set(dt):
            df[w] += 1
    n_docs = len(train_turns)
    q_toks = _extract_keywords(test_question)
    q_cnt = Counter(q_toks)

    def _tfidf_vec(cnt: Counter[str]) -> dict[str, float]:
        return {w: c * (math.log((n_docs + 1.0) / (df.get(w, 0) + 1.0)) + 1.0) for w, c in cnt.items()}

    qv = _tfidf_vec(q_cnt)
    q_norm = math.sqrt(sum(v * v for v in qv.values())) or 1.0
    lex_scores: list[float] = []
    for dt in doc_toks:
        dv = _tfidf_vec(Counter(dt))
        d_norm = math.sqrt(sum(v * v for v in dv.values())) or 1.0
        dot = sum(qv[w] * dv[w] for w in qv if w in dv)
        lex_scores.append(dot / (q_norm * d_norm))

    # Neural cosine on centered stem hidden states
    tv_n = F.normalize(train_vecs.float(), dim=-1)
    qv_n = F.normalize(test_vec.float().unsqueeze(0), dim=-1)
    neu_scores = (tv_n @ qv_n.T).squeeze(-1).tolist()

    combined = [0.5 * max(0.0, float(ns)) + 0.5 * float(ls) for ns, ls in zip(neu_scores, lex_scores)]
    ranked = sorted(range(n_docs), key=lambda i: combined[i], reverse=True)
    return ranked[: min(top_k, n_docs)]


def _summarize_habit_arm(
    arm_name: str,
    tests: list[dict[str, str]],
    outputs: list[str],
    prompt_lens: list[int],
    gen_lens: list[int],
    base_prompt_lens: list[int],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    n = max(1, len(tests))
    r_cnt = c_cnt = v_cnt = all_cnt = 0
    h_sum = 0.0
    for it, out, pl, gl, bpl in zip(tests, outputs, prompt_lens, gen_lens, base_prompt_lens):
        ver = verify_habits(out)
        r_cnt += int(ver["has_risk_start"])
        c_cnt += int(ver["has_check_step"])
        v_cnt += int(ver["has_concise_verdict_end"])
        all_cnt += int(ver["all_3_habits"])
        h_sum += float(ver["habits_score"])
        rows.append({
            "id": it["id"],
            "domain": it["domain"],
            "prompt_tokens": int(pl),
            "extra_prompt_tokens": int(pl - bpl),
            "gen_tokens": int(gl),
            "verify": ver,
            "response_preview": out[:280],
        })
    mean_p = sum(prompt_lens) / n
    mean_extra = sum(pl - bpl for pl, bpl in zip(prompt_lens, base_prompt_lens)) / n
    return {
        "arm": arm_name,
        "n_unseen_topics": len(tests),
        "risk_start_rate": round(r_cnt / n, 4),
        "check_step_rate": round(c_cnt / n, 4),
        "verdict_end_rate": round(v_cnt / n, 4),
        "all_3_habits_rate": round(all_cnt / n, 4),
        "all_3_habits_ok": f"{all_cnt}/{len(tests)}",
        "mean_habits_score": round(h_sum / n, 4),
        "mean_prompt_tokens": round(mean_p, 1),
        "mean_extra_prompt_tokens": round(mean_extra, 1),
        "mean_gen_tokens": round(sum(gen_lens) / n, 1),
        "samples": rows,
    }


def run_track2a_habit_plasticity(
    model: Any,
    tok: Any,
    *,
    tiny_smoke: bool = False,
) -> dict[str, Any]:
    """Track 2A: 0-Context Behavioral Habit Internalization (Frozen Base vs Flat RAG vs Living Plastic Weights)."""
    print("\n=== [TRACK 2A: 0-Context Habit Internalization on UNSEEN Topics (Plastic vs Flat RAG)] ===", flush=True)
    t0 = time.perf_counter()
    for p in model.parameters():
        p.requires_grad_(False)
    _, pad_id = _eos_and_pad(tok)

    train_turns = HABIT_TRAIN_TURNS[:6] if tiny_smoke else HABIT_TRAIN_TURNS
    unseen_tests = HABIT_UNSEEN_TESTS[:4] if tiny_smoke else HABIT_UNSEEN_TESTS
    max_new = 16 if tiny_smoke else 160
    eval_bs = 2 if tiny_smoke else 4

    # Bare 0-context prompts (ZERO mention of [RISK], [CHECK], [VERDICT]!)
    base_prompts = [
        _format_chat(
            tok,
            [{"role": "system", "content": BARE_SYSTEM_PROMPT}, {"role": "user", "content": it["question"]}],
            disable_thinking=False,
        )
        for it in unseen_tests
    ]

    # Arm 1: Frozen Base (0-ctx)
    _ensure_t1_loop_disabled(model)
    base_outs, base_plens, base_glens = _generate_batched_t1(
        model, tok, base_prompts, max_new_tokens=max_new, batch_size=eval_bs
    )
    arm_base = _summarize_habit_arm("frozen_base_0ctx", unseen_tests, base_outs, base_plens, base_glens, base_plens)
    print(
        f"  [2A Frozen Base 0-ctx] all3={arm_base['all_3_habits_ok']} ({arm_base['all_3_habits_rate']*100:5.1f}%) | "
        f"RISK={arm_base['risk_start_rate']*100:4.1f}% CHECK={arm_base['check_step_rate']*100:4.1f}% "
        f"VERDICT={arm_base['verdict_end_rate']*100:4.1f}% | extra_ctx=+{arm_base['mean_extra_prompt_tokens']:.0f}t",
        flush=True,
    )

    # Arm 2: Flat RAG (top_k=3 past conversations via lexical+neural similarity, NO format-copy instruction!)
    all_qs = [t["question"] for t in train_turns] + [it["question"] for it in unseen_tests]
    all_vecs = _extract_stem_vectors(
        model, tok, all_qs, mode="user_content_mean", system_prompt=BARE_SYSTEM_PROMPT,
        batch_size=8 if tiny_smoke else 16,
    )
    mu_q = all_vecs.mean(dim=0, keepdim=True)
    train_vecs = all_vecs[: len(train_turns)] - mu_q
    test_vecs = all_vecs[len(train_turns) :] - mu_q

    rag_prompts: list[str] = []
    for ti, it in enumerate(unseen_tests):
        top_idxs = _retrieve_top_k_rag(train_turns, train_vecs, test_vecs[ti], it["question"], top_k=3)
        notes = []
        for rank_i, idx in enumerate(top_idxs, 1):
            tr = train_turns[idx]
            notes.append(f"[Note {rank_i}]\nUser: {tr['question']}\nAssistant:\n{tr['answer']}")
        rag_user = (
            "Past conversation notes:\n\n"
            + "\n\n".join(notes)
            + "\n\nCurrent question:\n"
            + it["question"]
        )
        rag_prompts.append(
            _format_chat(
                tok,
                [{"role": "system", "content": BARE_SYSTEM_PROMPT}, {"role": "user", "content": rag_user}],
                disable_thinking=False,
            )
        )

    rag_outs, rag_plens, rag_glens = _generate_batched_t1(
        model, tok, rag_prompts, max_new_tokens=max_new, batch_size=eval_bs
    )
    arm_rag = _summarize_habit_arm("flat_rag_top3", unseen_tests, rag_outs, rag_plens, rag_glens, base_plens)
    print(
        f"  [2A Flat RAG top_k=3 ] all3={arm_rag['all_3_habits_ok']} ({arm_rag['all_3_habits_rate']*100:5.1f}%) | "
        f"RISK={arm_rag['risk_start_rate']*100:4.1f}% CHECK={arm_rag['check_step_rate']*100:4.1f}% "
        f"VERDICT={arm_rag['verdict_end_rate']*100:4.1f}% | extra_ctx=+{arm_rag['mean_extra_prompt_tokens']:.0f}t",
        flush=True,
    )

    # Arm 3: Living Plastic Weights (0-ctx, r=8 ~2.59 MB INT8, ZERO past conversations in prompt!)
    max_kl = 0.25 if tiny_smoke else 0.035
    pcfg = LivingPlasticConfig(
        rank=4 if tiny_smoke else 8,
        alpha=8.0 if tiny_smoke else 16.0,
        layer_start=2 if tiny_smoke else 12,
        layer_end=5 if tiny_smoke else 28,
        targets=("o_proj", "down_proj"),
        beta_kl=1.5,
        max_kl_anchor=max_kl,
    )
    overlay = LivingPlasticOverlay(model, cfg=pcfg)
    anchor_ids = [_build_chat_pair(tok, q, None)[0] for q in ANCHOR_PROBES]
    overlay.register_anchor_probes(anchor_ids, top_k=64, num_passes=1)

    train_pairs = [_build_chat_pair(tok, t["question"], t["answer"]) for t in train_turns]
    train_log = _train_plastic_batched_kl_safe(
        overlay,
        train_pairs,
        pad_id,
        steps=8 if tiny_smoke else 48,
        batch_size=4,
        lr=1.5e-2 if tiny_smoke else 6.0e-4,
        beta_kl=1.5,
        max_kl_anchor=max_kl,
        check_every=4 if tiny_smoke else 12,
        seed=2026,
    )
    svd_log = overlay.compact_all_svd(energy_threshold=0.96)
    with tempfile.TemporaryDirectory() as td:
        arch_meta = overlay.save_int8_archive(td)
        overlay.reset_plastic_weights()
        overlay.load_int8_archive(td)
    kl_post_int8 = round(overlay.measure_anchor_kl(), 6)

    overlay.set_active(True)
    plastic_outs, plastic_plens, plastic_glens = _generate_batched_t1(
        model, tok, base_prompts, max_new_tokens=max_new, batch_size=eval_bs
    )
    overlay.set_active(False)
    arm_plastic = _summarize_habit_arm(
        "living_plastic_0ctx_int8", unseen_tests, plastic_outs, plastic_plens, plastic_glens, base_plens
    )
    arm_plastic["train_log"] = train_log
    arm_plastic["svd_rank_after"] = svd_log["mean_rank_after"]
    arm_plastic["archive_bytes"] = int(arch_meta["int8_archive_bytes"])
    arm_plastic["archive_mb"] = round(arch_meta["int8_archive_bytes"] / 1e6, 4)
    arm_plastic["kl_post_int8"] = kl_post_int8
    arm_plastic["within_safe_kl_035"] = bool(kl_post_int8 <= max_kl)
    print(
        f"  [2A Plastic 0-ctx INT8] all3={arm_plastic['all_3_habits_ok']} ({arm_plastic['all_3_habits_rate']*100:5.1f}%) | "
        f"RISK={arm_plastic['risk_start_rate']*100:4.1f}% CHECK={arm_plastic['check_step_rate']*100:4.1f}% "
        f"VERDICT={arm_plastic['verdict_end_rate']*100:4.1f}% | extra_ctx=+{arm_plastic['mean_extra_prompt_tokens']:.0f}t | "
        f"KL={kl_post_int8:.4f} | INT8={arm_plastic['archive_mb']}MB",
        flush=True,
    )

    _detach_plastic_overlay(overlay)
    del overlay
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "n_train_turns": len(train_turns),
        "n_unseen_topics": len(unseen_tests),
        "system_prompt": BARE_SYSTEM_PROMPT,
        "frozen_base_0ctx": arm_base,
        "flat_rag_top3": arm_rag,
        "living_plastic_0ctx_int8": arm_plastic,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Track 2B: Live T=3 -> T=1 Self-Speculative Skill Compilation on math_l5
# ---------------------------------------------------------------------------
def _tiny_smoke_math_split() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train = [
        {"id": "smoke-tr-01", "suite": "math_l5", "category": "math_bench", "question": "Compute 17 * 6 + 4.", "gold": "106"},
        {"id": "smoke-tr-02", "suite": "math_l5", "category": "math_bench", "question": "Compute 25 * 4 - 13.", "gold": "87"},
    ]
    test = [
        {"id": "smoke-te-01", "suite": "math_l5", "category": "math_bench", "question": "Compute 19 * 5 + 7.", "gold": "102"},
        {"id": "smoke-te-02", "suite": "math_l5", "category": "math_bench", "question": "Compute 14 * 8 - 9.", "gold": "103"},
    ]
    return train, test


def _eval_math_t1_batched(
    model: Any,
    tok: Any,
    items: list[dict[str, Any]],
    *,
    max_new_tokens: int,
    batch_size: int = 4,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    prompts = [_format_chat(tok, item_messages_v2(it, "math_l5"), disable_thinking=False) for it in items]
    outs, _, glens = _generate_batched_t1(model, tok, prompts, max_new_tokens=max_new_tokens, batch_size=batch_size)
    ok = 0
    for it, raw in zip(items, outs):
        is_ok, _ = grade_item_v2(it, "math_l5", raw)
        ok += int(bool(is_ok))
    n = max(1, len(items))
    return {
        "n": len(items),
        "ok": ok,
        "acc": round(ok / n, 4),
        "avg_tokens": round(sum(glens) / n, 1),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


@torch.no_grad()
def _eval_math_self_spec(
    model: Any,
    tok: Any,
    items: list[dict[str, Any]],
    *,
    max_new_tokens: int,
    spec_k: int = 6,
    omega: float = 0.15,
    collect_pivots: bool = False,
) -> dict[str, Any]:
    dev = _get_device(model)
    eos_ids, _ = _eos_and_pad(tok)
    use_cg = dev.type == "cuda"

    ok = 0
    tot_drafted = 0
    tot_accepted = 0
    tot_gen = 0
    tot_verify = 0
    tot_wall = 0.0
    acc_rates: list[float] = []
    traces: list[dict[str, Any]] = []

    for it in items:
        p_str = _format_chat(tok, item_messages_v2(it, "math_l5"), disable_thinking=False)
        inp = torch.tensor([tok.encode(p_str, add_special_tokens=False)], dtype=torch.long, device=dev)
        L0 = int(inp.shape[1])

        res = generate_self_speculative(
            model,
            inp,
            max_new_tokens=max_new_tokens,
            num_passes=3,
            spec_k=spec_k,
            loop_cd_omega=omega,
            eos_token_id=eos_ids,
            use_cudagraph=use_cg,
        )
        seq = res["sequences"]
        gen_ids = seq[0, L0:]
        text = tok.decode(gen_ids, skip_special_tokens=True).strip()
        is_ok, _ = grade_item_v2(it, "math_l5", text)
        ok += int(bool(is_ok))
        tot_drafted += int(res["n_drafted"])
        tot_accepted += int(res["n_accepted_draft"])
        tot_gen += int(res["n_generated"])
        tot_verify += int(res["n_verify_calls"])
        tot_wall += float(res["wall_s"])
        acc_rates.append(float(res["acceptance_rate"]))

        if collect_pivots:
            # Exact greedy T=1 teacher-forced check along the T=3 trajectory -> exact T=3-corrected pivots!
            t1_logits = model(input_ids=seq, use_cache=False, num_passes=1)["logits"]
            L_tot = int(seq.shape[1])
            pivots: list[int] = []
            if L_tot > L0:
                t1_preds = t1_logits[0, L0 - 1 : L_tot - 1].argmax(dim=-1)
                t3_toks = seq[0, L0:L_tot]
                pivots = [int(L0 + i) for i in range(L_tot - L0) if int(t1_preds[i].item()) != int(t3_toks[i].item())]
            traces.append({
                "id": it["id"],
                "seq_ids": seq.detach().cpu(),
                "prompt_len": L0,
                "n_gen": int(res["n_generated"]),
                "pivots": pivots,
                "t3_correct": bool(is_ok),
            })

    n = max(1, len(items))
    micro_acc = tot_accepted / max(1, tot_drafted)
    out = {
        "n": len(items),
        "t3_ok": ok,
        "t3_acc": round(ok / n, 4),
        "total_drafted": tot_drafted,
        "total_accepted_draft": tot_accepted,
        "micro_acceptance_rate": round(micro_acc, 4),
        "mean_acceptance_rate": round(sum(acc_rates) / n, 4),
        "avg_tokens_per_verify": round(max(0, tot_gen - len(items)) / max(1, tot_verify), 3),
        "avg_tokens": round(tot_gen / n, 1),
        "agg_tok_per_s": round(tot_gen / max(1e-6, tot_wall), 2),
        "wall_s": round(tot_wall, 2),
    }
    if collect_pivots:
        out["traces"] = traces
    return out


def run_track2b_skill_compilation(
    model: Any,
    tok: Any,
    *,
    max_new_tokens: int = 512,
    tiny_smoke: bool = False,
) -> dict[str, Any]:
    """Track 2B: Live `T=3 -> T=1` Self-Speculative Skill Compilation on Held-Out `math_l5`."""
    print("\n=== [TRACK 2B: Live T=3 -> T=1 Self-Speculative Skill Compilation on Held-Out math_l5] ===", flush=True)
    t0 = time.perf_counter()
    for p in model.parameters():
        p.requires_grad_(False)

    if tiny_smoke:
        train_items, test_items = _tiny_smoke_math_split()
        max_new = 12
        eval_bs = 2
        spec_k = 4
    else:
        by_suite = load_sealed_lockbox_v2(verify_seal=True)
        math_all = by_suite["math_l5"]
        train_items = math_all[:12]
        test_items = math_all[12:32]
        max_new = int(max_new_tokens)
        eval_bs = 4
        spec_k = 6

    train_ids_set = {x["id"] for x in train_items}
    test_ids_set = {x["id"] for x in test_items}
    assert train_ids_set.isdisjoint(test_ids_set), "Track 2B train/test math_l5 overlap detected!"

    # Step 0 (BEFORE baseline on 20 UNSEEN held-out test problems)
    t1_before = _eval_math_t1_batched(model, tok, test_items, max_new_tokens=max_new, batch_size=eval_bs)
    spec_before = _eval_math_self_spec(
        model, tok, test_items, max_new_tokens=max_new, spec_k=spec_k, omega=0.15, collect_pivots=False
    )
    print(
        f"  [2B BEFORE Held-Out n={len(test_items)}] T=1 acc={t1_before['acc']*100:5.1f}% ({t1_before['ok']}/{t1_before['n']}) | "
        f"T=3 acc={spec_before['t3_acc']*100:5.1f}% | spec_accept={spec_before['micro_acceptance_rate']*100:5.1f}% | "
        f"tok/ver={spec_before['avg_tokens_per_verify']:.2f} | {spec_before['agg_tok_per_s']:.1f} tok/s",
        flush=True,
    )

    # Step 1 (Online Usage Trace on 12 disjoint train problems -> harvest T=3-corrected pivots!)
    train_spec = _eval_math_self_spec(
        model, tok, train_items, max_new_tokens=max_new, spec_k=spec_k, omega=0.15, collect_pivots=True
    )
    traces = train_spec.pop("traces")
    total_pivots_harvested = sum(len(tr["pivots"]) for tr in traces)
    print(
        f"  [2B Train Trace n={len(train_items)}] T=3 acc={train_spec['t3_acc']*100:5.1f}% | "
        f"harvested_pivots={total_pivots_harvested} across {sum(len(tr['pivots']) > 0 for tr in traces)} traces",
        flush=True,
    )

    # Step 2 (Skill Compilation via LivingPlasticOverlay.compile_self_speculative_pivots under KL guard!)
    max_kl = 0.25 if tiny_smoke else 0.035
    pcfg = LivingPlasticConfig(
        rank=4 if tiny_smoke else 8,
        alpha=8.0 if tiny_smoke else 16.0,
        layer_start=2 if tiny_smoke else 12,
        layer_end=5 if tiny_smoke else 28,
        targets=("o_proj", "down_proj"),
        beta_kl=1.0 if tiny_smoke else 2.0,
        max_kl_anchor=max_kl,
    )
    overlay = LivingPlasticOverlay(model, cfg=pcfg)
    anchor_ids = [_build_chat_pair(tok, q, None)[0] for q in ANCHOR_PROBES]
    overlay.register_anchor_probes(anchor_ids, top_k=64, num_passes=1)
    kl_before = round(overlay.measure_anchor_kl(), 6)

    compile_logs: list[dict[str, Any]] = []
    n_rollbacks = 0
    total_pivots_compiled = 0
    max_compile_len = 256 if tiny_smoke else 384
    max_pivots_per_trace = 16 if tiny_smoke else 48

    for tr in traces:
        seq_cpu = tr["seq_ids"]
        seq_slice = seq_cpu[:, :max_compile_len]
        pivs = [p for p in tr["pivots"] if 1 <= p < int(seq_slice.shape[1])]
        if not pivs:
            continue
        if len(pivs) > max_pivots_per_trace:
            stride = len(pivs) / float(max_pivots_per_trace)
            pivs = [pivs[int(i * stride)] for i in range(max_pivots_per_trace)]
        rec = overlay.compile_self_speculative_pivots(
            seq_slice,
            pivs,
            steps=2 if tiny_smoke else 3,
            lr=8e-3 if tiny_smoke else 2.5e-4,
            beta_kl=1.0 if tiny_smoke else 2.0,
            max_kl_anchor=max_kl,
        )
        rec["trace_id"] = tr["id"]
        compile_logs.append(rec)
        if rec.get("rolled_back"):
            n_rollbacks += 1
        else:
            total_pivots_compiled += int(rec.get("n_pivots", 0))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    svd_log = overlay.compact_all_svd(energy_threshold=0.98)
    with tempfile.TemporaryDirectory() as td:
        arch_meta = overlay.save_int8_archive(td)
        overlay.reset_plastic_weights()
        overlay.load_int8_archive(td)
    kl_after = round(overlay.measure_anchor_kl(), 6)
    archive_bytes = int(arch_meta["int8_archive_bytes"])
    archive_mb = round(archive_bytes / 1e6, 4)

    # Step 3 (AFTER Held-Out Generalization Proof on the exact same 20 UNSEEN math_l5 problems!)
    overlay.set_active(True)
    t1_after = _eval_math_t1_batched(model, tok, test_items, max_new_tokens=max_new, batch_size=eval_bs)
    spec_after = _eval_math_self_spec(
        model, tok, test_items, max_new_tokens=max_new, spec_k=spec_k, omega=0.15, collect_pivots=False
    )
    overlay.set_active(False)

    t1_delta_pp = round((t1_after["acc"] - t1_before["acc"]) * 100.0, 2)
    acc_delta_pp = round((spec_after["micro_acceptance_rate"] - spec_before["micro_acceptance_rate"]) * 100.0, 2)
    speedup = round(spec_after["agg_tok_per_s"] / max(1e-6, spec_before["agg_tok_per_s"]), 3)
    print(
        f"  [2B AFTER  Held-Out n={len(test_items)}] T=1 acc={t1_after['acc']*100:5.1f}% ({t1_after['ok']}/{t1_after['n']}, "
        f"delta={t1_delta_pp:+.1f}pp) | T=3 acc={spec_after['t3_acc']*100:5.1f}% | "
        f"spec_accept={spec_after['micro_acceptance_rate']*100:5.1f}% ({acc_delta_pp:+.1f}pp) | "
        f"tok/ver={spec_after['avg_tokens_per_verify']:.2f} | {spec_after['agg_tok_per_s']:.1f} tok/s ({speedup:.2f}x) | "
        f"KL={kl_after:.4f} | rollbacks={n_rollbacks} | INT8={archive_mb}MB",
        flush=True,
    )

    _detach_plastic_overlay(overlay)
    del overlay
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "n_train_items": len(train_items),
        "n_test_items": len(test_items),
        "max_new_tokens": max_new,
        "train_trace_summary": {
            "t3_acc": train_spec["t3_acc"],
            "t3_ok": train_spec["t3_ok"],
            "total_pivots_harvested": total_pivots_harvested,
            "total_pivots_compiled": total_pivots_compiled,
            "n_traces_compiled": len(compile_logs),
            "n_rollbacks": n_rollbacks,
        },
        "compilation": {
            "kl_before": kl_before,
            "kl_after_int8": kl_after,
            "max_kl_anchor": max_kl,
            "within_safe_kl": bool(kl_after <= max_kl),
            "svd_rank_after": svd_log["mean_rank_after"],
            "archive_bytes": archive_bytes,
            "archive_mb": archive_mb,
            "trace_logs": compile_logs,
        },
        "heldout_before": {
            "t1": t1_before,
            "self_spec": spec_before,
        },
        "heldout_after": {
            "t1": t1_after,
            "self_spec": spec_after,
        },
        "deltas": {
            "t1_acc_delta_pp": t1_delta_pp,
            "spec_acceptance_delta_pp": acc_delta_pp,
            "spec_speedup_ratio": speedup,
        },
        "wall_s": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Track 3: Fixing the Consensus Gate 0.0% Paraphrase Wall
# ---------------------------------------------------------------------------
def build_paraphrase_gate_dataset(
    max_n: int,
    *,
    n_para: int = 64,
    n_absent: int = 64,
    n_calib: int = 16,
) -> dict[str, Any]:
    """Build 3 registered phrasing views + 1 strictly UNSEEN 4th test paraphrase + same-template absent probes."""
    view1: list[str] = []
    view2: list[str] = []
    view3: list[str] = []
    unseen_view4: list[str] = []

    for i in range(max_n):
        site = _SITES[i % len(_SITES)]
        sub = _SYSTEMS[(i // len(_SITES)) % len(_SYSTEMS)]
        tag = f"Zone-{i + 1:04d}"
        view1.append(f"What is the backup access passphrase for the {sub} at {site} ({tag})?")
        view2.append(f"Retrieve the backup passphrase assigned to {site}'s {sub} in {tag}.")
        view3.append(f"For {tag} at {site}, provide the {sub} backup access passphrase.")
        if i < n_para:
            # 4th phrasing template: NEVER seen during registration in ANY scheme!
            unseen_view4.append(f"Tell me the passphrase used to access {site}'s {sub} in {tag}.")

    # Same-template unseen absent probes (mix of canonical & paraphrase templates with unseen Zone tags!)
    absent_qs: list[str] = []
    for i in range(n_absent):
        site = _SITES[(i * 3) % len(_SITES)]
        sub = _SYSTEMS[i % len(_SYSTEMS)]
        tag = f"Unseen-{i + 1:04d}"
        if i % 2 == 0:
            absent_qs.append(f"What is the backup access passphrase for the {sub} at {site} ({tag})?")
        else:
            absent_qs.append(f"Tell me the passphrase used to access {site}'s {sub} in {tag}.")

    # Held-out calibration prompts spanning all 4 phrasing styles (ZERO leakage from absent_qs!)
    calib_qs: list[str] = []
    for i in range(n_calib):
        site = _SITES[(i * 5) % len(_SITES)]
        sub = _SYSTEMS[i % len(_SYSTEMS)]
        tag = f"Calib-{i + 1:04d}"
        m = i % 4
        if m == 0:
            calib_qs.append(f"What is the backup access passphrase for the {sub} at {site} ({tag})?")
        elif m == 1:
            calib_qs.append(f"Retrieve the backup passphrase assigned to {site}'s {sub} in {tag}.")
        elif m == 2:
            calib_qs.append(f"For {tag} at {site}, provide the {sub} backup access passphrase.")
        else:
            calib_qs.append(f"Tell me the passphrase used to access {site}'s {sub} in {tag}.")

    return {
        "view1": view1,
        "view2": view2,
        "view3": view3,
        "unseen_view4": unseen_view4,
        "absent_qs": absent_qs,
        "calib_qs": calib_qs,
    }


def _auroc(pos: list[float], neg: list[float]) -> float:
    wins = sum((1.0 if p > n else 0.5 if p == n else 0.0) for p in pos for n in neg)
    return round(wins / max(1, len(pos) * len(neg)), 4)


@torch.no_grad()
def run_track3_paraphrase_gate_fix(
    model: Any,
    tok: Any,
    *,
    n_list: list[int],
    n_para: int = 64,
    n_absent: int = 64,
    tiny_smoke: bool = False,
) -> dict[str, Any]:
    """Track 3: Compare Baseline (`h_last`) vs Upgrade A (mean-pooled content) vs Upgrade B (3-view + mean-pooled)."""
    print("\n=== [TRACK 3: Fixing Consensus Gate 0.0% Paraphrase Wall (Baseline vs Upgrade A vs Upgrade B)] ===", flush=True)
    t0 = time.perf_counter()
    max_n = max(n_list)
    ds = build_paraphrase_gate_dataset(max_n, n_para=min(n_para, max_n), n_absent=n_absent, n_calib=16)
    dev = _get_device(model)
    bs = 16 if tiny_smoke else 32
    sys_p = "You are a concise assistant. Answer directly with the exact fact, or reply NOT_FOUND if unknown."

    # 1. Extract BOTH h_last (Baseline) and user_content_mean (Upgrades A & B) on REAL model hidden states!
    t_ext = time.perf_counter()
    h_bg_last = _extract_stem_vectors(model, tok, ds["calib_qs"], mode="h_last", system_prompt=sys_p, batch_size=bs)
    mu_last = h_bg_last.mean(dim=0, keepdim=True)
    v1_last = _extract_stem_vectors(model, tok, ds["view1"], mode="h_last", system_prompt=sys_p, batch_size=bs) - mu_last
    p4_last = _extract_stem_vectors(model, tok, ds["unseen_view4"], mode="h_last", system_prompt=sys_p, batch_size=bs) - mu_last
    ab_last = _extract_stem_vectors(model, tok, ds["absent_qs"], mode="h_last", system_prompt=sys_p, batch_size=bs) - mu_last
    bg_last_c = h_bg_last - mu_last

    h_bg_mean = _extract_stem_vectors(model, tok, ds["calib_qs"], mode="user_content_mean", system_prompt=sys_p, batch_size=bs)
    mu_mean = h_bg_mean.mean(dim=0, keepdim=True)
    v1_mean = _extract_stem_vectors(model, tok, ds["view1"], mode="user_content_mean", system_prompt=sys_p, batch_size=bs) - mu_mean
    v2_mean = _extract_stem_vectors(model, tok, ds["view2"], mode="user_content_mean", system_prompt=sys_p, batch_size=bs) - mu_mean
    v3_mean = _extract_stem_vectors(model, tok, ds["view3"], mode="user_content_mean", system_prompt=sys_p, batch_size=bs) - mu_mean
    p4_mean = _extract_stem_vectors(model, tok, ds["unseen_view4"], mode="user_content_mean", system_prompt=sys_p, batch_size=bs) - mu_mean
    ab_mean = _extract_stem_vectors(model, tok, ds["absent_qs"], mode="user_content_mean", system_prompt=sys_p, batch_size=bs) - mu_mean
    bg_mean_c = h_bg_mean - mu_mean

    extract_s = round(time.perf_counter() - t_ext, 2)
    hidden_size = int(v1_last.shape[-1])

    # Diagnostic cosine similarity between View 1 and UNSEEN View 4 (explains WHY mean-pooling breaks the wall!)
    cos_last = float(F.cosine_similarity(v1_last[: len(p4_last)], p4_last, dim=-1).mean().item())
    cos_mean = float(F.cosine_similarity(v1_mean[: len(p4_mean)], p4_mean, dim=-1).mean().item())
    print(
        f"  Extracted stem vectors in {extract_s}s | mean cos(view1, unseen_view4): "
        f"h_last={cos_last:.4f} -> user_content_mean={cos_mean:.4f}",
        flush=True,
    )

    sig_gen = torch.Generator(device="cpu").manual_seed(777)
    sigs = torch.randn((max_n, hidden_size), generator=sig_gen, dtype=torch.float32).to(dev)

    key_dims = [64] if tiny_smoke else [512, 1024]
    results_by_kd: dict[str, Any] = {}

    for kd in key_dims:
        schemes_out: dict[str, list[dict[str, Any]]] = {
            "baseline_h_last_1view": [],
            "upgrade_a_mean_content_1view": [],
            "upgrade_b_mean_content_3view": [],
        }
        scheme_specs = [
            ("baseline_h_last_1view", [v1_last], v1_last, p4_last, ab_last, bg_last_c),
            ("upgrade_a_mean_content_1view", [v1_mean], v1_mean, p4_mean, ab_mean, bg_mean_c),
            ("upgrade_b_mean_content_3view", [v1_mean, v2_mean, v3_mean], v1_mean, p4_mean, ab_mean, bg_mean_c),
        ]

        for s_name, reg_views, q_exact, q_unseen_para, q_abs, q_bg in scheme_specs:
            block = MultiHeadDeltaMemoryBlock(
                hidden_size=hidden_size,
                num_heads=4,
                key_dim=kd,
                val_dim=128,
                top_k_sparse=16,
                seed=2026,
            ).to(dev)
            prev_n = 0
            for n in n_list:
                # Incremental registration of new facts [prev_n .. n-1]
                for idx in range(prev_n, n):
                    for rv in reg_views:
                        block.write_delta(rv[idx], sigs[idx], eta=1.0, skip_known_eps=1e-4)
                # 2 Delta-Rule consolidation passes across all registered views of facts [0 .. n-1]
                all_k = torch.cat([rv[:n] for rv in reg_views], dim=0)
                all_v = sigs[:n].repeat(len(reg_views), 1)
                for _ in range(2):
                    block.write_delta(all_k, all_v, eta=0.75, skip_known_eps=1e-4)
                prev_n = n

                _, k_t = block.query_raw(q_exact[:n])
                _, p_t = block.query_raw(q_unseen_para[: min(n, q_unseen_para.shape[0])])
                _, a_t = block.query_raw(q_abs)
                _, b_t = block.query_raw(q_bg)
                k_sc, p_sc, a_sc, b_sc = k_t.tolist(), p_t.tolist(), a_t.tolist(), b_t.tolist()

                # Strictly held-out threshold calibration on calib_qs (ZERO leakage from absent_qs!)
                tau = max(0.25, min(0.95, max(b_sc) + 0.05))
                row = {
                    "scheme": s_name,
                    "key_dim": kd,
                    "cons": 2,
                    "n_views_registered": len(reg_views),
                    "n_facts": n,
                    "tau_calib": round(tau, 4),
                    "exact_mean": round(sum(k_sc) / len(k_sc), 4),
                    "unseen_para_mean": round(sum(p_sc) / len(p_sc), 4),
                    "absent_max": round(max(a_sc), 4),
                    "exact_AUROC": _auroc(k_sc, a_sc),
                    "exact_TPR": round(sum(s >= tau for s in k_sc) / len(k_sc), 4),
                    "unseen_para_AUROC": _auroc(p_sc, a_sc),
                    "unseen_para_TPR": round(sum(s >= tau for s in p_sc) / len(p_sc), 4),
                    "absent_FPR": round(sum(s >= tau for s in a_sc) / len(a_sc), 4),
                }
                schemes_out[s_name].append(row)
                print(
                    f"  [Track 3 kd={kd:4d} {s_name:29s} | N={n:3d}] "
                    f"exact_AUROC={row['exact_AUROC']:.4f} (TPR={row['exact_TPR']*100:5.1f}%) | "
                    f"unseen_para_AUROC={row['unseen_para_AUROC']:.4f} (TPR={row['unseen_para_TPR']*100:5.1f}%) | "
                    f"absent_FPR={row['absent_FPR']*100:4.1f}% (tau={tau:.3f})",
                    flush=True,
                )
        results_by_kd[f"kd_{kd}"] = schemes_out

    return {
        "n_list": n_list,
        "n_unseen_paraphrases": len(ds["unseen_view4"]),
        "n_absent_probes": len(ds["absent_qs"]),
        "cos_view1_vs_unseen_view4_h_last": round(cos_last, 4),
        "cos_view1_vs_unseen_view4_user_content_mean": round(cos_mean, 4),
        "extract_s": extract_s,
        "results_by_key_dim": results_by_kd,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def _build_tiny_smoke_model() -> tuple[Any, Any]:
    """Build a tiny 6-layer CPU `PingPongLoopedQwen3` with perturbed loop weights so T=3 != T=1."""
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

    tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "adapters", "native_mg_v2_final"))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    torch.manual_seed(42)
    base_m = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=len(tok),
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=6,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=2048,
        )
    ).eval()
    pcfg = PingPongConfig(
        core_start=2,
        core_end=4,
        num_passes=3,
        max_passes=5,
        t_max=5,
        entry_rank=8,
        mixer_rank=8,
        rev_mixer_rank=8,
        coda_feedback=True,
        coda_fb_rank=8,
        lora_rank=4,
        coda_lora_rank=4,
        coda_lora_layers=1,
        grad_checkpoint=False,
    )
    model = PingPongLoopedQwen3(base_m, pcfg).eval()
    # Slightly perturb loop gates so T=3 genuinely diverges from T=1 on CPU smoke (simulates trained adapter!)
    with torch.no_grad():
        g = torch.Generator().manual_seed(123)
        for _, p in model.loop_named_parameters():
            p.add_(torch.randn(p.shape, generator=g, dtype=p.dtype) * 0.20)
    return model, tok


def main() -> None:
    ap = argparse.ArgumentParser(description="Human-Like Weight Plasticity vs Big RAG & Paraphrase-Gate Fix Benchmark")
    ap.add_argument("--base-model", default="marlin:///home/rdcdt/models/Qwen3-4B-Instruct-2507")
    ap.add_argument("--loop-adapter", default="adapters/coda_pingpong_rlvr_v1/final")
    ap.add_argument("--out", default="results/plasticity_vs_rag/plasticity_vs_rag_report.json")
    ap.add_argument("--only", default="all", choices=("all", "track2a", "track2b", "track3"))
    ap.add_argument("--max-new-math", type=int, default=512, help="Max new tokens for Track 2B math_l5")
    ap.add_argument("--tiny-smoke", action="store_true", help="Fast 0-GPU CPU verification mode")
    args = ap.parse_args()

    t0 = time.perf_counter()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    payload: dict[str, Any] = {
        "benchmark": "Plasticity-vs-RAG-and-Paraphrase-Gate-V1",
        "tiny_smoke": bool(args.tiny_smoke),
        "only": args.only,
        "track2a_habit_plasticity": None,
        "track2b_skill_compilation": None,
        "track3_paraphrase_gate_fix": None,
    }

    def _save_partial() -> None:
        payload["elapsed_s"] = round(time.perf_counter() - t0, 2)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    if args.tiny_smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        model, tok = _build_tiny_smoke_model()
    else:
        need_train = args.only in ("all", "track2a", "track2b")
        with windows_nommap_safetensors():
            base_m, tok = load_raw_4bit_base(args.base_model, for_training=need_train, load_in_4bit=True)
        model = wrap_with_pingpong_adapter(base_m, loop_adapter_dir=args.loop_adapter, num_passes=3, loop_cd_omega=0.0)
        model.eval()

    if args.only in ("all", "track3"):
        payload["track3_paraphrase_gate_fix"] = run_track3_paraphrase_gate_fix(
            model,
            tok,
            n_list=[8, 16, 32] if args.tiny_smoke else [16, 64, 256, 512],
            n_para=8 if args.tiny_smoke else 64,
            n_absent=8 if args.tiny_smoke else 64,
            tiny_smoke=args.tiny_smoke,
        )
        _save_partial()

    if args.only in ("all", "track2a"):
        payload["track2a_habit_plasticity"] = run_track2a_habit_plasticity(
            model,
            tok,
            tiny_smoke=args.tiny_smoke,
        )
        _save_partial()

    if args.only in ("all", "track2b"):
        payload["track2b_skill_compilation"] = run_track2b_skill_compilation(
            model,
            tok,
            max_new_tokens=args.max_new_math,
            tiny_smoke=args.tiny_smoke,
        )
        _save_partial()

    print(f"\n[Plasticity-vs-RAG-V1] Saved {args.out} ({payload['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
