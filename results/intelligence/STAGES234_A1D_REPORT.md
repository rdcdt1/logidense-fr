# Track A-1d Stages 2–4 — résultats finaux (25 déc. 2026)

Résultats bruts : `results/intelligence/qwen35_paper_b_upgrades_a1d_stages234.json` (tous les stages `status=complete`).
Checkpoints ajoutés : `adapters/qwen3_dense_learned_kv_bank_a1d.pt` et `adapters/qwen35_learned_salience_only_2mb_a1d.pt`.
Le run 1B `oneb_msal16384` a été arrêté sur demande à 37 001 216 tokens (1 982 tok/s, KV 530 MB, pic 4 183 MB) pour libérer le GPU. Aucun fichier du paper gelé n'a été modifié.

## Stage 2a — DeltaS vs H2O accumulé vs salience apprise

Définitions implémentées :
- **DeltaS** : par bloc de 64 tokens, sur les 8 couches GDN [2,6,10,14,18,22,26,30], drift normalisé `||S_after-S_before||_F/(||S_before||_F+1e-6)` ; score d'un token = moyenne des drifts des 8 couches pour son bloc. Prepass streaming O(1) : les couches full-attention sont roulées Sink64+Win512, l'état GDN reste exact. Les tokens décodés sans score de drift reçoivent 0.
- **H2O accumulé vrai** : à chaque chunk de prefill et chaque pas de décodage, masse d'attention softmax exacte `Q@K^T/sqrt(d)` après RoPE, sommée sur têtes de requête et positions de requête, accumulée par clé à travers toute la séquence ; Top-M par masse accumulée, récursivement avec Sink64+Win512.

| Tâche | naive_rolling | DeltaS | H2O accumulé | learned_salience_only |
|---|---:|---:|---:|---:|
| NIAH évincé 4k–32k, n=12, m_sal=64 | 0/12 (0 %) | 0/12 (0 %) | 0/12 (0 %) | **12/12 (100 %)** |
| Real Multi-Hop QA 16k–64k, n=9, max_new=512, m_sal=128 | 0/9 (0 %) | 0/9 (0 %) | 0/9 (0 %) | **9/9 (100 %)** |

KV fixe max : 19,19 MB (naive), 21,19 MB (DeltaS/H2O) sur NIAH ; 22,0 MB (naive), 26,0 MB (DeltaS/H2O/learned m_sal=128) sur QA. Les heuristiques s'arrêtent souvent tôt (réponses fausses) ; le bank appris répond correctement aux 21 tâches. À noter : les 3 lignes QA 16k de la première exécution (avant optimisation du prepass DeltaS) sont identiques aux 3 autres longueurs : 0 pour toutes les heuristiques, 1 pour learned.

## Stage 2b — RULER-style, saturation multi-faits, PPL réel

### RULER-style 16k & 32k, m_sal=128, greedy max_new=256 (diagnostics maison, pas le harness RULER officiel)
| Tâche | naive | H2O accum. | DeltaS | learned_salience_only |
|---|---:|---:|---:|---:|
| Multi-Key : 8 UUID enterrés, rappel des 8 | 0/8 aux 2 longueurs | 0/8 | 0/8 | **0/8 aux 2 longueurs** (sortie UUID dégradée/formatée) |
| Multi-Value : 4 valeurs pour 1 clé | 0/4 aux 2 | 0/4 | 0/4 | **4/4 au 16k et 4/4 au 32k** |
| Variable Tracking 4 sauts X0→X1→X2→X3→valeur | 0/1 aux 2 | 0/1 | 0/1 | **1/1 au 16k et 1/1 au 32k** |

Bilan tâches complètes : learned 4/6 (66,7 %), 10/26 items rappelés (38,5 %) ; toutes les heuristiques 0/26. Le bank appris réussit Multi-Value et le chaînage 4 sauts mais échoue au rappel multi-UUID. Résultat négatif à rapporter tel quel.

### Saturation multi-faits à 16 384t, K passcodes simultanés, salience-only, m_lat=0, zéro réentraînement
| M_sal | K=4 | K=8 | K=16 | K=32 | Moyenne | KV fixe observé |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 4/4 100 % | 3/8 37,5 % | 3/16 18,75 % | 2/32 6,25 % | 40,62 % | 21,03–23,00 MB |
| 64 | 4/4 100 % | 5/8 62,5 % | 3/16 18,75 % | 2/32 6,25 % | 46,88 % | 22,03–24,00 MB |
| 128 | 4/4 100 % | 8/8 100 % | 11/16 68,75 % | 24/32 75,0 % | 85,94 % | 24,03–26,00 MB |
| 256 | 4/4 100 % | 8/8 100 % | 16/16 100 % | 31/32 96,88 % | 99,22 % | 28,03–30,00 MB |
| 512 | 4/4 100 % | 8/8 100 % | 16/16 100 % | 32/32 100 % | **100 %** | 36,03–38,00 MB |

Loi capacité nette : M=256 presque parfait (99,2 %) et M=512 parfait ; M≤64 s'effondre dès 8 faits. Chaque slot de saillance coûte ~32 KiB pour les 8 couches ; KV fixe augmente par paliers. (K=4/K=8/K=16/K=32 utilisent des prompts différents, d'où la légère variation de KV à M fixé.)

### PPL sur 4 documents réels disjoints de 8 192t (`authentic_mix.jsonl`), évaluation teacher-forced sur les 4 096 derniers tokens après folding
| Arm | PPL moyenne | PPL géom. | NLL moyen | Δ vs Full-KV | KV fixe moyen |
|---|---:|---:|---:|---:|---:|
| Full-KV O(L) | **2,9899** | 2,9720 | 1,08925 | — | 256,0 MB |
| naive_rolling | 3,1728 | 3,1493 | 1,14718 | +6,12 % | 18,0 MB |
| heuristic_deltas | 3,1639 | 3,1440 | 1,14549 | +5,82 % | 20,0 MB |
| heuristic_h2o_accum | 3,1566 | 3,1337 | 1,14220 | +5,58 % | 20,0 MB |
| learned_salience_only (M=64) | 3,2212 | 3,1983 | 1,16263 | +7,74 % | 20,0 MB |
| learned_dual_channel (32+32) | 3,2430 | 3,2197 | 1,16927 | +8,47 % | 20,0 MB |

Vérité honnête : sur la PPL de documents réels, les banks appris sont **légèrement pires** que naive_rolling et des heuristiques ; H2O accumulé est le meilleur des arms O(1) mais reste +5,58 % au-dessus du Full-KV. Les banks appris sont donc utiles pour le rappel verbatim ciblé, pas pour la modélisation de langue générale.

## Stage 3 — Preuve croisée dense Qwen3-4B (36 couches full-attn, 0 GDN) vs hybride Qwen3.5-4B

- Modèle dense chargé via `marlin_qwen3.load_marlin_4bit_on_the_fly` (252 couches Marlin, SNR 21,05 dB, 78,8 s).
- Bank consolidateur générique `LayerKVConsolidator` : 36 couches, Hkv=8, Hq=32, D=128, rot=128, config entraînement m_sal=32,m_lat=32 ; **24 994 944 paramètres** ; checkpoint 100,18 MB (fp32).
- Entraînement identique SDPA distillation, 48 séquences disjointes (~2k), 3 époques, recapture streaming (RAM limitée), **344,5 s** : epoch1 learned SDPA 0,03860 vs rolling 0,04998 (−22,77 %) ; epoch2 0,03419 (−31,59 %) ; epoch3 0,03135 (−37,27 %) ; sal_kl 13,91→2,30→1,84.

### Erreur SDPA tenue à l'écart, 16 séquences × 36 couches = 576 évaluations
| Arm | Erreur SDPA | Réduction vs naive_rolling |
|---|---:|---:|
| naive_rolling | 0,04625 | — |
| heuristic_kv_norm | 0,03736 | −19,22 % |
| heuristic_h2o_snapkv | 0,03612 | −21,90 % |
| learned_latent_only | 0,04386 | −5,17 % |
| **learned_salience_only** | **0,02680** | **−42,05 %** |
| learned_dual_channel | 0,02892 | −37,47 % |

### NIAH évincé 4k–16k, n=9 (3 longueurs × 3 profondeurs), greedy max_new=24
| Arm | Hits | KV fixe max |
|---|---:|---:|
| naive_rolling | 0/9 | 21,38 MB |
| heuristic_kv_norm | 0/9 | 22,50 MB |
| heuristic_h2o_snapkv | 0/9 | 22,50 MB |
| learned_latent_only | 0/9 | 22,50 MB |
| **learned_salience_only** | **3/9 (33,3 %)** | 23,62 MB |
| learned_dual_channel | 0/9 | 23,62 MB |

Les 3 seuls succès dense sont les 3 sondes de 4k ; 0/6 à 8k et 16k. Sur l'hybride, le même type de bank salience-only obtient 12/12 de 4k à 32k (et 9/9 en QA réelle). Interprétation soutenue : la salience apprise améliore bien l'erreur d'attention sur le dense (meilleure arm, −42 %), mais sans les 24 couches GDN elle ne suffit pas à la récupération verbatim au-delà de 4k dans ce budget d'entraînement. C'est une preuve mécanistique en faveur de la **division du travail hybride** : GDN = compression sémantique lisse, couches full-attention = rétention exacte. Limite : une seule graine, modèle dense peut-être sous-entraîné ; ne pas surgénéraliser.

## Stage 4 — Checkpoint standalone salience-only (~2,1 MB actifs) sur Lockbox V2 scellé

- Bank neuf `M_sal=64, M_lat=0` ; params module 5 275 776 ; **scorer actif 1 056 800 params = 2,114 MB en BF16**. Le fichier `.pt` générique pèse 21 150 253 octets (21,15 MB) car `save()` sérialise aussi en fp32 les tenseurs latents inutilisés ; aucun canal latent n'est utilisé à l'inférence.
- Entraînement 3 époques, 48 séquences disjointes, **21,42 s** : learned SDPA 0,0395→0,0368→0,0360 vs naive rolling 0,0753 ; réduction d'erreur 47,46 %→51,06 %→**52,12 %** ; sal_kl 2,49→1,41→1,29.
- Protocole exact a1c Control2b : Lockbox V2 scellé n=50 par suite ; les items tronqués au baseline 1 536t sont régénérés avec le checkpoint standalone `m_sal=64,m_lat=0`, `max_new=4096`, `sink_tokens=longueur du prompt`, `window=512`, `stop_on_boxed_repeat=2` ; les items finis au baseline sont conservés de `qwen35_pp_v2_lockbox_n50.json base_t1`.

| Suite n=50 @4k | Base 1 536t | Items finis base | Tronqués rerun | Secourus parmi tronqués | **Combiné O(1) standalone** | W/L vs base | McNemar p | KV fixe max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| math_l5 | 28/50 | 28 | 21 | **6/21** | **34/50 = 68,0 %** | +6/−0 | 0,03125 | 47,44 MB |
| mmlu_pro_stem | 29/50 | 26 | 19 | **9/19** | **35/50 = 70,0 %** | +6/−0 | 0,03125 | 47,62 MB |

VRAM pic Stage4 : 2 766,2 MB. Les deux suites retrouvent le niveau des contrôles appris précédents (MMLU 70 %), avec un scorer salience pur ~2,1 MB actifs et zéro réentraînement à l'inférence. Le gain vient bien du secours des items tronqués (6/21 et9/19), sans perte sur les items déjà finis (W/L +6/−0 vs base1536).

## Limites générales
- Une seule graine ; benchmarks synthétiques maison pour NIAH/RULER/saturation ; n=9 QA réelle, n=4 documents PPL, n=50 par suite Lockbox.
- DeltaS implémenté au niveau bloc selon la définition fournie ; toute variante officielle au niveau token pourrait différer.
- PPL des heuristiques/learned utilise M=64 et chunks512, folding déclenché à128 tokens au-delà de la fenêtre ; Full-KV sans éviction.
- Dense Qwen3 : un seul entraînement 344 s, 3 époques ; le 0/6 au-delà de4k peut refléter le budget d'entraînement autant que l'architecture.
- Les résultats négatifs (PPL des banks appris, RULER Multi-Key, heuristiques0/21, dense3/9) sont à conserver dans le paper.
