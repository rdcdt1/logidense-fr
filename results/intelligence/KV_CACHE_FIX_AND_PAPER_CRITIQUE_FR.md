# LogiDense-FR — Pourquoi le run 10,5 M échoue, correctifs testés, et critique du paper « Beyond the KV Cache »

**Date :** 25 décembre 2026 (tests réalisés du 24 au 25 décembre)
**Périmètre :** Track A-1d (`eval_paper_b_10m_speed_a1d.py`, Qwen3.5-4B, bank KV apprise) + revue indépendante de `paper/beyond_kv_cache.md`.
**Aucun fichier source du projet n'a été modifié.** Les résultats expérimentaux agrégés sont dans `results/intelligence/qwen35_paper_b_retention_fixes.json`.

---

## 0. Résumé exécutif

1. **Cause du run 10,5 M raté : capacité de la banque de saillance, pas RoPE.**
   Le bank `learned_salience_only` garde un Top-`m_sal` exact par couche full-attention et par tête KV. Avec `m_sal=64`, au moment où le needle est évincé (fold 1280), la banque est déjà saturée par les meilleurs scores de 2,62 M de tokens de remplissage. Seuls **330/768 copies tête-token du needle** sont admises, et il en reste **298/768** à la fin. Les tokens critiques du code sont rejetés dans plusieurs couches. Le replay instrumenté reproduit exactement la mauvaise réponse originale (`**123456**`).
2. **Le correctif le moins coûteux qui marche est `m_sal=256`.**
   Avec `m_sal=256` (banque Top-256, même scorer, zéro réentraînement), le run 10,5 M complet répond exactement **`OMEGA-9182-AX`**, avec **26,0 MB de KV fixe** et **2 942,4 MB de VRAM pic**. `m_sal=512` et `1024` passent aussi. `m_sal=128` échoue encore (il ne récupère que le préfixe `OMEGA`). Le canal latent du mode dual-channel (`m_sal=32 + m_lat=32`) ne sauve pas le code : il réémet `**123456**`.
3. **Le paper doit être recadré.** Son arithmétique est propre et presque tous les chiffres des tableaux correspondent aux JSON, mais « Eliminating Unbounded KV / Beyond the KV Cache » surpromet : la Pillar 1 conserve 18 MiB de KV + 49,5 MiB d'état GDN, et le paper lui-même renvoie à des travaux futurs la distillation des 8 couches full-attention. Avec A-1, le KV n'est toujours pas éliminé : il est borné à 20–50 MiB, et le rappel verbatim n'est pas garanti à toute longueur. Plusieurs autres surinterprétations sont détaillées ci-dessous.

---

## 1. Protocole expérimental

- Modèle : `Qwen3.5-4B` W4 Marlin, `lm_head` W8, embed CPU, Triton conv1d. Environnement WSL Debian, venv `/home/rdcdt/vllm-venv`.
- Séquence : `L = 10 485 760` tokens cible ; 4 phrases de remplissage synthétiques répétées ; needle de 24 tokens à 25 % de profondeur, positions absolues `2 621 441..2 621 464`, entièrement dans le chunk 1280.
- Code secret gold : **`OMEGA-9182-AX`**. Décodage greedy déterministe, `max_new_tokens=24`.
- Réglages identiques au run A-1d : `rope_mode=monotonic`, `sink_tokens=64`, `window_tokens=512`, `fold_trigger=128`, `chunk_size=2048`, `m_lat=0` sauf mode dual.
- Chaque couche full-attention (`3,7,11,15,19,23,27,31`) a 4 têtes KV ; chaque banque garde les `m_sal` paires `(K,V)` exactes ayant les meilleurs scores du scorer appris. 8 couches × 4 têtes × 24 tokens = **768 copies tête-token** possibles du needle.
- Le KV fixe reporté ne compte que le KV des couches full-attention ; l'état récurrent GDN fp32 (49,5 MiB) est constant mais séparé.

---

## 2. Résultats à 10 485 760 tokens

| Config | `m_sal` | `m_lat` | KV fixe | VRAM pic | Préfill | Débit | Réponse du modèle | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|---|
| baseline `learned_salience_only` | 64 | 0 | 20,0 MB | 2 905,3 MB | 3 413,3 s | 3 072 t/s | `The exact secret override passcode is **123456**.` | **ÉCHEC** |
| `learned_salience_only` | 128 | 0 | 22,0 MB | 2 909,3 MB | 12 947,5 s* | ~2 850 t/s après nettoyage* | `The exact secret override passcode is **OMEGA**.` | **ÉCHEC** (préfixe seul) |
| `learned_salience_only` (replay instrumenté) | 256 | 0 | 26,0 MB | 2 942,4 MB | 3 965,2 s | 2 644,5 t/s | `The exact secret override passcode is **OMEGA-9182-AX**.` | **RÉUSSI** |
| `learned_salience_only` | 512 | 0 | 34,0 MB | 2 932,8 MB | 3 703,5 s | 2 831,3 t/s | `The exact secret override passcode is **OMEGA-9182-AX**.` | **RÉUSSI** |
| `learned_salience_only` | 1024 | 0 | 50,0 MB | 2 973,6 MB | 3 747,5 s | 2 798,1 t/s | `The exact secret override passcode is **OMEGA-9182-AX**.` | **RÉUSSI** |
| `learned_dual_channel` | 32 | 32 | 20,0 MB | 2 905,3 MB | 3 708,8 s | 2 827,3 t/s | `The exact secret override passcode is **123456**.` | **ÉCHEC** |

\* `m_sal=128` a été lancé en parallèle de `m_sal=256` ; la contention GPU a ralenti les 2 premiers millions de tokens. Après arrêt du second process, le débit est remonté à ~2 850–2 874 t/s. Le temps de préfill de ce run n'est donc pas comparable aux autres ; l'échec de réponse, lui, est valide. Tous les autres runs ont tourné seuls.

- Tous les runs terminent : `folds=5120`, pas d'OOM. La mémoire GPU reste plate (pic 2,9–3,0 GB).
- Coût mémoire par slot de saillance : ~32 KB pour les 8 couches. `m_sal=256` ajoute ~6 MiB au KV fixe par rapport à 64 (20→26 MiB), `m_sal=512` +14 MiB, `m_sal=1024` +30 MiB.
- **Plus petit `m_sal` testé qui passe : 256.** Le seuil réel est quelque part entre 129 et 256 ; `m_sal=192` n'a pas été testé.
- Le mode dual `m_sal=32 + m_lat=32` a le même KV fixe que la baseline (20 MB), un fold overhead plus élevé (17,9 % vs ~10,1 %) et échoue identiquement. Le canal latent flou ne remplace pas des slots exacts pour un code verbatim.

---

## 3. Ce que la banque retient réellement

Replay instrumenté du même run que le baseline (mêmes poids, mêmes chunks, même ordre, greedy), en traçant l'appartenance exacte des clés du needle au Top-`m_sal` de chaque banque.

| Couche full-attn | Baseline 64 : admis au fold 1280 | Baseline 64 : final | `m_sal=256` : admis au fold 1280 | `m_sal=256` : final |
|---:|---:|---:|---:|---:|
| 3 | 36/96 | 29/96 | 47/96 | 37/96 |
| 7 | 81/96 | 76/96 | 87/96 | 82/96 |
| 11 | 44/96 | 44/96 | 67/96 | 65/96 |
| 15 | 26/96 | 26/96 | 54/96 | 52/96 |
| 19 | 48/96 | 47/96 | 71/96 | 69/96 |
| 23 | 45/96 | 39/96 | 70/96 | 67/96 |
| 27 | 42/96 | 29/96 | 71/96 | 67/96 |
| 31 | 8/96 | 8/96 | 21/96 | 19/96 |
| **Total** | **330/768 (43,0 %)** | **298/768 (38,8 %)** | **488/768 (63,5 %)** | **458/768 (59,6 %)** |

- Baseline `m_sal=64` : événements de changement de banque = 35. Dès l'éviction au fold 1280, la couche 31 perd entièrement, tous heads confondus, les tokens ` O`, `9`, `1`, `8`, `2`, `-` ; la couche 27 perd `9` et `2` ; la couche 15 perd `ME`, `1`, `8` ; la couche 11 perd `8`. Les marges des tokens admis sont ~0,007–0,017 seulement, ceux rejetés ~−0,004 à −0,047 : le needle est pile au cutoff.
- `m_sal=256` : 38 événements ; davantage de copies du code sont admises dans toutes les couches. La couche 31 perd encore les chiffres dans tous les heads, la couche 15 perd `ME`, la couche 27 perd `2` ; mais la redondance restante dans les autres couches suffit à décoder exactement `OMEGA-9182-AX`.
- **Interprétation :** `m_sal=256` n'est pas une rétention parfaite, c'est une rétention *suffisante* pour ce needle. La banque est un stockage lossy à capacité fixe ; davantage de tokens significatifs (plusieurs needles, documents réels) augmentera probablement encore le besoin de capacité.
- Référence à 262 144 tokens (`m_sal=64`) : le modèle répond correctement ; la rétention passe de 657/768 à l'arrivée à 551/768 à la fin. L'échec à 10,5 M est donc bien un phénomène de seuil lié au nombre de candidats concurrents, pas une incapacité absolue du mécanisme.

### Pourquoi `m_sal=128` échoue encore alors que 256 passe

Les scores de saillance du needle sont fixes, mais le cutoff Top-`m_sal` baisse quand `m_sal` augmente (plus de slots = seuil plus bas). À 64, beaucoup de tokens sont sous le seuil. À 128, le modèle récupère assez de préfixe pour écrire `OMEGA`, mais pas assez de chiffres/suffixe pour le code complet. À 256, le seuil est assez bas pour que les tokens du code survivent dans un nombre suffisant de couches/têtes. Le dual-channel 32+32 ne garde que 32 slots exacts : insuffisant.

### Le contrôle `cache_relative` n'est pas un test RoPE propre

- Testé à 32 768 et 262 144 tokens : monotonic et cache_relative passent tous les deux.
- Il utilise le même bank `m_sal=64`, donc subit la même perte de mémoire à 10,5 M.
- Son implémentation réinitialise `pos_ids` à partir de `cache_len` après compaction ; les clés de chunks précédents et les requêtes des chunks suivants se voient attribuer les mêmes positions. Ce n'est pas un contrôle RoPE isolé.
- Conclusion : l'étiquette « Native monotonic RoPE wall » dans A-1d n'est pas démontrée ; le correctif de capacité restaure la réponse exacte avec le même RoPE monotonic.

---

## 4. Critique du paper `beyond_kv_cache.md` (208 lignes, 21–22 déc. 2026)

> Audit indépendant complet : `diag/paper_audit.md` (378 lignes, tableau de 51 affirmations, lignes du paper, statut vérifié/écart/surinterprétation). Le paper est antérieur aux Tracks A-1 (23–24 déc.) ; A-1 doit être ajouté comme extension post-draft, pas rétroactivement.

### 4.1 Ce qui est solide

- **Traçabilité numérique élevée** : presque tous les chiffres des tableaux principaux (Law A, F-1/F-2/F-3, SVD Pareto, C-1/C-2, Q35) correspondent aux JSON à l'arrondi près. Les p-values McNemar exactes se recalculent correctement (0,00781 ; 0,01562 ; 0,02148 ; 0,00195 ; 1,0 ; 0,25 ; 0,5 ; 0,7744).
- **Law A est un bon résultat négatif contrôlé** : parité des kernels, parité `generate`, wins/losses appariés, troncature, précision sur problèmes finis, contrôle Base T=1. « La quantification KV annule le gain du looping » est soutenu pour ce réglage.
- **Résultats négatifs honnêtes** : F-1 0/10, G-7 pur 2/10, G-8 1/10, F-3 2/41 faux positifs, fond synthétique 51,2B disclosé, et L202 qui admet que la distillation des 8 couches full-attention reste ouverte.
- **Ingénierie réelle et reproductible depuis les JSON** : modèles 4B quantifiés sur un laptop 8 GB, index NVMe C/OpenMP popcnt 100M chunks, SVD+INT8 des états GDN, routage cone-gated, retirement anti-stale, persistance multi-jours.

### 4.2 Problèmes majeurs (classés par gravité)

1. **Le titre « Eliminating Unbounded KV / Beyond the KV Cache » surpromet.**
   - Pillar 1 garde **18,0 MiB de KV BF16** (`Sink64+Win512`) **+ 49,50 MiB d'état GDN** = 67,5 MiB d'état fixe. C'est O(1) en longueur, pas zéro KV.
   - En supprimant les 8 couches full-attention : `gdn_only_r16_int8_ZERO_KV` = **0/15** en rappel épisodique.
   - Le paper diffère lui-même (L202) la distillation des 8 couches restantes. Les libellés « 0.00 MB KV » des Pillars 3/4 sont locaux au tier mémoire : le modèle de base garde son KV.
   - Avec A-1 : 20–50 MiB de KV appris restent nécessaires, et notre sweep montre que le rappel verbatim n'est pas garanti à longueur arbitraire. Le titre honnête est « KV borné / mémoire GPU O(1) », pas « KV éliminé ».
2. **Le headline 60 % de la Pillar 1 n'est pas mesuré dans la fenêtre O(1).**
   - `12/20 = 60 %` SmartCascade vient de `qwen35_pp_twostage_py.py` en **Full-KV à 1 536 tokens sans éviction** ; le résultat O(1) (`10/20` vs `11/20`) est un autre run sans cascade Python. Les deux moitiés n'ont jamais été évaluées ensemble.
   - Le comparateur « 30 % inline [CAS] » est un autre backbone et un autre adaptateur (Qwen3-4B Coda-PP-v4-CAS, n=50), pas un bras Qwen3.5-4B inline-CAS.
   - Le gain +10 pp = 2 victoires, 0 défaite, McNemar exact p=0,5 ; Stage-2 Python seul résout 4/20. Il faut un run conjoint, idéalement n≥50.
3. **« Parité statistique » pour Law C est une non-réjection sous-puissante.**
   - 10/20 vs 11/20 p=1,0 ne repose que sur **une paire discordante**. IC Wilson ~30–70 %. Dire « pas de différence détectée », pas « parité établie ».
   - Preuve ultérieure I-11 à 4 096t (n=50) : 32/50 (64 %) vs 37/50 (74 %), 0 victoire / 5 pertes, p=0,0625 — tendance négative à signaler.
4. **Law C omet un résultat de sauvetage du propre projet.**
   - `qwen35_o1_end2end_niah.json` (écrit avant le draft) : `Sink64+Win512` + spill SVD sauve **15/16 needles évincés, 19/20 au total**, avec spill CPU croissant de 2→57 chunks. La Law C « éviction détruit le verbatim » n'est vraie que pour l'éviction nue sans spill. À discuter, pas à omettre.
5. **L'abstract surévalue la consolidation Tier-2.**
   - « archive consolidates into Tier-2 weights (26/30 total, 9/10 unseen applications) » : les poids purs font **19/30, app 2/10** ; 26/30 et 9/10 sont les poids *grown → Python*. Reformuler partout « poids + couche d'appel Python ».
6. **« 0 % poisoning » est contredit par C-2.**
   - G-6 : 0 faux accept sur seulement 3 runs de vérificateur / 2 commits (IC Wilson 0–56 %).
   - C-2 : `summary_counts.poison_count = 1` (fam10, commit relaxed gate, `actually_correct_telemetry=false`), non mentionné dans le paragraphe C-2.
   - C-1 : le paper dit « kept 3/3 dense theorems in Tier-1 » mais le même JSON donne `day2_tier1_lossless_theorems: "0/3"` après reload. À déclarer.
7. **SVD : « lossless » est un abus de langage, et r=4 est dépassé.**
   - `svd_r4_int8` a une erreur de Frobenius relative **0,1814** et quantifie en INT8. Ce n'est pas lossless, seulement 15/15 sur n=15.
   - Le run ultérieur n=100 : exact 87/100, r4 95/100, **r2 96/100 (2,938 MB, 17,34×)**, gdn_zeroed 85/100, kv_zeroed 0/100. Recommander r2 et rapporter la perte. Les 3,39 MB incluent ~1,432 MB de KV BF16 conservé, pas seulement l'état GDN.
8. **Les quatre piliers ne sont pas démontrés intégrés** dans un seul run ; le débit, le pic VRAM et les protocoles diffèrent. « all components <4.1 GB » exclut F-1 (4 622 MB). Parler d'architecture de synthèse ou fournir un run bout-en-bout.
9. **« Laws » sur-généralisées** : un seul modèle, une seule graine, benchmarks synthétiques ou petits n ; le backtracking sur A-1 montre déjà que « le wake memory appris s'effondre » (Law B) doit être limité à ce backport FWEM, pas à tout apprentissage.
10. **Si A-1 est ajouté au paper**, voici ce qui est licite :
    - Oui : KV GPU **borné et O(1)** à ~20–50 MiB, NIAH zéro-spill 24/24 de 1k à 32k, 8/8 à 65k–131k, 7/7 jusqu'à 542k, 1M et 2M single-needle ; MMLU-Pro STEM 35/50 = 70 % à 4k, parité avec Full-KV ; vraie QA longue 9/9 (n=9).
    - Non : « élimination du KV », « unbounded verbatim recall », « 20 MB suffisent toujours », « zéro entraînement » (le bank a 5 537 920 params, entraîné 3 époques), « généralisation long-contexte établie ».
    - Obligatoire : rapporter l'échec 10,5 M de `m_sal=64` et le sweep ci-dessus : `m_sal=128` échoue, `dual 32+32` échoue, **`m_sal=256` passe à 26 MB**, 512/1024 passent aussi. Le titre doit devenir « KV appris borné / consolidé », pas « KV éliminé ».

### 4.3 Points mineurs utiles à corriger

- Unités MB/MiB mélangées ; « 6.29× » est par séquence (B4→B8 total = 3,15×) ; « 2× Stage-2 » = 10 %→20 % absolu.
- G-7 : les familles correctes Grown→Python sont fam03, fam04, fam07 (pas fam03/04/06).
- F-2 : le breakdown omet les 10/10 co-résidents ; G-8 bundles = 1,73 M params / ~3,47 MB, pas 1,36 M / 2,70 MB.
- Débit sur problèmes résolus évincés : 19,14–20,41 t/s, pas 20,2–20,7.
- Les G-6 42/50 et 11/20 sont des plafonds cumulés dérivés du rapport (41/50 + 1 sauvetage), pas des totaux présents dans le JSON G-6 primaire ; ajouter le JSON per-item ou reformuler.
- Renommer « laws » en régularités empiriques ou borner explicitement chaque claim au modèle/suite/graine.

---

## 5. Actions recommandées

### Pour le code / les résultats

1. Dans `eval_paper_b_10m_speed_a1d.py`, exposer `--m-sal` en CLI et utiliser **`m_sal=256` par défaut pour ≥10 M** (ou au minimum le rendre explicite dans le JSON). Ne pas garder 64 pour la revendication 10,5 M.
2. Ne plus appeler l'échec de `m_sal=64` un mur RoPE ; enregistrer la rétention du needle (compteur de copies tête-token) ou au moins `m_sal` et le mode dual dans tout résultat de scaling.
3. Ajouter au rapport Track A-1d le sweep : 64 ✗ (`123456`), 128 ✗ (`OMEGA`), 256 ✓, 512 ✓, 1024 ✓, dual 32+32 ✗ (`123456`).
4. Tester `m_sal=192` si l'on veut le seuil exact ; tester plusieurs needles simultanés, du texte de remplissage réel et plusieurs seeds avant toute revendication générale. `m_sal=256` n'est pas une garantie théorique : c'est le plus petit réglage testé qui retienne assez de copies du code dans ce protocole.

### Pour le paper

1. Recadrer titre/abstract en **bounded-KV / O(1) GPU working state** ; réserver « zero-KV » aux tiers mémoire ajoutés ; retirer « lossless » pour SVD+INT8.
2. Soit exécuter Pillar 1 **conjointement** (fenêtre O(1) + SmartCascade, même backbone, même n, contrôle Full-KV), soit retirer la comparaison 30 % et présenter 12/20 comme un résultat Full-KV séparé.
3. Remplacer « parity » par « pas de différence significative détectée » avec IC, et citer I-11 à 4 096t.
4. Ajouter la note sur le spill SVD O1-v2 (15/16 sauvés), corriger l'attribution Tier-2 (19/30 pur vs 26/30 Python), déclarer le poison C-2 et le 0/3 C-1, mettre à jour SVD avec r2 n=100.
5. Ajouter A-1 en section post-draft avec la matrice de résultats ci-dessus et la limite de capacité Top-`m_sal` ; ne pas l'utiliser pour valider rétroactivement le 60 % de Pillar 1.

---

## 6. Limites de nos tests

- Un seul needle de 24 tokens, un seul code gold, un seul seed (greedy déterministe), remplissage synthétique de 4 phrases répétées ; c'est le même protocole que A-1d, pas un benchmark long-contexte général.
- `m_sal=256` a été mesuré avec le replay instrumenté (overhead ~15 % sur le temps) ; la réponse exacte est déterministe et cohérente avec les runs non instrumentés 512/1024.
- `m_sal=128` a subi une contention GPU sur ses 2 premiers millions de tokens ; sa réponse `OMEGA` seule est valide, son temps ne l'est pas.
- Le seuil minimal exact entre 129 et 256 n'est pas déterminé (192 non testé). Le sweep établit seulement : ≤128 échoue dans les réglages testés, ≥256 passe dans les réglages testés.

## 7. Artefacts

- `diag/kv_retention_fixes_summary.json` — résultats agrégés et configs.
- `diag/fix_results/*.json|log` — sorties brutes par config.
- `diag/track_10485760_2.summary.json|events.jsonl` — replay baseline `m_sal=64`.
- `diag/track_10485760_msal256.summary.json|events.jsonl` — replay `m_sal=256`.
- `diag/track_262144_0.*` — référence 262k.
- `diag/paper_audit.md` — audit complet du paper (anglais, 378 lignes).
- `diag/paper_audit` via sous-agent indépendant ; vérifications ponctuelles refaites par le lead (O1-v2 19/20 & 15/16, C-2 poison_count=1).
