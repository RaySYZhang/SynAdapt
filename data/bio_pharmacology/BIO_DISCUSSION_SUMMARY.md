# SynAdapt 生物与药理讨论补充实验自动汇总报告

## B1. 跨癌种谱系与未见细胞系分层增益（药理环境适配归因）
| dataset | tissue | n_cell_lines | mean_pos_rate | mean_synadapt_ap | mean_base_ap | mean_delta_ap | win_rate_vs_base | mean_synadapt_ef5 | mean_beta_regime |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ALMANAC-COSMIC | Other/Unmapped | 1 | 0.0723 | 0.3952 | 0.3547 | 0.0404 | 1.0 | 6.32 | 0.2678 |
| ALMANAC-COSMIC | Ovarian | 6 | 0.1055 | 0.5158 | 0.4848 | 0.031 | 1.0 | 6.59 | 0.3076 |
| ALMANAC-COSMIC | Prostate | 2 | 0.1192 | 0.4906 | 0.4612 | 0.0294 | 1.0 | 5.58 | 0.265 |
| ALMANAC-COSMIC | Renal | 7 | 0.0979 | 0.4421 | 0.4159 | 0.0263 | 1.0 | 6.14 | 0.3134 |
| ALMANAC-COSMIC | Lung | 8 | 0.1077 | 0.4236 | 0.3992 | 0.0245 | 1.0 | 5.67 | 0.3298 |
| ALMANAC-COSMIC | Leukemia | 6 | 0.219 | 0.5148 | 0.4908 | 0.024 | 1.0 | 3.48 | 0.3051 |
| ALMANAC-COSMIC | Melanoma | 7 | 0.1194 | 0.4822 | 0.4628 | 0.0193 | 0.8571 | 5.77 | 0.3232 |
| ALMANAC-COSMIC | Breast | 6 | 0.1208 | 0.4602 | 0.4426 | 0.0176 | 1.0 | 5.33 | 0.324 |
| ALMANAC-COSMIC | CNS | 5 | 0.116 | 0.5084 | 0.4921 | 0.0163 | 1.0 | 6.08 | 0.3463 |
| ALMANAC-COSMIC | Colon | 7 | 0.1053 | 0.4185 | 0.4025 | 0.016 | 1.0 | 5.64 | 0.3012 |
| DrugComb | Lung | 1 | 0.0334 | 0.5931 | 0.5004 | 0.0928 | 1.0 | 11.98 | 0.2068 |
| DrugComb | Other/Unmapped | 1 | 0.033 | 0.5545 | 0.4995 | 0.055 | 1.0 | 12.13 | 0.2118 |
| DrugComb | Melanoma | 2 | 0.0437 | 0.5508 | 0.5168 | 0.034 | 0.5 | 10.48 | 0.2102 |
| ONEIL-COSMIC | Melanoma | 5 | 0.0944 | 0.5728 | 0.5391 | 0.0337 | 0.8 | 7.72 | 0.4124 |
| ONEIL-COSMIC | Lung | 6 | 0.0936 | 0.5836 | 0.56 | 0.0235 | 0.8333 | 8.18 | 0.4281 |
| ONEIL-COSMIC | Ovarian | 6 | 0.0912 | 0.4832 | 0.4635 | 0.0198 | 0.6667 | 6.61 | 0.4233 |
| ONEIL-COSMIC | Colon | 6 | 0.0847 | 0.5444 | 0.5256 | 0.0188 | 0.8333 | 6.81 | 0.4176 |
| ONEIL-COSMIC | Other/Unmapped | 6 | 0.0767 | 0.4242 | 0.4062 | 0.018 | 1.0 | 6.39 | 0.419 |
| ONEIL-COSMIC | Breast | 2 | 0.1064 | 0.3577 | 0.3634 | -0.0056 | 0.5 | 4.15 | 0.4192 |
| ONEIL-COSMIC | Prostate | 1 | 0.1012 | 0.3865 | 0.4246 | -0.0381 | 0.0 | 4.39 | 0.4393 |

- 全部未见细胞系层面，SynAdapt 超越冻结基础塔的胜率：**90.1%**（共 91 株-队列评估）。

## B2. 同一药对跨肿瘤微环境“协同/拮抗极性反转”分辨力
| dataset | n_context_dependent_pairs | mean_synadapt_pair_auroc | mean_base_pair_auroc | mean_delta_auroc | mean_synadapt_pair_ap | mean_base_pair_ap | mean_delta_ap | pct_pairs_synadapt_wins_ap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ALMANAC-COSMIC | 1095 | 0.4991 | 0.4945 | 0.0046 | 0.2641 | 0.2586 | 0.0055 | 0.5014 |
| ONEIL-COSMIC | 221 | 0.4774 | 0.4873 | -0.0099 | 0.271 | 0.2792 | -0.0083 | 0.3937 |

## B3. 湿实验早期富集倍数与高置信未见协同组合
| dataset | eval_mode | top_pct | baseline_prevalence | synadapt_hit_rate | base_hit_rate | synadapt_enrichment_factor | base_enrichment_factor | synadapt_recall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ALMANAC-COSMIC | Cell-OOD | Top-1% | 0.1193 | 0.8885 | 0.8747 | 7.48 | 7.37 | 0.075 |
| ALMANAC-COSMIC | Cell-OOD | Top-5% | 0.1193 | 0.6407 | 0.6234 | 5.39 | 5.24 | 0.2696 |
| ALMANAC-COSMIC | Drug-OOD | Top-1% | 0.1197 | 0.5703 | 0.5133 | 4.74 | 4.26 | 0.0475 |
| ALMANAC-COSMIC | Drug-OOD | Top-5% | 0.1197 | 0.4207 | 0.3813 | 3.52 | 3.18 | 0.1759 |
| DrugComb | Cell-OOD | Top-1% | 0.0341 | 0.9111 | 0.9111 | 26.74 | 26.74 | 0.2847 |
| DrugComb | Cell-OOD | Top-5% | 0.0341 | 0.4789 | 0.4413 | 14.06 | 12.95 | 0.7083 |
| DrugComb | Drug-OOD | Top-1% | 0.0491 | 0.5344 | 0.5426 | 11.4 | 11.72 | 0.1147 |
| DrugComb | Drug-OOD | Top-5% | 0.0491 | 0.3001 | 0.288 | 6.14 | 6.08 | 0.3073 |
| ONEIL-COSMIC | Cell-OOD | Top-1% | 0.0894 | 0.7635 | 0.7698 | 8.67 | 8.76 | 0.0879 |
| ONEIL-COSMIC | Cell-OOD | Top-5% | 0.0894 | 0.5659 | 0.5529 | 6.39 | 6.23 | 0.3202 |
| ONEIL-COSMIC | Drug-OOD | Top-1% | 0.0911 | 0.6594 | 0.6454 | 8.46 | 8.31 | 0.0856 |
| ONEIL-COSMIC | Drug-OOD | Top-5% | 0.0911 | 0.3653 | 0.3612 | 4.48 | 4.47 | 0.224 |

### Top 高置信真阳性未见组合预览（每库前 5 条，完整列表见 `B3_top_unseen_cases.csv`）
| dataset | eval_mode | pair_key | cell_line | tissue | loewe | score | base_score | epistemic_sd |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ALMANAC-COSMIC | cell | 148124 + 2733525 | CCRF-CEM | Leukemia | 418.0 | 1.0 | 1.0 | 0.0539 |
| ALMANAC-COSMIC | cell | 148124 + 2733525 | MOLT-4 | Leukemia | 689.0 | 0.9998 | 1.0 | 0.0678 |
| ALMANAC-COSMIC | cell | 2733525 + 457193 | CCRF-CEM | Leukemia | 260.0 | 0.9998 | 1.0 | 0.047 |
| ALMANAC-COSMIC | drug | 148124 + 36314 | SF539 | CNS | 54.0 | 0.964 | 0.999 | 0.2681 |
| ALMANAC-COSMIC | drug | 148124 + 9941095 | RPMI-8226 | Leukemia | 401.0 | 0.9512 | 0.993 | 0.1515 |
| ALMANAC-COSMIC | drug | 148124 + 9941095 | HL-60 | Leukemia | 277.0 | 0.9482 | 0.9904 | 0.1593 |
| DrugComb | cell | PLICAMYCIN + VISMODEGIB | SKMEL28 | Melanoma | 25.34 | 0.9279 | 0.9833 | 0.0904 |
| DrugComb | cell | PLICAMYCIN + VANDETANIB | SKMEL28 | Melanoma | 32.47 | 0.9105 | 0.969 | 0.1043 |
| DrugComb | cell | ABIRATERONE + PLICAMYCIN | SKMEL28 | Melanoma | 31.69 | 0.9038 | 0.9588 | 0.0635 |
| DrugComb | drug | CABAZITAXEL + TRETINOIN | A549 | Lung | 14.13 | 0.8702 | 0.4012 | 0.098 |
| DrugComb | drug | 4543CHLOROPHENYL3OXOPIPERAZIN1YLMETHYL1HIMIDAZOL1YLMETHYLBENZONITRILE + SUNITINIB | RPMI7951 | Melanoma | 33.25 | 0.8567 | 0.9058 | 0.4022 |
| DrugComb | drug | PLICAMYCIN + VANDETANIB | SF539 | CNS | 25.64 | 0.8551 | 0.4172 | 0.0779 |
| ONEIL-COSMIC | cell | 11520894 + 11977753 | SW620 | Colon | 82.795 | 0.9954 | 0.9997 | 0.1981 |
| ONEIL-COSMIC | cell | 11520894 + 11977753 | A375 | Melanoma | 69.9184 | 0.9943 | 0.9994 | 0.2038 |
| ONEIL-COSMIC | cell | 11520894 + 11977753 | A427 | Other/Unmapped | 60.807 | 0.9927 | 0.999 | 0.1597 |
| ONEIL-COSMIC | drug | 11977753 + 36314 | T47D | Breast | 97.8085 | 0.9968 | 0.9968 | 0.1355 |
| ONEIL-COSMIC | drug | 11977753 + 36462 | T47D | Breast | 101.6126 | 0.9946 | 0.9946 | 0.0821 |
| ONEIL-COSMIC | drug | 11977753 + 6710780 | T47D | Breast | 54.5043 | 0.9941 | 0.9941 | 0.1669 |

### DrugComb 67.4% 掩码灰区低不确定性高潜能候选（共导出 30 条至 `B3_drugcomb_grayzone_candidates.csv`）
| dataset | eval_mode | pair_key | cell_line | tissue | observed_loewe | synadapt_prob | base_prob | pred_reg_score | epistemic_sd | beta_regime |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DrugComb | drug | CABAZITAXEL + TRETINOIN | SNB75 | CNS | -9.12 | 0.8733 | 0.4308 | -5.0102 | 0.0651 | 0.3334 |
| DrugComb | cell | PLICAMYCIN + VISMODEGIB | NCIH226 | Lung | 9.69 | 0.8656 | 0.9317 | 15.3388 | 0.1673 | 0.2226 |
| DrugComb | drug | PLICAMYCIN + VANDETANIB | NCIH522 | Lung | 0.61 | 0.8577 | 0.4262 | 1.1668 | 0.1245 | 0.3354 |
| DrugComb | drug | CABAZITAXEL + TRETINOIN | SF539 | CNS | 5.23 | 0.8511 | 0.3668 | -4.107 | 0.0719 | 0.3334 |
| DrugComb | drug | CABAZITAXEL + TRETINOIN | CAKI1 | Renal | 5.03 | 0.8498 | 0.3641 | -6.2172 | 0.1009 | 0.3326 |
| DrugComb | drug | CABAZITAXEL + LAPATINIB | OVCAR8 | Ovarian | -1.71 | 0.8494 | 0.37 | -5.6043 | 0.1104 | 0.3327 |
| DrugComb | drug | CABAZITAXEL + TRETINOIN | T47D | Breast | 1.86 | 0.8466 | 0.375 | -3.102 | 0.0986 | 0.3332 |
| DrugComb | drug | CABAZITAXEL + TRETINOIN | K562 | Leukemia | 0.55 | 0.8457 | 0.345 | -4.5109 | 0.0952 | 0.3326 |
| DrugComb | drug | CABAZITAXEL + TRETINOIN | A498 | Renal | -7.13 | 0.8425 | 0.3733 | -5.2316 | 0.0798 | 0.3328 |
| DrugComb | drug | CABAZITAXEL + LAPATINIB | SNB75 | CNS | -8.49 | 0.8383 | 0.3846 | -4.1537 | 0.1285 | 0.3325 |

## B4. 药物级正交 LLM 语义增量与认知不确定性湿实验风控
- **ALMANAC-COSMIC**：评估 86 种药物，其中 **19 种（22.1%）** 同时满足 `Full > No_LLM` 且 `Full > Shuffle_LLM`（正交文本净正向增益）。
- **DrugComb**：评估 84 种药物，其中 **25 种（29.8%）** 同时满足 `Full > No_LLM` 且 `Full > Shuffle_LLM`（正交文本净正向增益）。
- **ONEIL-COSMIC**：评估 38 种药物，其中 **6 种（15.8%）** 同时满足 `Full > No_LLM` 且 `Full > Shuffle_LLM`（正交文本净正向增益）。

### 认知不确定性 ($\sigma_{\text{epi}}$) 拒识 Risk-Coverage 曲线汇总（100% vs. 70% vs. 50% 覆盖率）
| dataset | eval_mode | coverage | abstained_pct | mean_ap | mean_p5 | mean_ef5 |
| --- | --- | --- | --- | --- | --- | --- |
| ALMANAC-COSMIC | Cell-OOD | 1.0 | 0 | 0.4598 | 0.6407 | 5.39 |
| ALMANAC-COSMIC | Cell-OOD | 0.7 | 30 | 0.5143 | 0.7024 | 5.91 |
| ALMANAC-COSMIC | Cell-OOD | 0.5 | 50 | 0.5463 | 0.7338 | 6.31 |
| ALMANAC-COSMIC | Drug-OOD | 1.0 | 0 | 0.2902 | 0.4207 | 3.52 |
| ALMANAC-COSMIC | Drug-OOD | 0.7 | 30 | 0.2908 | 0.4323 | 4.01 |
| ALMANAC-COSMIC | Drug-OOD | 0.5 | 50 | 0.2884 | 0.4288 | 4.24 |
| DrugComb | Cell-OOD | 1.0 | 0 | 0.6496 | 0.4789 | 14.06 |
| DrugComb | Cell-OOD | 0.7 | 30 | 0.7352 | 0.5267 | 16.06 |
| DrugComb | Cell-OOD | 0.5 | 50 | 0.7497 | 0.5185 | 16.31 |
| DrugComb | Drug-OOD | 1.0 | 0 | 0.2747 | 0.3001 | 6.14 |
| DrugComb | Drug-OOD | 0.7 | 30 | 0.2745 | 0.2582 | 6.85 |
| DrugComb | Drug-OOD | 0.5 | 50 | 0.2836 | 0.251 | 7.11 |
| ONEIL-COSMIC | Cell-OOD | 1.0 | 0 | 0.4608 | 0.5659 | 6.39 |
| ONEIL-COSMIC | Cell-OOD | 0.7 | 30 | 0.4701 | 0.534 | 8.62 |
| ONEIL-COSMIC | Cell-OOD | 0.5 | 50 | 0.4496 | 0.4722 | 9.65 |
| ONEIL-COSMIC | Drug-OOD | 1.0 | 0 | 0.2919 | 0.3653 | 4.48 |
| ONEIL-COSMIC | Drug-OOD | 0.7 | 30 | 0.267 | 0.3357 | 5.05 |
| ONEIL-COSMIC | Drug-OOD | 0.5 | 50 | 0.262 | 0.3116 | 5.22 |
